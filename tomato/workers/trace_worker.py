"""Trace worker: the consumer side of gateway -> queue -> trace store.

    python -m tomato.workers.trace_worker

It reads trace messages from a Redis Stream through a CONSUMER GROUP and
writes them to Postgres in batches.

Delivery guarantee, in three parts:
  * at-least-once from the queue: a message is only acknowledged (XACK) after
    its batch is committed. Until then Redis keeps it in the group's "pending"
    list, under the name of the consumer that read it.
  * recovery: every worker regularly takes over (XAUTOCLAIM) messages that have
    sat pending for more than a minute, whoever read them. So a worker that
    crashed mid-batch, or a batch whose insert failed, is picked up again by
    any worker, including a restarted one with a new name.
  * idempotent writes: the trace id is the primary key and the insert says
    ON CONFLICT DO NOTHING, so a redelivered message cannot create a duplicate.
At-least-once + idempotent = each trace is stored exactly once.
"""
import asyncio
import json
import os
import socket
import time
from datetime import datetime, timezone

from redis.exceptions import ResponseError

from tomato import db, kv

GROUP = "trace-writers"
STALE_AFTER_MS = 60_000     # a message pending this long belongs to a dead or failed batch
RECLAIM_EVERY_S = 30
COLUMNS = (
    "id", "ts", "team_id", "key_id", "route", "policy", "requested_model", "provider", "model",
    "status", "error", "stream", "cache", "fallback", "attempts", "prompt_tokens", "completion_tokens",
    "cost_inr", "latency_ms", "ttfb_ms", "overhead_ms", "session_id", "prompt_ref", "variant",
    "shadow_of", "pii", "request", "response",
)
DEFAULTS = {"stream": False, "cache": "miss", "fallback": False, "attempts": [], "prompt_tokens": 0,
            "completion_tokens": 0, "cost_inr": 0, "latency_ms": 0, "pii": {}, "status": 0}
INSERT = (
    f"INSERT INTO traces ({', '.join(COLUMNS)}) "
    f"VALUES ({', '.join(f'${i}' for i in range(1, len(COLUMNS) + 1))}) ON CONFLICT (id) DO NOTHING"
)


def _row(trace: dict) -> tuple:
    trace = {**DEFAULTS, **{k: v for k, v in trace.items() if v is not None}}
    trace["ts"] = datetime.fromtimestamp(float(trace.get("ts") or 0), tz=timezone.utc)
    return tuple(trace.get(column) for column in COLUMNS)


async def ensure_group() -> None:
    try:
        # id="0": a brand-new group starts from the oldest message still in the stream.
        await kv.client().xgroup_create(kv.k(kv.TRACE_STREAM), GROUP, id="0", mkstream=True)
    except ResponseError as error:
        if "BUSYGROUP" not in str(error):  # BUSYGROUP = the group already exists, which is fine
            raise


async def _store(entries: list) -> int:
    """Write a batch to Postgres, then acknowledge it. If the insert raises,
    nothing is acknowledged and the messages stay pending for a later reclaim."""
    if not entries:
        return 0
    rows = []
    for _, fields in entries:
        try:
            rows.append(_row(json.loads(fields["trace"])))
        except Exception:
            continue  # a malformed message is acknowledged and dropped, not retried forever
    if rows:
        await db.pool().executemany(INSERT, rows)
    await kv.client().xack(kv.k(kv.TRACE_STREAM), GROUP, *[entry_id for entry_id, _ in entries])
    return len(entries)


async def process_batch(consumer: str, *, block_ms: int = 2000, count: int = 200) -> int:
    """Read up to `count` NEW messages, store them, acknowledge them. Returns how many."""
    reply = await kv.client().xreadgroup(
        GROUP, consumer, {kv.k(kv.TRACE_STREAM): ">"}, count=count, block=block_ms
    )
    return await _store(reply[0][1] if reply else [])


async def reclaim_stale(consumer: str, *, min_idle_ms: int = STALE_AFTER_MS, count: int = 200) -> int:
    """Take over messages some consumer read but never acknowledged, and store them."""
    reply = await kv.client().xautoclaim(
        kv.k(kv.TRACE_STREAM), GROUP, consumer, min_idle_time=min_idle_ms, start_id="0-0", count=count
    )
    # Entries deleted from the stream since they were read come back with no fields: skip those.
    return await _store([(entry_id, fields) for entry_id, fields in reply[1] if fields])


async def main() -> None:
    await db.init_db()
    await ensure_group()
    consumer = f"{socket.gethostname()}-{os.getpid()}"
    print(f"trace worker {consumer} started", flush=True)
    last_reclaim = 0.0
    while True:
        try:
            if time.monotonic() - last_reclaim > RECLAIM_EVERY_S:
                last_reclaim = time.monotonic()
                while await reclaim_stale(consumer):
                    pass
            await process_batch(consumer)
        except Exception as error:
            print(f"trace worker error: {error!r}", flush=True)
            await asyncio.sleep(1)


if __name__ == "__main__":
    asyncio.run(main())
