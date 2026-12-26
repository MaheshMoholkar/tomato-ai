"""The gateway's side of the trace pipeline: gateway -> queue -> trace store.

The gateway never writes traces to Postgres itself. It drops one JSON message
on a Redis Stream and moves on. A separate process (workers/trace_worker.py)
reads the stream and does the slow, batched database writes.

Why: the caller is waiting for tokens, not for our bookkeeping. If the trace
store is slow or down, requests are unaffected; messages simply wait in the
stream.
"""
import asyncio
import json

from tomato import kv

MAX_STREAM_LENGTH = 100_000  # cap memory if the worker is down; oldest traces are dropped first

_background: set[asyncio.Task] = set()


def run_in_background(coroutine) -> None:
    """Start a task without awaiting it. The set keeps a reference so the task
    is not garbage-collected before it finishes."""
    task = asyncio.create_task(coroutine)
    _background.add(task)
    task.add_done_callback(_background.discard)


async def _publish(trace: dict) -> None:
    try:
        await kv.client().xadd(
            kv.k(kv.TRACE_STREAM), {"trace": json.dumps(trace, default=str)},
            maxlen=MAX_STREAM_LENGTH, approximate=True,
        )
    except Exception:
        pass  # losing a trace is acceptable; failing a request because of one is not


def emit(trace: dict) -> None:
    """Fire and forget. This is where the hot path ends."""
    run_in_background(_publish(trace))


async def drain() -> None:
    """Wait for in-flight background work (used at shutdown and in tests)."""
    if _background:
        await asyncio.gather(*list(_background), return_exceptions=True)
