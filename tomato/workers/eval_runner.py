"""Eval runner: background jobs that compare prompt versions across models.

    python -m tomato.workers.eval_runner

A run is a grid: every dataset item x every prompt version x every model.
Each cell is one real request THROUGH THE GATEWAY (so evals are traced and
billed like any other team), scored against the item's expected answer.

The job queue is just the eval_runs table. `FOR UPDATE SKIP LOCKED` lets any
number of runners poll it safely: each queued run is claimed by exactly one.
"""
import asyncio
import time

import httpx

from tomato import auth, catalog, db
from tomato.config import settings

CONCURRENCY = 4
POLL_SECONDS = 2


def score(output: str, expected: str, scorer: str) -> bool:
    output, expected = (output or "").strip().lower(), expected.strip().lower()
    if scorer == "exact":
        return output.strip(" .\"'") == expected
    return expected in output  # "contains"


async def claim_run() -> dict | None:
    row = await db.pool().fetchrow(
        """UPDATE eval_runs SET status = 'running', started_at = now()
           WHERE id = (SELECT id FROM eval_runs WHERE status = 'queued'
                       ORDER BY created_at FOR UPDATE SKIP LOCKED LIMIT 1)
           RETURNING *"""
    )
    return dict(row) if row else None


async def run_cell(client: httpx.AsyncClient, api_key: str, run: dict, prompt_name: str,
                   item: dict, version: int, model: str) -> None:
    started = time.perf_counter()
    result = {"output": None, "correct": False, "cost": 0.0, "pt": 0, "ct": 0, "error": None}
    try:
        reply = await client.post(
            f"{settings.gateway_url}/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "X-Tomato-Route": "eval",
                "X-Tomato-Cache": "off",        # measure the model, not the cache
                "X-Tomato-No-Fallback": "1",    # measure THIS model, not whatever it fell back to
            },
            json={
                "model": model,
                "prompt": {"name": prompt_name, "version": version, "variables": item["variables"]},
                "messages": [{"role": "user", "content": item["input"]}],
                "max_tokens": 300,
            },
        )
        data = reply.json()
        if reply.status_code != 200:
            result["error"] = (data.get("error") or {}).get("message", f"HTTP {reply.status_code}")[:300]
        else:
            usage = data.get("usage") or {}
            result["output"] = data["choices"][0]["message"].get("content") or ""
            result["pt"], result["ct"] = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
            served_by = catalog.get(data.get("model"))
            result["cost"] = served_by.cost_inr(result["pt"], result["ct"]) if served_by else 0.0
            result["correct"] = score(result["output"], item["expected"], run["scorer"])
    except Exception as error:
        result["error"] = repr(error)[:300]
    await db.pool().execute(
        """INSERT INTO eval_results (run_id, item_id, version, model, output, correct, latency_ms,
                                     cost_inr, prompt_tokens, completion_tokens, error)
           VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11) ON CONFLICT DO NOTHING""",
        run["id"], item["id"], version, model, result["output"], result["correct"],
        (time.perf_counter() - started) * 1000, result["cost"], result["pt"], result["ct"], result["error"],
    )


async def execute_run(run: dict, api_key: str) -> None:
    prompt_name = await db.pool().fetchval("SELECT name FROM prompts WHERE id = $1", run["prompt_id"])
    items = [dict(r) for r in await db.pool().fetch(
        "SELECT id, input, variables, expected FROM eval_items WHERE dataset_id = $1 ORDER BY id", run["dataset_id"]
    )]
    gate = asyncio.Semaphore(CONCURRENCY)  # be a polite client: a few requests at a time

    async with httpx.AsyncClient(timeout=120) as client:
        async def guarded(item, version, model):
            async with gate:
                await run_cell(client, api_key, run, prompt_name, item, version, model)

        await asyncio.gather(*[
            guarded(item, version, model)
            for version in run["versions"] for model in run["models"] for item in items
        ])


async def work_once(api_key: str) -> bool:
    run = await claim_run()
    if run is None:
        return False
    try:
        await execute_run(run, api_key)
        await db.pool().execute("UPDATE eval_runs SET status = 'done', finished_at = now() WHERE id = $1", run["id"])
    except Exception as error:
        await db.pool().execute(
            "UPDATE eval_runs SET status = 'failed', error = $2, finished_at = now() WHERE id = $1",
            run["id"], repr(error)[:500],
        )
    return True


async def main() -> None:
    await db.init_db()
    api_key = await auth.internal_key("platform-evals")
    print("eval runner started", flush=True)
    while True:
        try:
            if not await work_once(api_key):
                await asyncio.sleep(POLL_SECONDS)
        except Exception as error:
            print(f"eval runner error: {error!r}", flush=True)
            await asyncio.sleep(POLL_SECONDS)


if __name__ == "__main__":
    asyncio.run(main())
