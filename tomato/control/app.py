"""The control plane: where humans configure the platform and look at it.

    uvicorn tomato.control.app:app --port 8081

It owns the prompt registry and eval runs, and will own teams, keys, budgets,
routing policies and the dashboards. It is never on the path of an LLM
request: if this service is down, the gateway keeps serving with the
configuration it has. The two only meet in Postgres and Redis.
"""
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request

from tomato import db, kv, seed
from tomato.catalog import MODELS
from tomato.config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    await db.init_db()
    await seed.seed()
    yield
    await kv.close_kv()
    await db.close_db()


app = FastAPI(title="Tomato AI Control Plane", lifespan=lifespan, docs_url=None, redoc_url=None)


def admin(request: Request) -> None:
    """Every admin API call must carry the admin token."""
    token = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
    if token != settings.admin_token:
        raise HTTPException(401, "admin token required")


def rows(records) -> list[dict]:
    return [dict(r) for r in records]


@app.get("/healthz")
async def healthz():
    return {"ok": True}


@app.get("/admin/api/models", dependencies=[Depends(admin)])
async def list_models():
    return [{"id": m.id, "provider": m.provider, "tier": m.tier} for m in MODELS.values()]


# ----------------------------------------------------- prompt registry -----

@app.get("/admin/api/prompts", dependencies=[Depends(admin)])
async def list_prompts():
    prompts = rows(await db.pool().fetch("SELECT * FROM prompts ORDER BY name"))
    versions = rows(await db.pool().fetch("SELECT * FROM prompt_versions ORDER BY version"))
    for prompt in prompts:
        prompt["versions"] = [v for v in versions if v["prompt_id"] == prompt["id"]]
    return prompts


@app.post("/admin/api/prompts", dependencies=[Depends(admin)])
async def save_prompt(body: dict):
    """Create a prompt, or add a new version to an existing one. Versions are
    never edited in place: that is what makes an eval result reproducible."""
    name, template = (body.get("name") or "").strip(), body.get("template") or ""
    if not name or not template.strip():
        raise HTTPException(400, "name and template are required")
    async with db.pool().acquire() as conn, conn.transaction():
        prompt_id = await conn.fetchval(
            """INSERT INTO prompts (name) VALUES ($1)
               ON CONFLICT (name) DO UPDATE SET name = EXCLUDED.name RETURNING id""", name)
        version = await conn.fetchval(
            "SELECT COALESCE(MAX(version), 0) + 1 FROM prompt_versions WHERE prompt_id = $1", prompt_id)
        await conn.execute(
            "INSERT INTO prompt_versions (prompt_id, version, template, note) VALUES ($1, $2, $3, $4)",
            prompt_id, version, template, body.get("note") or "")
        # The first version of a prompt goes live automatically; later ones must be promoted.
        await conn.execute(
            "UPDATE prompts SET live_version = $2 WHERE id = $1 AND live_version IS NULL", prompt_id, version)
    return {"name": name, "version": version}


@app.post("/admin/api/prompts/{name}/promote", dependencies=[Depends(admin)])
async def promote_prompt(name: str, body: dict):
    """Make a version live. One UPDATE; gateways pick it up within seconds. No deploy."""
    updated = await db.pool().fetchval(
        """UPDATE prompts p SET live_version = $2
           WHERE p.name = $1 AND EXISTS (
               SELECT 1 FROM prompt_versions v WHERE v.prompt_id = p.id AND v.version = $2)
           RETURNING p.live_version""",
        name, int(body.get("version") or 0),
    )
    if updated is None:
        raise HTTPException(404, "prompt or version not found")
    return {"name": name, "live_version": updated}


# --------------------------------------------------------------- evals -----

@app.get("/admin/api/datasets", dependencies=[Depends(admin)])
async def list_datasets():
    return rows(await db.pool().fetch(
        """SELECT d.id, d.name, count(i.id) AS items FROM eval_datasets d
           LEFT JOIN eval_items i ON i.dataset_id = d.id GROUP BY d.id ORDER BY d.name"""))


@app.get("/admin/api/datasets/{name}", dependencies=[Depends(admin)])
async def get_dataset(name: str):
    return rows(await db.pool().fetch(
        """SELECT i.id, i.input, i.variables, i.expected FROM eval_items i
           JOIN eval_datasets d ON d.id = i.dataset_id WHERE d.name = $1 ORDER BY i.id""", name))


@app.post("/admin/api/datasets", dependencies=[Depends(admin)])
async def create_dataset(body: dict):
    name, items = (body.get("name") or "").strip(), body.get("items") or []
    if not name or not items:
        raise HTTPException(400, "name and items are required")
    async with db.pool().acquire() as conn, conn.transaction():
        dataset_id = await conn.fetchval(
            """INSERT INTO eval_datasets (name) VALUES ($1)
               ON CONFLICT (name) DO UPDATE SET name = EXCLUDED.name RETURNING id""", name)
        await conn.executemany(
            "INSERT INTO eval_items (dataset_id, input, variables, expected) VALUES ($1, $2, $3, $4)",
            [(dataset_id, i["input"], i.get("variables") or {}, i["expected"]) for i in items])
    return {"name": name, "added": len(items)}


@app.post("/admin/api/evals", dependencies=[Depends(admin)])
async def queue_eval(body: dict):
    """Queue a run. This only inserts a row; the eval-runner service does the work."""
    dataset_id = await db.pool().fetchval("SELECT id FROM eval_datasets WHERE name = $1", body.get("dataset"))
    prompt_id = await db.pool().fetchval("SELECT id FROM prompts WHERE name = $1", body.get("prompt"))
    versions = [int(v) for v in body.get("versions") or []]
    models = [m for m in body.get("models") or [] if m in MODELS]
    if not dataset_id or not prompt_id or not versions or not models:
        raise HTTPException(400, "dataset, prompt, versions and known models are required")
    run_id = await db.pool().fetchval(
        """INSERT INTO eval_runs (dataset_id, prompt_id, versions, models, scorer)
           VALUES ($1, $2, $3, $4, $5) RETURNING id""",
        dataset_id, prompt_id, versions, models, body.get("scorer") or "contains")
    return {"id": str(run_id), "status": "queued"}


@app.get("/admin/api/evals", dependencies=[Depends(admin)])
async def list_evals():
    return rows(await db.pool().fetch(
        """SELECT r.id, r.status, r.versions, r.models, r.scorer, r.error, r.created_at, r.finished_at,
                  p.name AS prompt, d.name AS dataset
           FROM eval_runs r JOIN prompts p ON p.id = r.prompt_id JOIN eval_datasets d ON d.id = r.dataset_id
           ORDER BY r.created_at DESC LIMIT 30"""))


@app.get("/admin/api/evals/{run_id}", dependencies=[Depends(admin)])
async def eval_report(run_id: str):
    """The comparison table: one row per (prompt version, model) with accuracy, latency and cost."""
    summary = rows(await db.pool().fetch(
        """SELECT version, model, count(*) AS total,
                  count(*) FILTER (WHERE correct) AS correct,
                  count(*) FILTER (WHERE error IS NOT NULL) AS errors,
                  round(100.0 * count(*) FILTER (WHERE correct) / count(*), 1) AS accuracy_pct,
                  round(avg(latency_ms)::numeric, 0) AS avg_latency_ms,
                  round((percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms))::numeric, 0) AS p95_latency_ms,
                  round(sum(cost_inr), 5) AS cost_inr
           FROM eval_results WHERE run_id = $1 GROUP BY version, model ORDER BY version, model""", run_id))
    details = rows(await db.pool().fetch(
        """SELECT e.item_id, i.input, i.expected, e.version, e.model, e.output, e.correct, e.error,
                  round(e.latency_ms::numeric, 0) AS latency_ms
           FROM eval_results e JOIN eval_items i ON i.id = e.item_id
           WHERE e.run_id = $1 ORDER BY e.item_id, e.version, e.model""", run_id))
    run = await db.pool().fetchrow("SELECT status, error FROM eval_runs WHERE id = $1", run_id)
    return {"status": run["status"] if run else "unknown", "error": run["error"] if run else None,
            "summary": summary, "details": details}
