"""The control plane: where humans configure the platform and look at it.

    uvicorn tomato.control.app:app --port 8081

It owns teams, keys, budgets, routing policies, the prompt registry, eval
runs and the dashboards. It is never on the path of an LLM request: if this
service is down, the gateway keeps serving with the configuration it has.
The two only meet in Postgres (config, traces) and Redis (live spend).
"""
import difflib
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse

from mcp.server.transport_security import TransportSecuritySettings

from tomato import auth, db, kv, mcp_server, seed
from tomato.catalog import MODELS
from tomato.config import settings
from tomato.gateway import limits
from tomato.gateway.router import POLICY_ALIASES

STATIC = Path(__file__).parent / "static"


# The MCP server as an ASGI app answering at /mcp. Stateless JSON mode: each tool
# call is one plain HTTP request and response, which passes through any proxy.
mcp_app = mcp_server.server.streamable_http_app(
    streamable_http_path="/mcp", stateless_http=True, json_response=True,
    # We authenticate with the admin token instead of restricting by Host header.
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)


async def mcp_with_auth(scope, receive, send):
    """Everything that reaches this point is unmatched by the routes above, so it is
    either an MCP call (admin token required) or a 404."""
    if scope["type"] == "http":
        headers = dict(scope.get("headers") or [])
        token = headers.get(b"authorization", b"").decode().removeprefix("Bearer ").strip()
        if scope.get("path") != "/mcp" or token != settings.admin_token:
            status = 404 if scope.get("path") != "/mcp" else 401
            await send({"type": "http.response.start", "status": status, "headers": [(b"content-type", b"application/json")]})
            await send({"type": "http.response.body", "body": b'{"detail":"not found"}' if status == 404 else b'{"detail":"admin token required"}'})
            return
    await mcp_app(scope, receive, send)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await db.init_db()
    await seed.seed()
    async with mcp_server.server.session_manager.run():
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


async def team_or_404(team_id: str) -> dict:
    try:
        row = await db.pool().fetchrow("SELECT * FROM teams WHERE id = $1", team_id)
    except Exception:
        row = None
    if row is None:
        raise HTTPException(404, "team not found")
    return dict(row)


# ----------------------------------------------------------------- UI ------

@app.get("/admin/")
async def index():
    return FileResponse(STATIC / "index.html")


@app.get("/healthz")
async def healthz():
    return {"ok": True}


# -------------------------------------------------------------- teams ------

@app.get("/admin/api/teams", dependencies=[Depends(admin)])
async def list_teams():
    teams = rows(await db.pool().fetch("SELECT * FROM teams ORDER BY created_at"))
    keys = rows(await db.pool().fetch(
        "SELECT id, team_id, name, key_prefix, rpm, revoked, created_at FROM api_keys ORDER BY created_at"))
    routes = rows(await db.pool().fetch("SELECT * FROM routes ORDER BY name"))
    for team in teams:
        team["keys"] = [k for k in keys if k["team_id"] == team["id"]]
        team["routes"] = [r for r in routes if r["team_id"] == team["id"]]
        team["usage"] = await limits.usage(str(team["id"]))  # live counters from Redis
    return teams


@app.post("/admin/api/teams", dependencies=[Depends(admin)])
async def create_team(body: dict):
    name = (body.get("name") or "").strip()
    if not name:
        raise HTTPException(400, "name is required")
    try:
        return await auth.create_team(
            name, rpm=body.get("rpm"), budget_inr=body.get("budget_inr"), token_budget=body.get("token_budget"),
            blocked_topics=body.get("blocked_topics") or [],
            default_policy=POLICY_ALIASES.get(body.get("default_policy") or "", "cheapest"),
        )
    except Exception as error:
        raise HTTPException(409, f"could not create team: {error}")


EDITABLE = {"budget_inr", "token_budget", "blocked_topics", "default_policy", "cache_enabled", "cache_threshold",
            "cache_ttl_s", "shadow_model", "shadow_rate", "ab_model_a", "ab_model_b", "ab_percent_b"}


@app.patch("/admin/api/teams/{team_id}", dependencies=[Depends(admin)])
async def update_team(team_id: str, body: dict):
    await team_or_404(team_id)
    changes = {k: v for k, v in body.items() if k in EDITABLE}
    if "default_policy" in changes:
        changes["default_policy"] = POLICY_ALIASES.get(changes["default_policy"], "cheapest")
    for column in ("shadow_model", "ab_model_a", "ab_model_b"):
        if changes.get(column) == "":
            changes[column] = None
        if changes.get(column) and changes[column] not in MODELS:
            raise HTTPException(400, f"unknown model: {changes[column]}")
    if not changes:
        raise HTTPException(400, "nothing to update")
    # Column names come from the EDITABLE allow-list, never from the request, so this is injection-safe.
    assignments = ", ".join(f"{column} = ${i}" for i, column in enumerate(changes, start=2))
    await db.pool().execute(f"UPDATE teams SET {assignments} WHERE id = $1", team_id, *changes.values())
    return await team_or_404(team_id)


@app.post("/admin/api/teams/{team_id}/keys", dependencies=[Depends(admin)])
async def create_key(team_id: str, body: dict):
    await team_or_404(team_id)
    key = auth.new_key()
    await db.pool().execute(
        "INSERT INTO api_keys (team_id, name, key_hash, key_prefix, rpm) VALUES ($1, $2, $3, $4, $5)",
        team_id, body.get("name") or "default", auth.hash_key(key), key[:10], body.get("rpm"),
    )
    return {"api_key": key, "note": "Shown once. Only its hash is stored."}


@app.delete("/admin/api/keys/{key_id}", dependencies=[Depends(admin)])
async def revoke_key(key_id: str):
    await db.pool().execute("UPDATE api_keys SET revoked = true WHERE id = $1", key_id)
    return {"revoked": True}


@app.put("/admin/api/teams/{team_id}/routes", dependencies=[Depends(admin)])
async def set_route(team_id: str, body: dict):
    await team_or_404(team_id)
    name, policy = (body.get("name") or "").strip(), POLICY_ALIASES.get(body.get("policy") or "")
    if not name or not policy:
        raise HTTPException(400, "name and a valid policy (cheapest, fastest, quality) are required")
    await db.pool().execute(
        """INSERT INTO routes (team_id, name, policy) VALUES ($1, $2, $3)
           ON CONFLICT (team_id, name) DO UPDATE SET policy = EXCLUDED.policy""",
        team_id, name, policy,
    )
    return {"name": name, "policy": policy}


@app.delete("/admin/api/teams/{team_id}/routes/{name}", dependencies=[Depends(admin)])
async def delete_route(team_id: str, name: str):
    await db.pool().execute("DELETE FROM routes WHERE team_id = $1 AND name = $2", team_id, name)
    return {"deleted": True}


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


# ------------------------------------------------------- observability -----

REAL = "shadow_of IS NULL"  # shadow copies are experiments, not traffic; keep them out of the stats


@app.get("/admin/api/overview", dependencies=[Depends(admin)])
async def overview(hours: float = 24):
    """The dashboard: p50/p95 latency, error rate, cache hit rate, spend by team."""
    window = f"ts > now() - make_interval(secs => $1) AND {REAL}"
    seconds = hours * 3600
    aggregates = """
        count(*) AS requests,
        count(*) FILTER (WHERE status >= 500) AS errors,
        count(*) FILTER (WHERE status BETWEEN 400 AND 499) AS rejected,
        round((percentile_cont(0.5)  WITHIN GROUP (ORDER BY latency_ms))::numeric, 1) AS p50_ms,
        round((percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms))::numeric, 1) AS p95_ms,
        round((percentile_cont(0.95) WITHIN GROUP (ORDER BY overhead_ms))::numeric, 1) AS overhead_p95_ms,
        count(*) FILTER (WHERE cache LIKE 'hit%') AS cache_hits,
        count(*) FILTER (WHERE cache <> 'bypass') AS cache_lookups,
        count(*) FILTER (WHERE fallback) AS fallbacks,
        COALESCE(round(sum(cost_inr), 4), 0) AS spend_inr,
        COALESCE(sum(prompt_tokens + completion_tokens), 0) AS tokens"""
    pool = db.pool()
    totals = dict(await pool.fetchrow(f"SELECT {aggregates} FROM traces WHERE {window}", seconds))
    by_team = rows(await pool.fetch(
        f"""SELECT COALESCE(t.name, 'deleted team') AS team, {aggregates}
            FROM traces LEFT JOIN teams t ON t.id = traces.team_id
            WHERE {window} GROUP BY t.name ORDER BY sum(cost_inr) DESC NULLS LAST LIMIT 50""", seconds))
    by_model = rows(await pool.fetch(
        f"""SELECT COALESCE(provider, '-') AS provider, COALESCE(model, '-') AS model, {aggregates}
            FROM traces WHERE {window} GROUP BY provider, model ORDER BY count(*) DESC""", seconds))
    by_route = rows(await pool.fetch(
        f"""SELECT COALESCE(route, 'default') AS route, {aggregates}
            FROM traces WHERE {window} GROUP BY route ORDER BY count(*) DESC LIMIT 20""", seconds))
    bucket = "minute" if hours <= 2 else "hour"
    series = rows(await pool.fetch(
        f"""SELECT date_trunc('{bucket}', ts) AS bucket, count(*) AS requests,
                   count(*) FILTER (WHERE status >= 500) AS errors,
                   round((percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms))::numeric, 1) AS p95_ms,
                   COALESCE(round(sum(cost_inr), 4), 0) AS spend_inr
            FROM traces WHERE {window} GROUP BY 1 ORDER BY 1""", seconds))
    return {"hours": hours, "totals": totals, "by_team": by_team, "by_model": by_model,
            "by_route": by_route, "series": series}


@app.get("/admin/api/traces", dependencies=[Depends(admin)])
async def list_traces(team: str = "", session: str = "", limit: int = 100):
    return rows(await db.pool().fetch(
        """SELECT tr.id, tr.ts, t.name AS team, tr.route, tr.policy, tr.requested_model, tr.provider, tr.model,
                  tr.status, tr.error, tr.stream, tr.cache, tr.fallback, tr.prompt_tokens, tr.completion_tokens,
                  tr.cost_inr, round(tr.latency_ms::numeric, 1) AS latency_ms,
                  round(tr.overhead_ms::numeric, 1) AS overhead_ms, tr.session_id, tr.prompt_ref, tr.variant,
                  tr.shadow_of
           FROM traces tr LEFT JOIN teams t ON t.id = tr.team_id
           WHERE ($1 = '' OR t.name = $1) AND ($2 = '' OR tr.session_id = $2)
           ORDER BY tr.ts DESC LIMIT $3""",
        team, session, min(limit, 500)))


@app.get("/admin/api/traces/{trace_id}", dependencies=[Depends(admin)])
async def get_trace(trace_id: str):
    row = await db.pool().fetchrow(
        "SELECT tr.*, t.name AS team FROM traces tr LEFT JOIN teams t ON t.id = tr.team_id WHERE tr.id = $1",
        trace_id)
    if row is None:
        raise HTTPException(404, "trace not found (the trace worker may not have written it yet)")
    return dict(row)


@app.get("/admin/api/shadow", dependencies=[Depends(admin)])
async def shadow_report():
    """G3: live model vs shadow candidate, on the same real requests."""
    pairs = rows(await db.pool().fetch(
        """SELECT live.model AS live_model, shadow.model AS shadow_model,
                  live.latency_ms AS live_ms, shadow.latency_ms AS shadow_ms,
                  live.cost_inr AS live_cost, shadow.cost_inr AS shadow_cost,
                  live.response AS live_response, shadow.response AS shadow_response,
                  shadow.status AS shadow_status, live.id AS trace_id
           FROM traces shadow JOIN traces live ON live.id = shadow.shadow_of
           ORDER BY shadow.ts DESC LIMIT 300"""))
    groups: dict[tuple, list] = {}
    for pair in pairs:
        # A cheap text-overlap score (0..1). It shows how often the candidate says
        # roughly the same thing; it is a signal for a human, not a quality verdict.
        pair["similarity"] = round(difflib.SequenceMatcher(
            None, pair["live_response"] or "", pair["shadow_response"] or "").ratio(), 3)
        groups.setdefault((pair["live_model"], pair["shadow_model"]), []).append(pair)
    summary = []
    for (live_model, shadow_model), items in groups.items():
        ok = [p for p in items if p["shadow_status"] == 200]
        n = len(ok) or 1
        summary.append({
            "live_model": live_model, "shadow_model": shadow_model, "pairs": len(items),
            "shadow_errors": len(items) - len(ok),
            "live_avg_ms": round(sum(p["live_ms"] for p in ok) / n, 1),
            "shadow_avg_ms": round(sum(p["shadow_ms"] for p in ok) / n, 1),
            "live_cost_inr": round(sum(float(p["live_cost"]) for p in ok), 5),
            "shadow_cost_inr": round(sum(float(p["shadow_cost"]) for p in ok), 5),
            "avg_similarity": round(sum(p["similarity"] for p in ok) / n, 3),
        })
    return {"summary": summary, "samples": pairs[:20]}


@app.get("/admin/api/ab", dependencies=[Depends(admin)])
async def ab_report(hours: float = 24):
    """Bonus: online metrics per A/B arm."""
    return rows(await db.pool().fetch(
        """SELECT t.name AS team, tr.variant, tr.model, count(*) AS requests,
                  round(100.0 * count(*) FILTER (WHERE tr.status >= 400) / count(*), 1) AS error_pct,
                  round((percentile_cont(0.5) WITHIN GROUP (ORDER BY tr.latency_ms))::numeric, 1) AS p50_ms,
                  round((percentile_cont(0.95) WITHIN GROUP (ORDER BY tr.latency_ms))::numeric, 1) AS p95_ms,
                  round(avg(tr.cost_inr), 5) AS avg_cost_inr,
                  round(avg(tr.completion_tokens), 0) AS avg_output_tokens,
                  count(f.trace_id) AS votes,
                  round(100.0 * count(*) FILTER (WHERE f.score > 0) / NULLIF(count(f.trace_id), 0), 1) AS liked_pct
           FROM traces tr JOIN teams t ON t.id = tr.team_id
           LEFT JOIN feedback f ON f.trace_id = tr.id AND f.team_id = tr.team_id
           WHERE tr.variant IS NOT NULL AND tr.shadow_of IS NULL AND tr.ts > now() - make_interval(secs => $1)
           GROUP BY t.name, tr.variant, tr.model ORDER BY t.name, tr.variant""", hours * 3600))


@app.get("/admin/api/orders", dependencies=[Depends(admin)])
async def list_orders():
    """The mock orders database the refund agent works on (customer phone numbers masked)."""
    return rows(await db.pool().fetch(
        """SELECT o.id, o.customer_name, o.restaurant, o.items, o.amount_inr, o.status, o.issue,
                  o.delivered_late_min, r.amount_inr AS refunded_inr, r.status AS refund_status
           FROM orders o LEFT JOIN refunds r ON r.order_id = o.id ORDER BY o.id"""))


# Last: the MCP endpoint (bonus). Mounted at the root so its own path (/mcp) stays intact.
app.mount("/", mcp_with_auth)
