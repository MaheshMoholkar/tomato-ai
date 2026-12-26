"""The prompt registry and evals: the control plane's API, the gateway's use
of registry prompts, and an eval run end to end through the eval runner."""
import uuid

import httpx
import pytest
import pytest_asyncio

from tomato import auth, db, seed
from tomato.config import settings
from tomato.control.app import app as control_app
from tomato.gateway import prompts, tracing
from tomato.gateway.app import app as gateway_app
from tomato.workers import eval_runner, trace_worker

from conftest import ask

URL = "/v1/chat/completions"
ADMIN = {"Authorization": f"Bearer {settings.admin_token}"}


@pytest_asyncio.fixture
async def control(client):
    """The control plane over HTTP. It shares the database pool the gateway fixture opened."""
    transport = httpx.ASGITransport(app=control_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://control", headers=ADMIN) as http:
        yield http


def unique(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


async def save(control, name: str, template: str, note: str = "") -> int:
    reply = await control.post("/admin/api/prompts", json={"name": name, "template": template, "note": note})
    assert reply.status_code == 200
    return reply.json()["version"]


# ------------------------------------------------------------ registry
async def test_admin_api_needs_the_admin_token(control):
    for path in ("/admin/api/prompts", "/admin/api/datasets", "/admin/api/evals", "/admin/api/models"):
        assert (await control.get(path, headers={"Authorization": "Bearer wrong"})).status_code == 401
        assert (await control.get(path)).status_code == 200


async def test_versions_are_immutable_and_the_first_goes_live(control):
    name = unique("greeter")
    assert await save(control, name, "v1 greet {{name}}") == 1
    assert await save(control, name, "v2 welcome {{name}}", "warmer") == 2
    listed = next(p for p in (await control.get("/admin/api/prompts")).json() if p["name"] == name)
    assert listed["live_version"] == 1                                   # saving a new version does not change what is live
    assert [(v["version"], v["template"]) for v in listed["versions"]] == [(1, "v1 greet {{name}}"), (2, "v2 welcome {{name}}")]
    assert (await control.post("/admin/api/prompts", json={"name": name, "template": "  "})).status_code == 400


async def test_promote_changes_what_callers_get_without_a_deploy(client, control, team):
    name, headers = unique("greeter"), await team()
    await save(control, name, "v1 greet {{name}}")
    await save(control, name, "v2 welcome {{name}}")
    body = ask("hello", prompt={"name": name, "variables": {"name": "Asha"}})

    before = await client.post(URL, json=body, headers=headers)
    assert before.status_code == 200 and before.headers["x-tomato-prompt"] == f"{name}@1"

    promoted = await control.post(f"/admin/api/prompts/{name}/promote", json={"version": 2})
    assert promoted.json() == {"name": name, "live_version": 2}
    prompts.forget_cache()                                               # in production: at most CACHE_TTL_S later
    after = await client.post(URL, json=body, headers=headers)
    assert after.headers["x-tomato-prompt"] == f"{name}@2" and after.headers["x-tomato-cache"] == "miss"

    pinned = await client.post(URL, json=ask("hello", prompt={"name": name, "version": 1, "variables": {"name": "Asha"}}), headers=headers)
    assert pinned.headers["x-tomato-prompt"] == f"{name}@1"              # pinned versions still work
    assert (await control.post(f"/admin/api/prompts/{name}/promote", json={"version": 9})).status_code == 404


async def test_the_rendered_prompt_reaches_the_model_as_the_system_message(client, control, team, monkeypatch):
    from tomato.gateway.providers import PROVIDERS
    name, seen = unique("policy"), {}
    await save(control, name, "Refunds above ₹{{limit}} go to a human at {{ company }}.")
    original = PROVIDERS["mock-a"].complete

    async def spy(model, body):
        seen.update(body)
        return await original(model, body)

    monkeypatch.setattr(PROVIDERS["mock-a"], "complete", spy)
    body = ask("refund please", prompt={"name": name, "variables": {"limit": 1000, "company": "Tomato"}})
    assert (await client.post(URL, json=body, headers=await team())).status_code == 200
    assert seen["messages"][0] == {"role": "system", "content": "Refunds above ₹1000 go to a human at Tomato."}
    assert "prompt" not in seen                                          # the extension field never goes upstream


async def test_prompt_errors_are_the_callers_4xx(client, control, team):
    name, headers = unique("greeter"), await team()
    await save(control, name, "greet {{name}}")
    missing = await client.post(URL, json=ask("hello", prompt={"name": name}), headers=headers)
    assert missing.status_code == 400 and missing.json()["error"]["code"] == "prompt_variables_missing"
    unknown = await client.post(URL, json=ask("hello", prompt={"name": "no-such-prompt"}), headers=headers)
    assert unknown.status_code == 404 and unknown.json()["error"]["code"] == "prompt_not_found"
    malformed = await client.post(URL, json=ask("hello", prompt="greeter"), headers=headers)
    assert malformed.status_code == 400 and malformed.json()["error"]["code"] == "invalid_prompt"


def test_render_fills_variables_and_names_the_missing_ones():
    assert prompts.render("Hi {{ name }}, order {{id}}", {"name": "Asha", "id": 7}) == "Hi Asha, order 7"
    with pytest.raises(Exception) as caught:
        prompts.render("{{b}} and {{a}} and {{a}}", {})
    assert "a, b" in caught.value.message


# --------------------------------------------------------------- evals
def test_scorers():
    assert eval_runner.score("I would APPROVE this.", "approve", "contains")
    assert not eval_runner.score("DENY", "approve", "contains")
    assert eval_runner.score(' "Approve." ', "approve", "exact") and not eval_runner.score("approve it", "approve", "exact")


async def test_seed_is_idempotent_and_provides_two_prompt_versions(control):
    await seed.seed()
    await seed.seed()
    classifier = next(p for p in (await control.get("/admin/api/prompts")).json() if p["name"] == "refund-classifier")
    assert [v["version"] for v in classifier["versions"]] == [1, 2] and classifier["live_version"] == 1
    assert len((await control.get("/admin/api/datasets/refund-tickets")).json()) == 14


async def test_queueing_an_eval_validates_its_inputs(control):
    await seed.seed()
    for bad in ({"dataset": "nope", "prompt": "refund-classifier", "versions": [1], "models": ["mock-small"]},
                {"dataset": "refund-tickets", "prompt": "refund-classifier", "versions": [], "models": ["mock-small"]},
                {"dataset": "refund-tickets", "prompt": "refund-classifier", "versions": [1], "models": ["not-a-model"]}):
        assert (await control.post("/admin/api/evals", json=bad)).status_code == 400, bad


async def test_an_eval_run_compares_two_versions_across_two_models(client, control, monkeypatch):
    """The whole pipeline: queue through the control plane, run through the
    gateway, read the comparison table. On mock providers the accuracy itself
    means nothing; the grid, the scoring and the report are what is tested."""
    prompt, dataset = unique("classifier"), unique("tickets")
    await save(control, prompt, "v1: answer APPROVE or DENY for {{company}}")
    await save(control, prompt, "v2: decide carefully for {{company}}. Answer APPROVE or DENY")
    items = [{"input": f"ticket {i} says approve", "variables": {"company": "Tomato"}, "expected": "approve"} for i in range(3)]
    assert (await control.post("/admin/api/datasets", json={"name": dataset, "items": items})).json() == {"name": dataset, "added": 3}

    queued = await control.post("/admin/api/evals", json={
        "dataset": dataset, "prompt": prompt, "versions": [1, 2], "models": ["mock-small", "mock-large"]})
    run_id = queued.json()["id"]
    assert queued.json()["status"] == "queued"

    # The runner reaches the gateway over HTTP; here that goes straight into the app.
    monkeypatch.setattr(settings, "gateway_url", "http://gateway")
    real_client = httpx.AsyncClient
    monkeypatch.setattr(eval_runner.httpx, "AsyncClient",
                        lambda **kw: real_client(transport=httpx.ASGITransport(app=gateway_app), **kw))
    api_key = await auth.internal_key("platform-evals-test")
    while await eval_runner.work_once(api_key):      # drain the queue, including runs other tests left
        pass

    report = (await control.get(f"/admin/api/evals/{run_id}")).json()
    assert report["status"] == "done" and report["error"] is None
    assert [(row["version"], row["model"]) for row in report["summary"]] == [
        (1, "mock-large"), (1, "mock-small"), (2, "mock-large"), (2, "mock-small")]
    for row in report["summary"]:
        assert row["total"] == 3 and row["errors"] == 0 and row["correct"] == 3 and float(row["accuracy_pct"]) == 100.0
        assert float(row["cost_inr"]) > 0 and row["avg_latency_ms"] is not None and row["p95_latency_ms"] is not None
    assert len(report["details"]) == 12 and all(d["output"] for d in report["details"])
    listed = next(r for r in (await control.get("/admin/api/evals")).json() if r["id"] == run_id)
    assert listed["status"] == "done" and listed["prompt"] == prompt and listed["dataset"] == dataset


async def test_a_queued_run_is_claimed_by_exactly_one_runner(control):
    await seed.seed()
    while await eval_runner.claim_run():             # start from an empty queue
        pass
    await control.post("/admin/api/evals", json={
        "dataset": "refund-tickets", "prompt": "refund-classifier", "versions": [1], "models": ["mock-small"]})
    import asyncio
    claims = await asyncio.gather(*[eval_runner.claim_run() for _ in range(5)])
    assert len([c for c in claims if c is not None]) == 1
    await db.pool().execute("DELETE FROM eval_runs WHERE status = 'running'")


# ----------------------------------------------------------- dashboard
async def test_dashboard_reports_latency_errors_and_spend_by_team(client, control, team):
    headers = await team()
    context = await auth.lookup(headers["Authorization"].removeprefix("Bearer "))
    long_prompt = "a long prompt so this team has the highest spend in the window " * 300
    for i in range(3):
        await client.post(URL, json=ask(f"{long_prompt}{i}"),
                          headers={**headers, "X-Tomato-Route": "checkout", "X-Tomato-Policy": "quality"})
    await client.post(URL, json=ask("all down"), headers={**headers, "X-Tomato-Chaos": "fail-provider=mock-a,mock-b"})
    await tracing.drain()
    await trace_worker.ensure_group()
    while await trace_worker.process_batch("test", block_ms=50):
        pass

    overview = (await control.get("/admin/api/overview", params={"hours": 0.05})).json()
    # by_team is ordered by spend and capped; long prompts on the dearer model keep this team near the top.
    mine = next(row for row in overview["by_team"][:10] if row["team"] == context.team_name)
    assert mine["requests"] == 4 and mine["errors"] == 1 and float(mine["spend_inr"]) > 0
    assert mine["p50_ms"] is not None and float(mine["p95_ms"]) >= float(mine["p50_ms"])
    assert overview["totals"]["requests"] >= 4 and overview["series"]
    assert any(row["route"] == "checkout" for row in overview["by_route"])

    listed = (await control.get("/admin/api/traces", params={"team": context.team_name})).json()
    assert len(listed) == 4 and {row["status"] for row in listed} == {200, 503}
    detail = (await control.get(f"/admin/api/traces/{listed[0]['id']}")).json()
    assert detail["team"] == context.team_name and "attempts" in detail
    assert (await control.get("/admin/api/traces/chatcmpl-nope")).status_code == 404


# --------------------------------------------------------- experiments
async def store_traces():
    await tracing.drain()
    await tracing.drain()            # a shadow call is a background task that emits another one
    await trace_worker.ensure_group()
    while await trace_worker.process_batch("test", block_ms=50):
        pass


async def test_shadow_report_pairs_live_and_candidate_answers(client, control, team):
    headers = await team()
    context = await auth.lookup(headers["Authorization"].removeprefix("Bearer "))
    await db.pool().execute("UPDATE teams SET shadow_model = 'mock-large', shadow_rate = 1 WHERE id = $1::uuid", context.team_id)
    auth.forget_cache()
    replies = [await client.post(URL, json=ask(f"shadow this request {i}"), headers=headers) for i in range(3)]
    await store_traces()

    report = (await control.get("/admin/api/shadow")).json()
    mine = [s for s in report["samples"] if s["trace_id"] in {r.json()["id"] for r in replies}]
    assert len(mine) == 3 and {(s["live_model"], s["shadow_model"]) for s in mine} == {("mock-small", "mock-large")}
    assert all(0 < s["similarity"] < 1 for s in mine)                 # the two mocks sign their answers differently
    group = next(g for g in report["summary"] if (g["live_model"], g["shadow_model"]) == ("mock-small", "mock-large"))
    assert group["pairs"] >= 3 and group["shadow_cost_inr"] > group["live_cost_inr"]
    # The caller is billed for the live answer only: the shadow call is the platform's experiment.
    usage = (await client.get("/v1/usage", headers=headers)).json()
    assert abs(usage["spent_inr"] - sum(float(r.headers["x-tomato-cost-inr"]) for r in replies)) < 1e-9


async def test_ab_report_gives_online_metrics_and_votes_per_arm(client, control, team):
    headers = await team()
    context = await auth.lookup(headers["Authorization"].removeprefix("Bearer "))
    await db.pool().execute(
        "UPDATE teams SET ab_model_a = 'mock-small', ab_model_b = 'mock-large', ab_percent_b = 50 WHERE id = $1::uuid", context.team_id)
    auth.forget_cache()
    for i in range(24):
        reply = await client.post(URL, json=ask(f"ab report request {i}"), headers={**headers, "X-Tomato-Session": f"s{i}"})
        score = 1 if reply.headers["x-tomato-variant"] == "B" else -1
        await client.post("/v1/feedback", json={"id": reply.json()["id"], "score": score}, headers=headers)
    await store_traces()

    arms = {row["variant"]: row for row in (await control.get("/admin/api/ab")).json() if row["team"] == context.team_name}
    assert set(arms) == {"A", "B"} and arms["A"]["requests"] + arms["B"]["requests"] == 24
    assert (arms["A"]["model"], arms["B"]["model"]) == ("mock-small", "mock-large")
    assert float(arms["A"]["liked_pct"]) == 0.0 and float(arms["B"]["liked_pct"]) == 100.0
    assert arms["A"]["votes"] == arms["A"]["requests"] and arms["A"]["p95_ms"] is not None

