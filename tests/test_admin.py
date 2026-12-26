"""The control plane's team administration, the admin UI, and the gateway's
forwarding that gives the whole platform one public URL."""
import uuid

import httpx
import pytest_asyncio

from tomato import auth
from tomato.config import settings
from tomato.control.app import app as control_app
from tomato.gateway import edge

from conftest import ask

URL = "/v1/chat/completions"
ADMIN = {"Authorization": f"Bearer {settings.admin_token}"}


@pytest_asyncio.fixture
async def control(client):
    transport = httpx.ASGITransport(app=control_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://control", headers=ADMIN) as http:
        yield http


async def new_team(control, **options) -> dict:
    reply = await control.post("/admin/api/teams", json={"name": f"team-{uuid.uuid4().hex[:8]}", **options})
    assert reply.status_code == 200
    return reply.json()


# --------------------------------------------------------------- teams
async def test_team_admin_needs_the_admin_token(control):
    assert (await control.get("/admin/api/teams", headers={"Authorization": "Bearer wrong"})).status_code == 401
    assert (await control.post("/admin/api/teams", json={"name": "x"}, headers={"Authorization": ""})).status_code == 401


async def test_create_a_team_and_use_its_key(client, control):
    team = await new_team(control, rpm=1, budget_inr=10, default_policy="quality", blocked_topics=["gambling"])
    headers = {"Authorization": f"Bearer {team['api_key']}"}
    first = await client.post(URL, json=ask("hello from a new team"), headers=headers)
    assert first.status_code == 200 and first.headers["x-tomato-policy"] == "quality"
    assert (await client.post(URL, json=ask("second in the same minute"), headers=headers)).status_code == 429

    listed = next(t for t in (await control.get("/admin/api/teams")).json() if t["id"] == team["team_id"])
    assert listed["name"] == team["team"] and float(listed["budget_inr"]) == 10 and listed["blocked_topics"] == ["gambling"]
    assert listed["keys"][0]["key_prefix"] == team["api_key"][:10] and "key_hash" not in listed["keys"][0]
    assert listed["usage"]["tokens"] > 0                                   # live counters from Redis
    assert (await control.post("/admin/api/teams", json={"name": team["team"]})).status_code == 409   # names are unique
    assert (await control.post("/admin/api/teams", json={"name": " "})).status_code == 400


async def test_budget_and_policy_changes_apply_without_a_restart(client, control):
    team = await new_team(control)
    headers = {"Authorization": f"Bearer {team['api_key']}"}
    assert (await client.post(URL, json=ask("before"), headers=headers)).status_code == 200
    updated = await control.patch(f"/admin/api/teams/{team['team_id']}", json={"budget_inr": 0, "default_policy": "best"})
    assert updated.status_code == 200 and updated.json()["default_policy"] == "quality"
    auth.forget_cache()                                                    # in production: at most AUTH_CACHE_TTL_S later
    blocked = await client.post(URL, json=ask("after"), headers=headers)
    assert blocked.status_code == 429 and blocked.json()["error"]["code"] == "budget_exceeded"

    for bad in ({}, {"name": "renamed"}, {"shadow_model": "not-a-model"}):
        assert (await control.patch(f"/admin/api/teams/{team['team_id']}", json=bad)).status_code == 400, bad
    assert (await control.patch(f"/admin/api/teams/{uuid.uuid4()}", json={"budget_inr": 1})).status_code == 404
    cleared = await control.patch(f"/admin/api/teams/{team['team_id']}", json={"shadow_model": ""})
    assert cleared.json()["shadow_model"] is None


async def test_keys_can_be_added_and_revoked(client, control):
    team = await new_team(control)
    second = (await control.post(f"/admin/api/teams/{team['team_id']}/keys", json={"name": "mobile", "rpm": 5})).json()
    headers = {"Authorization": f"Bearer {second['api_key']}"}
    assert (await client.post(URL, json=ask("with the second key"), headers=headers)).status_code == 200

    listed = next(t for t in (await control.get("/admin/api/teams")).json() if t["id"] == team["team_id"])
    mobile = next(k for k in listed["keys"] if k["name"] == "mobile")
    assert len(listed["keys"]) == 2 and mobile["rpm"] == 5
    assert (await control.delete(f"/admin/api/keys/{mobile['id']}")).json() == {"revoked": True}
    auth.forget_cache()
    assert (await client.post(URL, json=ask("revoked"), headers=headers)).status_code == 401
    original = {"Authorization": f"Bearer {team['api_key']}"}
    assert (await client.post(URL, json=ask("the first key still works"), headers=original)).status_code == 200


async def test_routes_give_a_use_case_its_own_policy(client, control):
    team = await new_team(control, default_policy="cheapest")
    headers = {"Authorization": f"Bearer {team['api_key']}"}
    saved = await control.put(f"/admin/api/teams/{team['team_id']}/routes", json={"name": "escalations", "policy": "best-quality"})
    assert saved.json() == {"name": "escalations", "policy": "quality"}
    assert (await control.put(f"/admin/api/teams/{team['team_id']}/routes", json={"name": "x", "policy": "random"})).status_code == 400
    auth.forget_cache()
    routed = await client.post(URL, json=ask("escalate"), headers={**headers, "X-Tomato-Route": "escalations"})
    assert routed.headers["x-tomato-model"] == "mock-large"
    await control.delete(f"/admin/api/teams/{team['team_id']}/routes/escalations")
    auth.forget_cache()
    routed = await client.post(URL, json=ask("escalate again"), headers={**headers, "X-Tomato-Route": "escalations"})
    assert routed.headers["x-tomato-model"] == "mock-small"


# ------------------------------------------------------------- UI, edge
async def test_admin_ui_is_served(control):
    page = await control.get("/admin/")
    assert page.status_code == 200 and page.headers["content-type"].startswith("text/html") and "<html" in page.text.lower()


async def test_gateway_forwards_admin_paths_so_there_is_one_public_url(client, monkeypatch):
    monkeypatch.setattr(edge, "_client", httpx.AsyncClient(transport=httpx.ASGITransport(app=control_app)))
    assert (await client.get("/", follow_redirects=False)).headers["location"] == "/admin/"
    page = await client.get("/admin/")
    assert page.status_code == 200 and "<html" in page.text.lower()
    assert (await client.get("/admin/api/teams")).status_code == 401                 # the admin token is still required
    teams = await client.get("/admin/api/teams", headers=ADMIN)
    assert teams.status_code == 200 and isinstance(teams.json(), list)
    assert (await client.get("/no-such-service/x")).status_code == 404


async def test_a_down_service_is_a_502_and_never_affects_llm_traffic(client, team, monkeypatch):
    monkeypatch.setattr(edge, "UPSTREAMS", {**edge.UPSTREAMS, "admin": "http://127.0.0.1:9"})
    assert (await client.get("/admin/api/teams", headers=ADMIN)).status_code == 502
    assert (await client.post(URL, json=ask("the control plane is down"), headers=await team())).status_code == 200
