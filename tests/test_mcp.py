"""The MCP server: read-only operational tools over the platform's traces."""
import json

import httpx
import pytest_asyncio

from tomato import auth, mcp_server
from tomato.config import settings
from tomato.control.app import app as control_app
from tomato.gateway import tracing
from tomato.workers import trace_worker

from conftest import ask

URL = "/v1/chat/completions"
ADMIN = {"Authorization": f"Bearer {settings.admin_token}"}
MCP_HEADERS = {**ADMIN, "Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


@pytest_asyncio.fixture
async def traffic(client, team):
    """One team with three good requests and one failure, stored as traces."""
    headers = await team()
    context = await auth.lookup(headers["Authorization"].removeprefix("Bearer "))
    for i in range(3):
        await client.post(URL, json=ask(f"mcp traffic {i}"), headers=headers)
    await client.post(URL, json=ask("all down"), headers={**headers, "X-Tomato-Chaos": "fail-provider=mock-a,mock-b"})
    await tracing.drain()
    await trace_worker.ensure_group()
    while await trace_worker.process_batch("test", block_ms=50):
        pass
    return context.team_name


async def test_spend_by_team_answers_which_team_spent_the_most(traffic):
    rows = await mcp_server.spend_by_team("today")
    mine = next(row for row in rows if row["team"] == traffic)
    assert mine["requests"] == 4 and mine["spend_inr"] > 0 and mine["tokens"] > 0
    assert [row["spend_inr"] for row in rows] == sorted((row["spend_inr"] for row in rows), reverse=True)
    assert all(row["team"] != traffic for row in await mcp_server.spend_by_team("2020-01-01"))


async def test_team_usage_and_recent_errors(traffic):
    usage = await mcp_server.team_usage(traffic, hours=1)
    assert usage["requests"] == 4 and usage["errors"] == 1 and usage["p95_ms"] >= usage["p50_ms"]
    assert usage["models"][0]["model"] == "mock-small"
    errors = await mcp_server.recent_errors(limit=50)
    assert any(e["team"] == traffic and e["status"] == 503 for e in errors)


async def test_platform_health_survives_an_unreachable_gateway(traffic, monkeypatch):
    monkeypatch.setattr(settings, "gateway_url", "http://127.0.0.1:9")
    health = await mcp_server.platform_health(hours=1)
    assert health["requests"] >= 4 and health["providers"] == "gateway unreachable"


async def test_mcp_endpoint_needs_the_admin_token_and_lists_the_tools(client):
    transport = httpx.ASGITransport(app=control_app)
    async with mcp_server.server.session_manager.run():
        async with httpx.AsyncClient(transport=transport, base_url="http://control") as http:
            call = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
            assert (await http.post("/mcp", json=call)).status_code == 401
            assert (await http.get("/no-such-path", headers=ADMIN)).status_code == 404
            reply = await http.post("/mcp", content=json.dumps(call), headers=MCP_HEADERS)
            assert reply.status_code == 200
            names = {tool["name"] for tool in reply.json()["result"]["tools"]}
            assert names == {"spend_by_team", "team_usage", "platform_health", "recent_errors"}
