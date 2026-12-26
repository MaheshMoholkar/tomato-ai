"""The reference app: the refund agent's tools (policy in code) and the agent
loop end to end through the gateway."""
import json

import httpx
import httpx2
import openai
import pytest_asyncio

from tomato import auth, db, kv, seed
from tomato.agent import tools
from tomato.agent.app import app as agent_app, state
from tomato.config import settings
from tomato.gateway import tracing
from tomato.gateway.app import app as gateway_app
from tomato.workers import trace_worker

ADMIN = {"Authorization": f"Bearer {settings.admin_token}"}


@pytest_asyncio.fixture
async def orders(client):
    """The seeded mock orders, with no refunds yet."""
    await seed.seed()
    await db.pool().execute("DELETE FROM refunds")


@pytest_asyncio.fixture
async def agent(orders):
    """The agent over HTTP, with its OpenAI SDK pointed at the in-process gateway."""
    api_key = await auth.internal_key("refund-agent-test", policy="quality")
    state["llm"] = openai.AsyncOpenAI(
        base_url="http://gateway/v1", api_key=api_key, max_retries=0,
        http_client=openai.DefaultAsyncHttpxClient(transport=httpx2.ASGITransport(app=gateway_app)))
    transport = httpx.ASGITransport(app=agent_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://agent", headers=ADMIN) as http:
        yield http


# --------------------------------------------------------------- tools
async def test_policy_decides_eligibility_and_amount(orders):
    verdicts = {order: await tools.check_refund_eligibility(order) for order in
                ("ORD-1001", "ORD-1002", "ORD-1003", "ORD-1004", "ORD-1005", "ORD-1006", "ORD-1007", "ORD-1008")}
    assert (verdicts["ORD-1004"]["eligible"], verdicts["ORD-1004"]["max_refund_inr"]) == (True, 380.0)     # cancelled by restaurant: full
    assert (verdicts["ORD-1006"]["eligible"], verdicts["ORD-1006"]["max_refund_inr"]) == (True, 310.0)     # wrong item: full
    assert (verdicts["ORD-1001"]["eligible"], verdicts["ORD-1001"]["max_refund_inr"]) == (True, 135.0)     # items missing: 30%
    assert (verdicts["ORD-1003"]["eligible"], verdicts["ORD-1003"]["max_refund_inr"]) == (True, 124.0)     # 72 minutes late: 20%
    assert not verdicts["ORD-1002"]["eligible"] and not verdicts["ORD-1002"]["needs_human"]                # nothing went wrong
    assert not verdicts["ORD-1007"]["eligible"]                                                            # not delivered yet
    assert not verdicts["ORD-1005"]["eligible"] and verdicts["ORD-1005"]["needs_human"]                    # above ₹1000
    assert not verdicts["ORD-1008"]["eligible"] and verdicts["ORD-1008"]["needs_human"]                    # safety issue
    assert (await tools.check_refund_eligibility("ORD-9999"))["eligible"] is False


async def test_the_tool_rechecks_the_policy_whatever_the_model_asks(orders):
    assert (await tools.issue_refund("ORD-1002", 240, "customer insists"))["refunded"] is False            # not eligible
    assert (await tools.issue_refund("ORD-1001", 450, "full refund please"))["refunded"] is False          # above the 30% limit
    assert (await tools.issue_refund("ORD-1005", 100, "small goodwill"))["refunded"] is False              # needs a human
    assert await db.pool().fetchval("SELECT count(*) FROM refunds") == 0


async def test_refunds_are_idempotent(orders):
    first = await tools.issue_refund("ord-1004", 380, "cancelled by restaurant")                           # ids are case-insensitive
    assert first["refunded"] is True and first["order_id"] == "ORD-1004"
    again = await tools.issue_refund("ORD-1004", 380, "retried tool call")
    assert again["refunded"] is False
    assert await db.pool().fetchval("SELECT count(*) FROM refunds WHERE order_id = 'ORD-1004'") == 1
    assert (await tools.get_order("ORD-1004"))["existing_refund"] == {"amount_inr": 380.0, "status": "issued"}


async def test_escalation_blocks_a_later_refund(orders):
    assert (await tools.escalate_to_human("ORD-1005", "party order, three items missing"))["escalated"] is True
    assert (await tools.check_refund_eligibility("ORD-1005"))["reason"].startswith("This order already has")
    assert (await tools.escalate_to_human("ORD-9999", "unknown"))["escalated"] is False


# ---------------------------------------------------------- agent loop
async def test_agent_needs_the_admin_token_and_a_message(agent):
    assert (await agent.post("/agent/chat", json={"message": "hi"}, headers={"Authorization": "Bearer nope"})).status_code == 401
    assert (await agent.post("/agent/chat", json={"message": "  "})).status_code == 400


async def test_agent_runs_a_tool_through_the_gateway_and_is_traced(agent):
    reply = await agent.post("/agent/chat", json={"message": "Where is my order ORD-1001? Items were missing."})
    data = reply.json()
    assert reply.status_code == 200 and data["reply"]
    assert [step["tool"] for step in data["steps"]] == ["get_order"]                  # the mock model takes one tool step
    assert data["steps"][0]["result"]["order_id"] == "ORD-1001"
    assert len(data["trace_ids"]) == 2                                                 # the tool-call turn and the answer turn

    await tracing.drain()
    await trace_worker.ensure_group()
    while await trace_worker.process_batch("test", block_ms=50):
        pass
    traces = await db.pool().fetch("SELECT * FROM traces WHERE session_id = $1 ORDER BY ts", data["session_id"])
    assert [t["id"] for t in traces] == data["trace_ids"]
    assert {t["route"] for t in traces} == {"refund-agent"} and {t["prompt_ref"] for t in traces} == {"refund-agent@1"}
    assert {t["policy"] for t in traces} == {"quality"}                               # the agent's own team policy
    # The tool result carried the customer's phone number; no provider and no trace ever saw it.
    assert "9876543210" not in data["reply"] and "[PHONE]" in data["reply"]
    assert all("9876543210" not in json.dumps(t["request"]) for t in traces)


async def test_agent_remembers_the_conversation_per_session(agent):
    first = (await agent.post("/agent/chat", json={"message": "Check order ORD-1004"})).json()
    await agent.post("/agent/chat", json={"message": "and thank you", "session_id": first["session_id"]})
    history = json.loads(await kv.client().get(kv.k(f"agent:{first['session_id']}")))
    assert [m["role"] for m in history][:4] == ["user", "assistant", "tool", "assistant"]
    assert history[4] == {"role": "user", "content": "and thank you"}


async def test_a_tool_error_goes_back_to_the_model_as_data(orders):
    from tomato.agent.app import run_tool
    assert "Unknown tool" in (await run_tool("delete_everything", "{}"))["error"]
    assert "error" in await run_tool("get_order", "{not json")
    assert "error" in await run_tool("issue_refund", '{"order_id": "ORD-1004"}')     # missing arguments
