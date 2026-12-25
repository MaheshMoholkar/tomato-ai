"""End-to-end tests of the gateway over HTTP, using the mock providers."""
import json

from tomato import auth, db
from tomato.gateway.providers import PROVIDERS

from conftest import ask

URL = "/v1/chat/completions"
TOOLS = [{"type": "function", "function": {"name": "get_order", "parameters": {
    "type": "object", "properties": {"order_id": {"type": "string"}}}}}]


def sse_events(text: str) -> list:
    return [line[6:] for line in text.splitlines() if line.startswith("data: ")]


# ------------------------------------------------------------ M1 gateway
async def test_rejects_missing_and_wrong_keys(client):
    assert (await client.post(URL, json=ask("hi"))).status_code == 401
    reply = await client.post(URL, json=ask("hi"), headers={"Authorization": "Bearer tk_wrong"})
    assert reply.status_code == 401 and reply.json()["error"]["code"] == "invalid_api_key"


async def test_completion_has_openai_shape_and_usage(client, team):
    reply = await client.post(URL, json=ask("hello there"), headers=await team())
    data = reply.json()
    assert reply.status_code == 200 and data["object"] == "chat.completion"
    assert data["choices"][0]["message"]["role"] == "assistant" and data["choices"][0]["finish_reason"] == "stop"
    assert data["usage"]["total_tokens"] == data["usage"]["prompt_tokens"] + data["usage"]["completion_tokens"] > 0
    assert reply.headers["x-tomato-trace-id"] == data["id"]


async def test_streaming_is_valid_sse_ending_in_done(client, team):
    body = ask("stream this please", stream=True, stream_options={"include_usage": True})
    reply = await client.post(URL, json=body, headers=await team())
    assert reply.headers["content-type"].startswith("text/event-stream")
    events = sse_events(reply.text)
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
    assert "stream this please" in text
    assert chunks[-1]["usage"]["completion_tokens"] > 0 and chunks[-1]["choices"] == []
    assert {c["id"] for c in chunks} == {reply.headers["x-tomato-trace-id"]}


async def test_usage_chunk_is_hidden_unless_requested(client, team):
    reply = await client.post(URL, json=ask("no usage chunk", stream=True), headers=await team())
    assert all(json.loads(e)["choices"] for e in sse_events(reply.text)[:-1])


async def test_tool_calls_work_on_both_providers_streaming_and_not(client, team):
    headers = await team()
    for model, provider in (("mock-small", "mock-a"), ("mock-large", "mock-b")):
        reply = await client.post(URL, json=ask("where is ORD-1001", model=model, tools=TOOLS), headers=headers)
        call = reply.json()["choices"][0]["message"]["tool_calls"][0]
        assert reply.headers["x-tomato-provider"] == provider
        assert reply.json()["choices"][0]["finish_reason"] == "tool_calls"
        assert json.loads(call["function"]["arguments"]) == {"order_id": "ORD-1001"}

        reply = await client.post(URL, json=ask("where is ORD-1001", model=model, tools=TOOLS, stream=True), headers=headers)
        chunks = [json.loads(e) for e in sse_events(reply.text)[:-1]]
        arguments = "".join(c["choices"][0]["delta"]["tool_calls"][0]["function"].get("arguments", "")
                            for c in chunks if c["choices"] and c["choices"][0]["delta"].get("tool_calls"))
        assert json.loads(arguments) == {"order_id": "ORD-1001"}


async def test_a_tool_result_turn_gets_a_text_answer(client, team):
    messages = [
        {"role": "user", "content": "where is ORD-1001"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "get_order", "arguments": '{"order_id": "ORD-1001"}'}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "delivered on Monday"},
    ]
    reply = await client.post(URL, json={"model": "auto", "messages": messages, "tools": TOOLS}, headers=await team())
    choice = reply.json()["choices"][0]
    assert choice["finish_reason"] == "stop" and "delivered on Monday" in choice["message"]["content"]


async def test_unknown_model_name_is_routed_not_rejected(client, team):
    headers = await team()
    for name in ("auto", "some-model-we-never-heard-of", None):
        reply = await client.post(URL, json=ask("x", model=name), headers=headers)
        assert reply.status_code == 200 and reply.headers["x-tomato-model"] == "mock-small"  # the cheapest


async def test_malformed_bodies_are_400s(client, team):
    headers = await team()
    for raw in (b"{not json", b"[1, 2, 3]", b'{"messages": []}', b'{"messages": "hello"}', b'{"model": "auto"}'):
        reply = await client.post(URL, content=raw, headers=headers)
        assert reply.status_code == 400 and reply.json()["error"]["type"] == "invalid_request_error", raw


async def test_provider_failure_is_a_502_and_a_rejection_is_the_callers_4xx(client, team):
    headers = await team()
    for stream in (False, True):
        PROVIDERS["mock-a"].fail_status = 503
        reply = await client.post(URL, json=ask("down", stream=stream), headers=headers)
        assert reply.status_code == 502 and reply.json()["error"]["code"] == "provider_error"
        PROVIDERS["mock-a"].fail_status = 400
        reply = await client.post(URL, json=ask("bad", stream=stream), headers=headers)
        assert reply.status_code == 400 and reply.json()["error"]["code"] == "upstream_rejected"


async def test_models_endpoint_lists_auto_and_needs_a_key(client, team):
    assert (await client.get("/v1/models")).status_code == 401
    ids = [m["id"] for m in (await client.get("/v1/models", headers=await team())).json()["data"]]
    assert ids[0] == "auto" and {"mock-small", "mock-large"} <= set(ids)


# ------------------------------------------------------ keys and teams
async def test_keys_are_stored_hashed_and_revocation_works(client, team):
    headers = await team()
    key = headers["Authorization"].removeprefix("Bearer ")
    row = await db.pool().fetchrow("SELECT key_hash, key_prefix FROM api_keys WHERE key_hash = $1", auth.hash_key(key))
    assert row["key_prefix"] == key[:10] and key not in row["key_hash"]
    assert await db.pool().fetchval("SELECT count(*) FROM api_keys WHERE key_hash = $1", key) == 0

    await db.pool().execute("UPDATE api_keys SET revoked = true WHERE key_hash = $1", auth.hash_key(key))
    assert (await client.post(URL, json=ask("hi"), headers=headers)).status_code == 401


async def test_each_team_gets_its_own_key(client, team):
    first, second = await team(), await team()
    assert first != second
    one = await auth.lookup(first["Authorization"].removeprefix("Bearer "))
    two = await auth.lookup(second["Authorization"].removeprefix("Bearer "))
    assert one.team_id != two.team_id


# ---------------------------------------------------- the brief's hooks
async def test_providers_hook_lists_the_provider_names(client):
    assert (await client.get("/api/eval/providers")).json() == {"providers": ["mock-a", "mock-b"]}


async def test_eval_hook_returns_exactly_the_contract_and_rejects_wrong_types(client):
    for body in (None, b"", b"{}", b"null"):
        reply = await client.post("/api/eval/team", content=body) if body is not None else await client.post("/api/eval/team")
        assert reply.status_code == 200 and set(reply.json()) == {"api_key"} and reply.headers["cache-control"] == "no-store"
    ok = await client.post("/api/eval/team", json={"rpm": "5", "budget_inr": 0, "blocked_topics": "politics, gambling"})
    assert ok.status_code == 200
    saved = await auth.lookup(ok.json()["api_key"])
    assert saved.rpm == 5 and saved.budget_inr == 0 and saved.blocked_topics == ["politics", "gambling"]
    for bad in ({"rpm": True}, {"rpm": -1}, {"rpm": 2.5}, {"budget_inr": "lots"}, {"blocked_topics": [1, 2]}, {"blocked_topics": {"a": 1}}):
        reply = await client.post("/api/eval/team", json=bad)
        assert reply.status_code == 400 and reply.json()["error"]["code"] == "invalid_team_options", bad
    assert (await client.post("/api/eval/team", content=b"[1,2]")).status_code == 400
