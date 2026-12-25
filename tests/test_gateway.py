"""End-to-end tests of the gateway over HTTP, using the mock providers."""
import json

from tomato import auth, db
from tomato.config import settings
from tomato.gateway.breaker import breaker_for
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
        assert reply.status_code == 200 and reply.headers["x-tomato-model"] == "mock-small"  # the team's policy: cheapest


async def test_malformed_bodies_are_400s(client, team):
    headers = await team()
    for raw in (b"{not json", b"[1, 2, 3]", b'{"messages": []}', b'{"messages": "hello"}', b'{"model": "auto"}'):
        reply = await client.post(URL, content=raw, headers=headers)
        assert reply.status_code == 400 and reply.json()["error"]["type"] == "invalid_request_error", raw


async def test_models_endpoint_lists_auto_and_needs_a_key(client, team):
    assert (await client.get("/v1/models")).status_code == 401
    ids = [m["id"] for m in (await client.get("/v1/models", headers=await team())).json()["data"]]
    assert ids[0] == "auto" and {"mock-small", "mock-large"} <= set(ids)

# ------------------------------------------------- M2 routing/resilience
async def test_policy_can_be_chosen_by_model_name_or_header(client, team):
    headers = await team()
    assert (await client.post(URL, json=ask("a", model="cheapest"), headers=headers)).headers["x-tomato-model"] == "mock-small"
    assert (await client.post(URL, json=ask("b", model="best-quality"), headers=headers)).headers["x-tomato-model"] == "mock-large"
    reply = await client.post(URL, json=ask("c"), headers={**headers, "X-Tomato-Policy": "quality"})
    assert reply.headers["x-tomato-model"] == "mock-large" and reply.json()["x_tomato"]["policy"] == "quality"


async def test_policy_comes_from_the_named_route_then_the_team_default(client, team):
    headers = await team()
    context = await auth.lookup(headers["Authorization"].removeprefix("Bearer "))
    await db.pool().execute("UPDATE teams SET default_policy = 'quality' WHERE id = $1::uuid", context.team_id)
    await db.pool().execute("INSERT INTO routes (team_id, name, policy) VALUES ($1::uuid, 'summaries', 'cheapest')", context.team_id)
    auth.forget_cache()

    default = await client.post(URL, json=ask("on the default route"), headers=headers)
    assert default.headers["x-tomato-policy"] == "quality" and default.headers["x-tomato-model"] == "mock-large"
    named = await client.post(URL, json=ask("on a named route"), headers={**headers, "X-Tomato-Route": "summaries"})
    assert named.headers["x-tomato-policy"] == "cheapest" and named.headers["x-tomato-model"] == "mock-small"
    assert named.json()["x_tomato"]["route"] == "summaries"


async def test_chaos_header_fails_over_for_both_providers(client, team):
    headers = await team()
    for failed, expected in (("mock-a", "mock-b"), ("mock-b", "mock-a")):
        for stream in (False, True):
            reply = await client.post(URL, json=ask("survive chaos", stream=stream),
                                      headers={**headers, "X-Tomato-Chaos": f"fail-provider={failed}"})
            assert reply.status_code == 200
            assert reply.headers["x-tomato-provider"] == expected


async def test_chaos_header_is_ignored_when_the_hooks_are_off(client, team, monkeypatch):
    monkeypatch.setattr(settings, "enable_eval_hooks", False)
    reply = await client.post(URL, json=ask("no chaos here"), headers={**await team(), "X-Tomato-Chaos": "fail-provider=mock-a"})
    assert reply.status_code == 200 and reply.headers["x-tomato-provider"] == "mock-a"


async def test_fallback_on_real_provider_errors(client, team):
    headers = await team()
    for status in (429, 500, 503):
        PROVIDERS["mock-a"].fail_status = status
        reply = await client.post(URL, json=ask(f"fail with {status}"), headers=headers)
        assert reply.status_code == 200 and reply.headers["x-tomato-provider"] == "mock-b"
        assert reply.headers["x-tomato-fallback"] == "true"


async def test_same_provider_retry_is_not_reported_as_fallback(client, team):
    headers = await team()
    reply = await client.post(URL, json=ask("plain request"), headers=headers)
    assert reply.headers["x-tomato-fallback"] == "false" and reply.headers["x-tomato-attempts"] == "mock-a:200"
    chaos = await client.post(URL, json=ask("chaos request"), headers={**headers, "X-Tomato-Chaos": "fail-provider=mock-a"})
    assert chaos.headers["x-tomato-fallback"] == "true"


async def test_caller_mistakes_are_not_retried_elsewhere(client, team):
    headers = await team()
    for stream in (False, True):
        PROVIDERS["mock-a"].fail_status = 400
        before = PROVIDERS["mock-b"].calls
        reply = await client.post(URL, json=ask("bad request", stream=stream), headers=headers)
        assert reply.status_code == 400 and reply.json()["error"]["code"] == "upstream_rejected"
        assert PROVIDERS["mock-b"].calls == before
    assert breaker_for("mock-a").snapshot()["recent_failures"] == 0   # the caller's mistake is not the provider's fault


async def test_all_providers_down_is_a_clean_503(client, team):
    reply = await client.post(URL, json=ask("nobody home"),
                              headers={**await team(), "X-Tomato-Chaos": "fail-provider=mock-a,mock-b"})
    assert reply.status_code == 503 and reply.json()["error"]["code"] == "all_providers_failed"


async def test_a_failed_provider_is_not_tried_again_with_its_other_model(client, team):
    reply = await client.post(URL, json=ask("both down"), headers={**await team(), "X-Tomato-Chaos": "fail-provider=mock-a,mock-b"})
    assert reply.status_code == 503
    assert reply.headers["x-tomato-attempts"] == "mock-a:503,mock-a:503,mock-b:503,mock-b:503"   # each provider once (try + retry)


async def test_no_fallback_header_pins_the_first_choice(client, team):
    PROVIDERS["mock-a"].fail_status = 503
    before = PROVIDERS["mock-b"].calls
    reply = await client.post(URL, json=ask("pinned"), headers={**await team(), "X-Tomato-No-Fallback": "1"})
    assert reply.status_code == 503 and PROVIDERS["mock-b"].calls == before


async def test_timeouts_fall_back_without_retrying_the_same_provider(client, team, monkeypatch):
    monkeypatch.setattr(settings, "provider_timeout_s", 0.05)
    reply = await client.post(URL, json=ask("slow [mock:sleep=400]", model="mock-small"), headers=await team())
    assert reply.status_code == 503          # the directive makes every mock slow, so all time out...
    assert reply.headers["x-tomato-attempts"] == "mock-a:0,mock-b:0"   # ...but each was waited on only once


async def test_circuit_breaker_opens_and_skips_the_dead_provider(client, team):
    headers = await team()
    PROVIDERS["mock-a"].fail_status = 503
    for i in range(4):
        await client.post(URL, json=ask(f"trip the breaker {i}"), headers=headers)
    assert breaker_for("mock-a").state == "open"
    calls = PROVIDERS["mock-a"].calls
    reply = await client.post(URL, json=ask("after the breaker opened"), headers=headers)
    assert reply.status_code == 200 and PROVIDERS["mock-a"].calls == calls   # not even tried
    assert "mock-a:skipped" in reply.headers["x-tomato-attempts"]
    assert (await client.get("/api/status")).json()["providers"]["mock-a"]["state"] == "open"


async def test_open_breaker_is_probed_when_it_is_the_only_option(client, team):
    headers = await team()
    PROVIDERS["mock-a"].fail_status = 503
    for i in range(4):
        await client.post(URL, json=ask(f"open it {i}"), headers=headers)
    PROVIDERS["mock-a"].fail_status = 0   # mock-a has recovered, but its breaker is still open
    reply = await client.post(URL, json=ask("only a left"), headers={**headers, "X-Tomato-Chaos": "fail-provider=mock-b"})
    assert reply.status_code == 200 and reply.headers["x-tomato-provider"] == "mock-a"
    assert breaker_for("mock-a").state == "closed"   # the probe succeeded


async def test_stream_falls_back_when_a_provider_dies_after_its_opening_event(client, team):
    reply = await client.post(URL, json=ask("survive [mock:die-a]", stream=True), headers=await team())
    assert reply.status_code == 200 and reply.headers["x-tomato-provider"] == "mock-b"
    text = "".join(json.loads(e)["choices"][0]["delta"].get("content") or "" for e in sse_events(reply.text)[:-1])
    assert text.startswith("[mock-b]") and "error" not in reply.text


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
