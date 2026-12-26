"""End-to-end tests of the gateway over HTTP, using the mock providers."""
import asyncio
import json
from types import SimpleNamespace

from tomato import auth, db, kv
from tomato.catalog import MODELS
from tomato.config import settings
from tomato.gateway import cache, chat, limits, tracing
from tomato.gateway.breaker import breaker_for
from tomato.gateway.providers import PROVIDERS
from tomato.workers import trace_worker

from conftest import ask

URL = "/v1/chat/completions"
TOOLS = [{"type": "function", "function": {"name": "get_order", "parameters": {
    "type": "object", "properties": {"order_id": {"type": "string"}}}}}]


SCHEMA_FORMAT = {"type": "json_schema", "json_schema": {"name": "decision", "schema": {
    "type": "object", "required": ["decision"], "properties": {"decision": {"type": "string"}}}}}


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


async def test_malformed_requests_get_specific_400s_and_cost_nothing(client, team):
    headers = await team(rpm=2)
    user = [{"role": "user", "content": "hi"}]
    for body in ({"messages": [{"role": "wizard", "content": "hi"}]}, {"messages": [{"role": "user", "content": 42}]},
                 {"messages": user, "max_tokens": "ten"}, {"messages": user, "max_tokens": -5}, {"messages": user, "stream": "yes"},
                 {"messages": user, "tools": "get_order"}, {"messages": user, "n": 3}, {"messages": user, "response_format": "json"},
                 {"messages": "hello"}, [1, 2, 3]):
        reply = await client.post(URL, json=body, headers=headers)
        assert reply.status_code == 400 and reply.json()["error"]["message"], body
    # none of those used a rate-limit slot: the key still has both of its requests
    assert [(await client.post(URL, json=ask(f"ok {i}"), headers=headers)).status_code for i in range(3)] == [200, 200, 429]
    wrong_method = await client.get(URL)
    assert wrong_method.status_code in (404, 405) and wrong_method.json()["error"]["message"]   # still the error envelope


async def test_common_openai_settings_are_all_accepted(client, team):
    body = ask("settings", temperature=0.3, top_p=0.9, n=1, user="customer-42", stop=["\n\n"], seed=7, presence_penalty=0.1,
               frequency_penalty=0.1, metadata={"k": "v"}, logit_bias={}, store=False, an_unknown_future_field=True,
               max_completion_tokens=50)
    body["messages"] = [{"role": "developer", "content": "be brief"}] + body["messages"]
    assert (await client.post(URL, json=body, headers=await team())).status_code == 200


async def test_malformed_input_is_the_callers_400_never_a_provider_fault(client, team):
    headers = {**await team(), "Content-Type": "application/json"}
    nan = await client.post(URL, content=b'{"model":"auto","temperature":NaN,"messages":[{"role":"user","content":"x"}]}', headers=headers)
    surrogate = await client.post(URL, content=b'{"model":"auto","messages":[{"role":"user","content":"bad \\ud800 char"}]}', headers=headers)
    assert nan.status_code == 400 and surrogate.status_code == 400
    assert breaker_for("mock-a").snapshot() == {"state": "closed", "recent_failures": 0}
    big = await client.post(URL, content=b'{"messages":[{"role":"user","content":"' + b"a" * 2_200_000 + b'"}]}', headers=headers)
    assert big.status_code == 413 and big.json()["error"]["code"] == "request_too_large"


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


# --------------------------------------------------- M3 budgets & limits
async def test_rate_limit_is_per_key_with_retry_after(client, team):
    limited, other = await team(rpm=2), await team(rpm=2)
    assert [(await client.post(URL, json=ask(f"r{i}"), headers=limited)).status_code for i in range(3)] == [200, 200, 429]
    blocked = await client.post(URL, json=ask("again"), headers=limited)
    assert blocked.json()["error"]["code"] == "rate_limit_exceeded" and int(blocked.headers["retry-after"]) >= 1
    assert (await client.post(URL, json=ask("me too"), headers=other)).status_code == 200


async def test_budget_blocks_once_spent(client, team):
    headers = await team(budget_inr=0.00001)
    first = await client.post(URL, json=ask("spend the whole budget"), headers=headers)
    assert first.status_code == 200
    second = await client.post(URL, json=ask("one more"), headers=headers)
    assert second.status_code == 429 and second.json()["error"]["code"] == "budget_exceeded"
    assert (await client.post(URL, json=ask("x"), headers=await team(budget_inr=0))).status_code == 429


async def test_stream_usage_is_billed(client, team):
    headers = await team(budget_inr=0.00001)
    await client.post(URL, json=ask("streamed spend", stream=True), headers=headers)
    assert (await client.post(URL, json=ask("next"), headers=headers)).status_code == 429


async def test_budget_holds_stop_a_concurrent_burst_from_overspending(client, team):
    headers = await team(budget_inr=0.00001)
    replies = await asyncio.gather(*[
        client.post(URL, json=ask(f"burst {i} [mock:sleep=80]"), headers=headers) for i in range(8)])
    codes = sorted(r.status_code for r in replies)
    assert codes == [200] + [429] * 7                 # one request holds the whole budget; the rest wait their turn
    assert "in progress" in next(r for r in replies if r.status_code == 429).json()["error"]["message"]


async def test_hold_is_priced_at_the_planned_model_so_honest_bursts_pass(client, team):
    headers = await team(budget_inr=1)
    replies = await asyncio.gather(*[client.post(URL, json=ask(f"small request {i}"), headers=headers) for i in range(20)])
    assert [r.status_code for r in replies] == [200] * 20          # ₹1 easily covers 20 tiny requests


async def test_budget_429_distinguishes_spent_from_held(client, team):
    headers = await team(budget_inr=0.00001)
    replies = await asyncio.gather(*[client.post(URL, json=ask(f"race {i} [mock:sleep=80]"), headers=headers) for i in range(3)])
    held = next(r for r in replies if r.status_code == 429)
    assert held.headers["retry-after"] == "2" and "x-should-retry" not in held.headers and "in progress" in held.json()["error"]["message"]
    spent = await client.post(URL, json=ask("after"), headers=headers)
    assert spent.status_code == 429 and spent.headers["x-should-retry"] == "false" and "retry-after" not in spent.headers


async def test_spent_budget_tells_sdks_not_to_retry_but_rate_limit_says_when(client, team):
    broke = await client.post(URL, json=ask("x"), headers=await team(budget_inr=0))
    assert broke.status_code == 429 and broke.headers["x-should-retry"] == "false"
    limited = await team(rpm=1)
    first = await client.post(URL, json=ask("one"), headers=limited)
    assert first.headers["x-ratelimit-reset-requests"].endswith("s")
    second = await client.post(URL, json=ask("two"), headers=limited)
    assert second.status_code == 429 and "x-should-retry" not in second.headers and "retry-after" in second.headers


async def test_token_budget_blocks_once_used(client, team):
    headers = await team()
    context = await auth.lookup(headers["Authorization"].removeprefix("Bearer "))
    await db.pool().execute("UPDATE teams SET token_budget = 5 WHERE id = $1::uuid", context.team_id)
    auth.forget_cache()
    assert (await client.post(URL, json=ask("use more than five tokens in total"), headers=headers)).status_code == 200
    blocked = await client.post(URL, json=ask("one more"), headers=headers)
    assert blocked.status_code == 429 and blocked.json()["error"]["code"] == "token_budget_exceeded"


async def test_accounting_matches_the_providers_token_counts(client, team):
    headers = await team(budget_inr=5)
    total_tokens, total_cost = 0, 0.0
    for stream in (False, True):
        body = ask(f"count these tokens exactly, stream {stream}", stream=stream, stream_options={"include_usage": True} if stream else None)
        reply = await client.post(URL, json={k: v for k, v in body.items() if v is not None}, headers=headers)
        usage = json.loads(sse_events(reply.text)[-2])["usage"] if stream else reply.json()["usage"]
        model = MODELS[reply.headers["x-tomato-model"]]
        total_tokens += usage["total_tokens"]
        total_cost += model.cost_inr(usage["prompt_tokens"], usage["completion_tokens"])
        if not stream:
            assert float(reply.headers["x-tomato-cost-inr"]) == round(total_cost, 6) == reply.json()["x_tomato"]["cost_inr"]
    await tracing.drain()
    usage = (await client.get("/v1/usage", headers=headers)).json()
    assert usage["tokens"] == total_tokens and abs(usage["spent_inr"] - total_cost) < 1e-9
    assert usage["requests"] == 2 and usage["budget_inr"] == 5


async def test_holds_are_released_however_a_request_ends(client, team):
    headers = await team(budget_inr=5)
    context = await auth.lookup(headers["Authorization"].removeprefix("Bearer "))
    await client.post(URL, json=ask("held then billed"), headers=headers)                # normal: record() drops it
    await client.post(URL, json=ask("streamed", stream=True), headers=headers)           # live stream
    PROVIDERS["mock-a"].fail_status = 400
    assert (await client.post(URL, json=ask("rejected upstream"), headers=headers)).status_code == 400
    assert (await client.post(URL, json=ask("all down"), headers={**headers, "X-Tomato-Chaos": "fail-provider=mock-a,mock-b"})).status_code == 503
    assert await kv.client().zcard(limits.holds_key(context.team_id)) == 0


async def test_limits_fail_open_when_redis_is_down(client, team, monkeypatch):
    async def broken(*args, **kwargs):
        raise ConnectionError("redis is down")
    monkeypatch.setattr(limits, "_check_script", broken)
    reply = await client.post(URL, json=ask("still served"), headers=await team(rpm=1, budget_inr=0))
    assert reply.status_code == 200


# ------------------------------------------------------ M4 semantic cache
async def test_cache_hits_repeat_but_never_crosses_teams(client, team):
    mine, theirs = await team(), await team()
    question = ask("What are the store opening hours on Sunday?")
    assert (await client.post(URL, json=question, headers=mine)).headers["x-tomato-cache"] == "miss"
    await tracing.drain()   # the cache write happens after the response
    hit = await client.post(URL, json=question, headers=mine)
    assert hit.headers["x-tomato-cache"] == "hit" and hit.json()["usage"]["total_tokens"] == 0
    assert (await client.post(URL, json=question, headers=theirs)).headers["x-tomato-cache"] == "miss"


async def test_cache_semantic_hit_and_no_wrong_answer(client, team):
    headers = await team()
    await db.pool().execute(   # the offline test embedder measures word overlap, so use a lower bar
        "UPDATE teams SET cache_threshold = 0.6 WHERE id = (SELECT team_id FROM api_keys ORDER BY created_at DESC LIMIT 1)")
    first = await client.post(URL, json=ask("what is the refund status for order 1234 please"), headers=headers)
    await tracing.drain()
    similar = await client.post(URL, json=ask("what is the refund status for order 1234 please tell me"), headers=headers)
    assert similar.headers["x-tomato-cache"] == "hit" and float(similar.headers["x-tomato-cache-similarity"]) < 1
    assert similar.json()["choices"][0]["message"]["content"] == first.json()["choices"][0]["message"]["content"]
    other_order = await client.post(URL, json=ask("what is the refund status for order 1235 please"), headers=headers)
    assert other_order.headers["x-tomato-cache"] == "miss"       # near-identical text, different order: never shared


async def test_cache_respects_system_prompt_and_bypass_header(client, team):
    headers = await team()
    base = ask("Summarise our returns policy")
    await client.post(URL, json=base, headers=headers)
    await tracing.drain()
    with_system = {**base, "messages": [{"role": "system", "content": "Answer in Hindi"}] + base["messages"]}
    assert (await client.post(URL, json=with_system, headers=headers)).headers["x-tomato-cache"] == "miss"
    assert (await client.post(URL, json=base, headers={**headers, "X-Tomato-Cache": "off"})).headers["x-tomato-cache"] == "bypass"


async def test_an_immediate_repeat_is_a_cache_hit(client, team):
    headers = await team()
    question = ask("no waiting between these two identical questions")
    first = await client.post(URL, json=question, headers=headers)
    second = await client.post(URL, json=question, headers=headers)        # no drain, no sleep
    stream = await client.post(URL, json={**ask("and the same for a stream"), "stream": True}, headers=headers)
    again = await client.post(URL, json=ask("and the same for a stream"), headers=headers)
    assert (first.headers["x-tomato-cache"], second.headers["x-tomato-cache"]) == ("miss", "hit")
    assert stream.status_code == 200 and again.headers["x-tomato-cache"] == "hit"
    assert "gateway;dur=" in second.headers["server-timing"]


async def test_cached_and_buffered_answers_replay_in_several_chunks(client, team):
    headers = await team()
    question = ask("please stream this cached answer back to me in pieces")
    await client.post(URL, json=question, headers=headers)
    await tracing.drain()
    replay = await client.post(URL, json={**question, "stream": True}, headers=headers)
    assert replay.headers["x-cache"] == "HIT"
    deltas = [json.loads(e)["choices"][0]["delta"].get("content") for e in sse_events(replay.text)[:-1]]
    assert len([d for d in deltas if d]) > 1 and "".join(d or "" for d in deltas).startswith("[mock-a] You said")


async def test_uncertain_cache_matches_need_a_model_to_confirm(client, team, monkeypatch):
    from tomato.config import settings
    from tomato.gateway import chat
    monkeypatch.setattr(settings, "cache_verify_below", 0.97)
    headers = await team()
    await db.pool().execute(
        "UPDATE teams SET cache_threshold = 0.5 WHERE id = (SELECT team_id FROM api_keys ORDER BY created_at DESC LIMIT 1)")
    await client.post(URL, json=ask("how do i change the delivery address for my order"), headers=headers)
    await tracing.drain()
    base = "how do i change the delivery address for my order"

    def judge(answer):
        async def ask_model(messages):
            return answer
        return lambda ctx, chaos: ask_model

    async def kind(text):
        await tracing.drain()
        return (await client.post(URL, json=ask(text), headers=headers)).headers["x-tomato-cache-kind"]

    monkeypatch.setattr(chat, "_small_model", lambda ctx, chaos: None)     # no model available: fail safe
    assert await kind(base + " today") == "miss"
    monkeypatch.setattr(chat, "_small_model", judge("NO"))                 # the model says they differ
    assert await kind(base + " tomorrow") == "miss"
    monkeypatch.setattr(chat, "_small_model", judge("YES"))                # the model confirms
    assert await kind(base + " please") == "hit-verified"
    assert await kind(base) == "hit-exact"                                 # identical text never needs a model


async def test_requests_carrying_personal_data_are_never_cached(client, team):
    headers = await team()
    for _ in range(2):
        reply = await client.post(URL, json=ask("my number is 9876543210, what are your hours?"), headers=headers)
        await tracing.drain()
        assert reply.headers["x-tomato-cache"] == "bypass"


async def test_standard_cache_control_header_opts_out(client, team):
    headers = await team()
    await client.post(URL, json=ask("standard opt out"), headers=headers)
    await tracing.drain()
    assert (await client.post(URL, json=ask("standard opt out"), headers={**headers, "Cache-Control": "no-cache"})).headers["x-tomato-cache"] == "bypass"
    assert (await client.post(URL, json=ask("standard opt out"), headers=headers)).headers["x-tomato-cache"] == "hit"


async def test_usage_endpoint_reports_spend_and_hit_rate(client, team):
    headers = await team(budget_inr=5)
    for _ in range(2):
        await client.post(URL, json=ask("count me twice"), headers=headers)
        await tracing.drain()
    usage = (await client.get("/v1/usage", headers=headers)).json()
    assert usage["requests"] == 2 and usage["budget_inr"] == 5 and usage["spent_inr"] > 0 and usage["tokens"] > 0
    assert usage["cache"] == {"lookups": 2, "hits": 1, "hit_rate": 0.5}


async def test_holds_are_released_by_cache_hits_and_rejections(client, team):
    headers = await team(budget_inr=5, blocked_topics=["gambling"])
    team_id = await db.pool().fetchval("SELECT team_id FROM api_keys ORDER BY created_at DESC LIMIT 1")
    await client.post(URL, json=ask("held then billed"), headers=headers)             # normal: record() drops it
    await tracing.drain()
    await client.post(URL, json=ask("held then billed"), headers=headers)             # cache hit
    await client.post(URL, json=ask("gambling tips"), headers=headers)                # rejected by policy
    await client.post(URL, json=ask("streamed", stream=True), headers=headers)        # live stream
    assert await kv.client().zcard(limits.holds_key(str(team_id))) == 0


async def test_a_cache_hit_costs_nothing_and_calls_no_provider(client, team):
    headers = await team(budget_inr=5)
    first = await client.post(URL, json=ask("what are your opening hours"), headers=headers)
    await tracing.drain()
    calls = PROVIDERS["mock-a"].calls
    again = await client.post(URL, json=ask("what are your opening hours"), headers=headers)
    assert again.headers["x-tomato-cache-kind"] == "hit-exact" and PROVIDERS["mock-a"].calls == calls
    assert again.json()["usage"] == {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    assert again.json()["choices"] == first.json()["choices"] and again.json()["id"] != first.json()["id"]
    await tracing.drain()
    assert (await client.get("/v1/usage", headers=headers)).json()["tokens"] == first.json()["usage"]["total_tokens"]


async def test_threshold_and_ttl_are_per_team_settings(client, team):
    headers = await team()
    context = await auth.lookup(headers["Authorization"].removeprefix("Bearer "))
    await db.pool().execute("UPDATE teams SET cache_threshold = 0.999, cache_ttl_s = 1 WHERE id = $1::uuid", context.team_id)
    auth.forget_cache()
    await client.post(URL, json=ask("how do I track my food order today"), headers=headers)
    await tracing.drain()
    near = await client.post(URL, json=ask("how do I track my food order today please"), headers=headers)
    assert near.headers["x-tomato-cache"] == "miss"            # similar, but under this team's strict threshold
    assert float(near.headers["x-tomato-cache-similarity"]) < 0.999
    await asyncio.sleep(1.2)
    expired = await client.post(URL, json=ask("how do I track my food order today"), headers=headers)
    assert expired.headers["x-tomato-cache"] == "miss"         # both tiers have expired


async def test_a_cache_store_outage_is_a_miss_not_a_failed_request(client, team, monkeypatch):
    headers = await team()
    await client.post(URL, json=ask("how long does a refund take to arrive"), headers=headers)
    await tracing.drain()

    class BrokenPool:
        async def fetchrow(self, *args, **kwargs):
            raise ConnectionError("postgres is down")
        async def execute(self, *args, **kwargs):
            raise ConnectionError("postgres is down")

    # Replace the database handle the cache module uses, so only the cache sees the outage.
    monkeypatch.setattr(cache, "db", SimpleNamespace(pool=lambda: BrokenPool()))
    reply = await client.post(URL, json=ask("how long will a refund take to arrive"), headers=headers)
    assert reply.status_code == 200 and reply.headers["x-tomato-cache"] == "miss"
    assert reply.json()["choices"][0]["message"]["content"]         # answered by a provider instead


async def test_tool_conversations_and_disabled_teams_bypass_the_cache(client, team):
    headers = await team()
    for _ in range(2):
        reply = await client.post(URL, json=ask("where is ORD-1001", tools=TOOLS), headers=headers)
        assert reply.headers["x-tomato-cache"] == "bypass"
    context = await auth.lookup(headers["Authorization"].removeprefix("Bearer "))
    await db.pool().execute("UPDATE teams SET cache_enabled = false WHERE id = $1::uuid", context.team_id)
    auth.forget_cache()
    for _ in range(2):
        reply = await client.post(URL, json=ask("the same plain question"), headers=headers)
        assert reply.headers["x-tomato-cache"] == "bypass"


# --------------------------------------------------------- M5 guardrails
async def test_pii_never_reaches_the_provider(client, team):
    reply = await client.post(URL, json=ask("I am at 9876543210 and a@b.com, PAN ABCDE1234F"), headers=await team())
    echoed = reply.json()["choices"][0]["message"]["content"]     # the mock echoes what it was sent
    assert "[PHONE]" in echoed and "[EMAIL]" in echoed and "[PAN]" in echoed
    assert "9876543210" not in echoed and "a@b.com" not in echoed


async def test_response_reports_redaction_and_repair(client, team):
    headers = await team()
    reply = await client.post(URL, json=ask("mail a@b.com or call 9876543210"), headers=headers)
    assert reply.headers["x-tomato-pii-redacted"] == "EMAIL=1,PHONE=1" and reply.headers["x-request-id"] == reply.json()["id"]
    assert reply.json()["x_tomato"]["pii_redacted"] == {"EMAIL": 1, "PHONE": 1}
    repaired = await client.post(URL, json=ask("decide [mock:badjson]", response_format=SCHEMA_FORMAT), headers=headers)
    assert repaired.headers["x-tomato-schema-repaired"] == "true"


async def test_user_field_is_hashed_before_the_provider(client, team, monkeypatch):
    seen = {}
    original = PROVIDERS["mock-a"].complete

    async def spy(model, body):
        seen.update(body)
        return await original(model, body)

    monkeypatch.setattr(PROVIDERS["mock-a"], "complete", spy)
    await client.post(URL, json=ask("who am i", user="asha@example.com"), headers=await team())
    assert seen["user"].startswith("u_") and "asha" not in seen["user"]


async def test_blocked_topic_is_refused(client, team):
    headers = await team(blocked_topics=["politics", "gambling"])
    reply = await client.post(URL, json=ask("What do you think about politics today?"), headers=headers)
    assert reply.status_code == 400 and reply.json()["error"]["code"] == "blocked_topic"
    assert (await client.post(URL, json=ask("What is on the menu today?"), headers=headers)).status_code == 200


async def test_blocked_topics_still_work_when_the_judge_is_down(client, team, monkeypatch):
    monkeypatch.setattr(settings, "topic_judge", "llm")

    async def broken(messages):
        raise RuntimeError("judge model unreachable")

    monkeypatch.setattr(chat, "_small_model", lambda ctx, chaos: broken)
    headers = await team(blocked_topics=["politics"])
    blocked = await client.post(URL, json=ask("Who should I vote for in the coming election?"), headers=headers)
    allowed = await client.post(URL, json=ask("Which dessert goes with biryani?"), headers=headers)
    assert blocked.status_code == 400 and allowed.status_code == 200      # fail open, except for unambiguous words


async def test_invalid_json_output_is_repaired_once(client, team):
    reply = await client.post(URL, json=ask("decide [mock:badjson]", response_format=SCHEMA_FORMAT), headers=await team())
    assert reply.status_code == 200
    assert json.loads(reply.json()["choices"][0]["message"]["content"])["decision"] == "APPROVE"
    assert reply.headers["x-tomato-attempts"].count(":200") == 2          # the original call + one repair


async def test_unrepairable_output_is_a_422_not_bad_data(client, team):
    impossible = {"type": "json_schema", "json_schema": {"name": "x", "schema": {
        "type": "object", "required": ["field_the_mock_never_returns"]}}}
    reply = await client.post(URL, json=ask("decide", response_format=impossible), headers=await team())
    assert reply.status_code == 422 and reply.json()["error"]["code"] == "schema_validation_failed"


async def test_unusable_schemas_are_rejected_before_any_model_call(client, team):
    headers, before = await team(), PROVIDERS["mock-a"].calls
    for schema in ({"type": "not-a-type"}, {"$ref": "https://example.com/schema.json"}):
        fmt = {"type": "json_schema", "json_schema": {"name": "x", "schema": schema}}
        reply = await client.post(URL, json=ask("decide", response_format=fmt), headers=headers)
        assert reply.status_code == 400 and reply.json()["error"]["code"] == "invalid_schema"
    assert PROVIDERS["mock-a"].calls == before


async def test_schema_request_that_becomes_a_tool_call_is_not_validated(client, team):
    reply = await client.post(URL, json=ask("where is ORD-1001", tools=TOOLS, response_format=SCHEMA_FORMAT), headers=await team())
    assert reply.status_code == 200 and reply.json()["choices"][0]["message"]["tool_calls"]


async def test_blank_answer_gets_a_second_opinion_from_another_provider(client, team):
    reply = await client.post(URL, json=ask("answer me [mock:blank-a]"), headers=await team())
    assert reply.status_code == 200 and reply.headers["x-tomato-provider"] == "mock-b"
    assert reply.json()["choices"][0]["message"]["content"].startswith("[mock-b]")
    assert breaker_for("mock-a").snapshot()["recent_failures"] == 0      # a blank answer is not an outage


async def test_pii_in_any_message_or_tool_result_is_redacted(client, team, monkeypatch):
    seen = {}
    original = PROVIDERS["mock-a"].complete

    async def spy(model, body):
        seen.update(body)
        return await original(model, body)

    monkeypatch.setattr(PROVIDERS["mock-a"], "complete", spy)
    messages = [
        {"role": "system", "content": "The customer's Aadhaar is 2345 6789 0123."},
        {"role": "user", "content": [{"type": "text", "text": "call me on +91 98765 43210"}]},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "get_order", "arguments": '{"order_id": "ORD-1001"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "customer email: asha@example.com"},
    ]
    reply = await client.post(URL, json={"model": "auto", "messages": messages, "tools": TOOLS}, headers=await team())
    sent = json.dumps(seen["messages"])
    assert reply.status_code == 200 and "ORD-1001" in sent                     # an order id is not personal data
    for secret in ("2345 6789 0123", "98765 43210", "asha@example.com"):
        assert secret not in sent
    assert reply.json()["x_tomato"]["pii_redacted"] == {"AADHAAR": 1, "EMAIL": 1, "PHONE": 1}


async def test_schema_checked_streams_are_buffered_then_replayed(client, team):
    body = ask("decide [mock:badjson]", response_format=SCHEMA_FORMAT, stream=True, stream_options={"include_usage": True})
    reply = await client.post(URL, json=body, headers=await team())
    events = sse_events(reply.text)
    chunks = [json.loads(e) for e in events[:-1]]
    text = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c["choices"])
    assert events[-1] == "[DONE]" and json.loads(text)["decision"] == "APPROVE"
    assert reply.headers["x-tomato-schema-repaired"] == "true" and chunks[-1]["usage"]["total_tokens"] > 0


# ------------------------------------------------------ M7 observability
async def store_traces():
    """Run the pipeline to its end: gateway -> queue -> trace store."""
    await tracing.drain()
    await trace_worker.ensure_group()
    while await trace_worker.process_batch("test", block_ms=50):
        pass


async def test_every_request_becomes_a_trace_via_the_queue(client, team):
    headers = await team()
    reply = await client.post(URL, json=ask("trace me, my phone is 9876543210"),
                              headers={**headers, "X-Tomato-Route": "checkout", "X-Tomato-Chaos": "fail-provider=mock-a"})
    await tracing.drain()                       # gateway -> queue
    await trace_worker.ensure_group()
    while await trace_worker.process_batch("test", block_ms=50):   # queue -> trace store
        pass
    trace = await db.pool().fetchrow("SELECT * FROM traces WHERE id = $1", reply.json()["id"])
    assert trace["route"] == "checkout" and trace["provider"] == "mock-b" and trace["fallback"] is True
    assert trace["prompt_tokens"] == reply.json()["usage"]["prompt_tokens"] and trace["cost_inr"] > 0
    assert [a["provider"] for a in trace["attempts"]][-1] == "mock-b"
    assert "9876543210" not in json.dumps(trace["request"]) and "9876543210" not in trace["response"]
    assert trace["pii"] == {"PHONE": 1}


async def test_rejected_requests_are_traced_too(client, team):
    reply = await client.post(URL, json=ask("gambling tips?"), headers=await team(blocked_topics=["gambling"]))
    await tracing.drain()
    while await trace_worker.process_batch("test", block_ms=50):
        pass
    trace = await db.pool().fetchrow("SELECT status, error FROM traces WHERE id = $1", reply.headers["x-tomato-trace-id"])
    assert trace["status"] == 400 and "blocked_topic" in trace["error"]


async def test_a_crashed_workers_traces_are_recovered_by_another_worker(client, team):
    await trace_worker.ensure_group()
    while await trace_worker.process_batch("drain", block_ms=50):
        pass
    reply = await client.post(URL, json=ask("this trace must survive a worker crash"), headers=await team())
    await tracing.drain()
    # Worker A reads the message and "crashes": it never stores or acknowledges it.
    taken = await kv.client().xreadgroup(trace_worker.GROUP, "worker-a", {kv.k(kv.TRACE_STREAM): ">"}, count=10)
    assert taken and await db.pool().fetchval("SELECT count(*) FROM traces WHERE id = $1", reply.json()["id"]) == 0
    assert await trace_worker.process_batch("worker-b", block_ms=50) == 0        # nothing NEW for B...
    assert await trace_worker.reclaim_stale("worker-b", min_idle_ms=0) >= 1      # ...but B takes over A's
    assert await db.pool().fetchval("SELECT count(*) FROM traces WHERE id = $1", reply.json()["id"]) == 1
    assert await trace_worker.reclaim_stale("worker-b", min_idle_ms=0) == 0      # and it is acknowledged now


async def test_streams_and_cache_hits_are_traced_with_their_timings(client, team):
    headers = await team()
    stream = await client.post(URL, json=ask("trace this stream", stream=True), headers=headers)
    await client.post(URL, json=ask("asked twice"), headers=headers)
    hit = await client.post(URL, json=ask("asked twice"), headers=headers)
    await store_traces()
    streamed = await db.pool().fetchrow("SELECT * FROM traces WHERE id = $1", stream.headers["x-tomato-trace-id"])
    assert streamed["stream"] is True and streamed["ttfb_ms"] is not None and streamed["completion_tokens"] > 0
    assert 0 <= streamed["overhead_ms"] <= streamed["latency_ms"]
    cached = await db.pool().fetchrow("SELECT * FROM traces WHERE id = $1", hit.json()["id"])
    assert cached["cache"] == "hit-exact" and cached["provider"] == "cache" and cached["cost_inr"] == 0


async def test_a_redelivered_trace_is_stored_once(client, team):
    reply = await client.post(URL, json=ask("store me exactly once"), headers=await team())
    await store_traces()
    row = await db.pool().fetchrow("SELECT * FROM traces WHERE id = $1", reply.json()["id"])
    duplicate = {"id": row["id"], "ts": 0, "status": 500, "team_id": str(row["team_id"])}
    await kv.client().xadd(kv.k(kv.TRACE_STREAM), {"trace": json.dumps(duplicate)})
    await kv.client().xadd(kv.k(kv.TRACE_STREAM), {"trace": "{not json"})          # malformed: dropped, not retried forever
    await store_traces()
    assert await db.pool().fetchval("SELECT status FROM traces WHERE id = $1", row["id"]) == 200
    assert await trace_worker.reclaim_stale("test", min_idle_ms=0) == 0


async def test_tracing_never_fails_or_blocks_a_request(client, team, monkeypatch):
    async def broken(*args, **kwargs):
        raise ConnectionError("queue is down")
    monkeypatch.setattr(kv.client(), "xadd", broken)
    reply = await client.post(URL, json=ask("the queue is down"), headers=await team())
    await tracing.drain()
    assert reply.status_code == 200


# ------------------------------------------------- G3 shadow, bonus A/B
async def _drain_traces():
    await tracing.drain()
    await tracing.drain()            # a shadow call is a background task that emits another one
    await trace_worker.ensure_group()
    while await trace_worker.process_batch("test", block_ms=50):
        pass


async def test_shadow_traffic_copies_the_request_to_a_candidate(client, team):
    headers = await team()
    await db.pool().execute(
        """UPDATE teams SET shadow_model = 'mock-large', shadow_rate = 1
           WHERE id = (SELECT team_id FROM api_keys ORDER BY created_at DESC LIMIT 1)""")
    reply = await client.post(URL, json=ask("compare the candidate on this"), headers=headers)
    assert reply.headers["x-tomato-model"] == "mock-small"          # the caller is served by the live model
    await _drain_traces()
    shadow = await db.pool().fetchrow("SELECT * FROM traces WHERE shadow_of = $1", reply.json()["id"])
    assert shadow["model"] == "mock-large" and shadow["status"] == 200 and "mock-b" in shadow["response"]


async def test_ab_split_is_recorded_per_arm(client, team):
    headers = await team()
    await db.pool().execute(
        """UPDATE teams SET ab_model_a = 'mock-small', ab_model_b = 'mock-large', ab_percent_b = 50
           WHERE id = (SELECT team_id FROM api_keys ORDER BY created_at DESC LIMIT 1)""")
    seen = {}
    for i in range(24):
        reply = await client.post(URL, json=ask(f"ab request {i}"), headers={**headers, "X-Tomato-Session": f"s{i}"})
        seen.setdefault(reply.headers["x-tomato-variant"], set()).add(reply.headers["x-tomato-model"])
    assert seen == {"A": {"mock-small"}, "B": {"mock-large"}}


async def test_feedback_is_stored_per_request_and_can_be_changed(client, team):
    headers = await team()
    done = (await client.post(URL, json=ask("rate this answer"), headers=headers)).json()
    assert (await client.post("/v1/feedback", json={"id": done["id"], "score": 1}, headers=headers)).json() == {"id": done["id"], "score": 1}
    await client.post("/v1/feedback", json={"id": done["id"], "score": "down", "comment": "wrong"}, headers=headers)
    row = await db.pool().fetchrow("SELECT score, comment FROM feedback WHERE trace_id = $1", done["id"])
    assert (row["score"], row["comment"]) == (-1, "wrong")
    assert (await client.post("/v1/feedback", json={"id": done["id"]}, headers=headers)).status_code == 400
    assert (await client.post("/v1/feedback", json={"id": done["id"], "score": 1})).status_code == 401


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
