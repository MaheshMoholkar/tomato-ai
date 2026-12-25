"""Pure-logic tests: no network, no database."""
import json
from types import SimpleNamespace

from tomato.catalog import MODELS
from tomato.config import settings
from tomato.gateway import resilience, router
from tomato.gateway.breaker import CLOSED, HALF_OPEN, OPEN, CircuitBreaker
from tomato.gateway.providers.anthropic_provider import from_anthropic, to_anthropic
from tomato.gateway.providers.base import ProviderError


# -------------------------------------------------------------- catalog
def test_cost_is_priced_per_million_tokens_in_rupees():
    model = MODELS["mock-small"]   # $0.10 in, $0.40 out per 1M tokens
    assert model.cost_inr(1_000_000, 0) == 0.1 * settings.usd_inr
    assert model.cost_inr(0, 500_000) == 0.2 * settings.usd_inr


# ------------------------------------------------------ provider errors
def test_provider_errors_are_classified():
    for status in (0, 401, 403, 404, 408, 429, 500, 503):
        assert ProviderError(status, "x").is_provider_fault, status
    for status in (400, 413, 422):
        assert not ProviderError(status, "x").is_provider_fault, status
    assert ProviderError(0, "timeout").is_timeout and not ProviderError(0, "connection error").is_timeout


# ---------------------------------------------------- anthropic adapter
def test_openai_request_becomes_anthropic_request():
    body = {
        "max_tokens": 50, "temperature": 0.2, "tool_choice": "required",
        "tools": [{"type": "function", "function": {"name": "get_order", "description": "d",
                                                     "parameters": {"type": "object", "properties": {}}}}],
        "messages": [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "where is ORD-1?"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "get_order", "arguments": '{"order_id":"ORD-1"}'}},
                {"id": "b", "type": "function", "function": {"name": "get_order", "arguments": '{"order_id":"ORD-2"}'}}]},
            {"role": "tool", "tool_call_id": "a", "content": "delivered"},
            {"role": "tool", "tool_call_id": "b", "content": "late"},
        ],
    }
    out = to_anthropic(MODELS["claude-haiku-5-5"], body)
    assert out["system"] == "be brief" and out["max_tokens"] == 50
    assert "temperature" not in out
    assert out["tool_choice"] == {"type": "any"}
    assert out["tools"][0]["input_schema"] == {"type": "object", "properties": {}}
    assert [m["role"] for m in out["messages"]] == ["user", "assistant", "user"]
    assert "tools" not in to_anthropic(MODELS["claude-haiku-5-5"], {
        "tool_choice": "none", "tools": body["tools"], "messages": [{"role": "user", "content": "hi"}]})
    assert out["messages"][1]["content"][0] == {"type": "tool_use", "id": "a", "name": "get_order", "input": {"order_id": "ORD-1"}}
    # two tool results merged into ONE user turn, as Anthropic requires
    assert [b["tool_use_id"] for b in out["messages"][2]["content"]] == ["a", "b"]


def test_anthropic_response_becomes_openai_response():
    message = SimpleNamespace(
        id="msg_1", stop_reason="tool_use",
        content=[SimpleNamespace(type="text", text="Let me check."),
                 SimpleNamespace(type="tool_use", id="toolu_1", name="get_order", input={"order_id": "ORD-1"})],
        usage=SimpleNamespace(input_tokens=10, output_tokens=5, cache_creation_input_tokens=0, cache_read_input_tokens=2),
    )
    out = from_anthropic(message, "claude-haiku-5-5")
    choice = out["choices"][0]
    assert choice["finish_reason"] == "tool_calls" and choice["message"]["content"] == "Let me check."
    assert json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"]) == {"order_id": "ORD-1"}
    assert out["usage"] == {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17}


# -------------------------------------------------------------- breaker
def test_breaker_opens_then_probes_then_closes():
    now = [0.0]
    b = CircuitBreaker("p", clock=lambda: now[0])
    for _ in range(settings.breaker_failure_threshold - 1):
        b.record_failure()
    assert b.state == CLOSED and b.allow()
    b.record_failure()
    assert b.state == OPEN and not b.allow()            # open: skipped

    now[0] += settings.breaker_cooldown_s + 1
    assert b.allow() and b.state == HALF_OPEN           # cooldown over: one probe allowed
    assert not b.allow()                                # ...and only one
    b.record_failure()
    assert b.state == OPEN and not b.allow()            # probe failed: open again

    now[0] += settings.breaker_cooldown_s + 1
    assert b.allow()
    b.record_success()
    assert b.state == CLOSED and b.allow()              # probe succeeded: closed


def test_breaker_forgets_old_failures():
    now = [0.0]
    b = CircuitBreaker("p", clock=lambda: now[0])
    for _ in range(settings.breaker_failure_threshold - 1):
        b.record_failure()
    now[0] += settings.breaker_window_s + 1             # those failures are now outside the window
    b.record_failure()
    assert b.state == CLOSED


def test_a_lost_probe_is_replaced_after_the_provider_timeout():
    now = [0.0]
    b = CircuitBreaker("p", clock=lambda: now[0])
    for _ in range(settings.breaker_failure_threshold):
        b.record_failure()
    now[0] += settings.breaker_cooldown_s + 1
    assert b.allow() and not b.allow()                  # the probe is out and never reports back
    now[0] += settings.provider_timeout_s + 1
    assert b.allow()                                    # so another one is allowed


# -------------------------------------------------------------- backoff
def test_backoff_is_jittered_and_grows():
    for retry in range(4):
        ceiling = settings.backoff_base_s * 2 ** retry
        assert all(0 <= resilience.backoff_seconds(retry) <= ceiling for _ in range(50))


def test_which_failures_are_retried_on_the_same_provider():
    assert ProviderError(500, "x").retry_same_provider and ProviderError(0, "connection error").retry_same_provider
    assert not ProviderError(429, "x").retry_same_provider      # told to slow down: move on
    assert not ProviderError(0, "timeout").retry_same_provider  # already waited the full timeout once


# --------------------------------------------------------------- router
REAL = {"openrouter", "anthropic"}


def test_policies_pick_different_models():
    cheapest = router.plan("cheapest", "auto", REAL)
    quality = router.plan("quality", "auto", REAL)
    assert cheapest[0].input_usd + cheapest[0].output_usd == min(
        m.input_usd + m.output_usd for m in MODELS.values() if m.provider in REAL)
    assert quality[0].quality == max(m.quality for m in MODELS.values() if m.provider in REAL)


def test_unknown_policy_names_mean_cheapest():
    assert router.normalize_policy(None) == router.normalize_policy("nonsense") == "cheapest"
    assert router.normalize_policy("Best-Quality") == "quality" and router.normalize_policy("latency") == "fastest"


def test_mocks_never_win_policy_routing_next_to_a_real_provider():
    everything = REAL | {"mock-a", "mock-b"}
    for policy in ("cheapest", "fastest", "quality"):
        assert not any(m.provider.startswith("mock") for m in router.plan(policy, "auto", everything))
    assert router.plan("cheapest", "mock-small", everything)[0].id == "mock-small"   # still reachable by name


def test_fallback_chain_switches_provider_first():
    for policy in ("cheapest", "fastest", "quality"):
        chain = router.plan(policy, "auto", REAL)
        assert chain[0].provider != chain[1].provider


def test_named_model_falls_back_to_same_tier_on_other_provider():
    chain = router.plan("cheapest", "claude-sonnet-5", REAL)
    assert chain[0].id == "claude-sonnet-5"
    assert chain[1].provider == "openrouter" and chain[1].tier == "large"


def test_fastest_follows_measured_latency():
    slow = router.plan("fastest", "auto", REAL)[0]
    for _ in range(30):
        router.observe_latency(slow.id, 9000)           # that model just got slow
    assert router.plan("fastest", "auto", REAL)[0].id != slow.id
    router._latency_ms.clear()


def test_no_configured_provider_means_no_candidates():
    assert router.plan("cheapest", "auto", set()) == []
