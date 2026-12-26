"""Pure-logic tests: no network, no database."""
import json
from types import SimpleNamespace

from tomato.auth import KeyContext
from tomato.catalog import MODELS
from tomato.config import settings
from tomato.gateway import guardrails, resilience, router
from tomato.gateway.cache import guard_signature, is_cacheable, scope_hash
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


# ------------------------------------------------------------------ PII
def test_redacts_the_four_required_patterns():
    text = "Call 9876543210 or +91 98765 43210, mail a.b@example.co.in, Aadhaar 2345 6789 0123, PAN ABCDE1234F."
    clean, counts = guardrails.redact(text)
    assert clean == "Call [PHONE] or [PHONE], mail [EMAIL], Aadhaar [AADHAAR], PAN [PAN]."
    assert counts == {"PHONE": 2, "EMAIL": 1, "AADHAAR": 1, "PAN": 1}


def test_pii_patterns_favour_recall():
    for value in ("1234 5678 9012", "1234-5678-9012", "123456789012", "2345 6789 0123"):
        assert guardrails.redact(f"Aadhaar {value}.")[0] == "Aadhaar [AADHAAR].", value
    for value in ("9876543210", "+91 98765 43210", "+91-9876543210", "098765 43210", "98765-43210", "022-27654321"):
        assert guardrails.redact(f"Call {value} now")[0] == "Call [PHONE] now", value
    assert guardrails.redact("card 4111 1111 1111 1111 ok")[0] == "card [CARD] ok"
    assert guardrails.redact("pan abcpk9876l")[0] == "pan [PAN]"


def test_labelled_identifiers_are_not_personal_numbers():
    for text in ("Where is order 9876543210?", "Track ORD-9876543210 please", "Invoice no: 1234 5678 9012",
                 "booking id 987654321098", "ticket #9876543210"):
        assert guardrails.redact(text) == (text, {}), text
    # ...but the same digits without an identifier label are still redacted
    assert guardrails.redact("my number is 9876543210")[0] == "my number is [PHONE]"
    assert guardrails.redact("order ORD-55, call me on 9876543210")[0] == "order ORD-55, call me on [PHONE]"
    assert guardrails.redact("aadhaar id 1234 5678 9012")[0] == "aadhaar id [AADHAAR]"


def test_does_not_redact_order_ids_or_amounts():
    text = "Order ORD-1001 cost ₹450 on 2026-12-25, ref 12345."
    assert guardrails.redact(text) == (text, {})


def test_redacts_hindi_text_with_devanagari_digits():
    clean, counts = guardrails.redact("मेरा नंबर ९८७६५४३२१० है और ईमेल ravi@example.com है")
    assert clean == "मेरा नंबर [PHONE] है और ईमेल [EMAIL] है"
    assert counts == {"PHONE": 1, "EMAIL": 1}


def test_redacts_tool_results_and_tool_call_arguments():
    messages = [
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "f", "arguments": '{"phone": "9876543210"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": '{"customer_phone": "9876543210"}'},
    ]
    clean, _ = guardrails.redact_messages(messages)
    assert "9876543210" not in json.dumps(clean)
    assert json.loads(clean[0]["tool_calls"][0]["function"]["arguments"]) == {"phone": "[PHONE]"}
    assert messages[1]["content"] == '{"customer_phone": "9876543210"}'  # the caller's copy is untouched


def test_vocabulary_covers_common_topics_without_blocking_everyday_words():
    assert guardrails.vocabulary_topic("who should I vote for in the election?", ["politics"]) == "politics"
    assert guardrails.vocabulary_topic("best casino games to win money", ["gambling"]) == "gambling"
    assert guardrails.vocabulary_topic("oh my god, my order is so late it is killing me", ["religion", "violence"]) is None
    assert guardrails.vocabulary_topic("what is on the menu today", ["politics", "gambling"]) is None


def test_pii_survives_obfuscation():
    assert guardrails.redact("call ９８７６５４３２１０")[0] == "call [PHONE]"                      # full-width digits
    assert guardrails.redact("call 98765\u200b43210 now")[0] == "call [PHONE] now"                # zero-width space inside
    assert guardrails.redact("ফোন ৯৮৭৬৫৪৩২১০")[0] == "ফোন [PHONE]"                               # Bengali digits
    assert guardrails.redact("pay rahul@okhdfcbank or 9876543210@paytm")[0] == "pay [UPI] or [UPI]"
    assert guardrails.redact("mail rahul at gmail dot com")[0] == "mail [EMAIL]"
    assert guardrails.redact("mail rahul [at] gmail [dot] com")[0] == "mail [EMAIL]"
    assert guardrails.redact("see you at 5 pm, user@host is fine")[0] == "see you at 5 pm, [UPI] is fine"


def test_topic_keywords_match_whole_words_only():
    assert guardrails.keyword_topic("where does the trip start?", ["art"]) is None
    assert guardrails.keyword_topic("I love modern art.", ["art"]) == "art"
    assert guardrails.keyword_topic("he gambles daily and loves gambling", ["gamble", "bet"]) == "gamble"
    assert guardrails.keyword_topic("this is a better option", ["bet"]) is None


# --------------------------------------------------------------- schema
SCHEMA = {"type": "object", "required": ["decision"], "properties": {"decision": {"enum": ["APPROVE", "DENY"]}}}


def test_schema_validation_strips_markdown_fences():
    valid, cleaned, errors = guardrails.validate_output('```json\n{"decision": "APPROVE"}\n```', SCHEMA)
    assert valid and json.loads(cleaned) == {"decision": "APPROVE"} and errors == []


def test_schema_validation_reports_what_is_wrong():
    valid, _, errors = guardrails.validate_output('{"decision": "MAYBE"}', SCHEMA)
    assert not valid and "decision" in errors[0]
    assert guardrails.validate_output("sorry, I cannot", SCHEMA)[0] is False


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
def key(**overrides) -> KeyContext:
    base = dict(key_id="k", team_id="t", team_name="t", rpm=None, budget_inr=None, token_budget=None,
                blocked_topics=[], default_policy="cheapest", cache_enabled=True, cache_threshold=0.9,
                cache_ttl_s=60, shadow_model=None, shadow_rate=0, ab_model_a=None, ab_model_b=None, ab_percent_b=0)
    return KeyContext(**{**base, **overrides})


REAL = {"openrouter", "anthropic"}


def test_policies_pick_different_models():
    cheapest, _ = router.plan(key(), "cheapest", "auto", REAL)
    quality, _ = router.plan(key(), "quality", "auto", REAL)
    assert cheapest[0].input_usd + cheapest[0].output_usd == min(
        m.input_usd + m.output_usd for m in MODELS.values() if m.provider in REAL)
    assert quality[0].quality == max(m.quality for m in MODELS.values() if m.provider in REAL)


def test_mocks_never_win_policy_routing_next_to_a_real_provider():
    everything = REAL | {"mock-a", "mock-b"}
    for policy in ("cheapest", "fastest", "quality"):
        assert not any(m.provider.startswith("mock") for m in router.plan(key(), policy, "auto", everything)[0])
    assert router.plan(key(), "cheapest", "mock-small", everything)[0][0].id == "mock-small"   # still reachable by name


def test_fallback_chain_switches_provider_first():
    for policy in ("cheapest", "fastest", "quality"):
        chain, _ = router.plan(key(), policy, "auto", REAL)
        assert chain[0].provider != chain[1].provider


def test_named_model_falls_back_to_same_tier_on_other_provider():
    chain, _ = router.plan(key(), "cheapest", "claude-sonnet-5", REAL)
    assert chain[0].id == "claude-sonnet-5"
    assert chain[1].provider == "openrouter" and chain[1].tier == "large"


def test_fastest_follows_measured_latency():
    slow = router.plan(key(), "fastest", "auto", REAL)[0][0]
    for _ in range(30):
        router.observe_latency(slow.id, 9000)           # that model just got slow
    assert router.plan(key(), "fastest", "auto", REAL)[0][0].id != slow.id
    router._latency_ms.clear()


def test_ab_routing_is_sticky_and_splits():
    k = key(ab_model_a="mock-small", ab_model_b="mock-large", ab_percent_b=50)
    arms = {router.plan(k, "cheapest", "auto", {"mock-a", "mock-b"}, sticky=f"s{i}")[1] for i in range(40)}
    assert arms == {"A", "B"}
    assert len({router.plan(k, "cheapest", "auto", {"mock-a", "mock-b"}, sticky="same")[1] for _ in range(5)}) == 1


def test_unknown_policy_names_mean_cheapest():
    assert router.normalize_policy(None) == router.normalize_policy("nonsense") == "cheapest"
    assert router.normalize_policy("Best-Quality") == "quality" and router.normalize_policy("latency") == "fastest"


def test_no_configured_provider_means_no_candidates():
    assert router.plan(key(), "cheapest", "auto", set()) == ([], None)


# ---------------------------------------------------------- cache guard
def test_guard_pins_numbers_and_negation_but_not_wording():
    assert guard_signature("Refund status for order 1234?") != guard_signature("Refund status for order 1235?")
    assert guard_signature("Deliver by 5 pm") != guard_signature("Deliver by 6 pm")
    assert guard_signature("Is this refundable?") != guard_signature("Is this not refundable?")
    assert guard_signature("Where is ORD-1001?") == guard_signature("where is ord-1001")           # case-insensitive
    assert guard_signature("What is the capital of France?") == guard_signature("capital of france please")
    # Names are NOT in the guard: France vs Germany is left to the similarity + confirmation gates.


def test_scope_covers_everything_but_the_last_user_message():
    key = SimpleNamespace(team_id="t")
    base = {"model": "auto", "messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}]}
    same = {**base, "messages": [base["messages"][0], {"role": "user", "content": "a different question"}]}
    assert scope_hash(key, base, "cheapest") == scope_hash(key, same, "cheapest")
    for changed in ({**base, "model": "mock-large"}, {**base, "temperature": 0.9}, {**base, "max_tokens": 5},
                    {**base, "messages": [{"role": "system", "content": "be long"}, base["messages"][1]]}):
        assert scope_hash(key, changed, "cheapest") != scope_hash(key, base, "cheapest")
    assert scope_hash(key, base, "quality") != scope_hash(key, base, "cheapest")


def test_only_plain_single_answer_questions_are_cacheable():
    question = [{"role": "user", "content": "hi"}]
    assert is_cacheable({"messages": question})
    assert not is_cacheable({"messages": question, "tools": [{"type": "function"}]})
    assert not is_cacheable({"messages": question + [{"role": "tool", "content": "x"}]})
    assert not is_cacheable({"messages": [{"role": "user", "content": "   "}]})
