"""Pure-logic tests: no network, no database."""
import json
from types import SimpleNamespace

from tomato.catalog import MODELS
from tomato.config import settings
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
