"""A deterministic fake provider for tests and the load test.

It is NOT one of the two real providers the brief asks for. It exists so that
fallback, the circuit breaker, budgets and streaming can be tested offline,
for free, with exactly known latency. It only loads when ENABLE_MOCK_PROVIDER=1.

Directives inside the last user message steer it:
    [mock:fail=503]   raise that HTTP status
    [mock:badjson]    answer with invalid JSON (until asked to repair it)
    [mock:sleep=250]  wait that many milliseconds before answering
    [mock:blank-a]    provider mock-a answers with an empty string
    [mock:die-a]      provider mock-a's stream fails right after its opening event
"""
import asyncio
import json
import re
import time
from typing import AsyncIterator

from tomato.catalog import ModelInfo
from tomato.config import settings
from tomato.gateway.providers.base import ProviderError


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") for p in content or [] if p.get("type") == "text")


def _count(text: str) -> int:
    return max(1, len(text.split()))


class MockProvider:
    def __init__(self, name: str):
        self.name = name
        self.calls = 0          # tests read this to see whether the provider was hit
        self.fail_status = 0    # tests set this to make every call fail

    async def _plan(self, body: dict) -> dict:
        """Decide the answer: either text or one tool call."""
        self.calls += 1
        messages = body.get("messages", [])
        user_text = next((_text(m.get("content")) for m in reversed(messages) if m.get("role") == "user"), "")
        all_text = " ".join(_text(m.get("content")) for m in messages)

        sleep = re.search(r"\[mock:sleep=(\d+)\]", user_text)
        await asyncio.sleep(int(sleep.group(1)) / 1000 if sleep else settings.mock_latency_ms / 1000)

        fail = re.search(r"\[mock:fail=(\d+)\]", user_text)
        if self.fail_status or fail:
            raise ProviderError(self.fail_status or int(fail.group(1)), "mock failure", self.name)

        last = messages[-1] if messages else {}
        if body.get("tools") and last.get("role") != "tool" and body.get("tool_choice") != "none":
            # Call the first tool, filling an order id if one was mentioned.
            function = body["tools"][0]["function"]
            order = re.search(r"ORD-\d+", all_text)
            properties = (function.get("parameters") or {}).get("properties", {})
            arguments = {"order_id": order.group(0)} if order and "order_id" in properties else {}
            return {"tool": function["name"], "arguments": json.dumps(arguments)}
        if last.get("role") == "tool":
            return {"text": f"Based on the tool result: {_text(last.get('content'))[:200]}"}
        if "[mock:blank-a]" in user_text and self.name == "mock-a":
            return {"text": ""}
        if "[mock:badjson]" in all_text and "failed validation" not in all_text:
            return {"text": "this is not json"}
        if "JSON" in all_text and "schema" in all_text.lower():
            return {"text": '{"decision": "APPROVE", "amount": 100}'}
        return {"text": f"[{self.name}] You said: {user_text[:200]}"}

    def _usage(self, body: dict, output: str) -> dict:
        prompt = sum(_count(_text(m.get("content"))) for m in body.get("messages", []))
        completion = _count(output)
        return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}

    async def complete(self, model: ModelInfo, body: dict) -> dict:
        plan = await self._plan(body)
        if "tool" in plan:
            message = {"role": "assistant", "content": None, "tool_calls": [{
                "id": f"call_mock_{self.calls}", "type": "function",
                "function": {"name": plan["tool"], "arguments": plan["arguments"]},
            }]}
            finish, output = "tool_calls", plan["arguments"]
        else:
            message, finish, output = {"role": "assistant", "content": plan["text"]}, "stop", plan["text"]
        return {
            "id": "chatcmpl-mock", "object": "chat.completion", "created": int(time.time()),
            "model": model.id,
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": self._usage(body, output),
        }

    async def stream(self, model: ModelInfo, body: dict) -> AsyncIterator[dict]:
        plan = await self._plan(body)
        base = {"id": "chatcmpl-mock", "object": "chat.completion.chunk",
                "created": int(time.time()), "model": model.id}

        def chunk(delta: dict, finish: str | None = None) -> dict:
            return {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

        yield chunk({"role": "assistant", "content": ""})
        if self.name == "mock-a" and "[mock:die-a]" in json.dumps(body.get("messages")):
            raise ProviderError(503, "mock failure after the opening event", self.name)
        if "tool" in plan:
            yield chunk({"tool_calls": [{"index": 0, "id": f"call_mock_{self.calls}", "type": "function",
                                         "function": {"name": plan["tool"], "arguments": ""}}]})
            yield chunk({"tool_calls": [{"index": 0, "function": {"arguments": plan["arguments"]}}]})
            yield chunk({}, "tool_calls")
            output = plan["arguments"]
        else:
            for word in plan["text"].split(" "):
                yield chunk({"content": word + " "})
                if settings.mock_token_delay_ms:
                    await asyncio.sleep(settings.mock_token_delay_ms / 1000)
            yield chunk({}, "stop")
            output = plan["text"]
        yield {**base, "choices": [], "usage": self._usage(body, output)}

    async def embed(self, text: str) -> list[float]:
        raise ProviderError(501, "mock provider has no embeddings", self.name)
