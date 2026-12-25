"""Anthropic adapter: translates OpenAI chat-completions <-> the Messages API.

The two APIs disagree on almost every shape, so this file is the best place to
see what "one API over many providers" really costs:

  OpenAI                                  Anthropic
  --------------------------------------  ------------------------------------------
  system prompt is a message              system prompt is a top-level field
  tool call = assistant.tool_calls[]      tool call = a "tool_use" content block
  tool result = a role:"tool" message     tool result = a "tool_result" block in a user message
  arguments is a JSON *string*            input is a JSON *object*
  finish_reason: stop/length/tool_calls   stop_reason: end_turn/max_tokens/tool_use
  usage.prompt_tokens/completion_tokens   usage.input_tokens/output_tokens
"""
import json
import time
from typing import AsyncIterator

import anthropic

from tomato.catalog import ModelInfo
from tomato.config import settings
from tomato.gateway.providers.base import ProviderError

FINISH_REASON = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "tool_use": "tool_calls",
    "refusal": "content_filter",
}


def _text_of(content) -> str:
    """OpenAI content is a string or a list of parts; return just the text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content if part.get("type") == "text")


def _content_blocks(content) -> list[dict]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    blocks = []
    for part in content or []:
        if part.get("type") == "text" and part.get("text"):
            blocks.append({"type": "text", "text": part["text"]})
        elif part.get("type") == "image_url":
            blocks.append({"type": "image", "source": {"type": "url", "url": part["image_url"]["url"]}})
    return blocks


def to_anthropic(model: ModelInfo, body: dict) -> dict:
    """OpenAI request body -> keyword arguments for messages.create()."""
    system_parts: list[str] = []
    messages: list[dict] = []

    def append(role: str, blocks: list[dict]) -> None:
        if not blocks:
            return
        # Anthropic wants user/assistant turns to alternate, so consecutive
        # messages of one role (e.g. several tool results) merge into one.
        if messages and messages[-1]["role"] == role:
            messages[-1]["content"].extend(blocks)
        else:
            messages.append({"role": role, "content": blocks})

    for message in body.get("messages", []):
        role = message.get("role")
        if role in ("system", "developer"):
            system_parts.append(_text_of(message.get("content")))
        elif role == "user":
            append("user", _content_blocks(message.get("content")))
        elif role == "assistant":
            blocks = _content_blocks(message.get("content"))
            for call in message.get("tool_calls") or []:
                try:
                    arguments = json.loads(call["function"].get("arguments") or "{}")
                except json.JSONDecodeError:
                    arguments = {}
                blocks.append(
                    {"type": "tool_use", "id": call["id"], "name": call["function"]["name"], "input": arguments}
                )
            append("assistant", blocks)
        elif role == "tool":
            append(
                "user",
                [{
                    "type": "tool_result",
                    "tool_use_id": message.get("tool_call_id"),
                    "content": _text_of(message.get("content")),
                }],
            )

    params: dict = {
        "model": model.id,
        "messages": messages,
        "max_tokens": body.get("max_completion_tokens") or body.get("max_tokens") or settings.default_max_tokens,
    }
    if system_parts:
        params["system"] = "\n\n".join(part for part in system_parts if part)
    if body.get("stop"):
        stop = body["stop"]
        params["stop_sequences"] = [stop] if isinstance(stop, str) else stop

    uses_tools_already = any(m.get("role") == "tool" or m.get("tool_calls") for m in body.get("messages", []))
    if body.get("tool_choice") == "none" and not uses_tools_already:
        # "Do not call a tool." Claude answers this best when it is not shown the
        # tools at all; shown tools it may not use, it tends to reply with nothing.
        # (Once the history contains tool calls, the definitions must stay.)
        pass
    elif body.get("tools"):
        params["tools"] = [
            {
                "name": tool["function"]["name"],
                "description": tool["function"].get("description", ""),
                "input_schema": tool["function"].get("parameters") or {"type": "object", "properties": {}},
            }
            for tool in body["tools"]
            if tool.get("type") == "function"
        ]
        choice = body.get("tool_choice")
        if choice == "none":
            params["tool_choice"] = {"type": "none"}
        elif choice == "required":
            params["tool_choice"] = {"type": "any"}
        elif isinstance(choice, dict) and choice.get("function"):
            params["tool_choice"] = {"type": "tool", "name": choice["function"]["name"]}
        elif choice == "auto" or body.get("parallel_tool_calls") is False:
            params["tool_choice"] = {"type": "auto"}
        if body.get("parallel_tool_calls") is False and params.get("tool_choice", {}).get("type") != "none":
            params["tool_choice"]["disable_parallel_tool_use"] = True

    # Sampling parameters (temperature, top_p) are deliberately not forwarded:
    # current Claude models reject them. Catalog params (e.g. thinking) go in last.
    params.update(model.params)
    return params


def _usage(input_tokens: int, output_tokens: int) -> dict:
    return {
        "prompt_tokens": input_tokens,
        "completion_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }


def _input_tokens(usage) -> int:
    # Cached prompt tokens are reported separately; the prompt size is the sum.
    return (
        (usage.input_tokens or 0)
        + (getattr(usage, "cache_creation_input_tokens", 0) or 0)
        + (getattr(usage, "cache_read_input_tokens", 0) or 0)
    )


def from_anthropic(message, model_id: str) -> dict:
    """Anthropic Message object -> OpenAI chat.completion dict."""
    text_parts, tool_calls = [], []
    for block in message.content:
        if block.type == "text":
            text_parts.append(block.text)
        elif block.type == "tool_use":
            tool_calls.append({
                "id": block.id,
                "type": "function",
                "function": {"name": block.name, "arguments": json.dumps(block.input)},
            })
    # content is null only when the reply is purely tool calls, as in OpenAI's API
    assistant: dict = {"role": "assistant", "content": "".join(text_parts) or (None if tool_calls else "")}
    if tool_calls:
        assistant["tool_calls"] = tool_calls
    return {
        "id": message.id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_id,
        "choices": [{
            "index": 0,
            "message": assistant,
            "finish_reason": FINISH_REASON.get(message.stop_reason, "stop"),
        }],
        "usage": _usage(_input_tokens(message.usage), message.usage.output_tokens or 0),
    }


def _wrap(error: Exception, name: str) -> ProviderError:
    if isinstance(error, anthropic.APITimeoutError):
        return ProviderError(0, "timeout", name)
    if isinstance(error, anthropic.APIConnectionError):
        return ProviderError(0, f"connection error: {error}", name)
    if isinstance(error, anthropic.APIStatusError):
        return ProviderError(error.status_code, str(error.message), name)
    return ProviderError(0, f"unexpected: {error!r}", name)


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, api_key: str, base_url: str):
        self.client = anthropic.AsyncAnthropic(
            api_key=api_key, base_url=base_url, max_retries=0, timeout=settings.provider_timeout_s
        )

    async def complete(self, model: ModelInfo, body: dict) -> dict:
        try:
            message = await self.client.messages.create(**to_anthropic(model, body))
        except Exception as error:
            raise _wrap(error, self.name) from error
        return from_anthropic(message, model.id)

    async def stream(self, model: ModelInfo, body: dict) -> AsyncIterator[dict]:
        """Re-shape Anthropic's event stream into OpenAI chunks as they arrive."""
        created = int(time.time())

        def chunk(delta: dict, finish_reason: str | None = None) -> dict:
            return {
                "id": "chatcmpl-anthropic",
                "object": "chat.completion.chunk",
                "created": created,
                "model": model.id,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
            }

        input_tokens = output_tokens = 0
        tool_index = -1  # OpenAI numbers tool calls 0,1,2…; Anthropic numbers all content blocks
        try:
            events = await self.client.messages.create(**to_anthropic(model, body), stream=True)
            async for event in events:
                if event.type == "message_start":
                    input_tokens = _input_tokens(event.message.usage)
                    yield chunk({"role": "assistant", "content": ""})
                elif event.type == "content_block_start" and event.content_block.type == "tool_use":
                    tool_index += 1
                    yield chunk({"tool_calls": [{
                        "index": tool_index,
                        "id": event.content_block.id,
                        "type": "function",
                        "function": {"name": event.content_block.name, "arguments": ""},
                    }]})
                elif event.type == "content_block_delta":
                    if event.delta.type == "text_delta":
                        yield chunk({"content": event.delta.text})
                    elif event.delta.type == "input_json_delta":
                        yield chunk({"tool_calls": [{
                            "index": tool_index,
                            "function": {"arguments": event.delta.partial_json},
                        }]})
                elif event.type == "message_delta":
                    output_tokens = event.usage.output_tokens or 0
                    yield chunk({}, FINISH_REASON.get(event.delta.stop_reason, "stop"))
        except ProviderError:
            raise
        except Exception as error:
            raise _wrap(error, self.name) from error
        # Final usage-only chunk, the same shape OpenAI sends with include_usage.
        yield {
            "id": "chatcmpl-anthropic", "object": "chat.completion.chunk", "created": created,
            "model": model.id, "choices": [], "usage": _usage(input_tokens, output_tokens),
        }
