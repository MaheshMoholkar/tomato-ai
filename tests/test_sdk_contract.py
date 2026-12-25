"""Contract tests through the official OpenAI Python SDK.

The other test files speak raw HTTP. These prove the claim that matters to the
40 teams: an app that uses the stock SDK works by changing only its base URL,
including the SDK's own typed errors.
"""
import json

import httpx2  # the OpenAI SDK is built on httpx2, so its transport must come from there
import openai
import pytest
import pytest_asyncio

from tomato.gateway.app import app

TOOLS = [{"type": "function", "function": {"name": "get_order", "parameters": {
    "type": "object", "properties": {"order_id": {"type": "string"}}}}}]


def sdk_client(key: str) -> openai.AsyncOpenAI:
    return openai.AsyncOpenAI(
        api_key=key, base_url="http://gateway/v1", max_retries=0,
        http_client=openai.DefaultAsyncHttpxClient(transport=httpx2.ASGITransport(app=app)))


@pytest_asyncio.fixture
async def sdk(client, team):
    async def make(**options):
        return sdk_client((await team(**options))["Authorization"].removeprefix("Bearer "))
    return make


async def test_sdk_completion_and_usage(sdk):
    client = await sdk()
    done = await client.chat.completions.create(model="auto", messages=[
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": [{"type": "text", "text": "hello from the sdk"}]}], temperature=0.1, user="u1")
    assert done.object == "chat.completion" and done.choices[0].finish_reason == "stop"
    assert "hello from the sdk" in done.choices[0].message.content
    assert done.usage.total_tokens == done.usage.prompt_tokens + done.usage.completion_tokens > 0


async def test_sdk_streaming_with_and_without_usage(sdk):
    client = await sdk()
    plain = await client.chat.completions.create(model="auto", stream=True, messages=[{"role": "user", "content": "stream one"}])
    chunks = [chunk async for chunk in plain]
    assert all(chunk.choices for chunk in chunks) and chunks[-1].choices[0].finish_reason == "stop"
    assert "stream one" in "".join(c.choices[0].delta.content or "" for c in chunks)

    with_usage = await client.chat.completions.create(
        model="auto", stream=True, stream_options={"include_usage": True}, messages=[{"role": "user", "content": "stream two"}])
    chunks = [chunk async for chunk in with_usage]
    assert chunks[-1].choices == [] and chunks[-1].usage.total_tokens > 0


async def test_sdk_tool_calls_plain_and_streamed(sdk):
    client = await sdk()
    done = await client.chat.completions.create(model="auto", tools=TOOLS, tool_choice="auto",
                                                messages=[{"role": "user", "content": "where is ORD-1001"}])
    call = done.choices[0].message.tool_calls[0]
    assert done.choices[0].finish_reason == "tool_calls" and json.loads(call.function.arguments) == {"order_id": "ORD-1001"}

    stream = await client.chat.completions.create(model="auto", tools=TOOLS, stream=True,
                                                  messages=[{"role": "user", "content": "where is ORD-1002"}])
    arguments = ""
    async for chunk in stream:
        for choice in chunk.choices:
            for piece in choice.delta.tool_calls or []:
                arguments += piece.function.arguments or ""
    assert json.loads(arguments) == {"order_id": "ORD-1002"}


async def test_sdk_raises_its_own_typed_errors(sdk):
    with pytest.raises(openai.AuthenticationError) as caught:
        await sdk_client("tk_wrong").chat.completions.create(model="auto", messages=[{"role": "user", "content": "x"}])
    assert caught.value.code == "invalid_api_key"

    client = await sdk()
    with pytest.raises(openai.BadRequestError) as caught:
        await client.chat.completions.create(model="auto", messages=[])
    assert caught.value.code == "invalid_messages"


async def test_sdk_raises_a_typed_rate_limit_error(sdk):
    limited = await sdk(rpm=1)
    await limited.chat.completions.create(model="auto", messages=[{"role": "user", "content": "first"}])
    with pytest.raises(openai.RateLimitError) as caught:
        await limited.chat.completions.create(model="auto", messages=[{"role": "user", "content": "second"}])
    assert caught.value.code == "rate_limit_exceeded"


async def test_sdk_retries_a_rate_limit_but_not_a_spent_budget(sdk, team):
    """With retries on, the SDK must give up at once on a spent budget (we send
    X-Should-Retry: false). Otherwise every app would hammer a 429 it cannot fix."""
    key = (await team(budget_inr=0))["Authorization"].removeprefix("Bearer ")
    seen = []

    async def count(request):
        seen.append(request.url.path)

    client = openai.AsyncOpenAI(
        api_key=key, base_url="http://gateway/v1", max_retries=3,
        http_client=openai.DefaultAsyncHttpxClient(transport=httpx2.ASGITransport(app=app), event_hooks={"request": [count]}))
    with pytest.raises(openai.RateLimitError):
        await client.chat.completions.create(model="auto", messages=[{"role": "user", "content": "x"}])
    assert len(seen) == 1


async def test_sdk_raises_a_typed_error_for_a_blocked_topic(sdk):
    blocked = await sdk(blocked_topics=["gambling"])
    with pytest.raises(openai.BadRequestError) as caught:
        await blocked.chat.completions.create(model="auto", messages=[{"role": "user", "content": "gambling tips"}])
    assert caught.value.code == "blocked_topic"


async def test_sdk_lists_models(sdk):
    client = await sdk()
    assert "auto" in [model.id async for model in client.models.list()]
