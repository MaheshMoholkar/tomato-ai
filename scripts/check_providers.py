"""Verify the model catalog against the real providers, using your keys.

    uv run python scripts/check_providers.py

For every model in config/models.json whose provider has a key in .env, this
makes three tiny calls directly through the adapter (no gateway): a normal
completion, a streamed one and a tool call. Run it once after adding keys, and
again whenever you edit the catalog. It costs a fraction of a rupee.
"""
import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ["ENABLE_MOCK_PROVIDER"] = "0"

from tomato.catalog import MODELS
from tomato.gateway.providers import load_providers
from tomato.gateway.providers.base import ProviderError

TOOLS = [{"type": "function", "function": {
    "name": "get_order", "description": "Look up an order by id.",
    "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}}}]


async def check(provider, model) -> list[str]:
    results = []

    async def step(name, action):
        try:
            results.append(f"{name}: ok ({await action()})")
        except ProviderError as error:
            results.append(f"{name}: FAILED {error.status} {error.message[:160]}")
        except Exception as error:
            results.append(f"{name}: FAILED {error!r}"[:200])

    async def complete():
        r = await provider.complete(model, {"messages": [{"role": "user", "content": "Reply with the single word OK."}], "max_tokens": 200})
        return f"{r['choices'][0]['message'].get('content')!r}, usage {r['usage']['prompt_tokens']}+{r['usage']['completion_tokens']}"

    async def stream():
        text, usage = "", None
        async for chunk in provider.stream(model, {"messages": [{"role": "user", "content": "Count from 1 to 5."}], "max_tokens": 200}):
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices") or []:
                text += (choice.get("delta") or {}).get("content") or ""
        return f"{text.strip()[:40]!r}, usage reported: {usage is not None}"

    async def tool():
        r = await provider.complete(model, {"messages": [{"role": "user", "content": "Where is my order ORD-1001? Use the tool."}], "tools": TOOLS, "max_tokens": 300})
        call = r["choices"][0]["message"]["tool_calls"][0]["function"]
        return f"{call['name']}({json.loads(call['arguments'])})"

    await step("complete", complete)
    await step("stream", stream)
    await step("tool call", tool)
    return results


async def main() -> None:
    providers = load_providers()
    if not providers:
        print("No provider keys found. Put OPENAI_API_KEY and ANTHROPIC_API_KEY in .env first.")
        return
    failed = False
    for model in MODELS.values():
        if model.provider not in providers:
            continue
        print(f"\n{model.provider} / {model.id}")
        for line in await check(providers[model.provider], model):
            failed = failed or "FAILED" in line
            print("  " + line)
    for name in ("openai", "openrouter"):
        if name not in providers:
            continue
        try:
            vector = await providers[name].embed("hello")
            print(f"\n{name} embeddings: ok ({len(vector)} dimensions)")
        except ProviderError as error:
            failed = True
            print(f"\n{name} embeddings: FAILED {error.status} {error.message[:160]}")
    print("\nSome checks FAILED: fix config/models.json or the key." if failed else "\nAll checks passed.")


if __name__ == "__main__":
    asyncio.run(main())
