"""OpenAI adapter. The gateway already speaks OpenAI's format, so this is
mostly a pass-through with a parameter allow-list.

The same class serves any upstream that implements OpenAI's API. OpenRouter is
one: it is registered as its own provider ("openrouter") with its own key, base
URL and circuit breaker, because it is a separate company and a separate
failure domain from api.openai.com."""
from typing import AsyncIterator

import openai

from tomato.catalog import ModelInfo
from tomato.config import settings
from tomato.gateway.providers.base import ProviderError

# Only these client fields are forwarded upstream. An allow-list means a
# gateway-only field (like our "prompt" extension) can never leak to a provider.
PASS_THROUGH = (
    "messages", "tools", "tool_choice", "parallel_tool_calls", "response_format",
    "stop", "seed", "temperature", "top_p", "presence_penalty", "frequency_penalty", "user",
)


def _wrap(error: Exception, name: str) -> ProviderError:
    # Order matters: APITimeoutError is a subclass of APIConnectionError.
    if isinstance(error, openai.APITimeoutError):
        return ProviderError(0, "timeout", name)
    if isinstance(error, openai.APIConnectionError):
        return ProviderError(0, f"connection error: {error}", name)
    if isinstance(error, openai.APIStatusError):
        return ProviderError(error.status_code, str(error.message), name)
    return ProviderError(0, f"unexpected: {error!r}", name)


class OpenAIProvider:
    def __init__(self, api_key: str, base_url: str, name: str = "openai", embedding_model: str | None = None):
        self.name = name
        self.embedding_model = embedding_model or settings.embedding_model
        # max_retries=0: the SDK must not retry behind our back. Retries,
        # backoff and fallback are the gateway's decision (see resilience.py).
        self.client = openai.AsyncOpenAI(
            api_key=api_key, base_url=base_url, max_retries=0, timeout=settings.provider_timeout_s
        )

    def _params(self, model: ModelInfo, body: dict, stream: bool) -> dict:
        params = {key: body[key] for key in PASS_THROUGH if body.get(key) is not None}
        max_tokens = body.get("max_completion_tokens") or body.get("max_tokens")
        if max_tokens:
            params["max_completion_tokens"] = max_tokens  # the current name for max_tokens
        for key in model.drop:
            params.pop(key, None)
        params.update(model.params)
        params["model"] = model.id
        if stream:
            params["stream"] = True
            # Ask for token usage at the end of the stream: budgets need it.
            params["stream_options"] = {"include_usage": True}
        return params

    async def complete(self, model: ModelInfo, body: dict) -> dict:
        try:
            response = await self.client.chat.completions.create(**self._params(model, body, False))
        except Exception as error:
            raise _wrap(error, self.name) from error
        return response.model_dump(exclude_unset=True)

    async def stream(self, model: ModelInfo, body: dict) -> AsyncIterator[dict]:
        try:
            upstream = await self.client.chat.completions.create(**self._params(model, body, True))
            async for chunk in upstream:
                yield chunk.model_dump(exclude_unset=True)
        except ProviderError:
            raise
        except Exception as error:
            raise _wrap(error, self.name) from error

    async def embed(self, text: str) -> list[float]:
        try:
            result = await self.client.embeddings.create(model=self.embedding_model, input=text)
        except Exception as error:
            raise _wrap(error, self.name) from error
        return result.data[0].embedding
