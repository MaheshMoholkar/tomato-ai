"""The provider contract.

Inside the gateway everything speaks ONE dialect: the OpenAI chat-completions
format. A provider adapter's whole job is to translate that dialect to its
upstream API and back, and to turn upstream failures into ProviderError.
"""
from typing import AsyncIterator, Protocol

from tomato.catalog import ModelInfo


class ProviderError(Exception):
    """An upstream call failed. `status` is the HTTP status, or 0 for timeouts
    and connection errors (there was no HTTP response at all)."""

    def __init__(self, status: int, message: str, provider: str = "", soft: bool = False):
        super().__init__(message)
        self.status = status
        self.message = message
        self.provider = provider
        # soft = the provider is healthy but this answer is unusable (e.g. it came
        # back empty). Worth trying another provider; not a reason to retry the
        # same one, and not evidence for the circuit breaker.
        self.soft = soft

    @property
    def is_provider_fault(self) -> bool:
        """True when the provider is unhealthy or refusing us: timeouts, 5xx,
        429 rate limits, and auth failures (a broken key is our outage, not the
        caller's). These count against the circuit breaker and allow fallback."""
        return self.status == 0 or self.status >= 500 or self.status in (401, 403, 404, 408, 429)

    @property
    def is_timeout(self) -> bool:
        return self.status == 0 and self.message == "timeout"

    @property
    def retry_same_provider(self) -> bool:
        """A quick transient fault (5xx, dropped connection) is worth one more
        try on the same provider. Two kinds of fault are not:
          * 429: the provider just told us it is overloaded, so move on;
          * timeout: we already waited the full timeout once. Waiting it a
            second time doubles the caller's delay before fallback even starts."""
        return not self.soft and ((self.status == 0 and not self.is_timeout) or self.status >= 500)

    @property
    def is_model_specific(self) -> bool:
        """404 = this model id is unknown to the provider. The provider itself
        is fine, so its other models are still worth trying."""
        return self.status == 404 or self.soft


class Provider(Protocol):
    name: str

    async def complete(self, model: ModelInfo, body: dict) -> dict:
        """Return a full OpenAI-format chat.completion dict, including `usage`."""
        ...

    def stream(self, model: ModelInfo, body: dict) -> AsyncIterator[dict]:
        """Yield OpenAI-format chat.completion.chunk dicts. The last chunk
        carries `usage` and an empty `choices` list."""
        ...


def estimate_tokens(text: str) -> int:
    """Rough fallback (about 4 characters per token) for the rare case where a
    provider does not report usage, e.g. a stream that died half way."""
    return max(1, len(text) // 4)
