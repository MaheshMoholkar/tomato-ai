"""The provider registry: which upstream providers this process can use."""
from tomato.config import settings
from tomato.gateway.providers.anthropic_provider import AnthropicProvider
from tomato.gateway.providers.base import Provider, ProviderError
from tomato.gateway.providers.mock import MockProvider
from tomato.gateway.providers.openai_provider import OpenAIProvider

__all__ = ["PROVIDERS", "ProviderError", "load_providers"]

PROVIDERS: dict[str, Provider] = {}


def load_providers() -> dict[str, Provider]:
    """A provider is enabled when its API key is configured."""
    PROVIDERS.clear()
    if settings.openai_api_key:
        PROVIDERS["openai"] = OpenAIProvider(settings.openai_api_key, settings.openai_base_url)
    if settings.anthropic_api_key:
        PROVIDERS["anthropic"] = AnthropicProvider(settings.anthropic_api_key, settings.anthropic_base_url)
    if settings.openrouter_api_key:
        PROVIDERS["openrouter"] = OpenAIProvider(
            settings.openrouter_api_key, settings.openrouter_base_url,
            name="openrouter", embedding_model=settings.openrouter_embedding_model,
        )
    if settings.enable_mock_provider:
        PROVIDERS["mock-a"] = MockProvider("mock-a")
        PROVIDERS["mock-b"] = MockProvider("mock-b")
    return PROVIDERS
