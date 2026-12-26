"""Redis (Valkey) access. Used for things that must be fast and shared between
gateway replicas: rate-limit windows, budget counters, the exact-match cache
and the trace queue."""
import redis.asyncio as redis

from tomato.config import settings

_client: redis.Redis | None = None

TRACE_STREAM = "traces"


def client() -> redis.Redis:
    global _client
    if _client is None:
        _client = redis.Redis.from_url(settings.redis_url, decode_responses=True)
    return _client


def k(name: str) -> str:
    """Every key gets the project prefix, so the platform can share a Redis with other apps."""
    return f"{settings.redis_key_prefix}{name}"


async def close_kv() -> None:
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None
