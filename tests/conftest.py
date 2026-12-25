"""Test setup. Tests run against the real Postgres and Valkey from
docker-compose, with the two mock providers standing in for the real ones,
so the whole suite is free and deterministic. A separate database and key
prefix keep test data away from development data."""
import os

# Must happen before anything imports tomato.config.
os.environ.update({
    "ENABLE_MOCK_PROVIDER": "1", "ENABLE_EVAL_HOOKS": "1", "MOCK_LATENCY_MS": "1",
    "OPENAI_API_KEY": "", "ANTHROPIC_API_KEY": "", "OPENROUTER_API_KEY": "",      # never call real providers from tests
    "REDIS_KEY_PREFIX": "tomatotest:", "AUTH_CACHE_TTL_S": "0", "BACKOFF_BASE_S": "0.001", "TOPIC_JUDGE": "keyword",
    "CACHE_VERIFY_BELOW": "0",   # no real model in tests to confirm matches, so accept by threshold alone
})
DEV_DB = os.environ.get("DATABASE_URL", "postgresql://tomato:tomato@localhost:5433/tomato")
os.environ["DATABASE_URL"] = DEV_DB.rsplit("/", 1)[0] + "/tomato_test"

import asyncpg
import httpx
import pytest_asyncio

from tomato import auth
from tomato.gateway import breaker, prompts, router
from tomato.gateway.app import app
from tomato.gateway.providers import PROVIDERS


@pytest_asyncio.fixture(scope="session")
async def client():
    admin = await asyncpg.connect(DEV_DB)
    if not await admin.fetchval("SELECT 1 FROM pg_database WHERE datname = 'tomato_test'"):
        await admin.execute("CREATE DATABASE tomato_test")
    await admin.close()
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as http:
            yield http


@pytest_asyncio.fixture(autouse=True)
async def clean_state():
    breaker.reset_all()
    router._latency_ms.clear()
    auth.forget_cache()
    prompts.forget_cache()
    for provider in PROVIDERS.values():
        provider.fail_status = 0
    yield


@pytest_asyncio.fixture
async def team(client):
    """A fresh team per test, created through the same hook the graders use."""
    async def make(**options):
        reply = await client.post("/api/eval/team", json=options)
        assert reply.status_code == 200
        return {"Authorization": f"Bearer {reply.json()['api_key']}"}
    return make


def ask(text: str, **extra) -> dict:
    return {"model": "auto", "messages": [{"role": "user", "content": text}], **extra}
