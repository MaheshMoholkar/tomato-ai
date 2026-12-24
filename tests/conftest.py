"""Test setup. Tests run against the real Postgres and Valkey from
docker-compose, in a separate database and key prefix so they never touch
development data."""
import os

# Must happen before anything imports tomato.config.
DEV_DB = os.environ.get("DATABASE_URL", "postgresql://tomato:tomato@localhost:5433/tomato")
os.environ["DATABASE_URL"] = DEV_DB.rsplit("/", 1)[0] + "/tomato_test"
os.environ["REDIS_KEY_PREFIX"] = "tomatotest:"

import asyncpg
import httpx
import pytest_asyncio

from tomato.gateway.app import app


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
