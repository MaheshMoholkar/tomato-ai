"""Postgres access. One connection pool per process, plain SQL, no ORM."""
import json
from pathlib import Path

import asyncpg

from tomato.config import settings

_pool: asyncpg.Pool | None = None

# Any constant works; every service must use the same one.
_MIGRATION_LOCK = 4242


async def _init_connection(conn: asyncpg.Connection) -> None:
    # Make jsonb columns arrive as Python dicts/lists and accept them on the way in.
    for kind in ("json", "jsonb"):
        await conn.set_type_codec(kind, encoder=json.dumps, decoder=json.loads, schema="pg_catalog")


async def init_db(min_size: int = 1, max_size: int = 10) -> asyncpg.Pool:
    """Open the pool and apply the schema. Safe to call from every service."""
    global _pool
    if _pool is None:
        _pool = await asyncpg.create_pool(
            settings.database_url, min_size=min_size, max_size=max_size, init=_init_connection
        )
        await migrate()
    return _pool


async def migrate() -> None:
    schema = (Path(__file__).parent / "schema.sql").read_text()
    async with pool().acquire() as conn:
        # Several services start at once and all apply the schema. The advisory lock
        # makes them take turns instead of racing on CREATE statements.
        await conn.execute("SELECT pg_advisory_lock($1)", _MIGRATION_LOCK)
        try:
            await conn.execute(schema)
        finally:
            await conn.execute("SELECT pg_advisory_unlock($1)", _MIGRATION_LOCK)


def pool() -> asyncpg.Pool:
    if _pool is None:
        raise RuntimeError("init_db() has not been called")
    return _pool


async def close_db() -> None:
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None
