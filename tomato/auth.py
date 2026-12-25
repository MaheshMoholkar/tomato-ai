"""API keys and the per-request view of a team's configuration.

Keys look like `tk_<random>`. We store only a SHA-256 hash, so a database leak
does not leak usable keys. SHA-256 (not bcrypt) is right here: keys are long
random strings, so there is nothing to brute-force, and the lookup is on the
hot path where a slow hash would cost every request.
"""
import hashlib
import secrets
import time
from dataclasses import dataclass, field

from tomato import db
from tomato.config import settings


@dataclass
class KeyContext:
    """Everything the hot path needs to know about the caller. Loaded once,
    then cached in memory for a few seconds."""
    key_id: str
    team_id: str
    team_name: str
    rpm: int | None
    budget_inr: float | None
    token_budget: int | None
    blocked_topics: list[str]
    default_policy: str
    cache_enabled: bool
    cache_threshold: float
    cache_ttl_s: int
    shadow_model: str | None
    shadow_rate: float
    ab_model_a: str | None
    ab_model_b: str | None
    ab_percent_b: int
    routes: dict[str, str] = field(default_factory=dict)  # route name -> policy


def new_key() -> str:
    return "tk_" + secrets.token_urlsafe(32)


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


_cache: dict[str, tuple[float, KeyContext]] = {}


async def lookup(key: str) -> KeyContext | None:
    """Resolve an API key. Postgres is only touched on a cache miss, so the hot
    path normally needs zero database queries. The price: a revoked key or a
    changed budget takes up to AUTH_CACHE_TTL_S seconds to take effect."""
    digest = hash_key(key)
    cached = _cache.get(digest)
    now = time.monotonic()
    if cached and cached[0] > now:
        return cached[1]

    async with db.pool().acquire() as conn:
        row = await conn.fetchrow(
            """SELECT k.id AS key_id, k.rpm, t.*
               FROM api_keys k JOIN teams t ON t.id = k.team_id
               WHERE k.key_hash = $1 AND NOT k.revoked""",
            digest,
        )
        if row is None:
            _cache.pop(digest, None)
            return None
        routes = await conn.fetch("SELECT name, policy FROM routes WHERE team_id = $1", row["id"])

    context = KeyContext(
        key_id=str(row["key_id"]),
        team_id=str(row["id"]),
        team_name=row["name"],
        rpm=row["rpm"],
        budget_inr=float(row["budget_inr"]) if row["budget_inr"] is not None else None,
        token_budget=row["token_budget"],
        blocked_topics=list(row["blocked_topics"]),
        default_policy=row["default_policy"],
        cache_enabled=row["cache_enabled"],
        cache_threshold=row["cache_threshold"],
        cache_ttl_s=row["cache_ttl_s"],
        shadow_model=row["shadow_model"],
        shadow_rate=row["shadow_rate"],
        ab_model_a=row["ab_model_a"],
        ab_model_b=row["ab_model_b"],
        ab_percent_b=row["ab_percent_b"],
        routes={r["name"]: r["policy"] for r in routes},
    )
    _cache[digest] = (now + settings.auth_cache_ttl_s, context)
    return context


def forget_cache() -> None:
    _cache.clear()


async def create_team(
    name: str,
    *,
    rpm: int | None = None,
    budget_inr: float | None = None,
    token_budget: int | None = None,
    blocked_topics: list[str] | None = None,
    default_policy: str = "cheapest",
) -> dict:
    """Create a team with one API key. Returns the key in plain text: this is
    the only moment it exists outside the caller's hands."""
    key = new_key()
    async with db.pool().acquire() as conn, conn.transaction():
        team_id = await conn.fetchval(
            """INSERT INTO teams (name, budget_inr, token_budget, blocked_topics, default_policy)
               VALUES ($1, $2, $3, $4, $5) RETURNING id""",
            name, budget_inr, token_budget, blocked_topics or [], default_policy,
        )
        await conn.execute(
            "INSERT INTO api_keys (team_id, key_hash, key_prefix, rpm) VALUES ($1, $2, $3, $4)",
            team_id, hash_key(key), key[:10], rpm,
        )
    return {"team_id": str(team_id), "team": name, "api_key": key}


async def internal_key(team_name: str, policy: str = "cheapest") -> str:
    """Give an internal service (eval runner, refund agent) its own team and a
    fresh key at startup. Internal services go through the gateway like any
    other team, so they are traced, limited and billed the same way."""
    key = new_key()
    async with db.pool().acquire() as conn, conn.transaction():
        team_id = await conn.fetchval(
            """INSERT INTO teams (name, default_policy) VALUES ($1, $2)
               ON CONFLICT (name) DO UPDATE SET name = EXCLUDED.name RETURNING id""",
            team_name, policy,
        )
        await conn.execute("DELETE FROM api_keys WHERE team_id = $1 AND name = 'internal'", team_id)
        await conn.execute(
            "INSERT INTO api_keys (team_id, name, key_hash, key_prefix) VALUES ($1, 'internal', $2, $3)",
            team_id, hash_key(key), key[:10],
        )
    return key
