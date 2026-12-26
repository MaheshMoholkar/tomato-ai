"""Bonus: an MCP server over the platform.

MCP (Model Context Protocol) is a standard way to hand tools to an AI
assistant. This server exposes the platform's own operational data as tools,
so someone can ask Claude "which team spent the most yesterday?" and the
assistant answers by calling `spend_by_team` instead of guessing.

Two ways to run it:
  * over HTTP, mounted in the control plane at /mcp (admin token required)
  * over stdio for a local assistant:  python -m tomato.mcp_server

Every tool is read-only: the assistant can look, not change.
"""
import asyncio
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import httpx
from mcp.server.mcpserver import MCPServer

from tomato import db
from tomato.config import settings

IST = ZoneInfo("Asia/Kolkata")  # "yesterday" means yesterday in India, where Tomato's teams are

server = MCPServer(
    "tomato-ai-platform",
    instructions="Read-only operational data for Tomato's LLM gateway: spend, usage, latency and errors per team.",
)


def _day(day: str) -> date:
    today = datetime.now(IST).date()
    if day in ("", "today"):
        return today
    if day == "yesterday":
        return today - timedelta(days=1)
    return date.fromisoformat(day)


def _plain(records) -> list[dict]:
    return [{k: (float(v) if hasattr(v, "is_finite") else v) for k, v in dict(r).items()} for r in records]


@server.tool()
async def spend_by_team(day: str = "yesterday") -> list[dict]:
    """Spend in rupees, request count and tokens for every team on one day,
    highest spender first. `day` is "today", "yesterday" or a date like 2026-12-24 (India time)."""
    await db.init_db()
    return _plain(await db.pool().fetch(
        """SELECT t.name AS team, count(*) AS requests,
                  round(sum(tr.cost_inr), 4) AS spend_inr,
                  sum(tr.prompt_tokens + tr.completion_tokens) AS tokens
           FROM traces tr JOIN teams t ON t.id = tr.team_id
           WHERE (tr.ts AT TIME ZONE 'Asia/Kolkata')::date = $1 AND tr.shadow_of IS NULL
           GROUP BY t.name ORDER BY sum(tr.cost_inr) DESC""", _day(day)))


@server.tool()
async def team_usage(team: str, hours: float = 24) -> dict:
    """Usage for one team over the last N hours: requests, spend, latency
    percentiles, error rate, cache hit rate and the models that served it."""
    await db.init_db()
    row = await db.pool().fetchrow(
        """SELECT count(*) AS requests, COALESCE(round(sum(tr.cost_inr), 4), 0) AS spend_inr,
                  round((percentile_cont(0.5) WITHIN GROUP (ORDER BY tr.latency_ms))::numeric, 1) AS p50_ms,
                  round((percentile_cont(0.95) WITHIN GROUP (ORDER BY tr.latency_ms))::numeric, 1) AS p95_ms,
                  count(*) FILTER (WHERE tr.status >= 500) AS errors,
                  count(*) FILTER (WHERE tr.status = 429) AS rate_limited_or_over_budget,
                  count(*) FILTER (WHERE tr.cache LIKE 'hit%') AS cache_hits,
                  count(*) FILTER (WHERE tr.fallback) AS fallbacks
           FROM traces tr JOIN teams t ON t.id = tr.team_id
           WHERE t.name = $1 AND tr.ts > now() - make_interval(secs => $2) AND tr.shadow_of IS NULL""",
        team, hours * 3600)
    models = await db.pool().fetch(
        """SELECT tr.model, count(*) AS requests FROM traces tr JOIN teams t ON t.id = tr.team_id
           WHERE t.name = $1 AND tr.ts > now() - make_interval(secs => $2) AND tr.model IS NOT NULL
           GROUP BY tr.model ORDER BY count(*) DESC""", team, hours * 3600)
    return {**_plain([row])[0], "models": _plain(models)}


@server.tool()
async def platform_health(hours: float = 1) -> dict:
    """Overall gateway health for the last N hours: traffic, p50/p95 latency,
    error rate, cache hit rate, fallbacks, and each provider's circuit-breaker state."""
    await db.init_db()
    row = await db.pool().fetchrow(
        """SELECT count(*) AS requests,
                  round((percentile_cont(0.5) WITHIN GROUP (ORDER BY latency_ms))::numeric, 1) AS p50_ms,
                  round((percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms))::numeric, 1) AS p95_ms,
                  count(*) FILTER (WHERE status >= 500) AS errors,
                  count(*) FILTER (WHERE cache LIKE 'hit%') AS cache_hits,
                  count(*) FILTER (WHERE fallback) AS fallbacks,
                  COALESCE(round(sum(cost_inr), 4), 0) AS spend_inr
           FROM traces WHERE ts > now() - make_interval(secs => $1) AND shadow_of IS NULL""", hours * 3600)
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            providers = (await client.get(f"{settings.gateway_url}/api/status")).json()["providers"]
    except Exception:
        providers = "gateway unreachable"
    return {**_plain([row])[0], "providers": providers}


@server.tool()
async def recent_errors(limit: int = 10) -> list[dict]:
    """The most recent failed requests (HTTP 5xx) with team, provider and error message."""
    await db.init_db()
    return _plain(await db.pool().fetch(
        """SELECT tr.ts::text AS time, t.name AS team, tr.provider, tr.model, tr.status, tr.error
           FROM traces tr LEFT JOIN teams t ON t.id = tr.team_id
           WHERE tr.status >= 500 ORDER BY tr.ts DESC LIMIT $1""", min(limit, 50)))


if __name__ == "__main__":
    server.run("stdio")
