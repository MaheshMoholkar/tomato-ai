"""Prompt registry, as seen from the hot path.

A caller sends, instead of hard-coding its system prompt:

    "prompt": {"name": "refund-agent", "variables": {"max_refund_inr": 1000}}

The gateway looks up the LIVE version of that prompt, fills in the variables
and puts the result at the front of the conversation as the system message.
Promoting a new version is one UPDATE in Postgres, and every app picks it up
within a few seconds: no deploy, no restart.
"""
import re
import time

from tomato import db
from tomato.gateway.errors import GatewayError

CACHE_TTL_S = 5.0
_cache: dict[tuple[str, int | None], tuple[float, int, str]] = {}

VARIABLE = re.compile(r"\{\{\s*(\w+)\s*\}\}")


def render(template: str, variables: dict) -> str:
    missing = [name for name in VARIABLE.findall(template) if name not in variables]
    if missing:
        raise GatewayError(
            400, f"prompt is missing variables: {', '.join(sorted(set(missing)))}",
            "invalid_request_error", "prompt_variables_missing",
        )
    return VARIABLE.sub(lambda match: str(variables[match.group(1)]), template)


async def resolve(name: str, version: int | None = None) -> tuple[int, str]:
    """Return (version number, template). version=None means "whatever is live"."""
    now = time.monotonic()
    cached = _cache.get((name, version))
    if cached and cached[0] > now:
        return cached[1], cached[2]
    row = await db.pool().fetchrow(
        """SELECT v.version, v.template
           FROM prompts p JOIN prompt_versions v ON v.prompt_id = p.id
           WHERE p.name = $1 AND v.version = COALESCE($2::int, p.live_version)""",
        name, version,
    )
    if row is None:
        raise GatewayError(404, f"prompt '{name}' (version {version or 'live'}) not found",
                           "invalid_request_error", "prompt_not_found")
    _cache[(name, version)] = (now + CACHE_TTL_S, row["version"], row["template"])
    return row["version"], row["template"]


async def apply(body: dict) -> tuple[dict, str | None]:
    """Expand the `prompt` extension field. Returns (body, "name@version" or None)."""
    reference = body.get("prompt")
    if not reference:
        return body, None
    if not isinstance(reference, dict) or not reference.get("name"):
        raise GatewayError(400, "'prompt' must be an object with a 'name'", "invalid_request_error", "invalid_prompt")
    version, template = await resolve(reference["name"], reference.get("version"))
    system = render(template, reference.get("variables") or {})
    body = {k: v for k, v in body.items() if k != "prompt"}
    body["messages"] = [{"role": "system", "content": system}] + list(body.get("messages") or [])
    return body, f"{reference['name']}@{version}"


def forget_cache() -> None:
    _cache.clear()
