"""The test hooks from the brief's "Required contract". The automated tests
call these exactly as written, so their paths and JSON shapes must not change.
They are only mounted when ENABLE_EVAL_HOOKS=1."""
import json
import secrets
import time

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from tomato import auth, kv
from tomato.config import settings
from tomato.gateway.errors import GatewayError
from tomato.gateway.providers import PROVIDERS

router = APIRouter()


async def _limit_creation(request: Request) -> None:
    """The hook has no authentication (the brief's tests call it bare), so cap
    how many teams one address can create per minute."""
    address = (request.headers.get("x-forwarded-for", "").split(",")[0].strip()
               or (request.client.host if request.client else "unknown"))
    counter = kv.k(f"hook:{address}:{int(time.time() // 60)}")
    try:
        created = await kv.client().incr(counter)
        await kv.client().expire(counter, 120)
    except Exception:
        return
    if created > settings.eval_hook_teams_per_minute:
        raise GatewayError(429, "Too many teams created from this address. Try again in a minute.",
                           "rate_limit_error", "rate_limit_exceeded", {"Retry-After": "60"})


def _option(options: dict, name: str, kind):
    """Read one optional number from the hook body, strictly: a wrong type is a
    400, not a silent guess. (bool is a subclass of int in Python, hence the check.)"""
    value = options.get(name)
    if value is None:
        return None
    if isinstance(value, str) and value.strip().replace(".", "", 1).isdigit():
        value = float(value)   # numbers sent as strings are accepted
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0 or value != value:
        raise GatewayError(400, f"'{name}' must be a non-negative number.", "invalid_request_error", "invalid_team_options")
    if kind is int and value != int(value):
        raise GatewayError(400, f"'{name}' must be a whole number.", "invalid_request_error", "invalid_team_options")
    return kind(value)


@router.post("/api/eval/team")
async def create_eval_team(request: Request):
    """Create a throwaway team with one key. The body is optional, and so is
    each of rpm, budget_inr and blocked_topics. Returns exactly {"api_key"}."""
    await _limit_creation(request)
    try:
        options = json.loads(await request.body() or b"{}")
    except Exception:
        raise GatewayError(400, "The body must be JSON, or empty.", "invalid_request_error", "invalid_json")
    if options is None:
        options = {}
    if not isinstance(options, dict):
        raise GatewayError(400, "The body must be a JSON object, or empty.", "invalid_request_error", "invalid_team_options")

    topics = options.get("blocked_topics") or []
    if isinstance(topics, str):
        topics = [t.strip() for t in topics.split(",")]
    if not isinstance(topics, list) or not all(isinstance(t, str) for t in topics):
        raise GatewayError(400, "'blocked_topics' must be a list of strings.", "invalid_request_error", "invalid_team_options")
    rpm, budget = _option(options, "rpm", int), _option(options, "budget_inr", float)
    if budget is None:
        budget = settings.eval_team_default_budget_inr   # budget_inr: 0 is kept as 0, which blocks everything

    team = await auth.create_team(
        f"eval-{secrets.token_hex(5)}", rpm=rpm, budget_inr=budget,
        blocked_topics=[t.strip() for t in topics if t.strip()],
    )
    # Exactly the documented shape, and never cached by anything in between: it carries a secret.
    return JSONResponse({"api_key": team["api_key"]}, headers={"Cache-Control": "no-store"})


@router.get("/api/eval/providers")
async def list_providers():
    """The names the chaos header accepts: X-Tomato-Chaos: fail-provider=<name>."""
    names = [name for name in PROVIDERS if not name.startswith("mock")] or list(PROVIDERS)
    return {"providers": names}   # the test doubles are never advertised next to real providers
