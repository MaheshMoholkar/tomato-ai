"""Rate limits and budgets, enforced in Redis so every gateway replica sees
the same counters.

Two different questions, answered in ONE Redis round trip before the model is
called:

  * rate limit  "has this KEY made too many requests in the last 60 seconds?"
  * budget      "has this TEAM already spent its rupees / tokens this month,
                 counting requests that are still in flight?"

And one write after the model answers: add what the request really cost.

Why "in flight" matters. The true cost of a request is only known when it
finishes. If the check looked at finished spend alone, ten requests arriving
together at a nearly-empty budget would all pass. So an admitted request
places a HOLD: an estimate of its cost, kept until it finishes. The check is
`spent + holds >= budget`. A hold is released when the request ends, and
expires by itself after two minutes if the gateway dies mid-request.
"""
import time
import uuid

from tomato import kv
from tomato.auth import KeyContext
from tomato.gateway.errors import GatewayError

WINDOW_MS = 60_000
HOLD_TTL_MS = 120_000

# Runs atomically inside Redis: no other command can interleave, so two
# replicas can never both take the last rate-limit slot or the last rupee.
#
# KEYS  1 rate-limit sorted set   2 spend   3 tokens   4 holds sorted set
# ARGV  1 now_ms  2 window_ms  3 rpm (-1 = none)  4 request id
#       5 budget_inr (-1 = none)  6 token_budget (-1 = none)  7 hold amount  8 hold expiry ms
CHECK_LUA = """
local now, window, limit = tonumber(ARGV[1]), tonumber(ARGV[2]), tonumber(ARGV[3])

-- Rate limit: a sliding-window log. One sorted-set entry per request, scored by time.
redis.call('ZREMRANGEBYSCORE', KEYS[1], 0, now - window)
local count = redis.call('ZCARD', KEYS[1])
local allowed, retry_ms = 1, 0
if limit >= 0 and count >= limit then
  allowed = 0
elseif limit >= 0 then
  redis.call('ZADD', KEYS[1], now, ARGV[4])
  redis.call('PEXPIRE', KEYS[1], window)
  count = count + 1
end
-- When the oldest request in the window expires, one slot frees up.
local oldest = redis.call('ZRANGE', KEYS[1], 0, 0, 'WITHSCORES')
if oldest[2] then retry_ms = tonumber(oldest[2]) + window - now end

-- Budget: finished spend plus the holds of requests still running.
local spent = tonumber(redis.call('GET', KEYS[2]) or '0')
local tokens = tonumber(redis.call('GET', KEYS[3]) or '0')
redis.call('ZREMRANGEBYSCORE', KEYS[4], 0, now)          -- drop holds whose request never finished
local held = 0
for _, member in ipairs(redis.call('ZRANGE', KEYS[4], 0, -1)) do
  held = held + tonumber(string.match(member, '|(.+)$'))
end
local budget, token_budget = tonumber(ARGV[5]), tonumber(ARGV[6])
local over = 0
if budget >= 0 and spent + held >= budget then over = 1
elseif token_budget >= 0 and tokens >= token_budget then over = 2 end

if allowed == 1 and over == 0 and budget >= 0 then
  redis.call('ZADD', KEYS[4], tonumber(ARGV[8]), ARGV[4] .. '|' .. ARGV[7])
  redis.call('PEXPIRE', KEYS[4], tonumber(ARGV[8]) - now)
end
return {allowed, count, retry_ms, tostring(spent), tostring(tokens), over, tostring(held)}
"""
_check_script = None


def _month() -> str:
    return time.strftime("%Y%m", time.gmtime())


def spend_key(team_id: str) -> str:
    return kv.k(f"spend:{team_id}:{_month()}")


def tokens_key(team_id: str) -> str:
    return kv.k(f"tokens:{team_id}:{_month()}")


def holds_key(team_id: str) -> str:
    return kv.k(f"holds:{team_id}")


def stats_key(team_id: str) -> str:
    return kv.k(f"stats:{team_id}:{_month()}")


async def check(key: KeyContext, estimated_cost_inr: float = 0.0) -> tuple[dict, str | None]:
    """Raise a 429 GatewayError if the caller is over a limit. Otherwise return
    (rate-limit headers, hold id). The hold id must be given back to record()
    or release() when the request ends."""
    global _check_script
    if _check_script is None:
        _check_script = kv.client().register_script(CHECK_LUA)

    now_ms = int(time.time() * 1000)
    request_id = f"{now_ms}-{uuid.uuid4().hex[:10]}"
    hold = f"{request_id}|{estimated_cost_inr:.6f}"
    try:
        allowed, count, retry_ms, spent, tokens, over, held = await _check_script(
            keys=[kv.k(f"rl:{key.key_id}"), spend_key(key.team_id), tokens_key(key.team_id), holds_key(key.team_id)],
            args=[now_ms, WINDOW_MS, key.rpm if key.rpm is not None else -1, request_id,
                  key.budget_inr if key.budget_inr is not None else -1,
                  key.token_budget if key.token_budget is not None else -1,
                  f"{estimated_cost_inr:.6f}", now_ms + HOLD_TTL_MS],
        )
    except Exception:
        # Redis is down. Fail OPEN: serving un-metered for a while is better
        # than taking every team offline because the limiter broke.
        return {}, None

    spent, tokens, held = float(spent), int(float(tokens)), float(held)
    headers = {}
    if key.rpm is not None:
        headers = {  # the names OpenAI uses, which its SDKs and many dashboards already read
            "X-RateLimit-Limit-Requests": str(key.rpm),
            "X-RateLimit-Remaining-Requests": str(max(0, key.rpm - int(count))),
            "X-RateLimit-Reset-Requests": f"{max(0.0, float(retry_ms) / 1000):.0f}s",
        }
    # A spent budget will not recover in a few seconds: tell OpenAI SDKs not to auto-retry it.
    no_retry = {**headers, "X-Should-Retry": "false"}
    if not allowed:
        retry_s = max(1, int(float(retry_ms) / 1000) + 1)
        raise GatewayError(
            429,
            f"Rate limit reached for this API key: {key.rpm} requests per minute. Retry in {retry_s}s.",
            "rate_limit_error", "rate_limit_exceeded",
            {**headers, "Retry-After": str(retry_s)},
        )
    if over == 1 and spent < key.budget_inr:
        # Not spent yet: requests still running hold the rest. That clears in seconds, so say "retry".
        raise GatewayError(
            429,
            f"Team '{key.team_name}' is at its monthly budget of ₹{key.budget_inr:.4f}: spent ₹{spent:.4f} "
            f"plus ₹{held:.4f} held by requests in progress. Retry when they finish.",
            "insufficient_quota", "budget_exceeded", {**headers, "Retry-After": "2"},
        )
    if over == 1:
        raise GatewayError(
            429,
            f"Team '{key.team_name}' has used its monthly budget: spent ₹{spent:.4f} of ₹{key.budget_inr:.4f}.",
            "insufficient_quota", "budget_exceeded", no_retry,
        )
    if over == 2:
        raise GatewayError(
            429,
            f"Team '{key.team_name}' has used its monthly token budget: {tokens} of {key.token_budget} tokens.",
            "insufficient_quota", "token_budget_exceeded", no_retry,
        )
    return headers, (hold if key.budget_inr is not None else None)


async def record(key: KeyContext, tokens: int, cost_inr: float, hold: str | None = None) -> None:
    """Add a finished request's real usage to the team's monthly counters and
    drop its hold. Awaited before the response ends, so the very next request
    sees the true spend and no stale hold."""
    if tokens <= 0 and cost_inr <= 0 and hold is None:
        return
    try:
        pipe = kv.client().pipeline(transaction=False)
        if cost_inr > 0:
            pipe.incrbyfloat(spend_key(key.team_id), cost_inr)
            pipe.expire(spend_key(key.team_id), 40 * 86400)
        if tokens > 0:
            pipe.incrby(tokens_key(key.team_id), tokens)
            pipe.expire(tokens_key(key.team_id), 40 * 86400)
        if hold is not None:
            pipe.zrem(holds_key(key.team_id), hold)
        await pipe.execute()
    except Exception:
        pass  # the trace still carries the cost, so spend can be rebuilt from Postgres


async def release(key: KeyContext, hold: str | None) -> None:
    """Drop a hold without charging anything (the request was rejected or served from cache)."""
    await record(key, 0, 0.0, hold)


async def count(key: KeyContext, cache_kind: str) -> None:
    """Live per-team counters behind GET /v1/usage (requests and cache hit rate)."""
    try:
        pipe = kv.client().pipeline(transaction=False)
        pipe.hincrby(stats_key(key.team_id), "requests", 1)
        if cache_kind != "bypass":
            pipe.hincrby(stats_key(key.team_id), "cache_lookups", 1)
        if cache_kind.startswith("hit"):
            pipe.hincrby(stats_key(key.team_id), "cache_hits", 1)
        pipe.expire(stats_key(key.team_id), 40 * 86400)
        await pipe.execute()
    except Exception:
        pass


async def stats(team_id: str) -> dict:
    return {name: int(value) for name, value in (await kv.client().hgetall(stats_key(team_id))).items()}


async def usage(team_id: str) -> dict:
    spent, tokens = await kv.client().mget(spend_key(team_id), tokens_key(team_id))
    return {"spent_inr": float(spent or 0), "tokens": int(float(tokens or 0))}
