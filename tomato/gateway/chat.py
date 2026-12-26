"""POST /v1/chat/completions: the hot path, top to bottom.

Read `_handle()` first. It is the whole request pipeline in order:

    authenticate -> rate limit & budget -> prompt registry -> PII redaction
    -> blocked topics -> route -> cache lookup -> provider call (with fallback)
    -> schema check -> account usage -> respond -> [trace, cache write, shadow]

Everything in square brackets happens after the caller has its answer.
"""
import asyncio
import copy
import hashlib
import json
import random
import re
import time
import uuid
from dataclasses import dataclass, field

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from tomato import auth, db
from tomato.auth import KeyContext
from tomato.catalog import MODELS, ModelInfo
from tomato.config import settings
from tomato.gateway import cache, guardrails, limits, prompts, resilience, router as routing, tracing
from tomato.gateway.errors import GatewayError
from tomato.gateway.providers import PROVIDERS
from tomato.gateway.providers.base import ProviderError, estimate_tokens

router = APIRouter()

ZERO_USAGE = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
REPLAY_CHUNK_CHARS = 24


@dataclass
class Ctx:
    """Everything we learn about one request as it moves through the pipeline.
    At the end it becomes the trace."""
    trace_id: str
    started: float
    key: KeyContext | None = None
    route: str = "default"
    policy: str = ""
    requested_model: str = ""
    stream: bool = False
    session_id: str | None = None
    prompt_ref: str | None = None
    variant: str | None = None
    cache: str = "bypass"
    attempts: list = field(default_factory=list)
    provider: str | None = None
    model: str | None = None
    status: int = 200
    error: str | None = None
    usage: dict = field(default_factory=lambda: dict(ZERO_USAGE))
    cost_inr: float = 0.0
    extra_cost_inr: float = 0.0   # guardrail and embedding calls made on the caller's behalf, not yet billed
    similarity: float | None = None
    upstream_ms: float = 0.0      # time spent waiting on providers (chat, embeddings, topic judge)
    ttfb_ms: float | None = None
    overhead_ms: float | None = None
    pii: dict = field(default_factory=dict)
    request_log: dict | None = None
    response_text: str = ""
    limit_headers: dict = field(default_factory=dict)
    hold: str | None = None       # budget hold placed at admission; released when the request ends
    hold_deferred: bool = False   # True while a live stream is still running (it releases at its end)
    repaired: bool = False        # the JSON-schema repair retry was used
    emitted: bool = False

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.started) * 1000

    @property
    def fallback(self) -> bool:
        """True when a different PROVIDER than the first choice ended up being
        tried. A successful retry on the same provider is a retry, not a fallback."""
        return len({attempt.provider for attempt in self.attempts}) > 1


# ------------------------------------------------------------ helpers ------

def _chaos_providers(request: Request) -> set[str]:
    """Parse `X-Tomato-Chaos: fail-provider=<name>[,<name>]`. Only honoured when
    the eval hooks are switched on, so it cannot be used against production."""
    if not settings.enable_eval_hooks:
        return set()
    match = re.search(r"fail-provider\s*=\s*([\w.\-, ]+)", request.headers.get("x-tomato-chaos", ""), re.I)
    if not match:
        return set()
    return {name.strip().lower() for name in re.split(r"[,\s]+", match.group(1)) if name.strip()}


def _reject_constant(name: str):
    raise ValueError(f"{name} is not valid JSON")


async def _read_body(request: Request):
    """Parse the request strictly. Anything a provider's HTTP client could choke
    on is refused here with a 400, as the caller's mistake. If it travelled
    further it would fail inside the provider call, look like a provider fault,
    and count against the circuit breaker that every team shares."""
    raw = await request.body()
    if len(raw) > settings.max_body_bytes:
        raise GatewayError(413, f"Request body is larger than {settings.max_body_bytes} bytes.",
                           "invalid_request_error", "request_too_large")
    try:
        body = json.loads(raw, parse_constant=_reject_constant)   # NaN and Infinity are not JSON
        json.dumps(body, ensure_ascii=False).encode("utf-8")      # lone surrogates cannot be sent upstream
    except Exception:
        raise GatewayError(400, "Request body must be valid JSON (UTF-8, no NaN or Infinity).",
                           "invalid_request_error", "invalid_json")
    return body


ROLES = {"system", "developer", "user", "assistant", "tool", "function"}


def _validate(body) -> None:
    """Refuse a malformed request with a specific 400 before it costs anything:
    no rate-limit slot, no budget hold, no provider call. The message says what
    is wrong, in OpenAI's error shape, so the caller's SDK shows it."""
    def bad(message: str, code: str = "invalid_request"):
        raise GatewayError(400, message, "invalid_request_error", code)

    if not isinstance(body, dict):
        bad("The request body must be a JSON object.")
    messages = body.get("messages")
    if not (isinstance(messages, list) and messages) and not body.get("prompt"):
        bad("'messages' must be a non-empty array.", "invalid_messages")
    for index, message in enumerate(messages or []):
        if not isinstance(message, dict) or message.get("role") not in ROLES:
            bad(f"messages[{index}].role must be one of: {', '.join(sorted(ROLES))}.", "invalid_messages")
        content = message.get("content")
        if content is not None and not isinstance(content, (str, list)):
            bad(f"messages[{index}].content must be a string, an array of parts, or null.", "invalid_messages")
        if isinstance(content, list) and not all(isinstance(part, dict) for part in content):
            bad(f"messages[{index}].content parts must be objects.", "invalid_messages")
    for name in ("max_tokens", "max_completion_tokens"):
        value = body.get(name)
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
            bad(f"'{name}' must be a positive integer.")
    if body.get("stream") is not None and not isinstance(body["stream"], bool):
        bad("'stream' must be true or false.")
    if body.get("tools") is not None and not (isinstance(body["tools"], list) and all(
            isinstance(t, dict) and isinstance(t.get("function"), dict) and t["function"].get("name") for t in body["tools"])):
        bad("'tools' must be an array of {\"type\": \"function\", \"function\": {\"name\": ...}} objects.")
    if body.get("n") not in (None, 1):
        bad("Only n=1 is supported.", "unsupported_parameter")
    response_format = body.get("response_format")
    if response_format is not None and not (isinstance(response_format, dict) and isinstance(response_format.get("type"), str)):
        bad("'response_format' must be an object with a 'type'.")


async def _authenticate(request: Request) -> KeyContext:
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise GatewayError(401, "Missing API key. Send 'Authorization: Bearer <key>'.",
                           "invalid_request_error", "missing_api_key")
    key = await auth.lookup(token.strip())
    if key is None:
        raise GatewayError(401, "Incorrect API key provided.", "invalid_request_error", "invalid_api_key")
    return key


def _estimate_cost_inr(body: dict, planned: ModelInfo) -> float:
    """A guess at what this request will cost, used as its budget hold: prompt
    size at ~4 characters per token plus the output it may produce, priced at
    the model routing has planned. Pricing at the dearest model instead looked
    safer but refused honest traffic: 20 parallel small requests each held
    ₹0.44 against a ₹1 budget when their real cost was under a paisa."""
    prompt_tokens = estimate_tokens(json.dumps(body.get("messages") or ""))
    output_tokens = min(body.get("max_completion_tokens") or body.get("max_tokens") or 512, 1024)
    return planned.cost_inr(prompt_tokens, output_tokens)


def _truncate(value, limit: int = 4000):
    if isinstance(value, str) and len(value) > limit:
        return value[:limit] + f"…[{len(value) - limit} more chars]"
    return value


def _request_log(body: dict) -> dict:
    """What we keep of a request in its trace. Built from the REDACTED body."""
    messages = []
    for message in body.get("messages", []):
        entry = {"role": message.get("role"), "content": _truncate(guardrails.text_of(message.get("content")))}
        if message.get("tool_calls"):
            entry["tool_calls"] = [
                {"name": c["function"]["name"], "arguments": _truncate(c["function"].get("arguments"))}
                for c in message["tool_calls"]
            ]
        if message.get("tool_call_id"):
            entry["tool_call_id"] = message["tool_call_id"]
        messages.append(entry)
    return {
        "model": body.get("model"),
        "messages": messages,
        "tools": [t["function"]["name"] for t in body.get("tools") or [] if t.get("function")],
    }


def _headers(ctx: Ctx) -> dict:
    """Response headers that make the gateway's decisions visible to callers and tests."""
    headers = {
        "X-Tomato-Trace-Id": ctx.trace_id,
        "X-Tomato-Provider": ctx.provider or "none",
        "X-Tomato-Model": ctx.model or "none",
        "X-Tomato-Policy": ctx.policy,
        "X-Tomato-Cache": "hit" if ctx.cache.startswith("hit") else "miss" if ctx.cache == "miss" else "bypass",
        "X-Tomato-Cache-Kind": ctx.cache,   # hit-exact | hit-semantic | hit-verified | miss | bypass
        "X-Tomato-Fallback": "true" if ctx.fallback else "false",
        "X-Tomato-Attempts": ",".join(
            f"{a.provider}:{'skipped' if a.error.startswith('circuit open') else a.status}" for a in ctx.attempts
        ),
        "X-Tomato-Overhead-Ms": f"{ctx.overhead_ms or 0:.1f}",
        **ctx.limit_headers,
    }
    headers["X-Cache"] = headers["X-Tomato-Cache"].upper()   # the CDN convention (HIT / MISS), for tools that look for it
    headers["Server-Timing"] = f"upstream;dur={ctx.upstream_ms:.1f}, gateway;dur={ctx.overhead_ms or 0:.1f}"
    headers["X-Request-Id"] = ctx.trace_id
    headers["X-Tomato-Cost-Inr"] = f"{ctx.cost_inr:.6f}"
    headers["X-Tomato-PII-Redacted"] = ",".join(f"{label}={n}" for label, n in sorted(ctx.pii.items())) or "none"
    if ctx.prompt_ref:
        headers["X-Tomato-Prompt"] = ctx.prompt_ref   # name@version of the registry prompt that was applied
    if ctx.repaired:
        headers["X-Tomato-Schema-Repaired"] = "true"
    if ctx.variant:
        headers["X-Tomato-Variant"] = ctx.variant
    if ctx.similarity is not None:
        # Shown on misses too: the best similarity found, so a threshold can be tuned from real traffic.
        headers["X-Tomato-Cache-Similarity"] = f"{ctx.similarity:.4f}"
    return headers


def _metadata(ctx: Ctx) -> dict:
    """The same facts as the headers, inside the JSON body, for callers that
    cannot read response headers. OpenAI SDKs ignore fields they do not know."""
    return {
        "trace_id": ctx.trace_id, "provider": ctx.provider, "policy": ctx.policy, "route": ctx.route,
        "cache": ctx.cache, "fallback": ctx.fallback, "cost_inr": round(ctx.cost_inr, 6),
        "prompt": ctx.prompt_ref, "pii_redacted": ctx.pii, "schema_repaired": ctx.repaired,
    }


def _emit(ctx: Ctx) -> None:
    """Hand the finished trace to the async pipeline. Called once per request."""
    if ctx.emitted or ctx.key is None:
        return
    ctx.emitted = True
    if ctx.extra_cost_inr:
        # A cache hit or a rejected request never reached _account(): bill its helper calls here.
        ctx.cost_inr += ctx.extra_cost_inr
        tracing.run_in_background(limits.record(ctx.key, 0, ctx.extra_cost_inr))
        ctx.extra_cost_inr = 0.0
    tracing.run_in_background(limits.count(ctx.key, ctx.cache))
    latency = ctx.elapsed_ms()
    if ctx.overhead_ms is None:
        ctx.overhead_ms = max(0.0, latency - ctx.upstream_ms)
    tracing.emit({
        "id": ctx.trace_id,
        "ts": time.time(),
        "team_id": ctx.key.team_id,
        "key_id": ctx.key.key_id,
        "route": ctx.route,
        "policy": ctx.policy,
        "requested_model": ctx.requested_model,
        "provider": ctx.provider,
        "model": ctx.model,
        "status": ctx.status,
        "error": ctx.error,
        "stream": ctx.stream,
        "cache": ctx.cache,
        "fallback": ctx.fallback,
        "attempts": [a.as_dict() for a in ctx.attempts],
        "prompt_tokens": ctx.usage.get("prompt_tokens", 0),
        "completion_tokens": ctx.usage.get("completion_tokens", 0),
        "cost_inr": ctx.cost_inr,
        "latency_ms": latency,
        "ttfb_ms": ctx.ttfb_ms,
        "overhead_ms": ctx.overhead_ms,
        "session_id": ctx.session_id,
        "prompt_ref": ctx.prompt_ref,
        "variant": ctx.variant,
        "pii": ctx.pii,
        "request": ctx.request_log,
        "response": _truncate(guardrails.redact(ctx.response_text)[0], 8000),
    })


async def _call(ctx: Ctx, candidates: list[ModelInfo], call, chaos: set[str], timeout_s: float | None = None):
    """resilience.execute() plus bookkeeping, with failures turned into HTTP errors."""
    try:
        result, candidate, attempts = await resilience.execute(candidates, call, chaos, timeout_s)
    except resilience.AllProvidersFailed as failure:
        ctx.attempts += failure.attempts
        ctx.upstream_ms += sum(a.ms for a in failure.attempts)
        tried = ", ".join(f"{a.provider}/{a.model}: {a.error or a.status}" for a in failure.attempts) or "none available"
        raise GatewayError(503, f"All providers failed. Tried: {tried}", "api_error", "all_providers_failed")
    except resilience.UpstreamRejected as rejected:
        ctx.attempts += rejected.attempts
        ctx.upstream_ms += sum(a.ms for a in rejected.attempts)
        raise GatewayError(rejected.error.status, f"{rejected.error.provider}: {rejected.error.message}",
                           "invalid_request_error", "upstream_rejected")
    ctx.attempts += attempts
    ctx.upstream_ms += sum(a.ms for a in attempts)
    ctx.provider, ctx.model = candidate.provider, candidate.id
    return result, candidate


async def _account(ctx: Ctx, candidate: ModelInfo, usage: dict) -> None:
    """Money is synchronous: the team's counters are updated before the response
    finishes, so a team at its budget is stopped on its very next request."""
    ctx.usage = {
        "prompt_tokens": ctx.usage["prompt_tokens"] + usage.get("prompt_tokens", 0),
        "completion_tokens": ctx.usage["completion_tokens"] + usage.get("completion_tokens", 0),
    }
    ctx.usage["total_tokens"] = ctx.usage["prompt_tokens"] + ctx.usage["completion_tokens"]
    cost = candidate.cost_inr(usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))
    cost += ctx.extra_cost_inr   # the team also pays for the embedding and topic-judge calls made for it
    ctx.extra_cost_inr = 0.0
    ctx.cost_inr += cost
    hold, ctx.hold = ctx.hold, None   # the real cost replaces the estimate
    await limits.record(ctx.key, usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0), cost, hold)


def _small_model(ctx: Ctx, chaos: set[str]):
    """Build an 'ask the cheapest real model' function. The gateway uses it for
    two yes/no judgements made on a caller's behalf: "is this about a blocked
    topic?" and "are these two questions the same?". It goes through the same
    retry/fallback/breaker path as any call, and its cost is billed to the team.
    Returns None when only mock providers exist."""
    candidates = routing._spread_providers([
        m for m in routing._rank(list(MODELS.values()), "cheapest")
        if m.provider in PROVIDERS and not m.provider.startswith("mock")])
    if not candidates:
        return None

    async def ask(messages: list[dict]) -> str:
        body = {"messages": messages, "max_tokens": 60}
        started = time.perf_counter()
        try:
            response, judge, _ = await resilience.execute(
                candidates, lambda c: PROVIDERS[c.provider].complete(c, body), chaos, timeout_s=6
            )
        finally:
            ctx.upstream_ms += (time.perf_counter() - started) * 1000
        usage = response.get("usage") or {}
        ctx.extra_cost_inr += judge.cost_inr(usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))
        return response["choices"][0]["message"].get("content") or ""

    return ask


async def _store_in_cache(key: KeyContext, found, response: dict, model_id: str) -> None:
    """Write the cache entry before the response ends, so a caller who repeats
    the question immediately gets a hit. Capped at half a second: past that the
    write carries on in the background and the caller is not kept waiting."""
    task = asyncio.ensure_future(cache.store(key, found, response, model_id))
    try:
        await asyncio.wait_for(asyncio.shield(task), timeout=0.5)
    except asyncio.TimeoutError:
        tracing._background.add(task)
        task.add_done_callback(tracing._background.discard)


def _shadow(ctx: Ctx, key: KeyContext, body: dict) -> None:
    """G3: send a copy of this request to a candidate model, after the fact.
    The caller never waits for it and never sees its answer; the result is
    stored as its own trace, linked to the real one, for comparison."""
    candidate = MODELS.get(key.shadow_model or "")
    if candidate is None or candidate.provider not in PROVIDERS or candidate.id == ctx.model:
        return
    if ctx.cache.startswith("hit") or ctx.status != 200 or random.random() >= key.shadow_rate:
        return

    async def run() -> None:
        started = time.perf_counter()
        trace = {
            "id": "shadow-" + uuid.uuid4().hex[:24], "ts": time.time(), "team_id": key.team_id,
            "key_id": key.key_id, "route": ctx.route, "policy": "shadow", "requested_model": candidate.id,
            "provider": candidate.provider, "model": candidate.id, "status": 200, "stream": False,
            "cache": "bypass", "shadow_of": ctx.trace_id, "session_id": ctx.session_id,
            "request": ctx.request_log,
        }
        try:
            response = await PROVIDERS[candidate.provider].complete(candidate, {**body, "stream": False})
            usage = response.get("usage") or {}
            message = response["choices"][0]["message"]
            trace.update(
                prompt_tokens=usage.get("prompt_tokens", 0), completion_tokens=usage.get("completion_tokens", 0),
                cost_inr=candidate.cost_inr(usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)),
                response=_truncate(guardrails.redact(message.get("content") or json.dumps(message.get("tool_calls")))[0], 8000),
            )
        except ProviderError as error:
            trace.update(status=error.status or 504, error=error.message[:300])
        trace["latency_ms"] = (time.perf_counter() - started) * 1000
        tracing.emit(trace)

    tracing.run_in_background(run())


def _sse(payload: dict) -> str:
    """One Server-Sent Event: the line 'data: <json>' followed by a blank line."""
    return f"data: {json.dumps(payload)}\n\n"


def _as_stream(response: dict, include_usage: bool):
    """Replay a complete response as an SSE stream (cache hits, schema-checked output)."""
    base = {"id": response["id"], "object": "chat.completion.chunk",
            "created": response.get("created", int(time.time())), "model": response.get("model")}
    message = response["choices"][0]["message"]
    text = message.get("content") or ""

    def chunk(delta: dict, finish_reason: str | None = None) -> str:
        return _sse({**base, "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]})

    async def generate():
        yield chunk({"role": "assistant", "content": ""})
        # Sent in pieces like a live stream, so a client that renders deltas behaves the same.
        for start in range(0, len(text), REPLAY_CHUNK_CHARS):
            yield chunk({"content": text[start:start + REPLAY_CHUNK_CHARS]})
        for index, call in enumerate(message.get("tool_calls") or []):
            yield chunk({"tool_calls": [{"index": index, **call}]})
        yield chunk({}, response["choices"][0].get("finish_reason", "stop"))
        if include_usage:
            yield _sse({**base, "choices": [], "usage": response.get("usage", ZERO_USAGE)})
        yield "data: [DONE]\n\n"

    return generate()


# ------------------------------------------------------------ endpoint -----

@router.post("/v1/chat/completions")
async def chat_completions(request: Request):
    ctx = Ctx(trace_id="chatcmpl-" + uuid.uuid4().hex[:24], started=time.perf_counter())
    try:
        return await _handle(request, ctx)
    except GatewayError as error:
        # Rejected requests are traced too: a spike of 429s or blocked topics
        # is exactly what a dashboard is for.
        ctx.status, ctx.error = error.status, f"{error.code}: {error.message}"[:500]
        error.headers = {**_headers(ctx), **error.headers}
        _emit(ctx)
        raise
    finally:
        # A request that was never billed (rejected, or served from cache) still holds
        # part of the budget. Give it back before the caller can send the next request.
        if ctx.hold is not None and not ctx.hold_deferred and ctx.key is not None:
            hold, ctx.hold = ctx.hold, None
            await limits.release(ctx.key, hold)


async def _handle(request: Request, ctx: Ctx):
    # 1. Who is calling? (in-memory cache; Postgres only on a miss)
    key = ctx.key = await _authenticate(request)

    body = await _read_body(request)
    _validate(body)

    headers = request.headers
    chaos = _chaos_providers(request)
    ctx.stream = bool(body.get("stream"))
    ctx.requested_model = str(body.get("model") or "auto")
    ctx.route = headers.get("x-tomato-route") or "default"
    ctx.session_id = headers.get("x-tomato-session")
    # Policy, most specific first: an explicit header, a policy name used as the
    # model ("model": "fastest"), the named route's policy, the team default.
    ctx.policy = routing.normalize_policy(
        headers.get("x-tomato-policy")
        or (ctx.requested_model if ctx.requested_model.lower() in routing.POLICY_ALIASES else None)
        or key.routes.get(ctx.route)
        or key.default_policy
    )
    include_usage = bool((body.get("stream_options") or {}).get("include_usage"))

    # 2. Routing: policy -> ordered candidates. The tail of the list is the fallback chain.
    #    Pure computation, done first so the budget hold can be priced at the planned model.
    candidates, ctx.variant = routing.plan(
        key, ctx.policy, body.get("model"), set(PROVIDERS), sticky=ctx.session_id or key.key_id
    )
    if headers.get("x-tomato-no-fallback"):
        candidates = candidates[:1]
    if not candidates:
        raise GatewayError(503, "No LLM provider is configured on this gateway.", "api_error", "no_providers")

    # 3. Rate limit and budget: one Redis round trip. Raises 429.
    ctx.limit_headers, ctx.hold = await limits.check(key, _estimate_cost_inr(body, candidates[0]))

    # 4. Prompt registry: expand {"prompt": {...}} into a system message.
    body, ctx.prompt_ref = await prompts.apply(body)

    # 5. PII redaction. From here on, the only copy of the request in memory is
    #    the redacted one, so nothing downstream (provider, cache, trace) can leak it.
    body["messages"], ctx.pii = guardrails.redact_messages(body["messages"])
    if body.get("user"):
        # OpenAI's `user` field identifies the end user to the provider. Apps often put an
        # email or phone number there, so the provider gets a stable one-way hash instead.
        body["user"] = "u_" + hashlib.sha256(f"{key.team_id}:{body['user']}".encode()).hexdigest()[:24]
    ctx.request_log = _request_log(body)

    # 6. Blocked topics.
    if key.blocked_topics:
        topic = await guardrails.blocked_topic(
            guardrails.recent_user_text(body["messages"]), key.blocked_topics, _small_model(ctx, chaos)
        )
        if topic:
            raise GatewayError(400, f"This request was blocked by your team's content policy (blocked topic: {topic}).",
                               "content_policy_violation", "blocked_topic")

    # 7. Structured output: remember the schema, ask for it in the prompt.
    schema = guardrails.requested_schema(body)
    cache_body = body  # what the cache fingerprints: before the schema instruction is added
    if schema is not None:
        problem = guardrails.schema_problem(schema)
        if problem:
            raise GatewayError(400, f"response_format schema rejected: {problem}", "invalid_request_error", "invalid_schema")
        body = guardrails.with_schema_instruction(body, schema)

    # 8. Cache lookup. Chaos requests skip it: they exist to exercise the provider path.
    found = None
    wants_cache = (headers.get("x-tomato-cache", "").lower() not in ("off", "bypass", "skip", "no-cache")
                   and not any(word in headers.get("cache-control", "").lower() for word in ("no-cache", "no-store")))
    # A request that carried personal data is about one person: it is neither looked up nor stored.
    if key.cache_enabled and wants_cache and not chaos and not ctx.pii and cache.is_cacheable(cache_body):
        ask = _small_model(ctx, chaos)

        async def same_question(stored: str, new: str) -> bool:
            return (await ask(cache.same_question_messages(stored, new))).strip().upper().startswith("YES")

        found = await cache.lookup(key, cache_body, ctx.policy, confirm=same_question if ask else None)
        ctx.upstream_ms += found.embed_ms
        ctx.extra_cost_inr += found.embed_cost_inr
        ctx.cache, ctx.similarity = found.kind, found.similarity
        if found.response is not None:
            return _serve_cached(ctx, found, include_usage)

    # 9. Call the model.
    if ctx.stream and schema is None:
        return await _stream(ctx, key, body, candidates, chaos, found, include_usage)

    blank: dict = {}

    async def complete(candidate: ModelInfo) -> dict:
        """One provider call. A blank answer (no text, no tool call, yet 'finished')
        is treated as a failed attempt the first time, so another provider gets
        a chance. If that one is blank too, blank is simply the answer."""
        answer = await PROVIDERS[candidate.provider].complete(candidate, body)
        reply = answer["choices"][0]
        if not blank and not (reply["message"].get("content") or "").strip() \
                and not reply["message"].get("tool_calls") and reply.get("finish_reason") == "stop":
            blank.update(answer=answer, candidate=candidate)
            await _account(ctx, candidate, answer.get("usage") or {})   # it still cost tokens
            raise ProviderError(502, "provider returned an empty answer", candidate.provider, soft=True)
        return answer

    try:
        response, candidate = await _call(ctx, candidates, complete, chaos)
        await _account(ctx, candidate, response.get("usage") or {})
    except GatewayError:
        if not blank:
            raise
        response, candidate = blank["answer"], blank["candidate"]   # nobody did better: return the blank one
        ctx.provider, ctx.model = candidate.provider, candidate.id
    message = response["choices"][0]["message"]

    # 10. Validate structured output; on failure give the model one chance to fix it.
    #     A reply that is a tool call has no content to validate yet: the JSON comes
    #     on a later turn, after the caller has run the tool.
    if schema is not None and not message.get("tool_calls"):
        valid, cleaned, errors = guardrails.validate_output(message.get("content") or "", schema)
        if not valid:
            repair = {**body, "messages": guardrails.repair_messages(body["messages"], message.get("content") or "", errors)}
            retry_order = [candidate] + [c for c in candidates if c.id != candidate.id]
            ctx.repaired = True
            response, candidate = await _call(
                ctx, retry_order, lambda c: PROVIDERS[c.provider].complete(c, repair), chaos
            )
            await _account(ctx, candidate, response.get("usage") or {})
            message = response["choices"][0]["message"]
            valid, cleaned, errors = guardrails.validate_output(message.get("content") or "", schema)
            if not valid:
                ctx.response_text = message.get("content") or ""
                raise GatewayError(
                    422, "The model's output did not match the requested JSON schema after one repair attempt: "
                    + "; ".join(errors), "api_error", "schema_validation_failed",
                )
        message["content"] = cleaned

    response["id"] = ctx.trace_id
    response["usage"] = ctx.usage  # includes the repair call, if there was one
    ctx.response_text = message.get("content") or json.dumps(message.get("tool_calls") or "")

    cacheable = found is not None and response["choices"][0].get("finish_reason") == "stop" and not message.get("tool_calls")
    if cacheable:
        await _store_in_cache(key, found, response, candidate.id)
    ctx.overhead_ms = max(0.0, ctx.elapsed_ms() - ctx.upstream_ms)
    _emit(ctx)
    _shadow(ctx, key, body)

    if ctx.stream:
        return StreamingResponse(_as_stream(response, include_usage), media_type="text/event-stream", headers=_headers(ctx))
    return JSONResponse({**response, "x_tomato": _metadata(ctx)}, headers=_headers(ctx))


def _serve_cached(ctx: Ctx, found: cache.Lookup, include_usage: bool):
    response = copy.deepcopy(found.response)
    response["id"] = ctx.trace_id
    response["created"] = int(time.time())
    # A cache hit used no provider tokens, so it reports and bills none.
    response["usage"] = dict(ZERO_USAGE)
    ctx.provider, ctx.model = "cache", response.get("model")
    ctx.response_text = response["choices"][0]["message"].get("content") or ""
    ctx.overhead_ms = max(0.0, ctx.elapsed_ms() - ctx.upstream_ms)
    _emit(ctx)
    headers = _headers(ctx)
    if ctx.stream:
        return StreamingResponse(_as_stream(response, include_usage), media_type="text/event-stream", headers=headers)
    return JSONResponse({**response, "x_tomato": _metadata(ctx)}, headers=headers)


async def _stream(ctx: Ctx, key: KeyContext, body: dict, candidates, chaos, found, include_usage: bool):
    """Streaming with fallback.

    The trick: do not send the HTTP response until the first chunk WITH SUBSTANCE
    (text, a tool call, or a finish) has arrived from a provider. Until then
    nothing has been promised to the caller, so a failing provider can be swapped
    for another one invisibly. Waiting for substance matters: providers send an
    opening event before they generate anything, and can still fail right after it.
    Once the first byte is sent the status line (200) is on the wire and fallback
    is no longer possible; a later failure can only be reported inside the stream.
    """
    def has_substance(chunk: dict) -> bool:
        return any((c.get("delta") or {}).get("content") or (c.get("delta") or {}).get("tool_calls")
                   or c.get("finish_reason") for c in chunk.get("choices") or [])

    async def open_stream(candidate: ModelInfo):
        iterator = PROVIDERS[candidate.provider].stream(candidate, body).__aiter__()
        opening: list[dict] = []
        while not (opening and has_substance(opening[-1])):
            try:
                opening.append(await iterator.__anext__())
            except StopAsyncIteration:
                raise ProviderError(502, "provider ended the stream before producing anything", candidate.provider)
        return opening, iterator

    (opening, iterator), candidate = await _call(
        ctx, candidates, open_stream, chaos, timeout_s=settings.first_chunk_timeout_s
    )
    ctx.hold_deferred = True   # from here the stream owns the hold; finish() releases it via _account()
    ctx.ttfb_ms = ctx.elapsed_ms()
    ctx.overhead_ms = max(0.0, ctx.ttfb_ms - ctx.upstream_ms)

    text_parts: list[str] = []
    state = {"usage": None, "finish_reason": None, "tool_calls": False, "done": False}

    def absorb(chunk: dict) -> dict | None:
        """Record what a chunk tells us; return what to forward (or None)."""
        chunk["id"] = ctx.trace_id
        if chunk.get("usage"):
            state["usage"] = chunk["usage"]
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            if delta.get("content"):
                text_parts.append(delta["content"])
            if delta.get("tool_calls"):
                state["tool_calls"] = True
            if choice.get("finish_reason"):
                state["finish_reason"] = choice["finish_reason"]
        if not chunk.get("choices") and not include_usage:
            return None  # the usage-only chunk: we always ask upstream for it, but only forward it if the caller asked
        return chunk

    async def finish() -> None:
        if state["done"]:
            return
        state["done"] = True
        text = "".join(text_parts)
        usage = state["usage"] or {
            # The provider never reported usage (the stream broke): estimate, so the tokens are still billed.
            "prompt_tokens": estimate_tokens(json.dumps(body.get("messages"))),
            "completion_tokens": estimate_tokens(text),
        }
        await _account(ctx, candidate, usage)
        ctx.response_text = text or ("[tool calls]" if state["tool_calls"] else "")
        if found is not None and ctx.status == 200 and state["finish_reason"] == "stop" and not state["tool_calls"] and text:
            stored = {
                "id": ctx.trace_id, "object": "chat.completion", "created": int(time.time()), "model": candidate.id,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                "usage": ctx.usage,
            }
            await _store_in_cache(key, found, stored, candidate.id)
        _emit(ctx)
        _shadow(ctx, key, body)

    async def generate():
        try:
            for chunk in opening:                 # what we read before committing to this provider
                forward = absorb(chunk)
                if forward is not None:
                    yield _sse(forward)
            async for chunk in iterator:          # the rest, as it arrives
                forward = absorb(chunk)
                if forward is not None:
                    yield _sse(forward)
            await finish()  # budgets are updated before the stream is declared done
            yield "data: [DONE]\n\n"
        except ProviderError as error:
            ctx.status, ctx.error = 502, f"stream interrupted: {error.message}"[:300]
            await finish()
            yield _sse({"error": {"message": f"Upstream stream interrupted: {error.message}", "type": "api_error", "code": "stream_interrupted"}})
            yield "data: [DONE]\n\n"
        finally:
            if not state["done"]:
                # The caller hung up mid-stream. Still bill and trace what was generated.
                ctx.error = ctx.error or "client disconnected"
                tracing.run_in_background(finish())

    return StreamingResponse(generate(), media_type="text/event-stream", headers={
        **_headers(ctx), "Cache-Control": "no-cache", "X-Accel-Buffering": "no",
    })


@router.post("/v1/feedback")
async def feedback(request: Request):
    """Record whether an answer was good: {"id": "<completion id>", "score": 1 | -1}.
    This is the "online metric" for A/B routing: the only signal about quality
    that comes from real users instead of an offline dataset."""
    key = await _authenticate(request)
    body = await _read_body(request)
    if not isinstance(body, dict):
        body = {}
    trace_id = str(body.get("id") or body.get("trace_id") or "")
    score = {"up": 1, "down": -1, "1": 1, "-1": -1}.get(str(body.get("score")).lower())
    if not trace_id or score is None:
        raise GatewayError(400, "Send {\"id\": \"<completion id>\", \"score\": 1 or -1}.",
                           "invalid_request_error", "invalid_feedback")
    await db.pool().execute(
        """INSERT INTO feedback (trace_id, team_id, score, comment) VALUES ($1, $2, $3, $4)
           ON CONFLICT (trace_id) DO UPDATE SET score = EXCLUDED.score, comment = EXCLUDED.comment, ts = now()""",
        trace_id[:80], key.team_id, score, (str(body["comment"])[:500] if body.get("comment") else None))
    return {"id": trace_id, "score": score}


@router.get("/v1/usage")
async def team_usage(request: Request):
    """What the calling team has used this month, live from Redis: spend against
    budget, tokens, request count and the cache hit rate."""
    key = await _authenticate(request)
    used, stats = await limits.usage(key.team_id), await limits.stats(key.team_id)
    lookups, hits = stats.get("cache_lookups", 0), stats.get("cache_hits", 0)
    return {
        "team": key.team_name,
        "spent_inr": round(used["spent_inr"], 6), "budget_inr": key.budget_inr,
        "tokens": used["tokens"], "token_budget": key.token_budget,
        "requests": stats.get("requests", 0),
        "cache": {"lookups": lookups, "hits": hits, "hit_rate": round(hits / lookups, 4) if lookups else None},
    }


@router.get("/v1/models")
async def list_models(request: Request):
    await _authenticate(request)
    data = [{"id": "auto", "object": "model", "owned_by": "tomato", "description": "routes by your team's policy"}]
    data += [{"id": m.id, "object": "model", "owned_by": m.provider} for m in MODELS.values() if m.provider in PROVIDERS]
    return {"object": "list", "data": data}
