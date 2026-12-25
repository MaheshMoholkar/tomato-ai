"""POST /v1/chat/completions: the hot path, top to bottom.

Read `_handle()` first. It is the whole request pipeline in order:

    authenticate -> parse -> route -> rate limit & budget
    -> provider call (with fallback) -> account usage -> respond

Later steps (guardrails, cache, tracing) slot in between these as they are
built.
"""
import json
import re
import time
import uuid
from dataclasses import dataclass, field

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from tomato import auth
from tomato.auth import KeyContext
from tomato.catalog import MODELS, ModelInfo
from tomato.config import settings
from tomato.gateway import background, limits, resilience, router as routing
from tomato.gateway.errors import GatewayError
from tomato.gateway.providers import PROVIDERS
from tomato.gateway.providers.base import ProviderError, estimate_tokens

router = APIRouter()

ZERO_USAGE = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


@dataclass
class Ctx:
    """Everything we learn about one request as it moves through the pipeline."""
    trace_id: str
    started: float
    key: KeyContext | None = None
    route: str = "default"
    policy: str = ""
    requested_model: str = ""
    stream: bool = False
    attempts: list = field(default_factory=list)
    provider: str | None = None
    model: str | None = None
    status: int = 200
    usage: dict = field(default_factory=lambda: dict(ZERO_USAGE))
    cost_inr: float = 0.0
    limit_headers: dict = field(default_factory=dict)
    hold: str | None = None       # budget hold placed at admission; released when the request ends
    hold_deferred: bool = False   # True while a live stream is still running (it releases at its end)
    emitted: bool = False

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


def _estimate_cost_inr(body: dict, planned: ModelInfo) -> float:
    """A guess at what this request will cost, used as its budget hold: prompt
    size at ~4 characters per token plus the output it may produce, priced at
    the model routing has planned. Pricing at the dearest model instead looked
    safer but refused honest traffic: 20 parallel small requests each held
    ₹0.44 against a ₹1 budget when their real cost was under a paisa."""
    prompt_tokens = estimate_tokens(json.dumps(body.get("messages") or ""))
    output_tokens = min(body.get("max_completion_tokens") or body.get("max_tokens") or 512, 1024)
    return planned.cost_inr(prompt_tokens, output_tokens)


def _emit(ctx: Ctx) -> None:
    """Close the books on a request. Called once per request, after the caller
    has its answer."""
    if ctx.emitted or ctx.key is None:
        return
    ctx.emitted = True
    background.run_in_background(limits.count(ctx.key, "bypass"))


async def _call(ctx: Ctx, candidates: list[ModelInfo], call, chaos: set[str], timeout_s: float | None = None):
    """resilience.execute() plus bookkeeping, with failures turned into HTTP errors."""
    try:
        result, candidate, attempts = await resilience.execute(candidates, call, chaos, timeout_s)
    except resilience.AllProvidersFailed as failure:
        ctx.attempts += failure.attempts
        tried = ", ".join(f"{a.provider}/{a.model}: {a.error or a.status}" for a in failure.attempts) or "none available"
        raise GatewayError(503, f"All providers failed. Tried: {tried}", "api_error", "all_providers_failed")
    except resilience.UpstreamRejected as rejected:
        ctx.attempts += rejected.attempts
        raise GatewayError(rejected.error.status, f"{rejected.error.provider}: {rejected.error.message}",
                           "invalid_request_error", "upstream_rejected")
    ctx.attempts += attempts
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
    ctx.cost_inr += cost
    hold, ctx.hold = ctx.hold, None   # the real cost replaces the estimate
    await limits.record(ctx.key, usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0), cost, hold)


def _headers(ctx: Ctx) -> dict:
    """Response headers that make the gateway's decisions visible to callers and tests."""
    return {
        **ctx.limit_headers,
        "X-Tomato-Cost-Inr": f"{ctx.cost_inr:.6f}",
        "X-Tomato-Trace-Id": ctx.trace_id,
        "X-Request-Id": ctx.trace_id,
        "X-Tomato-Provider": ctx.provider or "none",
        "X-Tomato-Model": ctx.model or "none",
        "X-Tomato-Policy": ctx.policy,
        "X-Tomato-Fallback": "true" if ctx.fallback else "false",
        "X-Tomato-Attempts": ",".join(
            f"{a.provider}:{'skipped' if a.error.startswith('circuit open') else a.status}" for a in ctx.attempts
        ),
    }


def _metadata(ctx: Ctx) -> dict:
    """The same facts as the headers, inside the JSON body, for callers that
    cannot read response headers. OpenAI SDKs ignore fields they do not know."""
    return {
        "trace_id": ctx.trace_id, "provider": ctx.provider, "policy": ctx.policy,
        "route": ctx.route, "fallback": ctx.fallback, "cost_inr": round(ctx.cost_inr, 6),
    }


def _sse(payload: dict) -> str:
    """One Server-Sent Event: the line 'data: <json>' followed by a blank line."""
    return f"data: {json.dumps(payload)}\n\n"


# ------------------------------------------------------------ endpoint -----

@router.post("/v1/chat/completions")
async def chat_completions(request: Request):
    ctx = Ctx(trace_id="chatcmpl-" + uuid.uuid4().hex[:24], started=time.perf_counter())
    try:
        return await _handle(request, ctx)
    except GatewayError as error:
        ctx.status = error.status
        error.headers = {**_headers(ctx), **error.headers}
        _emit(ctx)
        raise
    finally:
        # A request that was never billed (rejected before the model answered) still holds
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
    candidates = routing.plan(ctx.policy, body.get("model"), set(PROVIDERS))
    if headers.get("x-tomato-no-fallback"):
        candidates = candidates[:1]
    if not candidates:
        raise GatewayError(503, "No LLM provider is configured on this gateway.", "api_error", "no_providers")

    # 3. Rate limit and budget: one Redis round trip. Raises 429.
    ctx.limit_headers, ctx.hold = await limits.check(key, _estimate_cost_inr(body, candidates[0]))

    # 4. Call the model.
    if ctx.stream:
        return await _stream(ctx, body, candidates, chaos, include_usage)
    response, candidate = await _call(ctx, candidates, lambda c: PROVIDERS[c.provider].complete(c, body), chaos)
    await _account(ctx, candidate, response.get("usage") or {})

    response["id"] = ctx.trace_id
    response["usage"] = ctx.usage
    _emit(ctx)
    return JSONResponse({**response, "x_tomato": _metadata(ctx)}, headers=_headers(ctx))


async def _stream(ctx: Ctx, body: dict, candidates: list[ModelInfo], chaos: set[str], include_usage: bool):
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

    text_parts: list[str] = []
    state = {"usage": None, "done": False}

    def absorb(chunk: dict) -> dict | None:
        """Record what a chunk tells us; return what to forward (or None)."""
        chunk["id"] = ctx.trace_id
        if chunk.get("usage"):
            state["usage"] = chunk["usage"]
        for choice in chunk.get("choices") or []:
            if (choice.get("delta") or {}).get("content"):
                text_parts.append(choice["delta"]["content"])
        if not chunk.get("choices") and not include_usage:
            return None  # the usage-only chunk: we always ask upstream for it, but only forward it if the caller asked
        return chunk

    async def finish() -> None:
        if state["done"]:
            return
        state["done"] = True
        usage = state["usage"] or {
            # The provider never reported usage (the stream broke): estimate, so the tokens are still billed.
            "prompt_tokens": estimate_tokens(json.dumps(body.get("messages"))),
            "completion_tokens": estimate_tokens("".join(text_parts)),
        }
        await _account(ctx, candidate, usage)
        _emit(ctx)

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
            ctx.status = 502
            await finish()
            yield _sse({"error": {"message": f"Upstream stream interrupted: {error.message}", "type": "api_error", "code": "stream_interrupted"}})
            yield "data: [DONE]\n\n"
        finally:
            if not state["done"]:
                # The caller hung up mid-stream. Still bill what was generated.
                background.run_in_background(finish())

    return StreamingResponse(generate(), media_type="text/event-stream", headers={
        **_headers(ctx), "Cache-Control": "no-cache", "X-Accel-Buffering": "no",
    })


@router.get("/v1/usage")
async def team_usage(request: Request):
    """What the calling team has used this month, live from Redis: spend against
    budget, tokens and request count."""
    key = await _authenticate(request)
    used, stats = await limits.usage(key.team_id), await limits.stats(key.team_id)
    return {
        "team": key.team_name,
        "spent_inr": round(used["spent_inr"], 6), "budget_inr": key.budget_inr,
        "tokens": used["tokens"], "token_budget": key.token_budget,
        "requests": stats.get("requests", 0),
    }


@router.get("/v1/models")
async def list_models(request: Request):
    await _authenticate(request)
    data = [{"id": "auto", "object": "model", "owned_by": "tomato", "description": "routes by your team's policy"}]
    data += [{"id": m.id, "object": "model", "owned_by": m.provider} for m in MODELS.values() if m.provider in PROVIDERS]
    return {"object": "list", "data": data}
