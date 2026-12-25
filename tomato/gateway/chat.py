"""POST /v1/chat/completions: the hot path, top to bottom.

Read `_handle()` first. It is the whole request pipeline in order:

    authenticate -> parse -> route -> provider call (with fallback) -> respond

Later steps (limits, guardrails, cache, tracing) slot in between these as
they are built.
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
from tomato.gateway import resilience, router as routing
from tomato.gateway.errors import GatewayError
from tomato.gateway.providers import PROVIDERS
from tomato.gateway.providers.base import ProviderError

router = APIRouter()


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


async def _read_body(request: Request) -> dict:
    raw = await request.body()
    if len(raw) > settings.max_body_bytes:
        raise GatewayError(413, f"Request body is larger than {settings.max_body_bytes} bytes.",
                           "invalid_request_error", "request_too_large")
    try:
        body = json.loads(raw)
    except Exception:
        raise GatewayError(400, "Request body must be valid JSON.", "invalid_request_error", "invalid_json")
    if not isinstance(body, dict):
        raise GatewayError(400, "The request body must be a JSON object.", "invalid_request_error", "invalid_request")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise GatewayError(400, "'messages' must be a non-empty array.", "invalid_request_error", "invalid_messages")
    return body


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


def _headers(ctx: Ctx) -> dict:
    """Response headers that make the gateway's decisions visible to callers and tests."""
    return {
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
        "route": ctx.route, "fallback": ctx.fallback,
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
        error.headers = {**_headers(ctx), **error.headers}
        raise


async def _handle(request: Request, ctx: Ctx):
    # 1. Who is calling? (in-memory cache; Postgres only on a miss)
    key = ctx.key = await _authenticate(request)

    body = await _read_body(request)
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
    candidates = routing.plan(ctx.policy, body.get("model"), set(PROVIDERS))
    if headers.get("x-tomato-no-fallback"):
        candidates = candidates[:1]
    if not candidates:
        raise GatewayError(503, "No LLM provider is configured on this gateway.", "api_error", "no_providers")

    # 3. Call the model.
    if ctx.stream:
        return await _stream(ctx, body, candidates, chaos, include_usage)
    response, _ = await _call(ctx, candidates, lambda c: PROVIDERS[c.provider].complete(c, body), chaos)

    response["id"] = ctx.trace_id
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

    (opening, iterator), _ = await _call(
        ctx, candidates, open_stream, chaos, timeout_s=settings.first_chunk_timeout_s
    )

    def forwardable(chunk: dict) -> dict | None:
        chunk["id"] = ctx.trace_id
        if not chunk.get("choices") and not include_usage:
            return None  # the usage-only chunk: we always ask upstream for it, but only forward it if the caller asked
        return chunk

    async def generate():
        try:
            for chunk in opening:                 # what we read before committing to this provider
                if forwardable(chunk) is not None:
                    yield _sse(chunk)
            async for chunk in iterator:          # the rest, as it arrives
                if forwardable(chunk) is not None:
                    yield _sse(chunk)
        except ProviderError as error:
            yield _sse({"error": {"message": f"Upstream stream interrupted: {error.message}",
                                  "type": "api_error", "code": "stream_interrupted"}})
        yield "data: [DONE]\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream", headers={
        **_headers(ctx), "Cache-Control": "no-cache", "X-Accel-Buffering": "no",
    })


@router.get("/v1/models")
async def list_models(request: Request):
    await _authenticate(request)
    data = [{"id": "auto", "object": "model", "owned_by": "tomato", "description": "routes by your team's policy"}]
    data += [{"id": m.id, "object": "model", "owned_by": m.provider} for m in MODELS.values() if m.provider in PROVIDERS]
    return {"object": "list", "data": data}
