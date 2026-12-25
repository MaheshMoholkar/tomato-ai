"""POST /v1/chat/completions: the hot path, top to bottom.

Read `_handle()` first. It is the whole request pipeline in order:

    authenticate -> parse -> pick a model -> provider call -> respond

Later steps (limits, guardrails, cache, fallback, tracing) slot in between
these as they are built.
"""
import asyncio
import json
import time
import uuid
from dataclasses import dataclass

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from tomato import auth
from tomato.auth import KeyContext
from tomato.catalog import MODELS, ModelInfo
from tomato.config import settings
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
    requested_model: str = ""
    stream: bool = False
    provider: str | None = None
    model: str | None = None


# ------------------------------------------------------------ helpers ------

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


def _pick_model(requested: str | None) -> ModelInfo:
    """Choose the model for this request. A model the catalog knows, on a
    provider that is configured, is honoured. Any other name (the tests send
    "auto") gets the cheapest available model; ties go to the better one."""
    known = MODELS.get(requested or "")
    if known is not None and known.provider in PROVIDERS:
        return known
    available = [m for m in MODELS.values() if m.provider in PROVIDERS]
    real = [m for m in available if not m.provider.startswith("mock")]
    if real:
        # The mock providers are test doubles. Next to a real provider they are
        # only reachable by naming a mock model explicitly.
        available = real
    if not available:
        raise GatewayError(503, "No LLM provider is configured on this gateway.", "api_error", "no_providers")
    return min(available, key=lambda m: (m.input_usd + m.output_usd, -m.quality))


def _upstream_error(error: ProviderError) -> GatewayError:
    """Turn a provider failure into the gateway's answer. The provider's fault
    is a 502; a request the provider rejected is the caller's 4xx."""
    if error.is_provider_fault:
        return GatewayError(502, f"{error.provider} failed: {error.message}", "api_error", "provider_error")
    return GatewayError(error.status, f"{error.provider}: {error.message}", "invalid_request_error", "upstream_rejected")


def _headers(ctx: Ctx) -> dict:
    """Response headers that make the gateway's decisions visible to callers and tests."""
    return {
        "X-Tomato-Trace-Id": ctx.trace_id,
        "X-Request-Id": ctx.trace_id,
        "X-Tomato-Provider": ctx.provider or "none",
        "X-Tomato-Model": ctx.model or "none",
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
    ctx.key = await _authenticate(request)

    body = await _read_body(request)
    ctx.stream = bool(body.get("stream"))
    ctx.requested_model = str(body.get("model") or "auto")
    include_usage = bool((body.get("stream_options") or {}).get("include_usage"))

    # 2. Which model answers.
    model = _pick_model(body.get("model"))
    ctx.provider, ctx.model = model.provider, model.id

    # 3. Call it.
    if ctx.stream:
        return await _stream(ctx, body, model, include_usage)
    try:
        response = await PROVIDERS[model.provider].complete(model, body)
    except ProviderError as error:
        raise _upstream_error(error)

    response["id"] = ctx.trace_id
    return JSONResponse(response, headers=_headers(ctx))


async def _stream(ctx: Ctx, body: dict, model: ModelInfo, include_usage: bool):
    """Streaming.

    The HTTP response is not started until the first chunk WITH SUBSTANCE (text,
    a tool call, or a finish) has arrived from the provider. Until then nothing
    has been promised to the caller, so a provider that fails at the start is
    still an ordinary HTTP error. Waiting for substance matters: providers send
    an opening event before they generate anything, and can still fail right
    after it. Once the first byte is sent the status line (200) is on the wire;
    a later failure can only be reported inside the stream.
    """
    def has_substance(chunk: dict) -> bool:
        return any((c.get("delta") or {}).get("content") or (c.get("delta") or {}).get("tool_calls")
                   or c.get("finish_reason") for c in chunk.get("choices") or [])

    async def open_stream():
        iterator = PROVIDERS[model.provider].stream(model, body).__aiter__()
        opening: list[dict] = []
        while not (opening and has_substance(opening[-1])):
            try:
                opening.append(await iterator.__anext__())
            except StopAsyncIteration:
                raise ProviderError(502, "provider ended the stream before producing anything", model.provider)
        return opening, iterator

    try:
        opening, iterator = await asyncio.wait_for(open_stream(), settings.first_chunk_timeout_s)
    except asyncio.TimeoutError:
        raise _upstream_error(ProviderError(0, "timeout", model.provider))
    except ProviderError as error:
        raise _upstream_error(error)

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
    data = [{"id": "auto", "object": "model", "owned_by": "tomato", "description": "the gateway picks the model"}]
    data += [{"id": m.id, "object": "model", "owned_by": m.provider} for m in MODELS.values() if m.provider in PROVIDERS]
    return {"object": "list", "data": data}
