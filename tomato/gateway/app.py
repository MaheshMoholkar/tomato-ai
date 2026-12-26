"""The gateway service (the data plane).

    uvicorn tomato.gateway.app:app --port 8080
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from tomato import db, kv
from tomato.catalog import MODELS
from tomato.config import settings
from tomato.gateway import chat, edge, hooks, router as routing, tracing
from tomato.gateway.breaker import breaker_for
from tomato.gateway.errors import GatewayError, envelope, gateway_error_handler
from tomato.gateway.providers import PROVIDERS, load_providers

_HTTP_CODES = {404: "not_found", 405: "method_not_allowed"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    await db.init_db(min_size=2, max_size=20)
    load_providers()
    yield
    await tracing.drain()
    await kv.close_kv()
    await db.close_db()


app = FastAPI(title="Tomato AI Gateway", lifespan=lifespan, redoc_url=None)
app.add_exception_handler(GatewayError, gateway_error_handler)
app.include_router(chat.router)
if settings.enable_eval_hooks:
    app.include_router(hooks.router)


@app.exception_handler(StarletteHTTPException)
async def http_error(request, error: StarletteHTTPException):
    """404s and 405s raised by the framework, in the same error envelope as everything else."""
    code = _HTTP_CODES.get(error.status_code, "http_error")
    return JSONResponse(
        envelope(str(error.detail), "invalid_request_error", code),
        status_code=error.status_code,
        headers=getattr(error, "headers", None),
    )


@app.exception_handler(Exception)
async def unexpected_error(request, error: Exception):
    """A bug in the gateway must still answer in the OpenAI error envelope, not as bare text."""
    logging.getLogger("tomato").exception("unhandled error on %s", request.url.path)
    return JSONResponse(envelope("Internal gateway error.", "api_error", "internal_error"), status_code=500)


@app.get("/healthz")
@app.get("/health")
async def healthz():
    """Liveness only: the process is up. Says nothing about Postgres or Redis."""
    return {"ok": True}


@app.get("/readyz")
async def readyz():
    """Readiness: both stores answer. A deployment should route traffic on this one."""
    checks = {"postgres": False, "redis": False}
    try:
        checks["postgres"] = await db.pool().fetchval("SELECT 1") == 1
    except Exception:
        pass
    try:
        checks["redis"] = bool(await kv.client().ping())
    except Exception:
        pass
    ready = all(checks.values())
    return JSONResponse({"ok": ready, **checks}, status_code=200 if ready else 503)


@app.get("/api/status")
async def status():
    """Live routing state: which providers are up, breaker states, measured latency."""
    return {
        "providers": {name: breaker_for(name).snapshot() for name in PROVIDERS},
        "models": [
            {"id": m.id, "provider": m.provider, "tier": m.tier, "quality": m.quality,
             "input_usd": m.input_usd, "output_usd": m.output_usd,
             "latency_ms": round(routing.latency_of(m), 1)}
            for m in MODELS.values() if m.provider in PROVIDERS
        ],
        "eval_hooks": settings.enable_eval_hooks,
    }


# Last, so it only catches what the gateway itself does not handle.
app.include_router(edge.router)
