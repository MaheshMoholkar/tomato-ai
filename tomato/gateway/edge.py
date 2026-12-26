"""One public URL for the whole platform.

The gateway is the only service exposed to the internet. Requests that are
not for the gateway itself (the admin UI and API, the refund agent) are
forwarded to the service that owns them. This is not on the LLM hot path.
"""
import httpx
from fastapi import APIRouter, Request
from fastapi.responses import RedirectResponse, Response

from tomato.config import settings

router = APIRouter()
_client = httpx.AsyncClient(timeout=120)

UPSTREAMS = {"admin": settings.control_url, "agent": settings.agent_url, "mcp": settings.control_url}
HOP_BY_HOP = {"host", "content-length", "connection", "transfer-encoding", "content-encoding", "keep-alive"}


@router.get("/")
async def root():
    return RedirectResponse("/admin/")


@router.api_route("/mcp", methods=["GET", "POST", "DELETE"])
async def forward_mcp(request: Request):
    return await forward("mcp", "", request)


@router.api_route("/{service}/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
async def forward(service: str, path: str, request: Request):
    upstream = UPSTREAMS.get(service)
    if upstream is None:
        return Response('{"error":{"message":"Not found","type":"invalid_request_error","code":"not_found"}}',
                        status_code=404, media_type="application/json")
    headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_BY_HOP}
    try:
        reply = await _client.request(
            request.method, f"{upstream}/{service}/{path}".rstrip("/") + ("/" if path == "" and service != "mcp" else ""), params=request.query_params,
            content=await request.body(), headers=headers,
        )
    except httpx.HTTPError as error:
        return Response(f'{{"error":{{"message":"{service} service unavailable: {type(error).__name__}"}}}}',
                        status_code=502, media_type="application/json")
    passthrough = {k: v for k, v in reply.headers.items() if k.lower() not in HOP_BY_HOP}
    return Response(reply.content, status_code=reply.status_code, headers=passthrough)
