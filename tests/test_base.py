"""The service skeleton: health, readiness and the error envelope."""
from tomato import db, kv
from tomato.gateway.errors import GatewayError


async def test_healthz(client):
    reply = await client.get("/healthz")
    assert reply.status_code == 200
    assert reply.json() == {"ok": True}


async def test_readyz_reports_both_stores(client):
    reply = await client.get("/readyz")
    assert reply.status_code == 200
    assert reply.json() == {"ok": True, "postgres": True, "redis": True}


async def test_unknown_path_uses_the_openai_error_envelope(client):
    for path in ("/v1/no-such-path", "/no-such-path"):
        reply = await client.get(path, follow_redirects=True)
        assert reply.status_code == 404
        error = reply.json()["error"]
        assert error["type"] == "invalid_request_error" and error["code"] == "not_found" and error["message"]


async def test_wrong_method_uses_the_openai_error_envelope(client):
    reply = await client.post("/healthz")
    assert reply.status_code == 405
    assert reply.json()["error"]["code"] == "method_not_allowed"


def test_gateway_error_body():
    error = GatewayError(429, "Slow down.", "rate_limit_error", "rate_limit_exceeded", {"Retry-After": "3"})
    assert error.status == 429
    assert error.headers == {"Retry-After": "3"}
    assert error.body() == {
        "error": {"message": "Slow down.", "type": "rate_limit_error", "code": "rate_limit_exceeded", "param": None}
    }


async def test_schema_is_applied_and_reapplying_is_safe(client):
    assert await db.pool().fetchval("SELECT 1 FROM pg_extension WHERE extname = 'vector'") == 1
    await db.migrate()


def test_redis_keys_are_prefixed():
    assert kv.k("rl:abc") == "tomatotest:rl:abc"
