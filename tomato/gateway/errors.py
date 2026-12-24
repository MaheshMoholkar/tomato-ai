"""Errors the gateway returns to callers, in OpenAI's error envelope so that
existing OpenAI SDKs raise their normal exception types (RateLimitError etc.)."""
from fastapi import Request
from fastapi.responses import JSONResponse


def envelope(message: str, type: str, code: str) -> dict:
    return {"error": {"message": message, "type": type, "code": code, "param": None}}


class GatewayError(Exception):
    def __init__(self, status: int, message: str, type: str, code: str, headers: dict | None = None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.type = type
        self.code = code
        self.headers = headers or {}

    def body(self) -> dict:
        return envelope(self.message, self.type, self.code)


async def gateway_error_handler(request: Request, error: GatewayError) -> JSONResponse:
    return JSONResponse(error.body(), status_code=error.status, headers=error.headers)
