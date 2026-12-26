"""The gateway's FastAPI app: CORS, the request body limit and how errors are rendered. ``ModelshipAPI`` mounts its
routes on :data:`app`."""

from __future__ import annotations

import os
from http import HTTPStatus

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from starlette.datastructures import Headers
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Receive, Scope, Send

from modelship.logging import get_logger
from modelship.openai.protocol import create_error_response, server_error
from modelship.openai.replies import as_error_response, error_reply
from modelship.openai.utils.validation_errors import to_invalid_request
from modelship.utils import random_uuid

logger = get_logger("api")

_DEFAULT_MAX_BODY_BYTES = 50 * 1024 * 1024  # 50 MB


def max_body_bytes() -> int:
    """The largest request body the gateway takes, ``MSHIP_MAX_REQUEST_BODY_BYTES`` when set."""
    return int(os.environ.get("MSHIP_MAX_REQUEST_BODY_BYTES", _DEFAULT_MAX_BODY_BYTES))


class PayloadSizeLimitMiddleware:
    """Refuses a request whose body is larger than *max_bytes* with a 413. A plain ASGI middleware: Starlette's
    ``BaseHTTPMiddleware`` ends a reply's body normally when the app breaks off halfway, which hides from the client
    that its audio file is cut short."""

    def __init__(self, app: ASGIApp, max_bytes: int = _DEFAULT_MAX_BODY_BYTES):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and int(Headers(scope=scope).get("content-length", 0)) > self.max_bytes:
            error = create_error_response(
                f"Request body too large (limit: {self.max_bytes} bytes)",
                status_code=HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            )
            await error_reply(error)(scope, receive, send)
            return
        await self.app(scope, receive, send)


def build_app():
    # Runs at import time in both the driver process (binding the deployment) and
    # each replica process — before ModelshipAPI.__init__'s configure_logging() call
    # — so it must stay logging-free; ModelshipAPI.__init__ logs the outcome below instead.
    app = FastAPI()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(PayloadSizeLimitMiddleware, max_bytes=max_body_bytes())

    @app.exception_handler(RequestValidationError)
    async def log_validation_error(request: Request, exc: RequestValidationError):
        refusal = to_invalid_request(exc.errors(), request.query_params if exc.body is None else exc.body)
        logger.warning("%s %s -> 400: %s", request.method, request.url.path, refusal)
        return error_reply(create_error_response(refusal))

    # Starlette's own class, which FastAPI's and GatewayError extend: its router raises it for an unknown path or method
    @app.exception_handler(HTTPException)
    async def log_http_exception(request: Request, exc: HTTPException):
        logger.warning("%s %s -> %s: %s", request.method, request.url.path, exc.status_code, exc.detail)
        return error_reply(as_error_response(exc), exc.headers)

    @app.exception_handler(Exception)
    async def log_unhandled_exception(request: Request, exc: Exception):
        # imported here: Serve pickles the app with its handlers, and a ContextVar can't be pickled
        from modelship.logging import request_id_var

        request_id_var.set(request_id_var.get() or random_uuid())
        logger.exception("%s %s -> 500: %s", request.method, request.url.path, exc)
        return error_reply(server_error())

    return app


app = build_app()


__all__ = ["PayloadSizeLimitMiddleware", "app", "build_app", "max_body_bytes"]
