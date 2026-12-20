"""The gateway's FastAPI app: CORS, the request body limit and how errors are rendered. ``ModelshipAPI`` mounts its
routes on :data:`app`."""

from __future__ import annotations

import os
from http import HTTPStatus

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp

from modelship.logging import get_logger
from modelship.openai.gateway_call import GatewayError
from modelship.openai.protocol import create_error_response, server_error
from modelship.openai.replies import error_reply
from modelship.openai.utils.openai_errors import first_problem
from modelship.utils import random_uuid

logger = get_logger("api")

_DEFAULT_MAX_BODY_BYTES = 50 * 1024 * 1024  # 50 MB


def max_body_bytes() -> int:
    """The largest request body the gateway takes, ``MSHIP_MAX_REQUEST_BODY_BYTES`` when set."""
    return int(os.environ.get("MSHIP_MAX_REQUEST_BODY_BYTES", _DEFAULT_MAX_BODY_BYTES))


class PayloadSizeLimitMiddleware(BaseHTTPMiddleware):
    def __init__(self, app: ASGIApp, max_bytes: int = _DEFAULT_MAX_BODY_BYTES):
        super().__init__(app)
        self.max_bytes = max_bytes

    async def dispatch(self, request: Request, call_next):
        content_length = request.headers.get("content-length")
        if content_length is not None and int(content_length) > self.max_bytes:
            return JSONResponse(
                status_code=413,
                content={"detail": f"Request body too large (limit: {self.max_bytes} bytes)"},
            )
        return await call_next(request)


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
        found = first_problem(exc.errors(), drop=1)
        logger.warning("%s %s -> 400: %s", request.method, request.url.path, found.message)
        return error_reply(
            create_error_response(found.message, status_code=HTTPStatus.BAD_REQUEST, param=found.param, code=found.code)
        )

    @app.exception_handler(GatewayError)
    async def log_gateway_error(request: Request, exc: GatewayError):
        # MRO-based lookup means this wins over the plain-HTTPException handler below.
        logger.warning("%s %s -> %s: %s", request.method, request.url.path, exc.status_code, exc.detail)
        if exc.err is not None:
            return error_reply(exc.err)
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

    @app.exception_handler(HTTPException)
    async def log_http_exception(request: Request, exc: HTTPException):
        logger.warning("%s %s -> %s: %s", request.method, request.url.path, exc.status_code, exc.detail)
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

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
