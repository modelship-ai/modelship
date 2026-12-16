"""OpenAI-compatible error models and the error-response factory."""

import json
from http import HTTPStatus
from typing import Any

from pydantic import PrivateAttr, ValidationError

from modelship.logging import get_logger, request_id_var
from modelship.openai.protocol.base import OpenAIBaseModel

logger = get_logger("openai.protocol.error")


class ErrorInfo(OpenAIBaseModel):
    message: str
    type: str
    param: str | None = None
    # OpenAI error code identifier (e.g. "context_length_exceeded"). None when we
    # haven't mapped the underlying failure to a specific OpenAI-known code.
    code: str | None = None


class ErrorResponse(OpenAIBaseModel):
    error: ErrorInfo

    # HTTP status code carried for the gateway to set on the JSONResponse. Lives
    # outside `error` because OpenAI's spec has no HTTP status field on the
    # error object — the spec exposes status purely via the HTTP layer.
    _http_status: int = PrivateAttr(default=500)


def create_error_response(
    message: str | Exception,
    err_type: str | None = None,
    status_code: HTTPStatus | int = HTTPStatus.BAD_REQUEST,
    param: str | None = None,
    code: str | None = None,
) -> ErrorResponse:
    if isinstance(message, Exception):
        exc = message
        if isinstance(exc, ValueError):
            err_type = "invalid_request_error"
            status_code = HTTPStatus.BAD_REQUEST
            param = None
        elif isinstance(exc, NotImplementedError):
            err_type = "api_error"
            status_code = HTTPStatus.NOT_IMPLEMENTED
            param = None
        else:
            err_type = "api_error"
            status_code = HTTPStatus.INTERNAL_SERVER_ERROR
            param = None
        message = str(exc)

    resp = ErrorResponse(
        error=ErrorInfo(
            message=message,
            type=err_type or ("api_error" if status_code >= 500 else "invalid_request_error"),
            code=code,
            param=param,
        )
    )
    resp._http_status = int(status_code)
    return resp


def validation_error_from_cause(cause: BaseException) -> ErrorResponse:
    # A pydantic ValidationError's .args is only () locally; once it crosses the
    # Ray pickle boundary it becomes (model_title, [line_errors], ...) — args[0]
    # would be a bare model name like "TranscriptionRequest", not a useful
    # message, so always render those through str() instead.
    if isinstance(cause, ValidationError):
        base = str(cause)
    elif cause.args:
        base = cause.args[0]
    else:
        base = str(cause)
    return create_error_response(
        message=base,
        err_type="invalid_request_error",
        status_code=HTTPStatus.BAD_REQUEST,
        param=getattr(cause, "parameter", None),
    )


ERROR_SSE_PREFIX = 'data: {"error"'


def encode_error_sse(error: ErrorResponse) -> str:
    """Encode a mid-stream `ErrorResponse` as an SSE `data:` line.

    Shared by every loader's streaming chat/responses paths — a pre-generation
    failure is returned as a plain `ErrorResponse` instead (see `BaseInfer.create_chat_completion`);
    this is only for a failure after the stream has already started.
    """
    return f"data: {json.dumps(error.model_dump(mode='json'))}\n\n"


CONTEXT_LENGTH_EXCEEDED = "context_length_exceeded"


def context_length_error(context: int, prompt_tokens: int | None = None) -> ErrorResponse:
    """OpenAI's chat refusal of a prompt that doesn't fit the model's *context* tokens, in its words with ``messages``
    as the param. *prompt_tokens* is the prompt's size when the engine said; OpenAI always names it, so without one
    the sentence that does is left out."""
    size = f" However, your messages resulted in {prompt_tokens} tokens." if prompt_tokens is not None else ""
    return create_error_response(
        f"This model's maximum context length is {context} tokens.{size} Please reduce the length of the messages.",
        status_code=HTTPStatus.BAD_REQUEST,
        param="messages",
        code=CONTEXT_LENGTH_EXCEEDED,
    )


def for_responses(error: ErrorResponse) -> ErrorResponse:
    """*error* as the Responses API words it. A loader answers a prompt that doesn't fit the way chat does, and
    OpenAI words that differently on ``/v1/responses`` (param ``input``); any other error is the same on both."""
    if error.error.code != CONTEXT_LENGTH_EXCEEDED:
        return error
    return create_error_response(
        "Your input exceeds the context window of this model. Please adjust your input and try again.",
        status_code=HTTPStatus.BAD_REQUEST,
        param="input",
        code=CONTEXT_LENGTH_EXCEEDED,
    )


def server_error(status_code: HTTPStatus | int = HTTPStatus.INTERNAL_SERVER_ERROR) -> ErrorResponse:
    return create_error_response(
        f"The server had an error processing your request (request id: {request_id_var.get()}).",
        status_code=status_code,
    )


def response_error_code(error: ErrorResponse) -> str:
    """The ``response.failed`` code for *error*: ``context_length_exceeded`` for a prompt that doesn't fit, else
    ``invalid_prompt`` when the request is at fault."""
    if error.error.code == CONTEXT_LENGTH_EXCEEDED:
        return CONTEXT_LENGTH_EXCEEDED
    return "invalid_prompt" if error._http_status < 500 else "server_error"


def client_safe(item: Any) -> Any:
    if isinstance(item, ErrorResponse):
        if item._http_status < 500:
            return item
        logger.warning("Server error replaced for the client: %s", item.error.message)
        return server_error(item._http_status)
    if isinstance(item, str) and item.startswith(ERROR_SSE_PREFIX):
        error = json.loads(item.removeprefix("data: ")).get("error") or {}
        if error.get("type") == "invalid_request_error":
            return item
        logger.warning("Server error replaced for the client: %s", error.get("message"))
        return encode_error_sse(server_error())
    if isinstance(item, dict) and item.get("type") == "response.failed":
        response = item.get("response") or {}
        error = response.get("error") or {}
        if error.get("code") in ("invalid_prompt", CONTEXT_LENGTH_EXCEEDED):
            return item
        logger.warning("Server error replaced for the client: %s", error.get("message"))
        safe = {"code": "server_error", "message": server_error().error.message}
        return {**item, "response": {**response, "error": safe}}
    return item


__all__ = [
    "CONTEXT_LENGTH_EXCEEDED",
    "ERROR_SSE_PREFIX",
    "ErrorInfo",
    "ErrorResponse",
    "client_safe",
    "context_length_error",
    "create_error_response",
    "encode_error_sse",
    "for_responses",
    "server_error",
    "validation_error_from_cause",
]
