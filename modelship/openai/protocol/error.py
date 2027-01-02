"""OpenAI-compatible error models and the error-response factory."""

import json
from http import HTTPStatus
from typing import Any

from pydantic import PrivateAttr, ValidationError

from modelship.logging import get_logger, request_id_var
from modelship.openai.protocol.base import OpenAIBaseModel
from modelship.openai.utils.openai_errors import InvalidRequestError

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
    # the engine refused a prompt longer than its context; for a realtime session, never sent to a client
    _prompt_too_long: bool = PrivateAttr(default=False)


def create_error_response(
    message: str | Exception,
    err_type: str | None = None,
    status_code: HTTPStatus | int = HTTPStatus.BAD_REQUEST,
    param: str | None = None,
    code: str | None = None,
    prompt_too_long: bool = False,
) -> ErrorResponse:
    if isinstance(message, InvalidRequestError):
        message, param, code = message.message, message.param, message.code
    elif isinstance(message, Exception):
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
    resp._prompt_too_long = prompt_too_long
    return resp


def model_not_found(model: str) -> ErrorResponse:
    """OpenAI's refusal of a model it doesn't have, and of a Responses request to a model that generates no text."""
    return create_error_response(
        f"The model `{model}` does not exist or you do not have access to it.",
        status_code=HTTPStatus.NOT_FOUND,
        code="model_not_found",
    )


def chat_not_allowed() -> ErrorResponse:
    """OpenAI's refusal of a chat request to a model that generates no text."""
    return create_error_response("You are not allowed to sample from this model", status_code=HTTPStatus.FORBIDDEN)


def embeddings_not_allowed() -> ErrorResponse:
    """OpenAI's refusal of an embeddings request to a model that makes none."""
    return create_error_response(
        "You are not allowed to generate embeddings from this model", status_code=HTTPStatus.FORBIDDEN
    )


def action_not_supported() -> ErrorResponse:
    """Our refusal of a call a model can't serve, where OpenAI's own answer isn't known."""
    return create_error_response("model does not support this action", status_code=HTTPStatus.NOT_FOUND)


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


def server_error(status_code: HTTPStatus | int = HTTPStatus.INTERNAL_SERVER_ERROR) -> ErrorResponse:
    return create_error_response(
        f"The server had an error processing your request (request id: {request_id_var.get()}).",
        status_code=status_code,
    )


# The codes a ``response.failed`` carries: the request is at fault, or the server is.
INVALID_PROMPT = "invalid_prompt"
SERVER_ERROR = "server_error"


def response_error_code(error: ErrorResponse) -> str:
    """The ``response.failed`` code for *error*: ``invalid_prompt`` when the request is at fault."""
    return INVALID_PROMPT if error._http_status < 500 else SERVER_ERROR


def failure_error_response(code: str, message: str) -> ErrorResponse:
    """The error a ``response.failed`` of *code* and *message* is, the inverse of :func:`response_error_code`: a
    refused prompt is an ``invalid_request_error``, anything else a ``server_error``."""
    refused = code == INVALID_PROMPT
    return create_error_response(
        message,
        err_type="invalid_request_error" if refused else SERVER_ERROR,
        status_code=HTTPStatus.BAD_REQUEST if refused else HTTPStatus.INTERNAL_SERVER_ERROR,
        code=code,
    )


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
        if error.get("code") == INVALID_PROMPT:
            return item
        logger.warning("Server error replaced for the client: %s", error.get("message"))
        safe = {"code": SERVER_ERROR, "message": server_error().error.message}
        return {**item, "response": {**response, "error": safe}}
    return item


__all__ = [
    "ERROR_SSE_PREFIX",
    "INVALID_PROMPT",
    "SERVER_ERROR",
    "ErrorInfo",
    "ErrorResponse",
    "client_safe",
    "create_error_response",
    "encode_error_sse",
    "failure_error_response",
    "server_error",
    "validation_error_from_cause",
]
