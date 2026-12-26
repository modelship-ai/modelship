"""Turning what a model's handle call sends into the gateway's HTTP reply: an error, a whole response, or a stream of
SSE frames or of an audio file's bytes. The gateway's routes reply through :func:`reply`."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Mapping
from typing import Any

from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel
from starlette.exceptions import HTTPException

from modelship.logging import get_logger
from modelship.metrics import STREAM_CHUNKS_TOTAL, RequestTracker
from modelship.openai.gateway_call import GatewayError
from modelship.openai.protocol import (
    ERROR_SSE_PREFIX,
    TERMINAL_EVENT_TYPES,
    ErrorResponse,
    SpeechAudio,
    create_error_response,
    encode_error_sse,
    encode_sse_event,
    failure_event_from_frames,
    server_error,
)
from modelship.openai.protocol.responses.streaming import RESPONSE_FAILED_SSE_PREFIX, with_error_event
from modelship.openai.utils.remote_stream import validation_error_of

logger = get_logger("api")

# A whole reply's own rendering, which may refuse it; transcripts render their text formats this way.
Render = Callable[[Any], Response | ErrorResponse]

# The SSE frames that end a stream which failed after its first frame went out: given the model, the stream's first
# frame and its last one.
FailureFrames = Callable[[str, Any, Any], list[str]]

_FINAL_SSE_PREFIXES = ("data: [DONE]", *(f"event: {kind}\n" for kind in TERMINAL_EVENT_TYPES))


def error_reply(error: ErrorResponse, headers: Mapping[str, str] | None = None) -> JSONResponse:
    """*error* as an HTTP reply with its own status, and *headers*."""
    return JSONResponse(content=error.model_dump(mode="json"), status_code=error._http_status, headers=headers)


def as_error_response(exc: HTTPException) -> ErrorResponse:
    """*exc* in OpenAI's error shape."""
    if isinstance(exc, GatewayError):
        return exc.err
    return create_error_response(str(exc.detail), status_code=exc.status_code)


def plain_failure_frames(model: str, first: Any, last: Any) -> list[str]:
    """A bare ``data:`` error object, which every endpoint but ``/v1/responses`` ends a failed stream with. The
    message is generic; the details go to the server log."""
    return [encode_error_sse(server_error())]


def responses_failure_frames(model: str, first: Any, last: Any) -> list[str]:
    """The ``error`` event and a typed ``response.failed`` rebuilt from the frames already sent, each its own frame:
    the first carries the response's envelope, the last its sequence number."""
    failed = failure_event_from_frames(first, last, server_error().error.message, model=model)
    return [encode_sse_event(event) for event in with_error_event(failed)]


def log_inference_error(operation: str, model: str, error: ErrorResponse) -> None:
    logger.info(
        "Inference error endpoint=%s model=%s type=%s code=%s param=%s message=%.200s",
        operation,
        model,
        error.error.type,
        error.error.code,
        error.error.param,
        error.error.message,
    )


async def await_first(stream, model: str) -> tuple[Any, str | None]:
    """*stream*'s first item, or the error reply and error type for a call that failed before it: a refusal the
    replica raised as a validation error, or anything else as unhandled."""
    try:
        return await stream.__anext__(), None
    except Exception as e:
        # also a failure creating the generator or before its first item
        error = validation_error_of(e)
        if error is not None:
            logger.info("Validation error for model=%s: %s", model, error.error.message)
            return error_reply(error), "validation_error"
        logger.exception("Initial response generation failed for model=%s", model)
        return error_reply(server_error()), "unhandled"


async def reply(
    stream,
    tracker: RequestTracker,
    *,
    render: Render | None = None,
    failure: FailureFrames = plain_failure_frames,
) -> Response:
    """The HTTP reply to a handle call's *stream*, judged by its first item, with the request's outcome recorded on
    *tracker*: an error, a whole response (rendered by *render* when given), a speech's audio file sent as it is
    generated, or a stream of SSE frames, which closes with *failure*'s frames when it breaks. A stream records its own
    end. *stream* is untyped because Ray's stub types ``remote()`` as a response or a generator."""
    model, operation = tracker.model, tracker.operation
    first, error_type = await await_first(stream, model)
    if error_type is not None:
        tracker.finish("error", error_type)
        return first

    match first:
        case ErrorResponse():
            tracker.finish("error", "inference_error")
            log_inference_error(operation, model, first)
            return error_reply(first)
        case Response():
            tracker.finish("ok")
            return first
        case SpeechAudio():
            audio = (piece.audio async for piece in stream)
            return StreamingResponse(content=_relay(first.audio, audio, tracker), media_type=first.media_type)
        case BaseModel() if render is not None:
            rendered = render(first)
            if isinstance(rendered, ErrorResponse):
                tracker.finish("error", "invalid_request")
                return error_reply(rendered)
            tracker.finish("ok")
            return rendered
        case BaseModel():
            tracker.finish("ok")
            return JSONResponse(content=first.model_dump(mode="json"))
        case _:
            return StreamingResponse(content=_relay(first, stream, tracker, failure), media_type="text/event-stream")


async def _relay(first: Any, rest: AsyncIterator[Any], tracker: RequestTracker, failure: FailureFrames | None = None):
    """*first* then *rest*, counting each chunk and recording the stream's end on *tracker*. A stream that breaks after
    its headers went out can't change its status: SSE ends with *failure*'s frames and ``[DONE]``. With no *failure*,
    for an audio file, which has no room for an error, it raises, so the server drops the connection and the client
    sees that the file is cut short."""
    model = tracker.model
    last = first
    status, error_type, cause = "ok", None, None
    try:
        STREAM_CHUNKS_TOTAL.inc(tags={"model": model})
        if _is_failure_chunk(first):
            status, error_type = "error", "stream_error"
        tracker.chunk_sent(_is_final_chunk(first))
        yield first
        async for chunk in rest:
            STREAM_CHUNKS_TOTAL.inc(tags={"model": model})
            if _is_failure_chunk(chunk):
                status, error_type = "error", "stream_error"
            last = chunk
            tracker.chunk_sent(_is_final_chunk(chunk))
            yield chunk
    except Exception as exc:
        status, error_type, cause = "error", "stream_error", exc
        logger.exception("stream failed mid-response endpoint=%s model=%s", tracker.operation, model)
        if failure is None:
            raise
        for error_chunk in failure(model, first, last):
            tracker.chunk_sent(_is_final_chunk(error_chunk))
            yield error_chunk
        tracker.chunk_sent(final=True)
        yield "data: [DONE]\n\n"
    except BaseException as exc:
        cause = exc
        if status == "ok":
            status, error_type = "cancelled", None
        raise
    finally:
        tracker.finish(status, error_type, cause)


def _is_failure_chunk(chunk: Any) -> bool:
    return isinstance(chunk, str) and chunk.startswith((ERROR_SSE_PREFIX, RESPONSE_FAILED_SSE_PREFIX))


def _is_final_chunk(chunk: Any) -> bool:
    return isinstance(chunk, str) and chunk.startswith(_FINAL_SSE_PREFIXES)


__all__ = [
    "FailureFrames",
    "Render",
    "as_error_response",
    "await_first",
    "error_reply",
    "log_inference_error",
    "plain_failure_frames",
    "reply",
    "responses_failure_frames",
]
