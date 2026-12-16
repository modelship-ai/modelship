import asyncio
import contextlib
import os
import struct
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Awaitable, Callable, Coroutine
from dataclasses import dataclass
from typing import Any, NoReturn, TypeVar

from pydantic import ValidationError
from ray import serve
from ray.exceptions import RayActorError

from modelship.infer import infer_config
from modelship.infer.infer_config import ModelshipModelConfig, RawRequestProxy
from modelship.logging import TRACE, get_logger
from modelship.metrics import TIME_TO_FIRST_TOKEN_SECONDS
from modelship.openai.protocol import (
    CONTEXT_LENGTH_EXCEEDED,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionStreamResponse,
    EmbeddingRequest,
    ErrorInfo,
    ErrorResponse,
    ImageEditRequest,
    ImageGenerationRequest,
    ImageGenerationResponse,
    ImageVariationRequest,
    RawSpeechResponse,
    ResponseObject,
    ResponsesRequest,
    SpeechRequest,
    SttCapabilities,
    SttStreamOptions,
    SttStreamText,
    TranscriptionRequest,
    TranscriptionResponse,
    TranscriptionResponseVerbose,
    TranslationRequest,
    TranslationResponse,
    TranslationResponseVerbose,
    create_error_response,
    for_responses,
    response_error_code,
)
from modelship.openai.protocol.responses.adapter import UnsupportedResponsesFeatureError, responses_request_to_chat
from modelship.openai.protocol.responses.streaming import ResponsesStreamTranslator
from modelship.openai.utils.chat import UnsupportedContentError, normalize_chat_messages, truncate_messages_to_fit
from modelship.openai.utils.responses import responses_validation_error
from modelship.utils import base_request_id
from modelship.utils.downloads import locked_download
from modelship.utils.sources import ModelDownloadError, ModelSourceError, PinnedSource

logger = get_logger("infer")

_NOT_SUPPORTED = ErrorResponse(
    error=ErrorInfo(message="model does not support this action", type="invalid_request_error")
)
_NOT_SUPPORTED._http_status = 404

# 44-byte WAV header + 2 bytes of silence (one 16-bit sample at 16 kHz mono)
_MINIMAL_WAV_HEADER = struct.pack(
    "<4sI4s4sIHHIIHH4sI",
    b"RIFF",
    36 + 2,
    b"WAVE",  # RIFF chunk
    b"fmt ",
    16,
    1,
    1,
    16000,
    32000,
    2,
    16,  # fmt sub-chunk: PCM, mono, 16 kHz, 16-bit
    b"data",
    2,  # data sub-chunk: 2 bytes
)
MINIMAL_WAV = _MINIMAL_WAV_HEADER + b"\x00\x00"

_DISCONNECT_POLL_INTERVAL_S = 0.1

T = TypeVar("T")

TokenCounter = Callable[[list[dict]], Awaitable[int]]


@dataclass(frozen=True)
class ContentSupport:
    """The chat content parts a loaded model takes besides text; `normalize_chat_messages`
    refuses the others."""

    image: bool
    audio: bool


async def _failed_stream(
    request: ResponsesRequest, error: ErrorResponse, response_id: str | None
) -> AsyncGenerator[dict[str, Any], None]:
    """The events of a response that fails before it says anything: created, then failed with *error*."""
    translator = ResponsesStreamTranslator(request, response_id=response_id)
    for event in translator.start():
        yield event
    for event in translator.fail(error.error.message, response_error_code(error)):
        yield event


class ClientDisconnectedError(Exception):
    """Raised by `BaseInfer.run_cancellable` when the client disconnects before
    the guarded work finishes."""


async def _download_companion(pinned: PinnedSource, model_name: str, label: str) -> str:
    """Downloads a llama_server model's second GGUF, whose config key is *label*, and returns its path."""
    try:
        path = await locked_download(pinned, model_name)
    except ModelSourceError:
        raise
    except Exception as e:
        raise ModelDownloadError(f"Failed to download {label} for '{model_name}': {e}") from e
    logger.info("Downloaded %s for '%s' -> %s", label, model_name, path)
    return path


class BaseInfer[Prepared](ABC):
    def __init__(self, model_config: ModelshipModelConfig):
        self.model_config = model_config
        # request_id -> local event, set by the shared disconnect pump below.
        # One pump per replica (this instance) amortizes disconnect polling
        # across every request the replica is currently serving, instead of
        # each request polling the DisconnectRegistry actor independently.
        self._watched: dict[str, asyncio.Event] = {}
        self._pump_task: asyncio.Task[None] | None = None
        # DeployCoordinator handle, resolved on first use.
        self._coordinator: Any = None
        self._exclusive = asyncio.Lock()

    @staticmethod
    async def ensure_downloaded(model_config: ModelshipModelConfig) -> None:
        """Actor-side hook: download (or confirm already-cached) this
        deployment's model weights, then stamp the final path(s) onto
        `model_config`. Called before the loader is constructed, since
        preflight needs the file on disk during the loader's own `__init__`.

        Downloads hold a cluster-wide lease (see `locked_download`).
        Failures are wrapped in `ModelDownloadError` so they classify
        as transient (retried), except `ModelSourceError`, which
        stays fatal. Idempotent once `_resolved_path` is set."""
        if model_config._pinned_source is not None and model_config._resolved_path is None:
            try:
                model_config._resolved_path = await locked_download(model_config._pinned_source, model_config.name)
            except ModelSourceError:
                raise
            except Exception as e:
                raise ModelDownloadError(f"Failed to download model for '{model_config.name}': {e}") from e
            logger.info("Downloaded '%s' -> %s", model_config.name, model_config._resolved_path)

        if model_config._pinned_vad is not None and model_config._resolved_vad is None:
            try:
                model_config._resolved_vad = await locked_download(model_config._pinned_vad, model_config.name)
            except ModelSourceError:
                raise
            except Exception as e:
                raise ModelDownloadError(f"Failed to download the VAD model for '{model_config.name}': {e}") from e

        llama_cfg = model_config.llama_server_config
        if llama_cfg is not None and llama_cfg._pinned_mmproj is not None:
            # Overwrites the public `mmproj` field with the final path.
            # Clearing the pin makes a second call a no-op.
            llama_cfg.mmproj = await _download_companion(llama_cfg._pinned_mmproj, model_config.name, "mmproj")
            llama_cfg._pinned_mmproj = None

        spec = llama_cfg.spec if llama_cfg is not None else None
        if spec is not None and spec._pinned_draft_model is not None:
            spec.draft_model = await _download_companion(spec._pinned_draft_model, model_config.name, "draft_model")
            spec._pinned_draft_model = None

    async def run_blocking(self, fn: Callable[[threading.Event], T], *, exclusive: bool = True) -> T:
        if exclusive:
            await self._exclusive.acquire()
        stop = threading.Event()
        inner = asyncio.get_running_loop().run_in_executor(None, fn, stop)

        def finished(_inner: asyncio.Future[T]) -> None:
            if exclusive:
                self._exclusive.release()
            if stop.is_set() and not inner.cancelled() and (exc := inner.exception()) is not None:
                logger.debug("stopped work ended with %r", exc)

        inner.add_done_callback(finished)
        try:
            return await asyncio.shield(inner)
        except asyncio.CancelledError:
            stop.set()
            raise

    async def stream_blocking(
        self, fn: Callable[[Callable[[T], Any], threading.Event], Any], *, exclusive: bool = True
    ) -> AsyncGenerator[T, None]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[Any] = asyncio.Queue()
        done = object()

        def run(stop: threading.Event) -> None:
            try:
                fn(lambda item: loop.call_soon_threadsafe(queue.put_nowait, item), stop)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, done)

        worker = asyncio.ensure_future(self.run_blocking(run, exclusive=exclusive))
        try:
            while (item := await queue.get()) is not done:
                yield item
            await worker
        finally:
            worker.cancel()

    async def run_cancellable(self, work: Coroutine[Any, Any, T], raw_request: RawRequestProxy) -> T:
        """Run `work` to completion, or cancel it and raise `ClientDisconnectedError`
        if the client disconnects first.

        Cancelling the task is often sufficient by itself — e.g. vLLM's
        `AsyncLLM.generate()` aborts its own engine-side request when its
        consuming task is cancelled, needing no extra cleanup here. Loaders
        whose engine needs cleanup beyond task cancellation (freeing a
        connection/slot, etc.) should override `on_generation_aborted`.
        """
        event = self._watch_disconnect(raw_request)
        task = asyncio.ensure_future(work)
        watch = asyncio.ensure_future(event.wait())
        try:
            done, _pending = await asyncio.wait({task, watch}, return_when=asyncio.FIRST_COMPLETED)
            if task in done:
                return task.result()
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            await self.on_generation_aborted()
            raise ClientDisconnectedError
        finally:
            # Unconditional, regardless of how the try exits — including this
            # coroutine's own task being cancelled from outside (e.g. replica
            # shutdown) while suspended in asyncio.wait above, which otherwise
            # leaves `task` (the actual inference work) running unobserved.
            watch.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await watch
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            self._unwatch_disconnect(raw_request)

    async def run_cancellable_stream(
        self, work: AsyncGenerator[T, None], raw_request: RawRequestProxy
    ) -> AsyncGenerator[T, None]:
        """Streaming counterpart of `run_cancellable`.

        Races each pulled item against the same disconnect signal: cancelling
        the in-flight `__anext__()` call delivers `CancelledError` straight into
        `work`'s currently-suspended frame (and transitively into whatever it's
        awaiting, e.g. an engine's own generator), the same way cancelling a
        plain task does for `run_cancellable`. The `finally` block's `aclose()`
        is what actually guarantees `work` is closed on every exit path —
        including the consumer closing *this* generator early (`GeneratorExit`
        propagating out of the `yield`), which the disconnect branch's own
        `aclose()` above doesn't cover. It's a defensive no-op wherever `work`
        already self-terminated.

        `next_item` is tracked outside the loop so `finally` can reach it: if
        this generator is torn down (cancelled or `aclose()`d) while suspended
        in the `asyncio.wait` below rather than at the `yield`, `next_item`'s
        `__anext__()` call is still in flight and still owns `work`'s frame —
        calling `work.aclose()` before that settles raises `RuntimeError:
        aclose(): asynchronous generator is already running`. It must be
        cancelled and awaited first, same as the disconnect branch above does.
        """
        event = self._watch_disconnect(raw_request)
        watch = asyncio.ensure_future(event.wait())
        next_item: asyncio.Task[T] | None = None
        try:
            while True:
                next_item = asyncio.ensure_future(work.__anext__())
                done, _pending = await asyncio.wait({next_item, watch}, return_when=asyncio.FIRST_COMPLETED)
                if next_item in done:
                    try:
                        item = next_item.result()
                    except StopAsyncIteration:
                        return
                    yield item
                    continue
                next_item.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await next_item
                await work.aclose()
                await self.on_generation_aborted()
                raise ClientDisconnectedError
        finally:
            watch.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await watch
            self._unwatch_disconnect(raw_request)
            if next_item is not None and not next_item.done():
                next_item.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await next_item
            await work.aclose()

    async def _stream_responses(
        self,
        request: ResponsesRequest,
        chunks: AsyncGenerator[ChatCompletionStreamResponse, None],
        *,
        request_id: str,
        raw_request: RawRequestProxy,
        client_error: Callable[[Exception], ErrorResponse | None] = lambda _exc: None,
        response_id: str | None = None,
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Drive a Responses event stream: start() -> process() per chunk ->
        finish()/fail(). Yields plain event dicts; SSE/WS framing happens at the
        transport edge. `chunks.aclose()` in `finally` is required since closing
        this generator early doesn't propagate into `chunks` otherwise. `response_id`,
        when given, pins the id instead of the translator minting its own.
        """
        translator = ResponsesStreamTranslator(request, response_id=response_id)
        chunks = self._observe_first_token(chunks, raw_request)
        try:
            for event in translator.start():
                yield event
            try:
                async for chunk in chunks:
                    for event in translator.process(chunk):
                        yield event
            except ClientDisconnectedError:
                logger.info("responses request %s aborted: client disconnected", request_id)
                return
            except Exception as exc:
                error = client_error(exc)
                if error is None:
                    logger.exception("responses request %s failed mid-stream", request_id)
                    message, code = "Internal error during generation", "server_error"
                else:
                    error = for_responses(error)
                    message, code = error.error.message, response_error_code(error)
                for event in translator.fail(message, code):
                    yield event
                return
            for event in translator.finish():
                yield event
        finally:
            await chunks.aclose()

    async def _observe_first_token(
        self, chunks: AsyncGenerator[ChatCompletionStreamResponse, None], raw_request: RawRequestProxy
    ) -> AsyncGenerator[ChatCompletionStreamResponse, None]:
        observed = raw_request.request_id is None
        try:
            async for chunk in chunks:
                if not observed and any(
                    c.delta.content or c.delta.reasoning or c.delta.tool_calls for c in chunk.choices
                ):
                    observed = True
                    TIME_TO_FIRST_TOKEN_SECONDS.observe(
                        time.monotonic() - raw_request.received_at, tags={"model": self.model_config.name}
                    )
                yield chunk
        finally:
            await chunks.aclose()

    async def on_generation_aborted(self) -> None:
        """Hook for loaders whose engine needs cleanup beyond task cancellation
        when `run_cancellable` aborts a request on client disconnect. No-op by
        default — most engines are naturally cleaned up by cancellation alone
        (or, like a blocking call already running in a thread pool, can't be
        interrupted early regardless of what happens here)."""
        return None

    def _watch_disconnect(self, raw_request: RawRequestProxy) -> asyncio.Event:
        """Register `raw_request` with the shared per-replica disconnect pump and
        return a local event that fires once it disconnects. Unwatchable proxies
        (no registry/id — e.g. an internal warmup request) get an event that
        simply never fires, matching `is_disconnected()`'s "always connected"
        behavior for them.
        """
        event = asyncio.Event()
        if not raw_request.is_watchable:
            return event
        assert raw_request.request_id is not None
        self._watched[raw_request.request_id] = event
        if self._pump_task is None or self._pump_task.done():
            self._pump_task = asyncio.ensure_future(self._disconnect_pump())
        return event

    def _unwatch_disconnect(self, raw_request: RawRequestProxy) -> None:
        """Drop `raw_request` from the pump's watch set. Stops the pump once
        nothing is left to poll, rather than leaving it spinning idle. Mirrors
        `_watch_disconnect`'s `is_watchable` guard — an unwatchable proxy was
        never registered, so there's nothing to remove."""
        if not raw_request.is_watchable:
            return
        assert raw_request.request_id is not None
        self._watched.pop(raw_request.request_id, None)
        if not self._watched and self._pump_task is not None:
            self._pump_task.cancel()
            self._pump_task = None

    async def _disconnect_pump(self) -> None:
        """One background poller per replica, shared by every in-flight request's
        `run_cancellable`/`run_cancellable_stream` call. Batches what would
        otherwise be one DisconnectRegistry RPC per request per poll interval
        into a single `is_set_many` RPC per interval, fanning results out to
        each request's local event.
        """
        while self._watched:
            disconnected = await self._poll_disconnected_ids(list(self._watched))
            for request_id in disconnected:
                event = self._watched.get(request_id)
                if event is not None:
                    event.set()
            await asyncio.sleep(_DISCONNECT_POLL_INTERVAL_S)

    @staticmethod
    async def _poll_disconnected_ids(request_ids: list[str]) -> list[str]:
        """Injectable seam for `_disconnect_pump`: which of `request_ids` are
        disconnected right now, per the shared DisconnectRegistry. Degrades to
        "none disconnected" on any failure, not just a dead actor — this pump is
        shared by every concurrent request on the replica, so letting an
        unhandled exception escape would silently kill disconnect detection for
        all of them at once (until a later request happens to restart the pump),
        not just break one request's poll the way the old per-request loop did.
        """
        try:
            return await infer_config.get_disconnect_registry().is_set_many.remote(request_ids)
        except RayActorError:
            logger.warning("Disconnect registry unavailable; assuming clients connected")
            infer_config.reset_disconnect_registry()
            return []
        except Exception as exc:
            logger.warning("Unexpected error polling disconnect registry; assuming clients connected: %r", exc)
            return []

    def backend_died(self, reason: str) -> NoReturn:
        """Report the death to the deploy coordinator, then kill this replica.
        Never returns; a failed report is logged and exits anyway.

        The report is submitted, not awaited: Serve retries an ActorDiedError, so
        time spent alive with a dead backend turns that retry into a client 502."""
        try:
            config = self.model_config
            ceiling = config.autoscaling_config.max_replicas if config.autoscaling_config else config.num_replicas
            if (coordinator := self._deploy_coordinator()) is None:
                logger.error("No deploy coordinator to report the backend death of '%s' to", config.name)
            else:
                context = serve.get_replica_context()
                coordinator.report_replica_death.remote(context.app_name, ceiling, reason, context.replica_id.unique_id)
        except Exception:
            logger.exception("Failed to report backend death for '%s'", self.model_config.name)
        logger.error("Exiting actor for '%s': %s", self.model_config.name, reason)
        os._exit(1)

    def _deploy_coordinator(self):
        if self._coordinator is None:
            from modelship.deploy.deploy_coordinator import find_coordinator

            self._coordinator = find_coordinator()
        return self._coordinator

    @abstractmethod
    def shutdown(self) -> None:
        """Synchronously release resources (engine processes, GPU memory, etc.).

        Called during graceful teardown. Subclasses must implement to clean up
        loader-specific resources.
        """

    @abstractmethod
    async def start(self) -> None: ...

    @abstractmethod
    async def warmup(self) -> None:
        """Run a minimal inference pass to warm up the model (CUDA kernels, caches, etc.).

        Subclasses should override this to send a tiny dummy request through
        their actual inference path. The default is a no-op for loaders that
        don't need warmup.
        """

    async def create_chat_completion(
        self, request: ChatCompletionRequest, raw_request: RawRequestProxy
    ) -> ErrorResponse | ChatCompletionResponse | AsyncGenerator[str, None]:
        """Prepare the request, then dispatch to the loader's stream/no-stream seam.

        `_prepare_chat` is the single place a loader shapes/renders the request and
        can fail — a pre-generation failure (bad content, context overflow, ...)
        comes back here as a plain `ErrorResponse`, matching `create_response` and
        OpenAI's own behavior: a streaming request that fails before any token is
        produced gets a normal HTTP 4xx JSON body, not a `200` SSE stream carrying
        an error chunk. The streaming seam may refuse the request too, when its engine
        rejects it before sending anything.
        """
        # A chat template renders the tools whatever the tool_choice.
        if request.tool_choice == "none" and request.tools:
            request = request.model_copy(update={"tools": None})
        prepared = await self._prepare_chat(request, raw_request)
        if isinstance(prepared, ErrorResponse):
            return prepared
        if request.stream:
            return await self._create_chat_completion_stream(request, prepared, raw_request)
        return await self._create_chat_completion_no_stream(request, prepared, raw_request)

    async def create_response(
        self, request: ResponsesRequest, raw_request: RawRequestProxy, *, response_id: str | None = None
    ) -> ErrorResponse | ResponseObject | AsyncGenerator[dict[str, Any], None]:
        """Responses counterpart of `create_chat_completion` — see its docstring.
        `response_id`, when given, is threaded to the streaming seam (unused on
        non-stream: a background run always sets `stream=True`)."""
        prepared = await self._prepare_responses(request, raw_request)
        if isinstance(prepared, ErrorResponse):
            return self._refused(request, prepared, response_id)
        if request.stream:
            result = await self._create_response_stream(request, prepared, raw_request, response_id=response_id)
        else:
            result = await self._create_response_no_stream(request, prepared, raw_request)
        return self._refused(request, result, response_id) if isinstance(result, ErrorResponse) else result

    @staticmethod
    def _refused(
        request: ResponsesRequest, error: ErrorResponse, response_id: str | None
    ) -> ErrorResponse | AsyncGenerator[dict[str, Any], None]:
        """What a Responses request the loader refused gets: *error* in the words OpenAI uses on this endpoint. A
        streamed request whose prompt doesn't fit is a stream that fails at once, as OpenAI answers it, not an HTTP
        error."""
        error = for_responses(error)
        if request.stream and error.error.code == CONTEXT_LENGTH_EXCEEDED:
            return _failed_stream(request, error, response_id)
        return error

    async def _prepare_chat(
        self, request: ChatCompletionRequest, raw_request: RawRequestProxy
    ) -> ErrorResponse | Prepared:
        """Normalize a chat request's content and build it into what the loader's
        stream/no-stream seams need (`_build_chat`)."""
        if not self._accepts_chat():
            return _NOT_SUPPORTED
        request_id = f"chat-{base_request_id(raw_request)}"
        messages = self._normalize(request, request_id)
        if isinstance(messages, ErrorResponse):
            return messages
        return await self._build_chat(request.model_copy(update={"messages": messages}), raw_request)

    async def _prepare_responses(
        self, request: ResponsesRequest, raw_request: RawRequestProxy
    ) -> ErrorResponse | Prepared:
        """Responses counterpart of `_prepare_chat`: converts the request to chat,
        normalizes it, drops its oldest messages to fit the context under
        `truncation: "auto"`, then builds it the same way."""
        if not self._accepts_chat():
            return _NOT_SUPPORTED
        try:
            chat_request = responses_request_to_chat(request)
        except UnsupportedResponsesFeatureError as e:
            return create_error_response(e)
        except ValidationError as e:
            return responses_validation_error(e)
        chat_request.stream = bool(request.stream)
        request_id = f"resp-{base_request_id(raw_request)}"
        messages = self._normalize(chat_request, request_id)
        if isinstance(messages, ErrorResponse):
            return messages
        chat_request = chat_request.model_copy(update={"messages": messages})
        if request.truncation == "auto":
            truncated = await self._truncate(chat_request, request.max_output_tokens, request_id)
            chat_request = chat_request.model_copy(update={"messages": truncated})
        return await self._build_chat(chat_request, raw_request)

    def _normalize(self, request: ChatCompletionRequest, request_id: str) -> ErrorResponse | list[dict]:
        logger.log(
            TRACE,
            "request %s: messages=%s tools=%s tool_choice=%s",
            request_id,
            request.messages,
            request.tools,
            request.tool_choice,
        )
        support = self._content_support()
        try:
            return normalize_chat_messages(request.messages, supports_image=support.image, supports_audio=support.audio)
        except UnsupportedContentError as e:
            logger.warning("request %s rejected: %s", request_id, e)
            return create_error_response(e)

    async def _truncate(
        self, request: ChatCompletionRequest, max_output_tokens: int | None, request_id: str
    ) -> list[dict]:
        """Drop the oldest messages until the prompt leaves `max_output_tokens`, at
        least one token, of the context. When the context or a count can't be had,
        the messages go out whole and the engine refuses a prompt that doesn't fit."""
        messages: list[dict] = request.messages
        context = self._context_length()
        if context is None:
            logger.warning("request %s: truncation skipped (context size unknown)", request_id)
            return messages
        budget = context - max(max_output_tokens or 0, 1)
        try:
            return await truncate_messages_to_fit(messages, budget, self._token_counter(request))
        except Exception as e:
            logger.warning("request %s: truncation skipped (%s)", request_id, e)
            return messages

    def _accepts_chat(self) -> bool:
        """Whether this loader serves chat and Responses requests right now. Default:
        never, so `_prepare_chat` and `_prepare_responses` answer unsupported."""
        return False

    def _content_support(self) -> ContentSupport:
        """The content parts the model takes. Required once `_accepts_chat` is true."""
        raise NotImplementedError

    def _context_length(self) -> int | None:
        """Tokens one request's prompt and output share, or None when unknown."""
        return None

    def _token_counter(self, request: ChatCompletionRequest) -> TokenCounter:
        """Counts the prompt tokens `request`'s template renders for a list of
        messages. It may raise; `_truncate` then sends the messages whole."""
        raise NotImplementedError

    async def _build_chat(
        self, request: ChatCompletionRequest, raw_request: RawRequestProxy
    ) -> ErrorResponse | Prepared:
        """Build a normalized chat request into the seams' `Prepared`, or refuse it.
        Required once `_accepts_chat` is true."""
        raise NotImplementedError

    async def _create_chat_completion_stream(
        self, request: ChatCompletionRequest, prepared: Prepared, raw_request: RawRequestProxy
    ) -> ErrorResponse | AsyncGenerator[str, None]:
        """Streaming chat seam. `prepared` is whatever `_prepare_chat` returned —
        rendering/validation already succeeded, so this only drives generation and
        encodes SSE chunks. It returns an `ErrorResponse` instead of the stream when
        the engine refuses the request before sending anything, so the client gets an
        HTTP error. Unreachable unless a loader overrides `_prepare_chat` without
        overriding this."""
        raise NotImplementedError

    async def _create_chat_completion_no_stream(
        self, request: ChatCompletionRequest, prepared: Prepared, raw_request: RawRequestProxy
    ) -> ErrorResponse | ChatCompletionResponse:
        """Non-streaming chat seam. See `_create_chat_completion_stream`."""
        raise NotImplementedError

    async def _create_response_stream(
        self,
        request: ResponsesRequest,
        prepared: Prepared,
        raw_request: RawRequestProxy,
        *,
        response_id: str | None = None,
    ) -> ErrorResponse | AsyncGenerator[dict[str, Any], None]:
        """Streaming Responses seam. See `_create_chat_completion_stream`. `response_id`
        is forwarded straight to `_stream_responses`."""
        raise NotImplementedError

    async def _create_response_no_stream(
        self, request: ResponsesRequest, prepared: Prepared, raw_request: RawRequestProxy
    ) -> ErrorResponse | ResponseObject:
        """Non-streaming Responses seam. See `_create_chat_completion_stream`."""
        raise NotImplementedError

    async def create_embedding(self, request: EmbeddingRequest, raw_request: RawRequestProxy) -> ErrorResponse:
        return _NOT_SUPPORTED

    async def stt_capabilities(self) -> SttCapabilities | None:
        """What this model can do as speech to text; None when it doesn't transcribe."""
        return None

    async def create_transcription(
        self, audio_data: bytes, request: TranscriptionRequest, raw_request: RawRequestProxy
    ) -> ErrorResponse | TranscriptionResponse | TranscriptionResponseVerbose | AsyncGenerator[str, None]:
        return _NOT_SUPPORTED

    async def transcribe_push(
        self, key: str, pcm: bytes, rate: int, options: SttStreamOptions
    ) -> ErrorResponse | SttStreamText:
        """Appends *pcm*, 16-bit mono at *rate*, to stream *key*, opening it with *options* when there is none; its
        text so far."""
        return _NOT_SUPPORTED

    async def transcribe_finish(
        self, key: str, pcm: bytes, rate: int, options: SttStreamOptions
    ) -> ErrorResponse | SttStreamText:
        """As `transcribe_push`, then ends stream *key* and drops it; its final text."""
        return _NOT_SUPPORTED

    async def transcribe_close(self, key: str) -> None:
        """Drops stream *key*, if there is one."""
        return None

    async def create_translation(
        self, audio_data: bytes, request: TranslationRequest, raw_request: RawRequestProxy
    ) -> ErrorResponse | TranslationResponse | TranslationResponseVerbose | AsyncGenerator[str, None]:
        return _NOT_SUPPORTED

    async def create_speech(
        self, request: SpeechRequest, raw_request: RawRequestProxy
    ) -> ErrorResponse | RawSpeechResponse | AsyncGenerator[str, None]:
        return _NOT_SUPPORTED

    async def create_image_generation(
        self, request: ImageGenerationRequest, raw_request: RawRequestProxy
    ) -> ErrorResponse | ImageGenerationResponse:
        return _NOT_SUPPORTED

    async def create_image_edit(
        self,
        image_data: bytes,
        mask_data: bytes | None,
        request: ImageEditRequest,
        raw_request: RawRequestProxy,
    ) -> ErrorResponse | ImageGenerationResponse:
        return _NOT_SUPPORTED

    async def create_image_variation(
        self, image_data: bytes, request: ImageVariationRequest, raw_request: RawRequestProxy
    ) -> ErrorResponse | ImageGenerationResponse:
        return _NOT_SUPPORTED
