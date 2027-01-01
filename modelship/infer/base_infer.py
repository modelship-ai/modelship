import asyncio
import os
import struct
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any, NoReturn, TypeVar

from ray import serve

from modelship.infer.infer_config import ModelshipModelConfig, ModelUsecase, RawRequestProxy
from modelship.logging import TRACE, get_logger
from modelship.metrics import TIME_TO_FIRST_TOKEN_SECONDS
from modelship.openai.protocol import (
    INVALID_PROMPT,
    SERVER_ERROR,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionStreamResponse,
    EmbeddingRequest,
    ErrorResponse,
    ImageEditRequest,
    ImageGenerationRequest,
    ImageGenerationResponse,
    ImageVariationRequest,
    ResponseObject,
    ResponsesRequest,
    SpeechAudio,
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
    action_not_supported,
    chat_not_allowed,
    create_error_response,
    embeddings_not_allowed,
    model_not_found,
)
from modelship.openai.protocol.responses.adapter import responses_request_to_chat
from modelship.openai.protocol.responses.streaming import ResponsesStreamTranslator
from modelship.openai.utils.chat import normalize_chat_messages, truncate_messages_to_fit
from modelship.openai.utils.openai_errors import InvalidRequestError
from modelship.utils import base_request_id
from modelship.utils.downloads import locked_download
from modelship.utils.sources import ModelDownloadError, ModelSourceError, PinnedSource

logger = get_logger("infer")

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

T = TypeVar("T")

TokenCounter = Callable[[list[dict]], Awaitable[int]]

# The image formats every engine decodes. `image/jpg` is no registered type, but servers send it.
COMMON_IMAGE_TYPES = frozenset({"image/png", "image/jpeg", "image/jpg", "image/gif", "image/bmp"})


@dataclass(frozen=True)
class ContentSupport:
    """The chat content parts a loaded model takes besides text; `normalize_chat_messages`
    refuses the others. `image_types` are the MIME types its engine decodes, empty for a model that takes no images."""

    image_types: frozenset[str]
    audio: bool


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

    async def _stream_responses(
        self,
        request: ResponsesRequest,
        chunks: AsyncGenerator[ChatCompletionStreamResponse, None],
        *,
        request_id: str,
        raw_request: RawRequestProxy,
        client_error: Callable[[Exception], str | None] = lambda _exc: None,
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
            except Exception as exc:
                message, code = client_error(exc), INVALID_PROMPT
                if message is None:
                    logger.exception("responses request %s failed mid-stream", request_id)
                    message, code = "Internal error during generation", SERVER_ERROR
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
            return prepared
        if request.stream:
            return await self._create_response_stream(request, prepared, raw_request, response_id=response_id)
        return await self._create_response_no_stream(request, prepared, raw_request)

    async def _prepare_chat(
        self, request: ChatCompletionRequest, raw_request: RawRequestProxy
    ) -> ErrorResponse | Prepared:
        """Normalize a chat request's content and build it into what the loader's
        stream/no-stream seams need (`_build_chat`)."""
        if self.model_config.usecase is not ModelUsecase.generate:
            return chat_not_allowed()
        if not self._accepts_chat():
            return action_not_supported()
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
        if self.model_config.usecase is not ModelUsecase.generate:
            return model_not_found(self.model_config.name)
        if not self._accepts_chat():
            return action_not_supported()
        try:
            chat_request = responses_request_to_chat(request)
        except InvalidRequestError as e:
            return create_error_response(e)
        chat_request.stream = bool(request.stream)
        request_id = f"resp-{base_request_id(raw_request)}"
        messages = self._normalize(chat_request, request_id)
        if isinstance(messages, ErrorResponse):
            # it names a chat message, and the client sent input items
            messages.error.param = "input"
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
            return normalize_chat_messages(
                request.messages, image_types=support.image_types, supports_audio=support.audio
            )
        except InvalidRequestError as e:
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
        return embeddings_not_allowed()

    async def stt_capabilities(self) -> SttCapabilities | None:
        """What this model can do as speech to text; None when it doesn't transcribe."""
        return None

    async def create_transcription(
        self, audio_data: bytes, request: TranscriptionRequest, raw_request: RawRequestProxy
    ) -> ErrorResponse | TranscriptionResponse | TranscriptionResponseVerbose | AsyncGenerator[str, None]:
        return action_not_supported()

    async def transcribe_push(
        self, key: str, pcm: bytes, rate: int, options: SttStreamOptions
    ) -> ErrorResponse | SttStreamText:
        """Appends *pcm*, 16-bit mono at *rate*, to stream *key*, opening it with *options* when there is none; its
        text so far."""
        return action_not_supported()

    async def transcribe_finish(
        self, key: str, pcm: bytes, rate: int, options: SttStreamOptions
    ) -> ErrorResponse | SttStreamText:
        """As `transcribe_push`, then ends stream *key* and drops it; its final text."""
        return action_not_supported()

    async def transcribe_close(self, key: str) -> None:
        """Drops stream *key*, if there is one."""
        return None

    async def create_translation(
        self, audio_data: bytes, request: TranslationRequest, raw_request: RawRequestProxy
    ) -> ErrorResponse | TranslationResponse | TranslationResponseVerbose | AsyncGenerator[str, None]:
        return action_not_supported()

    async def create_speech(
        self, request: SpeechRequest, raw_request: RawRequestProxy
    ) -> ErrorResponse | AsyncGenerator[SpeechAudio, None] | AsyncGenerator[str, None]:
        return action_not_supported()

    async def create_image_generation(
        self, request: ImageGenerationRequest, raw_request: RawRequestProxy
    ) -> ErrorResponse | ImageGenerationResponse:
        return action_not_supported()

    async def create_image_edit(
        self,
        image_data: bytes,
        mask_data: bytes | None,
        request: ImageEditRequest,
        raw_request: RawRequestProxy,
    ) -> ErrorResponse | ImageGenerationResponse:
        return action_not_supported()

    async def create_image_variation(
        self, image_data: bytes, request: ImageVariationRequest, raw_request: RawRequestProxy
    ) -> ErrorResponse | ImageGenerationResponse:
        return action_not_supported()
