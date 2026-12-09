"""`PipelineCalls` in a pipeline replica: a session's calls to its pipeline's models through their Serve handles,
with the client's headers, identity and the disconnect registry bound."""

from collections.abc import AsyncGenerator
from functools import partial
from typing import Any, cast

from ray.exceptions import RayActorError, RayTaskError
from ray.serve.handle import DeploymentHandle, DeploymentResponseGenerator

from modelship.infer.infer_config import CallContext
from modelship.infer.pipelines.realtime.calls import Answer
from modelship.infer.pipelines.routes import ModelRoutes, ModelState
from modelship.logging import get_logger
from modelship.openai.protocol import (
    ErrorResponse,
    RawSpeechResponse,
    SpeechRequest,
    SttCapabilities,
    SttStreamOptions,
    SttStreamText,
    TranscriptionRequest,
    TranscriptionResponse,
    TranscriptionResponseVerbose,
)
from modelship.openai.protocol.responses.schemas import ResponsesRequest
from modelship.openai.utils.remote_stream import RemoteStream, validation_error_of
from modelship.utils import random_uuid

logger = get_logger("realtime")


async def _respond_stream(
    handle: DeploymentHandle, request: ResponsesRequest, call: CallContext, session_id: str
) -> AsyncGenerator[Any, None]:
    """*handle*'s streamed answer to *request*, routed on *session_id*; a validation failure in the replica comes
    back as an ErrorResponse. Closed early, it cancels the call and tells the replica through *call*'s registry."""
    stream = cast(
        "DeploymentResponseGenerator[Any]",
        handle.respond.options(stream=True, session_id=session_id).remote(request, call),
    )
    # a refusal ends the call in the replica
    refused = False
    abandon = partial(_mark_disconnected, call.registry, call.request_id)
    async with RemoteStream(stream, on_abandon=abandon, ended=lambda: refused) as events:
        try:
            async for event in events:
                yield event
        except RayTaskError as exc:
            error = validation_error_of(exc)
            if error is None:
                raise
            refused = True
            yield error


async def _mark_disconnected(registry: Any, req_id: str) -> None:
    try:
        await registry.set.remote(req_id)
    except RayActorError:
        logger.warning("Disconnect registry unavailable; lost the cancel of %s", req_id)


class ModelCalls:
    """A session's `PipelineCalls`. *routes* is the replica's model table."""

    def __init__(self, routes: ModelRoutes, headers: dict[str, str], registry: Any, identity: str):
        self._routes = routes
        self._headers = headers
        self._registry = registry
        self._identity = identity

    def model_state(self, model: str) -> ModelState:
        return self._routes.state(model)

    def respond(self, model: str, request: ResponsesRequest, session_id: str) -> Answer | None:
        handle = self._routes.handle(model)
        if handle is None:
            return None
        call = CallContext(self._headers, self._registry, random_uuid(), self._identity)
        return _respond_stream(handle, request, call, session_id)

    async def stt_capabilities(self, model: str) -> SttCapabilities | None:
        handle = self._routes.handle(model)
        if handle is None:
            return None
        return await handle.stt_capabilities.remote()

    async def transcribe(
        self, model: str, audio: bytes, request: TranscriptionRequest, session_id: str
    ) -> TranscriptionResponse | TranscriptionResponseVerbose | ErrorResponse | None:
        return await self._request("transcribe", model, session_id, audio, request)

    async def transcribe_push(
        self, model: str, key: str, pcm: bytes, rate: int, options: SttStreamOptions
    ) -> SttStreamText | ErrorResponse | None:
        return await self._stream_call("transcribe_push", model, key, pcm, rate, options, random_uuid(), self._identity)

    async def transcribe_finish(
        self, model: str, key: str, pcm: bytes, rate: int, options: SttStreamOptions
    ) -> SttStreamText | ErrorResponse | None:
        return await self._stream_call(
            "transcribe_finish", model, key, pcm, rate, options, random_uuid(), self._identity
        )

    async def transcribe_close(self, model: str, key: str) -> None:
        await self._stream_call("transcribe_close", model, key)

    async def speak(
        self, model: str, request: SpeechRequest, session_id: str
    ) -> RawSpeechResponse | ErrorResponse | None:
        return await self._request("speak", model, session_id, request)

    async def _request(self, method: str, model: str, session_id: str, *args: Any) -> Any:
        """Calls handle method *method* of *model* with *args* the way the gateway calls a model: the client's
        headers, the disconnect registry, a request id and the client's identity follow them, and the call is routed
        on *session_id*. The one item it streams back; None for none, or while nothing serves *model*."""
        handle = self._routes.handle(model)
        if handle is None:
            return None
        req_id = random_uuid()
        call = getattr(handle, method).options(stream=True, session_id=session_id)
        stream = cast(
            "DeploymentResponseGenerator[Any]",
            call.remote(*args, self._headers, self._registry, req_id, self._identity),
        )
        async with RemoteStream(stream, on_abandon=partial(_mark_disconnected, self._registry, req_id)) as items:
            results = [result async for result in items]
        return results[0] if results else None

    async def _stream_call(self, method: str, model: str, key: str, *args: Any) -> Any:
        """Calls handle method *method* of *model* on stream *key*, with *args* after the key; None while nothing
        serves *model*. The call carries the key as its session_id, which pins the stream to the replica holding
        it."""
        handle = self._routes.handle(model)
        if handle is None:
            return None
        return await getattr(handle, method).options(session_id=key).remote(key, *args)
