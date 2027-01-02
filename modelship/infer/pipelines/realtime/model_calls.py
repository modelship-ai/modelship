"""`PipelineCalls` in a pipeline replica: a session's calls to its pipeline's models through their Serve handles,
with the client's headers and identity bound, and the replicas the session came through as their callers."""

from collections.abc import AsyncGenerator
from typing import Any, cast

from ray.exceptions import RayTaskError
from ray.serve.handle import DeploymentHandle, DeploymentResponseGenerator

from modelship.deploy.routes import GatewayRoutes, ModelState
from modelship.infer.callers import Caller
from modelship.infer.infer_config import CallContext
from modelship.infer.pipelines.realtime.calls import Answer, PipelineCalls
from modelship.openai.protocol import (
    ErrorResponse,
    SpeechAudio,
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


async def _respond_stream(
    handle: DeploymentHandle, request: ResponsesRequest, call: CallContext, session_id: str
) -> AsyncGenerator[Any, None]:
    """*handle*'s streamed answer to *request*, routed on *session_id*; a validation failure in the replica comes
    back as an ErrorResponse. Closed early, it cancels the call."""
    stream = cast(
        "DeploymentResponseGenerator[Any]",
        handle.respond.options(stream=True, session_id=session_id).remote(request, call),
    )
    # a refusal ends the call in the replica
    refused = False
    async with RemoteStream(stream, ended=lambda: refused) as events:
        try:
            async for event in events:
                yield event
        except RayTaskError as exc:
            error = validation_error_of(exc)
            if error is None:
                raise
            refused = True
            yield error


class ModelCalls(PipelineCalls):
    """A session's `PipelineCalls`. *routes* is the replica's model table; *callers* the replicas the session came
    through, this one last."""

    def __init__(self, routes: GatewayRoutes, headers: dict[str, str], identity: str, callers: tuple[Caller, ...]):
        self._routes = routes
        self._headers = headers
        self._identity = identity
        self._callers = callers

    def _call(self) -> CallContext:
        """The session's context, for one new model call."""
        return CallContext(self._headers, random_uuid(), self._identity, self._callers)

    def model_state(self, model: str) -> ModelState:
        return self._routes.state(model)

    def respond(self, model: str, request: ResponsesRequest, session_id: str) -> Answer | None:
        handle = self._routes.handle(model)
        if handle is None:
            return None
        return _respond_stream(handle, request, self._call(), session_id)

    async def context_length(self, model: str) -> int | None:
        handle = self._routes.handle(model)
        if handle is None:
            return None
        return await handle.context_length.remote()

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

    async def speak(self, model: str, request: SpeechRequest, session_id: str) -> SpeechAudio | ErrorResponse | None:
        items = await self._items("speak", model, session_id, request)
        if not items or isinstance(items[0], ErrorResponse):
            return items[0] if items else None
        return SpeechAudio(audio=b"".join(piece.audio for piece in items), media_type=items[0].media_type)

    async def _request(self, method: str, model: str, session_id: str, *args: Any) -> Any:
        """The one item `_items` gets for a call answered whole; None for none."""
        items = await self._items(method, model, session_id, *args)
        return items[0] if items else None

    async def _items(self, method: str, model: str, session_id: str, *args: Any) -> list[Any]:
        """Calls handle method *method* of *model* with *args* the way the gateway calls a model, followed by a
        `CallContext` for a new request id, and routed on *session_id*. All it streams back; nothing while nothing
        serves *model*."""
        handle = self._routes.handle(model)
        if handle is None:
            return []
        call = self._call()
        method_call = getattr(handle, method).options(stream=True, session_id=session_id)
        stream = cast("DeploymentResponseGenerator[Any]", method_call.remote(*args, call))
        async with RemoteStream(stream) as items:
            return [item async for item in items]

    async def _stream_call(self, method: str, model: str, key: str, *args: Any) -> Any:
        """Calls handle method *method* of *model* on stream *key*, with *args* after the key; None while nothing
        serves *model*. The call carries the key as its session_id, which pins the stream to the replica holding
        it."""
        handle = self._routes.handle(model)
        if handle is None:
            return None
        return await getattr(handle, method).options(session_id=key).remote(key, *args)
