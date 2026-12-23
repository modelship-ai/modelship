"""Where a ``/v1/responses`` turn runs: on its model (:class:`ModelTarget`), or on the gateway's Responses app, which
calls the model itself, when the request has `mcp` tools or its model selects configured servers
(:class:`ResponsesAppTarget`). :class:`TurnTargets` picks one from the gateway's routing table, for every transport
alike, and hands every background run to the Responses app, which runs it on its model or, with MCP, on its own loop
(:class:`McpLoopTarget`)."""

from __future__ import annotations

import contextlib
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from ray.serve.handle import DeploymentHandle, DeploymentResponseGenerator

from modelship.infer.infer_config import CallContext
from modelship.openai.mcp.context import McpLoopContext
from modelship.openai.mcp.relay import relay_events, run_on_responses_app
from modelship.openai.mcp.spec import mcp_labels, wants_mcp
from modelship.openai.protocol import ErrorResponse, ResponseObject, ResponsesRequest
from modelship.openai.protocol.responses.streaming import ending
from modelship.openai.responses.background_start import BackgroundStarter, BackgroundTarget
from modelship.openai.responses.errors import responses_not_ready_error
from modelship.openai.utils import affinity
from modelship.openai.utils.remote_stream import RemoteStream

if TYPE_CHECKING:
    from modelship.deploy.routes import GatewayRoutes
    from modelship.openai.responses.turn import ResponsesTurn


class TurnTarget(ABC):
    """What runs a turn and streams its events back."""

    @abstractmethod
    def events(
        self, turn: ResponsesTurn, call: CallContext, response_id: str | None = None
    ) -> AsyncGenerator[Any, None]:
        """*turn*'s stream; *response_id* is the id a background run minted for it. Closed before the response's end,
        it cancels the call behind it."""


@dataclass
class ModelTarget(TurnTarget):
    """The turn runs on its model's app."""

    model: DeploymentHandle

    def events(
        self, turn: ResponsesTurn, call: CallContext, response_id: str | None = None
    ) -> AsyncGenerator[Any, None]:
        # Ray's stub widens remote() to a union since it doesn't overload on the stream literal.
        stream = cast(
            "DeploymentResponseGenerator[Any]",
            self.model.respond.options(
                stream=True, session_id=affinity.responses_key(turn.request, call.identity)
            ).remote(turn.request, call, response_id),
        )
        return _model_events(stream)


@dataclass
class ResponsesAppTarget(TurnTarget):
    """The turn runs on the gateway's Responses app, which lists and calls the MCP servers and calls *model*."""

    app: DeploymentHandle
    model: DeploymentHandle

    def events(
        self, turn: ResponsesTurn, call: CallContext, response_id: str | None = None
    ) -> AsyncGenerator[Any, None]:
        return run_on_responses_app(self.app, self.model, turn.request, turn.context, call, response_id)


@dataclass
class McpLoopTarget(TurnTarget):
    """A background turn in the Responses app, on the app's own MCP loop: *respond* streams the loop's events for a
    request, its context, the call and the response id."""

    respond: Callable[[ResponsesRequest, McpLoopContext, CallContext, str | None], AsyncGenerator[Any, None]]

    async def events(
        self, turn: ResponsesTurn, call: CallContext, response_id: str | None = None
    ) -> AsyncGenerator[Any, None]:
        async with contextlib.aclosing(self.respond(turn.request, turn.context, call, response_id)) as stream:
            async for item in relay_events(stream, turn.request, turn.context):
                yield item


class TurnTargets:
    """Picks each request's :class:`TurnTarget` from the gateway's routing table; the configured MCP servers each
    model selects come from it too."""

    def __init__(self, routes: GatewayRoutes):
        self._routes = routes

    def mcp_labels(self, request: ResponsesRequest) -> set[str]:
        """The MCP servers an approval in *request* may answer for: the client's and its model's configured ones."""
        return mcp_labels(request) | set(self._configured(request.model))

    def for_request(self, request: ResponsesRequest, model: DeploymentHandle) -> TurnTarget:
        """Where *request* runs, *model* being its model's handle. The Responses app runs it when it has `mcp` tools or
        its model selects configured servers; 503 while that app isn't ready, which is ready at zero replicas too, the
        request then waiting for one to start. Called after every check of the request itself, so the Responses app's
        readiness never hides a request error."""
        if not self._runs_mcp(request):
            return ModelTarget(model)
        return ResponsesAppTarget(self._responses_app(), model)

    def for_background(self, request: ResponsesRequest, model: DeploymentHandle) -> BackgroundStarter:
        """What starts the background run *request* asks for, *model* being its model's handle: always in the
        Responses app, so 503 while that isn't ready, whatever *request*'s tools."""
        return BackgroundStarter(self._responses_app(), BackgroundTarget(model.app_name, mcp=self._runs_mcp(request)))

    def _runs_mcp(self, request: ResponsesRequest) -> bool:
        return wants_mcp(request) or bool(self._configured(request.model))

    def _responses_app(self) -> DeploymentHandle:
        app = self._routes.responses.handle()
        if app is None:
            raise responses_not_ready_error()
        return app

    def _configured(self, model: str | None) -> list[str]:
        return self._routes.responses.servers(model)


async def _model_events(stream: DeploymentResponseGenerator[Any]) -> AsyncGenerator[Any, None]:
    """*stream*'s items; once the client has the response's end, a response sent whole or a refusal, the model call
    is left to run out."""
    answered = False
    async with RemoteStream(stream, ended=lambda: answered) as items:
        async for item in items:
            answered = answered or isinstance(item, ResponseObject | ErrorResponse) or ending(item) is not None
            yield item


__all__ = ["McpLoopTarget", "ModelTarget", "ResponsesAppTarget", "TurnTarget", "TurnTargets"]
