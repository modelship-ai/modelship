"""Starting a background run (``background: true``) in the gateway's Responses app, which runs it
(``ResponsesDeployment.start_background``): :class:`BackgroundStarter` is the gateway's side of the call, and
:class:`BackgroundTarget` tells the app where the turn runs."""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ray.serve.handle import DeploymentHandle

from modelship.infer.infer_config import CallContext
from modelship.logging import get_logger
from modelship.openai.protocol import ErrorResponse
from modelship.openai.protocol.base import random_uuid
from modelship.openai.responses.errors import ResponsesApiError, responses_not_ready_error
from modelship.openai.state import responses as responses_state
from modelship.state import StateStore, StateStoreUnavailableError

if TYPE_CHECKING:
    from modelship.openai.responses.turn import ResponsesTurn

logger = get_logger("openai.responses.background_start")

# How long the app may take to store a run and answer its `queued` response, a replica's cold start included.
START_TIMEOUT_S = 30


@dataclass(frozen=True)
class BackgroundTarget:
    """Where a background run's turn runs: on the model app *model_app*, called by the Responses app's MCP loop when
    *mcp* is set."""

    model_app: str
    mcp: bool


@dataclass
class BackgroundStarter:
    """Starts one background run in the Responses app *app*, to run on *target*."""

    app: DeploymentHandle
    target: BackgroundTarget

    async def start(
        self, turn: ResponsesTurn, call: CallContext, store: StateStore, *, buffered: bool
    ) -> dict[str, Any]:
        """Starts *turn* in the app, which keeps it in *store*; its `queued` response. *buffered* also buffers its
        events, for a client that follows them. Raises a 503 when the app doesn't answer in time or the run can't be
        stored."""
        response_id = f"resp_{random_uuid()}"
        response = self.app.start_background.remote(turn, self.target, call, response_id, buffered)
        try:
            started = await asyncio.wait_for(response, START_TIMEOUT_S)
        except TimeoutError:
            logger.warning("Responses app didn't start background request %s in %d s", call.request_id, START_TIMEOUT_S)
            response.cancel()
            # the app may have started the run already, its answer late: a run whose record is gone stops itself
            with contextlib.suppress(StateStoreUnavailableError):
                await responses_state.delete_async(store, call.identity, response_id)
            raise responses_not_ready_error() from None
        if isinstance(started, ErrorResponse):
            raise ResponsesApiError(started)
        return started


__all__ = ["START_TIMEOUT_S", "BackgroundStarter", "BackgroundTarget"]
