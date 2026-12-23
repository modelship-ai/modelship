"""Starting a background run (``background: true``) in the gateway's Responses app, which runs it
(``ResponsesDeployment.start_background``): :class:`BackgroundStarter` is the gateway's side of the call, and
:class:`BackgroundTarget` tells the app where the turn runs."""

from __future__ import annotations

import asyncio
import contextlib
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ray.serve.handle import DeploymentHandle

from modelship.infer.infer_config import CallContext
from modelship.logging import get_logger
from modelship.openai.protocol.base import random_uuid
from modelship.openai.protocol.responses.adapter import build_response_object
from modelship.openai.responses.errors import responses_not_ready_error, store_unavailable_error
from modelship.openai.state import responses as responses_state
from modelship.state import StateStore, StateStoreUnavailableError

if TYPE_CHECKING:
    from modelship.openai.responses.turn import ResponsesTurn

logger = get_logger("openai.responses.background_start")

# How long the app may take to start a run, a replica's cold start included.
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
        """Stores *turn*'s `queued` record in *store* and starts it in the app; its `queued` response. *buffered* also
        buffers its events, for a client that follows them. Raises a 503 when the run can't be stored or the app
        doesn't answer in time."""
        queued = await _store_queued(store, call.identity, turn)
        response = self.app.start_background.remote(turn, self.target, call, queued["id"], buffered)
        try:
            await asyncio.wait_for(response, START_TIMEOUT_S)
        except Exception as exc:
            response.cancel()
            # no client learns this id, and a run the app starts all the same stops itself once its record is gone
            with contextlib.suppress(StateStoreUnavailableError):
                await responses_state.delete_async(store, call.identity, queued["id"])
            if not isinstance(exc, TimeoutError):
                raise
            logger.warning("Responses app didn't start background request %s in %d s", call.request_id, START_TIMEOUT_S)
            raise responses_not_ready_error() from None
        return queued


async def _store_queued(store: StateStore, identity: str, turn: ResponsesTurn) -> dict[str, Any]:
    """Stores *turn*'s `queued` record, with its approval state, under a new response id; the response it holds."""
    response_id = f"resp_{random_uuid()}"
    response = build_response_object(
        turn.request,
        status="queued",
        output=[],
        usage=None,
        incomplete=None,
        response_id=response_id,
        created_at=int(time.time()),
        background=True,
    ).model_dump(mode="json")
    try:
        # the key first, so a record never exists without one
        await responses_state.heartbeat(store, identity, response_id)
        await responses_state.write_background(
            store,
            identity,
            response_id,
            response=response,
            parent=turn.parent.position if turn.parent is not None else None,
            input_items=turn.stored_input,
            mcp=turn.context.next_state(),
        )
    except StateStoreUnavailableError:
        logger.exception("State store unavailable creating background response %s", response_id)
        raise store_unavailable_error() from None
    return response


__all__ = ["START_TIMEOUT_S", "BackgroundStarter", "BackgroundTarget"]
