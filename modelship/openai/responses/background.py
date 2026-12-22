"""Background runs (``background: true``): :class:`BackgroundRuns` starts each as a detached task that drives its
turn to the end and stores its every transition, and a replica stopping waits for them. Following a run's events is
``background_stream``; cancelling, deleting and reading one back is ``stored_responses``."""

from __future__ import annotations

import asyncio
import contextlib
import time

from modelship.infer.infer_config import CallContext
from modelship.logging import get_logger
from modelship.metrics import RequestTracker
from modelship.openai.protocol import ErrorResponse, response_error_code, server_error
from modelship.openai.protocol.base import random_uuid
from modelship.openai.protocol.responses.adapter import build_response_object
from modelship.openai.responses.background_stream import EventBuffer
from modelship.openai.responses.errors import store_unavailable_error
from modelship.openai.responses.persistence import CompleteRecord
from modelship.openai.responses.stored_responses import failed_response
from modelship.openai.responses.targets import TurnTarget
from modelship.openai.responses.turn import ResponsesTurn, TurnOutcome
from modelship.openai.state import responses as responses_state
from modelship.openai.utils.remote_stream import validation_error_of
from modelship.state import StateStore, StateStoreUnavailableError

logger = get_logger("openai.responses.background")

# Drain task's heartbeat cadence; state/responses.py's staleness threshold is a multiple of this.
_HEARTBEAT_INTERVAL_S = 5.0


class BackgroundRuns:
    """A gateway replica's background runs. Serve calls the replica's ``__del__`` once its requests drain, which
    waits on :meth:`drain`, and kills it after ``graceful_shutdown_timeout_s``."""

    def __init__(self, store: StateStore):
        self._store = store
        # held so a run isn't GC'd mid-run
        self._tasks: set[asyncio.Task] = set()

    @property
    def running(self) -> set[asyncio.Task]:
        return set(self._tasks)

    async def start(
        self, turn: ResponsesTurn, target: TurnTarget, call: CallContext, tracker: RequestTracker, *, buffered: bool
    ) -> dict:
        """Stores *turn*'s `queued` record and starts running it on *target*; the response to send back at once.
        *buffered* also buffers its events, for a client that follows them."""
        response = await _create(self._store, call.identity, turn)
        task = asyncio.ensure_future(
            run_background(
                turn, target, call, store=self._store, response_id=response["id"], tracker=tracker, buffered=buffered
            )
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return response

    async def drain(self) -> None:
        """Waits for every run to end."""
        if running := list(self._tasks):
            logger.info("gateway: waiting for %d background response(s) before this replica stops", len(running))
            await asyncio.gather(*running, return_exceptions=True)


async def _create(store: StateStore, identity: str, turn: ResponsesTurn) -> dict:
    """Mint a response id, persist *turn*'s initial `queued` placeholder with its
    approval state, and return the serialized `ResponseObject` to send back to the
    client immediately."""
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
    )
    response_dict = response.model_dump(mode="json")
    try:
        await responses_state.write_background(
            store,
            identity,
            response_id,
            response=response_dict,
            parent=turn.parent.position if turn.parent is not None else None,
            input_items=turn.stored_input,
            mcp=turn.context.next_state(),
        )
    except StateStoreUnavailableError:
        logger.exception("State store unavailable creating background response %s", response_id)
        raise store_unavailable_error() from None
    # Best-effort: a failure here just means the first heartbeat tick (up to
    # _HEARTBEAT_INTERVAL_S later) re-seeds it — the placeholder record above is
    # already the durable source of truth, so this shouldn't fail the whole request.
    with contextlib.suppress(Exception):
        await responses_state.heartbeat(identity, response_id)
    return response_dict


async def run_background(
    turn: ResponsesTurn,
    target: TurnTarget,
    call: CallContext,
    *,
    store: StateStore,
    response_id: str,
    tracker: RequestTracker,
    buffered: bool = False,
) -> None:
    """Detached-task body for `background:true`: drives *turn*'s event stream on *target* to
    completion, persisting every terminal transition. `buffered=True` also buffers
    every event, for a client that follows them."""
    identity = call.identity
    turn.request.stream = True
    buffer = EventBuffer(store, identity, response_id) if buffered else None
    try:
        try:
            events = target.events(turn, call, response_id)
        except Exception:
            logger.exception("background response %s: dispatch failed", response_id)
            tracker.finish("error", "unhandled")
            await _write_failed(store, identity, response_id, server_error())
            return
        piped = turn.persisted(events, store, identity, CompleteRecord())
        if buffer is not None:
            piped = buffer.tee(piped)

        drain_task = asyncio.ensure_future(_drain_background_stream(piped, response_id))
        heartbeat_task = asyncio.ensure_future(_heartbeat_loop(store, identity, response_id))
        try:
            done, _pending = await asyncio.wait({drain_task, heartbeat_task}, return_when=asyncio.FIRST_COMPLETED)
            if drain_task not in done:
                # Heartbeat found this run cancelled: stop draining, no further write.
                tracker.finish("cancelled")
                drain_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await drain_task
                # closing the stream cancels the call behind it
                with contextlib.suppress(Exception):
                    await events.aclose()
                return
            outcome = drain_task.result()
        except Exception:
            logger.exception("background response %s: drain task raised unexpectedly", response_id)
            outcome = TurnOutcome(error_type="stream_error")
        finally:
            heartbeat_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await heartbeat_task

        if outcome.error is not None:
            tracker.finish("error", outcome.error_type)
            await _write_failed(store, identity, response_id, outcome.error)
        elif outcome.end == "failed" and outcome.response is not None:
            tracker.finish("error", outcome.error_type)
            # persist_response doesn't persist response.failed events; the poller needs it stored.
            await responses_state.write_terminal_if_not_terminal(
                store, identity, response_id, response=outcome.response
            )
        elif outcome.end != "finished":
            with contextlib.suppress(Exception):
                if await _cancelled(store, identity, response_id):
                    tracker.finish("cancelled")
            tracker.finish("error", "stream_error")
            # Stream ended with no terminal event (cancel race or actor crash) — don't leave a poller hanging.
            await _write_failed(store, identity, response_id, server_error())
        else:
            tracker.finish("ok")
    finally:
        # Idempotent: the terminal path already flushed via EventBuffer.tee; this
        # is what covers the abnormal exits above, which never reach a terminal event.
        if buffer is not None:
            await buffer.flush_and_discard()


async def _write_failed(store: StateStore, identity: str, response_id: str, error: ErrorResponse) -> None:
    record = await responses_state.read_async(store, identity, response_id)
    if record is not None:
        failed = failed_response(record.get("response") or {}, error.error.message, response_error_code(error))
        await responses_state.write_terminal_if_not_terminal(store, identity, response_id, response=failed)


async def _drain_background_stream(piped, response_id: str) -> TurnOutcome:
    """Consume *piped* (the `persist_response`-wrapped event stream) to completion."""
    outcome = TurnOutcome()
    started = False
    try:
        async for item in piped:
            started = True
            outcome.observe(item)
    except Exception as exc:
        error = validation_error_of(exc) if not started else None
        if error is not None:
            logger.info("background response %s: validation error: %s", response_id, error.error.message)
            outcome.fail(error, "validation_error")
        else:
            logger.exception("background response %s: event stream raised mid-drain", response_id)
    return outcome


async def _heartbeat_loop(store: StateStore, identity: str, response_id: str) -> None:
    """Refresh this run's HeartbeatRegistry entry every `_HEARTBEAT_INTERVAL_S`, and return once the run is
    cancelled: `stored_responses.cancel` marks its record `cancelled` and a DELETE removes it, from whichever gateway
    replica took the request. A record that can't be read is taken as not cancelled."""
    while True:
        await asyncio.sleep(_HEARTBEAT_INTERVAL_S)
        with contextlib.suppress(Exception):
            await responses_state.heartbeat(identity, response_id)
        with contextlib.suppress(Exception):
            if await _cancelled(store, identity, response_id):
                return


async def _cancelled(store: StateStore, identity: str, response_id: str) -> bool:
    """Whether the run *response_id* was cancelled or deleted; a run's own terminal write isn't a cancel."""
    record = await responses_state.read_async(store, identity, response_id, with_output=False)
    return record is None or record["response"].get("status") == "cancelled"


__all__ = ["BackgroundRuns", "run_background"]
