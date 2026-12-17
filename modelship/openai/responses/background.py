"""Background runs (``background: true``): the detached task that drives a turn and stores its every transition,
the replay log a streaming poller tails, cancelling and orphan detection."""

from __future__ import annotations

import asyncio
import contextlib
import time

from ray.serve.handle import DeploymentHandle

from modelship.infer.infer_config import CallContext, get_disconnect_registry
from modelship.logging import get_logger
from modelship.metrics import RequestTracker
from modelship.openai.protocol import SERVER_ERROR, ErrorResponse, response_error_code, server_error
from modelship.openai.protocol.base import random_uuid
from modelship.openai.protocol.responses.adapter import build_response_object
from modelship.openai.protocol.responses.streaming import ending, with_error_event
from modelship.openai.responses.errors import not_background_error, store_unavailable_error
from modelship.openai.responses.persistence import load_record
from modelship.openai.responses.turn import ResponsesTurn, TurnTally
from modelship.openai.state import responses as responses_state
from modelship.openai.utils.remote_stream import validation_error_of
from modelship.state import StateStore, StateStoreUnavailableError

logger = get_logger("openai.responses.background")

# Drain task's heartbeat cadence; state/responses.py's staleness threshold is a multiple of this.
_HEARTBEAT_INTERVAL_S = 5.0


# How often a tailer (live background+stream, or a GET resume) polls the event buffer
# for new entries.
_TAIL_POLL_INTERVAL_S = 0.25


# Held so a fire-and-forget buffer write isn't GC'd mid-write.
_pending_buffer_writes: set[asyncio.Task] = set()


class _StreamBuffer:
    """Writes events to the replay log in event order without blocking the caller: one write at a time, each taking
    every event queued while the one before it ran, so a slow store gets fewer, larger writes instead of falling
    behind. `flush_and_discard` waits for every queued event to be written before dropping the buffer, so a straggler
    can't land after it's gone."""

    def __init__(self, store: StateStore, identity: str, response_id: str) -> None:
        self._store = store
        self._identity = identity
        self._response_id = response_id
        self._queued: list[dict] = []
        self._writer: asyncio.Task | None = None

    def append(self, event: dict) -> None:
        self._queued.append(event)
        if self._writer is None or self._writer.done():
            self._writer = asyncio.ensure_future(self._write())
            _pending_buffer_writes.add(self._writer)
            self._writer.add_done_callback(_pending_buffer_writes.discard)

    async def _write(self) -> None:
        while self._queued:
            events, self._queued = self._queued, []
            try:
                await responses_state.append_stream_events(self._store, self._identity, self._response_id, events)
            except Exception:
                logger.warning(
                    "Failed to buffer %d events for response %s", len(events), self._response_id, exc_info=True
                )

    async def flush_and_discard(self) -> None:
        if self._writer is not None:
            await self._writer
            self._writer = None
        with contextlib.suppress(StateStoreUnavailableError):
            await responses_state.discard_stream_buffer(self._store, self._identity, self._response_id)


async def buffer_stream_events(gen, buffer: _StreamBuffer):
    """Tee every event dict flowing through *gen* into *buffer*, flushing and
    discarding it once a terminal event passes through."""
    async for item in gen:
        if isinstance(item, dict):
            buffer.append(item)
            if ending(item) is not None:
                await buffer.flush_and_discard()
        yield item


def _terminal_event_from_response(response: dict, after_sequence: int) -> dict | None:
    """Synthesize the terminal event a tailer missed, from the response's own final
    state. No event exists for `cancelled`; tailing simply ends there."""
    event_type = {
        "completed": "response.completed",
        "incomplete": "response.incomplete",
        "failed": "response.failed",
    }.get(response.get("status") or "")
    if event_type is None:
        return None
    return {"type": event_type, "sequence_number": after_sequence + 1, "response": response}


async def tail_background_events(store: StateStore, identity: str, response_id: str, *, after_sequence: int = -1):
    """Replay buffered events after *after_sequence*, then poll until terminal.
    Ends quietly (no error) if the response is deleted mid-tail."""
    resumed = after_sequence >= 0
    while True:
        try:
            events = await responses_state.read_stream_events_after(store, identity, response_id, after_sequence)
        except StateStoreUnavailableError:
            logger.exception("State store unavailable tailing response %s", response_id)
            return
        if events:
            for event in events:
                after_sequence = event.get("sequence_number", after_sequence)
                for sent in with_error_event(event):
                    yield sent
            if ending(events[-1]) is not None:
                return
            continue

        try:
            record = await responses_state.read_async(store, identity, response_id)
        except StateStoreUnavailableError:
            logger.exception("State store unavailable tailing response %s", response_id)
            return
        if record is None:
            return
        record = await reconcile_staleness(store, identity, response_id, record)
        response = record["response"]
        if response.get("status") in responses_state.TERMINAL_STATUSES:
            if after_sequence < 0:
                # Nothing has been seen yet (a fresh tail, not a resume from a real
                # cursor). The buffer can be fully written-and-discarded before this
                # tailer's first poll — buffer_stream_events discards it the instant
                # the terminal event passes through, and a tiny/fast generation can
                # finish quicker than _TAIL_POLL_INTERVAL_S — so without this, a
                # fresh connection would see only the terminal event and never
                # response.created. Its envelope must look like the opening one a live
                # connection would have seen — status in_progress, no output/usage yet —
                # not the terminal response dict, which would otherwise leak a completed
                # status and full output into what's supposed to be the opening event.
                created_response = {
                    **response,
                    "status": "in_progress",
                    "output": [],
                    "usage": None,
                    "incomplete_details": None,
                    "error": None,
                    "completed_at": None,
                }
                yield {"type": "response.created", "sequence_number": 0, "response": created_response}
                after_sequence = 0
            terminal = _terminal_event_from_response(response, after_sequence)
            if terminal is not None:
                # A connection that began with no cursor gets what a live one got, the error event before a failure; a
                # resume's client may already have it, and this can't tell, so it gets the terminal event alone.
                for sent in (terminal,) if resumed else with_error_event(terminal):
                    yield sent
            return

        await asyncio.sleep(_TAIL_POLL_INTERVAL_S)


async def start_background(store: StateStore, identity: str, turn: ResponsesTurn, req_id: str) -> dict:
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
        await responses_state.heartbeat(identity, response_id, req_id)
    return response_dict


async def run_background(
    turn: ResponsesTurn,
    model: DeploymentHandle,
    mcp_app: DeploymentHandle | None,
    headers: dict[str, str],
    req_id: str,
    identity: str,
    *,
    store: StateStore,
    response_id: str,
    tracker: RequestTracker,
    stream_buffer: bool = False,
) -> None:
    """Detached-task body for `background:true`: drives *turn*'s event stream to
    completion, persisting every terminal transition. `stream_buffer=True` also tees
    every event into the durable replay log a poller reads from."""
    turn.request.stream = True
    buffer = _StreamBuffer(store, identity, response_id) if stream_buffer else None
    try:
        try:
            registry = get_disconnect_registry()
            events = turn.events(model, mcp_app, CallContext(headers, registry, req_id, identity), response_id)
        except Exception:
            logger.exception("background response %s: dispatch failed", response_id)
            tracker.finish("error", "unhandled")
            await _write_failed(store, identity, response_id, server_error())
            return
        piped = turn.persisted(events, store, identity, conditional=True)
        if buffer is not None:
            piped = buffer_stream_events(piped, buffer)

        drain_task = asyncio.ensure_future(_drain_background_stream(piped, response_id))
        heartbeat_task = asyncio.ensure_future(_heartbeat_loop(identity, response_id, req_id))
        try:
            done, _pending = await asyncio.wait({drain_task, heartbeat_task}, return_when=asyncio.FIRST_COMPLETED)
            if drain_task not in done:
                # Heartbeat found this run cancelled: stop draining, no further write.
                tracker.finish("cancelled")
                drain_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await drain_task
                # best-effort abort, the registry signal is the primary path: closing the stream cancels its call
                with contextlib.suppress(Exception):
                    await events.aclose()
                return
            tally = drain_task.result()
        except Exception:
            logger.exception("background response %s: drain task raised unexpectedly", response_id)
            tally = TurnTally(error_type="stream_error")
        finally:
            heartbeat_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await heartbeat_task

        if tally.error is not None:
            tracker.finish("error", tally.error_type)
            await _write_failed(store, identity, response_id, tally.error)
        elif tally.end == "failed" and tally.response is not None:
            tracker.finish("error", tally.error_type)
            # persist_response doesn't persist response.failed events; the poller needs it stored.
            await responses_state.write_terminal_if_not_terminal(store, identity, response_id, response=tally.response)
        elif tally.end != "finished":
            with contextlib.suppress(Exception):
                if await registry.is_set.remote(req_id):
                    tracker.finish("cancelled")
            tracker.finish("error", "stream_error")
            # Stream ended with no terminal event (cancel race or actor crash) — don't leave a poller hanging.
            await _write_failed(store, identity, response_id, server_error())
        else:
            tracker.finish("ok")
    finally:
        # Idempotent: the terminal path already flushed via buffer_stream_events; this
        # is what covers the abnormal exits above, which never reach a terminal event.
        if buffer is not None:
            await buffer.flush_and_discard()


async def _write_failed(store: StateStore, identity: str, response_id: str, error: ErrorResponse) -> None:
    record = await responses_state.read_async(store, identity, response_id)
    if record is not None:
        failed = _mark_failed(record.get("response") or {}, error.error.message, response_error_code(error))
        await responses_state.write_terminal_if_not_terminal(store, identity, response_id, response=failed)


async def _drain_background_stream(piped, response_id: str) -> TurnTally:
    """Consume *piped* (the `persist_response`-wrapped event stream) to completion."""
    tally = TurnTally()
    started = False
    try:
        async for item in piped:
            started = True
            tally.observe(item)
    except Exception as exc:
        error = validation_error_of(exc) if not started else None
        if error is not None:
            logger.info("background response %s: validation error: %s", response_id, error.error.message)
            tally.fail(error, "validation_error")
        else:
            logger.exception("background response %s: event stream raised mid-drain", response_id)
    return tally


async def _heartbeat_loop(identity: str, response_id: str, req_id: str) -> None:
    """Refresh this run's HeartbeatRegistry entry every `_HEARTBEAT_INTERVAL_S`, and
    stop as soon as `DisconnectRegistry` shows `req_id` cancelled — the same signal
    `cancel_background`/`signal_background_cancel_if_in_progress` already set, so
    cancellation is detected without ever touching the response record."""
    registry = get_disconnect_registry()
    while True:
        await asyncio.sleep(_HEARTBEAT_INTERVAL_S)
        with contextlib.suppress(Exception):
            await responses_state.heartbeat(identity, response_id, req_id)
        with contextlib.suppress(Exception):
            if await registry.is_set.remote(req_id):
                return


async def cancel_background(store: StateStore, identity: str, response_id: str) -> dict:
    """Cancel an in-flight background response: signal `DisconnectRegistry` with the
    run's request id, then mark the record `cancelled`. Idempotent on an already-
    terminal response; 400s if it was never a background run."""
    record = await load_record(store, identity, response_id)
    response = record["response"]
    if not response.get("background"):
        raise not_background_error(response_id)
    if response.get("status") in responses_state.TERMINAL_STATUSES:
        return response

    req_id = None
    with contextlib.suppress(Exception):
        req_id = await responses_state.req_id_for(identity, response_id)
    if req_id:
        registry = get_disconnect_registry()
        with contextlib.suppress(Exception):
            await registry.set.remote(req_id)

    cancelled = {**response, "status": "cancelled", "completed_at": None}
    try:
        await responses_state.write_terminal_if_not_terminal(store, identity, response_id, response=cancelled)
    except StateStoreUnavailableError:
        logger.exception("State store unavailable cancelling response %s", response_id)
        raise store_unavailable_error() from None
    with contextlib.suppress(StateStoreUnavailableError):
        await responses_state.discard_stream_buffer(store, identity, response_id)
    updated = await load_record(store, identity, response_id)
    return updated["response"]


async def signal_background_cancel_if_in_progress(identity: str, response_id: str, record: dict) -> None:
    """`DELETE /{id}` on an in-flight background run implies cancel: signal the
    registry (same mechanism `cancel_background` uses) before the caller deletes the
    record, so the drain task's heartbeat loop tears the run down."""
    response = record.get("response") or {}
    if not response.get("background") or response.get("status") in responses_state.TERMINAL_STATUSES:
        return
    req_id = None
    with contextlib.suppress(Exception):
        req_id = await responses_state.req_id_for(identity, response_id)
    if req_id:
        registry = get_disconnect_registry()
        with contextlib.suppress(Exception):
            await registry.set.remote(req_id)


async def reconcile_staleness(store: StateStore, identity: str, response_id: str, record: dict) -> dict:
    """`GET`-time orphan detection: if *record* is a non-terminal background run
    with a stale heartbeat, transition it to `failed` and persist. No-op otherwise."""
    response = record.get("response") or {}
    if response.get("status") not in ("queued", "in_progress"):
        return record
    try:
        alive = await responses_state.is_alive(identity, response_id)
    except Exception:
        # Registry unreachable: ambiguous, not evidence of staleness — don't risk
        # marking a genuinely healthy run failed over a transient hiccup.
        logger.warning("HeartbeatRegistry unavailable reconciling staleness for response %s", response_id)
        return record
    if alive:
        return record
    failed = _mark_failed(
        response, "Background response orphaned: its worker stopped reporting progress.", SERVER_ERROR
    )
    try:
        await responses_state.write_terminal_if_not_terminal(store, identity, response_id, response=failed)
    except StateStoreUnavailableError:
        logger.exception("State store unavailable reconciling staleness for response %s", response_id)
        raise store_unavailable_error() from None
    with contextlib.suppress(StateStoreUnavailableError):
        await responses_state.discard_stream_buffer(store, identity, response_id)
    try:
        updated = await responses_state.read_async(store, identity, response_id)
    except StateStoreUnavailableError:
        logger.exception("State store unavailable reconciling staleness for response %s", response_id)
        raise store_unavailable_error() from None
    return updated if updated is not None else record


def _mark_failed(response: dict, message: str, code: str) -> dict:
    return {**response, "status": "failed", "error": {"code": code, "message": message}}


__all__ = [
    "buffer_stream_events",
    "cancel_background",
    "reconcile_staleness",
    "run_background",
    "signal_background_cancel_if_in_progress",
    "start_background",
    "tail_background_events",
]
