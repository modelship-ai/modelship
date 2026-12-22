"""The event stream of a background response (``background: true`` with ``stream: true``): buffered in the state
store as the run goes (:class:`EventBuffer`), so a client can follow it from any gateway replica, or pick it up again
with ``GET /v1/responses/{id}?stream=true&starting_after=N`` (:func:`follow`)."""

from __future__ import annotations

import asyncio
import contextlib

from modelship.logging import get_logger
from modelship.openai.protocol.responses.streaming import ending, with_error_event
from modelship.openai.responses.stored_responses import fail_if_orphaned
from modelship.openai.state import responses as responses_state
from modelship.state import StateStore, StateStoreUnavailableError

logger = get_logger("openai.responses.background_stream")

# How often a follower polls the buffer for new events.
_POLL_INTERVAL_S = 0.25

# Held so a fire-and-forget buffer write isn't GC'd mid-write.
_pending_writes: set[asyncio.Task] = set()


class EventBuffer:
    """Writes a run's events to the buffer in event order without blocking the run: one write at a time, each taking
    every event queued while the one before it ran, so a slow store gets fewer, larger writes instead of falling
    behind. `flush_and_discard` waits for every queued event to be written before dropping the buffer, so a straggler
    can't land after it's gone."""

    def __init__(self, store: StateStore, identity: str, response_id: str) -> None:
        self._store = store
        self._identity = identity
        self._response_id = response_id
        self._queued: list[dict] = []
        self._writer: asyncio.Task | None = None

    async def tee(self, gen):
        """*gen*'s items, each event dict also buffered; the buffer is flushed and discarded once the terminal event
        passes."""
        async for item in gen:
            if isinstance(item, dict):
                self.append(item)
                if ending(item) is not None:
                    await self.flush_and_discard()
            yield item

    def append(self, event: dict) -> None:
        self._queued.append(event)
        if self._writer is None or self._writer.done():
            self._writer = asyncio.ensure_future(self._write())
            _pending_writes.add(self._writer)
            self._writer.add_done_callback(_pending_writes.discard)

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


def _terminal_event_from_response(response: dict, after_sequence: int) -> dict | None:
    """Synthesize the terminal event a follower missed, from the response's own final
    state. No event exists for `cancelled`; following simply ends there."""
    event_type = {
        "completed": "response.completed",
        "incomplete": "response.incomplete",
        "failed": "response.failed",
    }.get(response.get("status") or "")
    if event_type is None:
        return None
    return {"type": event_type, "sequence_number": after_sequence + 1, "response": response}


async def follow(store: StateStore, identity: str, response_id: str, *, after_sequence: int = -1):
    """Replay buffered events after *after_sequence*, then poll until terminal.
    Ends quietly (no error) if the response is deleted mid-follow."""
    resumed = after_sequence >= 0
    while True:
        try:
            events = await responses_state.read_stream_events_after(store, identity, response_id, after_sequence)
        except StateStoreUnavailableError:
            logger.exception("State store unavailable following response %s", response_id)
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
            logger.exception("State store unavailable following response %s", response_id)
            return
        if record is None:
            return
        record = await fail_if_orphaned(store, identity, response_id, record)
        response = record["response"]
        if response.get("status") in responses_state.TERMINAL_STATUSES:
            if after_sequence < 0:
                # Nothing has been seen yet (a fresh follow, not a resume from a real
                # cursor). The buffer can be fully written-and-discarded before this
                # follower's first poll — EventBuffer.tee discards it the instant
                # the terminal event passes through, and a tiny/fast generation can
                # finish quicker than _POLL_INTERVAL_S — so without this, a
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

        await asyncio.sleep(_POLL_INTERVAL_S)


__all__ = ["EventBuffer", "follow"]
