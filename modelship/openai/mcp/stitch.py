"""Stitching one model turn's Responses event stream into the outer response
the MCP loop builds. The stitcher renumbers the turn's events onto the outer
response and hands each function call, once the model has finished it, to a
:class:`CallHandler` (``mcp/queue.py``), which emits it; the stitcher knows
nothing of MCP. ``mcp/loop.py`` makes one per response.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from modelship.openai.mcp.output import EventStamper, ResponseOutput
from modelship.openai.protocol import ErrorResponse
from modelship.openai.protocol.responses.streaming import ending

_FUNCTION_CALL = "function_call"
_CALL_EVENTS = ("response.function_call_arguments.delta", "response.function_call_arguments.done")


@dataclass
class ModelCall:
    """A function call a model turn made: its item (final once ``done``), its
    position in the turn, and its events as the model sent them, for a call the
    client runs."""

    item: dict[str, Any]
    rel_oi: int | None
    events: list[dict[str, Any]] = field(default_factory=list)
    done: bool = False

    @property
    def name(self) -> str:
        return self.item.get("name") or ""

    @property
    def arguments(self) -> str:
        return self.item.get("arguments") or ""

    @property
    def cut_off(self) -> bool:
        """The model stopped before finishing the call."""
        return self.item.get("status") == "incomplete"


class CallHandler(ABC):
    """What the stitcher hands a turn's finished calls to, in the model's order."""

    @abstractmethod
    def handle(self, call: ModelCall) -> AsyncIterator[dict[str, Any]]:
        """Emit *call*, running it or handing it to the client."""

    @property
    @abstractmethod
    def turn_over(self) -> bool:
        """Whether the last call handled ended the model's turn."""


@dataclass
class TurnResult:
    """What one model turn left once its stream was read: its function calls in
    the model's order, and how the turn ended. ``read_to_end`` is false when the
    stitcher stopped early, so the caller cancels the turn."""

    calls: list[ModelCall] = field(default_factory=list)
    read_to_end: bool = False
    error: ErrorResponse | None = None
    failed: dict[str, Any] | None = None
    incomplete: dict[str, Any] | None = None


@dataclass
class _Turn:
    """One turn's bookkeeping: its outer output slots by inner ``output_index``,
    its calls, how many were handed over, and the events waiting behind a call
    the model hasn't finished."""

    slots: dict[int, int] = field(default_factory=dict)
    calls: dict[str, ModelCall] = field(default_factory=dict)
    order: list[ModelCall] = field(default_factory=list)
    handed: int = 0
    backlog: list[dict[str, Any]] = field(default_factory=list)
    final_items: dict[int, dict[str, Any]] = field(default_factory=dict)

    def call_for(self, event: dict[str, Any]) -> ModelCall:
        item = event.get("item") or {}
        call_id = item.get("id") or event.get("item_id") or ""
        call = self.calls.get(call_id)
        if call is None:
            call = self.calls[call_id] = ModelCall(item=item, rel_oi=event.get("output_index"))
            self.order.append(call)
        return call

    def next_call(self) -> ModelCall | None:
        return self.order[self.handed] if self.handed < len(self.order) else None


class Stitcher:
    """Renumbers model turns' events onto one outer response, in the model's order.

    An item's events go out with the outer sequence number and the outer
    ``output_index`` the item took when it was added. A function call's events
    are held back with the call, which goes to the handler once the model has
    finished it; the turn's later items wait behind it. The stitcher stops
    reading a turn as soon as a call ends it: nothing the model makes after that
    call is kept, and the caller cancels the turn."""

    def __init__(self, stamper: EventStamper, output: ResponseOutput) -> None:
        self._stamper = stamper
        self._output = output

    async def run_turn(
        self, inner_gen: AsyncIterator[Any], result: TurnResult, handler: CallHandler
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Read one model turn, yielding the outer response's events and filling *result*."""
        turn = _Turn()
        result.calls = turn.order
        async for event in inner_gen:
            if isinstance(event, ErrorResponse):
                result.error = event
                result.read_to_end = True
                return
            if not isinstance(event, dict):
                continue
            etype = event.get("type")
            if etype in ("response.created", "response.in_progress"):
                continue
            end = ending(event)
            if end == "failed":
                result.failed = event.get("response") or {}
                result.read_to_end = True
                return
            if end == "finished":
                response = event.get("response") or {}
                if etype == "response.incomplete":
                    result.incomplete = response.get("incomplete_details") or {}
                self._output.add_usage(response.get("usage"))
                self._finish(response.get("output") or [], turn)
                result.read_to_end = True
                async for out in self._advance(turn, handler):
                    yield out
                return

            if (event.get("item") or {}).get("type") == _FUNCTION_CALL or etype in _CALL_EVENTS:
                call = turn.call_for(event)
                call.events.append(event)
                if etype == "response.output_item.done":
                    call.item = event["item"]
                    call.done = True
            else:
                turn.backlog.append(event)
            async for out in self._advance(turn, handler):
                yield out
            if handler.turn_over:
                return

    async def _advance(self, turn: _Turn, handler: CallHandler) -> AsyncGenerator[dict[str, Any], None]:
        """Send out every event before the first call not yet handed over, then
        hand that call over once the model has finished it, and repeat."""
        while True:
            blocking = turn.next_call()
            limit = blocking.rel_oi if blocking is not None else None
            waiting = []
            for event in turn.backlog:
                rel_oi = event.get("output_index")
                if blocking is None or (isinstance(rel_oi, int) and isinstance(limit, int) and rel_oi < limit):
                    yield self._forward(event, turn)
                else:
                    waiting.append(event)
            turn.backlog = waiting
            if blocking is None or not blocking.done:
                return
            turn.handed += 1
            async for out in handler.handle(blocking):
                yield out
            if handler.turn_over:
                return

    def _forward(self, event: dict[str, Any], turn: _Turn) -> dict[str, Any]:
        rel_oi = event.get("output_index")
        if not isinstance(rel_oi, int):
            return self._stamper.renumber(event)
        etype = event.get("type")
        if etype == "response.output_item.added":
            turn.slots[rel_oi] = self._output.claim()
        slot = turn.slots.get(rel_oi)
        if etype == "response.output_item.done" and slot is not None:
            self._output.put(slot, turn.final_items.get(rel_oi, event.get("item") or {}))
        return self._stamper.renumber(event, slot)

    def _finish(self, output: list[dict[str, Any]], turn: _Turn) -> None:
        """Take the turn's final items: every call is finished now, and an item
        the model never streamed is added as it stands."""
        waiting = {event.get("output_index") for event in turn.backlog}
        for rel_oi, item in enumerate(output):
            if item.get("type") == _FUNCTION_CALL:
                call = turn.calls.get(item.get("id") or "")
                if call is None:
                    call = turn.calls[item.get("id") or ""] = ModelCall(item=item, rel_oi=rel_oi)
                    turn.order.append(call)
                call.item = item
                call.done = True
            elif rel_oi in turn.slots:
                self._output.put(turn.slots[rel_oi], item)
            elif rel_oi in waiting:
                turn.final_items[rel_oi] = item
            else:
                self._output.add(item)
