"""The outer response the MCP loop builds from its model turns and tool calls:
:class:`EventStamper` gives every event the response's one ``sequence_number``
series, and :class:`ResponseOutput` holds its output items by ``output_index``
and builds the response objects its lifecycle events carry. ``mcp/loop.py``
makes one of each per response and shares them with ``mcp/stitch.py`` and
``mcp/queue.py``.
"""

from __future__ import annotations

import time
from typing import Any

from modelship.openai.mcp.attachments import CallAttachments, items_with_attachments
from modelship.openai.protocol.responses.adapter import build_response_object, parse_output_item
from modelship.openai.protocol.responses.schemas import (
    ResponseInputTokensDetails,
    ResponseOutputTokensDetails,
    ResponsesRequest,
    ResponseUsage,
)


class EventStamper:
    """Numbers the outer response's events: one ``sequence_number`` series
    across every model turn and tool call."""

    def __init__(self) -> None:
        self._seq = 0

    def _next(self) -> int:
        n = self._seq
        self._seq += 1
        return n

    def stamp(self, event_type: str, output_index: int | None = None, **payload: Any) -> dict[str, Any]:
        """A new event of the outer response."""
        out: dict[str, Any] = {"type": event_type, "sequence_number": self._next(), **payload}
        if output_index is not None:
            out["output_index"] = output_index
        return out

    def renumber(self, event: dict[str, Any], output_index: int | None = None) -> dict[str, Any]:
        """A model turn's *event* as the outer response's: its next sequence
        number and, when the event has one, the outer *output_index*."""
        out = {**event, "sequence_number": self._next()}
        if "output_index" in out:
            out["output_index"] = output_index
        return out


def _sum_usage(a: ResponseUsage | None, b: ResponseUsage | None) -> ResponseUsage | None:
    if a is None:
        return b
    if b is None:
        return a
    a_in = a.input_tokens_details.cached_tokens if a.input_tokens_details else 0
    b_in = b.input_tokens_details.cached_tokens if b.input_tokens_details else 0
    a_out = a.output_tokens_details.reasoning_tokens if a.output_tokens_details else 0
    b_out = b.output_tokens_details.reasoning_tokens if b.output_tokens_details else 0
    return ResponseUsage(
        input_tokens=a.input_tokens + b.input_tokens,
        output_tokens=a.output_tokens + b.output_tokens,
        total_tokens=a.total_tokens + b.total_tokens,
        input_tokens_details=ResponseInputTokensDetails(cached_tokens=a_in + b_in),
        output_tokens_details=ResponseOutputTokensDetails(reasoning_tokens=a_out + b_out),
    )


class ResponseOutput:
    """The outer response's output items in ``output_index`` order, its summed
    usage, the response objects built from them, and the ``attachments`` its MCP calls returned, which those objects
    leave out. An item takes its slot when its ``output_item.added`` goes out and is filled in when it's done."""

    def __init__(self, request: ResponsesRequest, response_id: str) -> None:
        self._request = request
        self._response_id = response_id
        self._created_at = int(time.time())
        self._items: list[dict[str, Any] | None] = []
        self._refused: dict[int, list[dict[str, Any]]] = {}  # by the output_index the next item takes
        self.attachments: CallAttachments = {}
        self.usage: ResponseUsage | None = None

    def claim(self) -> int:
        """Reserve the next output slot."""
        self._items.append(None)
        return len(self._items) - 1

    def put(self, index: int, item: dict[str, Any]) -> None:
        """Fill slot *index* with its finished *item*."""
        self._items[index] = item

    def add(self, item: dict[str, Any]) -> int:
        """Claim the next slot for a finished *item*."""
        index = self.claim()
        self.put(index, item)
        return index

    def add_refused(self, call: dict[str, Any], result: str) -> None:
        """Keep the function call item *call*, which was refused, and the *result* the model reads for it: the model
        sees both in :meth:`as_input`, the response's output has neither."""
        answer = {"type": "function_call_output", "call_id": call.get("call_id"), "output": result}
        self._refused.setdefault(len(self._items), []).extend([call, answer])

    def as_input(self) -> list[dict[str, Any]]:
        """What the model's next turn reads of this response: the finished items, with their attachments, and the
        refused calls, in order."""
        found: list[dict[str, Any]] = []
        for index, item in enumerate([*self._items, None]):
            found.extend(self._refused.get(index, []))
            if item is not None:
                found.append(item)
        return items_with_attachments(found, self.attachments)

    def items(self) -> list[dict[str, Any]]:
        """The finished items, in order."""
        return [item for item in self._items if item is not None]

    def add_usage(self, usage: dict[str, Any] | None) -> None:
        if usage is not None:
            self.usage = _sum_usage(self.usage, ResponseUsage.model_validate(usage))

    def response(
        self,
        status: str,
        *,
        incomplete_reason: str | None = None,
        error: dict[str, str] | None = None,
        with_output: bool = True,
    ) -> dict[str, Any]:
        """The response object with *status*, as a lifecycle event carries it."""
        response = build_response_object(
            self._request,
            status=status,
            output=[parse_output_item(item) for item in self.items()] if with_output else [],
            usage=self.usage if with_output else None,
            incomplete={"reason": incomplete_reason} if incomplete_reason else None,
            response_id=self._response_id,
            created_at=self._created_at,
            completed_at=int(time.time()) if status == "completed" else None,
            error=error,
            background=bool(self._request.background),
        )
        return response.model_dump(mode="json")
