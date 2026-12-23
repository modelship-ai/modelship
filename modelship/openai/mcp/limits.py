"""How many MCP calls one ``/v1/responses`` response runs. ``mcp/loop.py`` makes one :class:`CallLimits` per response
and reports its model turns to it; ``mcp/queue.py`` asks it before each call and reports what became of the call.

A call past a limit isn't run: the model reads why as its result and goes again, so it can answer with what it has. A
model that keeps calling is stopped after ``MAX_REFUSED_TURNS`` turns.
"""

from __future__ import annotations

from modelship.openai.protocol.responses.call_notices import max_tool_calls_reached, max_turns_reached

# Model turns whose calls run, whatever max_tool_calls says: the end of a model that never stops calling.
MAX_TURNS = 100

# Turns with a refused call after which the response ends without the model's answer.
MAX_REFUSED_TURNS = 3


class CallLimits:
    """One response's count of the calls it ran, approved ones included, and of its model turns, against the client's
    *max_tool_calls* and ``MAX_TURNS``."""

    def __init__(self, max_tool_calls: int | None) -> None:
        self._max_tool_calls = max_tool_calls
        self._ran = 0
        self._turns = 0
        self._refused_turns = 0
        self._turn_refused = False

    @property
    def exhausted(self) -> bool:
        """Whether the model kept calling past a limit for ``MAX_REFUSED_TURNS`` turns."""
        return self._refused_turns >= MAX_REFUSED_TURNS

    def refusal(self) -> str | None:
        """What the model reads instead of the next call's result, or None when the call may run."""
        if self._max_tool_calls is not None and self._ran >= self._max_tool_calls:
            return max_tool_calls_reached(self._max_tool_calls)
        if self._turns > MAX_TURNS:
            return max_turns_reached(MAX_TURNS)
        return None

    def turn_started(self) -> None:
        self._turns += 1
        self._turn_refused = False

    def call_ran(self) -> None:
        self._ran += 1

    def call_refused(self) -> None:
        if not self._turn_refused:
            self._turn_refused = True
            self._refused_turns += 1


__all__ = ["MAX_REFUSED_TURNS", "MAX_TURNS", "CallLimits"]
