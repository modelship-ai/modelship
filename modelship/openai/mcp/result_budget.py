"""How much the MCP calls of one turn may return, text and images together: a ``/v1/responses`` response's
(``mcp/queue.py``) or those a realtime response made (``realtime/mcp/calls.py``). ``mcp/client.py`` holds a single
result to it too, before the result leaves the process that called the server. What a client sends itself is limited by
the size of its request instead.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from modelship.openai.mcp.attachments import image_size, notice_part
from modelship.openai.mcp.outcomes import CallOutcome, McpFailure
from modelship.openai.protocol.responses.call_notices import tool_results_too_large

# The results are stored with the conversation, and go to the model with every later turn.
MAX_RESULT_BYTES = 10 * 1024 * 1024


class ResultBudget:
    """What is left of ``MAX_RESULT_BYTES`` for the results of one turn's calls."""

    def __init__(self) -> None:
        self._left = MAX_RESULT_BYTES

    def fit(self, outcome: CallOutcome) -> CallOutcome:
        """*outcome* as the turn keeps it, taken off what is left: failed when its text doesn't fit, and with a
        notice in place of each image that doesn't."""
        text = outcome.output if outcome.error is None else outcome.error
        if not self._take(len(text.encode("utf-8"))):
            error = f"The tool results of this turn exceed {MAX_RESULT_BYTES} bytes."
            failure = McpFailure("tool_execution_error", error)
            return replace(outcome, output="", attachments=[], error=error, failure=failure)
        return replace(outcome, attachments=[self._fit_attachment(part) for part in outcome.attachments])

    def _fit_attachment(self, part: dict[str, Any]) -> dict[str, Any]:
        if part["type"] != "input_image" or self._take(image_size(part)):
            return part
        return notice_part(tool_results_too_large(MAX_RESULT_BYTES))

    def _take(self, size: int) -> bool:
        """Takes *size* bytes off what is left; False, taking none, when they don't fit."""
        if size > self._left:
            return False
        self._left -= size
        return True


__all__ = ["MAX_RESULT_BYTES", "ResultBudget"]
