"""How much the MCP calls of one turn may return, text and images together. They are stored with the conversation and go
to the model with every later turn."""

from dataclasses import replace

from modelship.openai.mcp.outcomes import CallOutcome, McpFailure
from modelship.openai.protocol.responses.call_notices import tool_results_too_large

MAX_TURN_BYTES = 10 * 1024 * 1024


class ResultBudget:
    """What one turn's calls may still return: one per ``/v1/responses`` response (``mcp/queue.py``), or per realtime
    response that made calls (``realtime/mcp/calls.py``)."""

    def __init__(self) -> None:
        self._left = MAX_TURN_BYTES

    def charge(self, outcome: CallOutcome) -> CallOutcome:
        """*outcome*, failed when its text doesn't fit, and with a notice in place of each image that doesn't."""
        text = outcome.output if outcome.error is None else outcome.error
        if not self._fits(len(text.encode())):
            error = f"The tool results of this turn exceed {MAX_TURN_BYTES} bytes."
            return CallOutcome(error=error, failure=McpFailure("tool_execution_error", error))
        notice = {"type": "input_text", "text": tool_results_too_large(MAX_TURN_BYTES)}
        kept = [
            part if part["type"] != "input_image" or self._fits(len(part["image_url"]) * 3 // 4) else notice
            for part in outcome.attachments
        ]
        return replace(outcome, attachments=kept)

    def _fits(self, size: int) -> bool:
        """Whether *size* bytes are left, which are then used up."""
        if size > self._left:
            return False
        self._left -= size
        return True


__all__ = ["MAX_TURN_BYTES", "ResultBudget"]
