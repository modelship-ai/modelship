"""What the model reads as the result of an MCP call that has none of its own: one that was refused or rejected, or that
hasn't ended. Each notice is a JSON object, never a sentence, so it reads the same to a model in any language. The
``/v1/responses`` loop (``mcp/limits.py``), the Responses input adapter (``adapter.py``) and a realtime session's
conversation use them.
"""

import json
from typing import Any


def _notice(**fields: Any) -> str:
    return json.dumps(fields, ensure_ascii=False)


# A call that waits for its approval or its turn, or runs.
CALL_IN_PROGRESS = _notice(status="in_progress")


def call_rejected(reason: str | None) -> str:
    """The client rejected the call, for *reason* when it gave one."""
    return _notice(error="tool_call_rejected", reason=reason) if reason else _notice(error="tool_call_rejected")


def max_tool_calls_reached(limit: int) -> str:
    """The response already ran *limit* calls, its ``max_tool_calls``."""
    return _notice(error="max_tool_calls_reached", limit=limit)


def max_turns_reached(limit: int) -> str:
    """The response already took *limit* model turns, the most it runs calls for."""
    return _notice(error="max_turns_reached", limit=limit)


__all__ = ["CALL_IN_PROGRESS", "call_rejected", "max_tool_calls_reached", "max_turns_reached"]
