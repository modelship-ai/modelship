"""What the model reads as the result of an MCP call that has none of its own: one that was refused or rejected, or that
hasn't ended; and in place of a file in a tool's result that it can't be given. Each notice is a JSON object, never a
sentence, so it reads the same to a model in any language. The ``/v1/responses`` loop (``mcp/limits.py``),
the Responses input adapter (``adapter.py``) and a realtime session's conversation use them; ``mcp/attachments.py``,
``mcp/result_budget.py``, the adapter and ``normalize_chat_messages`` (``utils/chat.py``) those for a file.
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


def tool_results_too_large(max_bytes: int) -> str:
    """With this file the tool results of the turn would hold more than *max_bytes*."""
    return _notice(error="tool_results_too_large", max_bytes=max_bytes)


def file_not_supported(kind: str) -> str:
    """The tool returned a file of *kind*, its MIME type where that is known, which the model can't read."""
    return _notice(error="file_not_supported", type=kind)


# The tool returned an image and the response that was to read it failed.
IMAGE_NOT_READ = _notice(error="image_not_read")


__all__ = [
    "CALL_IN_PROGRESS",
    "IMAGE_NOT_READ",
    "call_rejected",
    "file_not_supported",
    "max_tool_calls_reached",
    "max_turns_reached",
    "tool_results_too_large",
]
