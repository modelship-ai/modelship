"""What the model reads as the result of a tool call that has none of its own: one that wasn't run. Each notice is a
JSON object, never a sentence, so it reads the same to a model in any language. ``mcp/queue.py`` gives them to the model
of a ``/v1/responses`` request.
"""

import json
from typing import Any


def _notice(**fields: Any) -> str:
    return json.dumps(fields, ensure_ascii=False)


def max_tool_calls_reached(limit: int) -> str:
    """The response already ran *limit* calls, its ``max_tool_calls``."""
    return _notice(error="max_tool_calls_reached", limit=limit)


def max_turns_reached(limit: int) -> str:
    """The response already took *limit* model turns, the most it runs calls for."""
    return _notice(error="max_turns_reached", limit=limit)


__all__ = ["max_tool_calls_reached", "max_turns_reached"]
