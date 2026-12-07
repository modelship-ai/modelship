"""The tool policy of one MCP server: which of its tools the model sees
(``allowed_tools``) and which need the client's approval (``require_approval``),
in the Responses API's shapes. ``mcp/spec.py`` builds one per ``mcp`` tool of a
request; it imports neither Ray nor ``mcp``, so a config schema can validate with it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from modelship.openai.protocol.responses.schemas import McpListToolsTool


def _read_only(tool: McpListToolsTool) -> bool:
    annotations = tool.annotations or {}
    return bool(annotations.get("readOnlyHint") or annotations.get("read_only_hint"))


def _tool_names(value: Any, field: str) -> list[str]:
    """A ``tool_names`` value must be a list of strings: a bare string would turn
    ``name in tool_names`` into a substring test."""
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ValueError(f"'{field}' must be a list of strings")
    return value


def _require_bool(value: Any, field: str) -> None:
    """``isinstance(1, bool)`` is False, so ints are refused too."""
    if not isinstance(value, bool):
        raise ValueError(f"'{field}' must be a boolean")


@dataclass(frozen=True)
class ToolPolicy:
    """``allowed_tools`` and ``require_approval`` as a request or config sends them.
    :meth:`validate` refuses a malformed one; :meth:`filter` and
    :meth:`requires_approval` read a valid one."""

    allowed_tools: Any = None
    require_approval: Any = None

    def validate(self) -> None:
        """Raise ``ValueError`` naming the first malformed field."""
        allowed = self.allowed_tools
        if isinstance(allowed, list):
            _tool_names(allowed, "allowed_tools")
        elif isinstance(allowed, dict):
            if "read_only" in allowed:
                _require_bool(allowed["read_only"], "allowed_tools.read_only")
            if allowed.get("tool_names") is not None:
                _tool_names(allowed["tool_names"], "allowed_tools.tool_names")
        elif allowed is not None:
            raise ValueError("unsupported 'allowed_tools' shape")

        approval = self.require_approval
        if approval is None or approval in ("always", "never"):
            return
        if not isinstance(approval, dict):
            raise ValueError("unsupported 'require_approval' shape")
        buckets = [key for key in ("never", "always") if key in approval]
        for key in buckets:
            if not isinstance(approval[key], dict):
                raise ValueError(f"'require_approval.{key}' must be an object")
            if "read_only" in approval[key]:
                _require_bool(approval[key]["read_only"], f"require_approval.{key}.read_only")
        for key in buckets:
            if approval[key].get("tool_names") is not None:
                _tool_names(approval[key]["tool_names"], f"require_approval.{key}.tool_names")

    def filter(self, tools: list[McpListToolsTool]) -> list[McpListToolsTool]:
        """The tools ``allowed_tools`` lets the model see: a name list,
        ``{"tool_names": [...]}`` and/or ``{"read_only": true}``."""
        allowed = self.allowed_tools
        if allowed is None:
            return tools
        if isinstance(allowed, list):
            return [t for t in tools if t.name in allowed]
        names = allowed.get("tool_names")
        if names is not None:
            tools = [t for t in tools if t.name in names]
        if allowed.get("read_only"):
            tools = [t for t in tools if _read_only(t)]
        return tools

    def requires_approval(self, tool: McpListToolsTool) -> bool:
        """Whether a call of *tool* waits for the client. Unset means ``"always"``,
        OpenAI's default; a name list wins over ``read_only``, ``never`` over ``always``."""
        setting = self.require_approval
        if setting is None or setting == "always":
            return True
        if setting == "never":
            return False
        never = setting.get("never") or {}
        always = setting.get("always") or {}
        if tool.name in (never.get("tool_names") or []):
            return False
        if tool.name in (always.get("tool_names") or []):
            return True
        return not (never.get("read_only") and _read_only(tool))


__all__ = ["ToolPolicy"]
