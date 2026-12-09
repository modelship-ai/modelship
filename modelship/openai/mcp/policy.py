"""The tool policy of one MCP server: which of its tools the model sees
(``allowed_tools``) and which need the client's approval (``require_approval``),
in the Responses API's shapes. ``mcp/spec.py`` builds one per ``mcp`` tool of a
request; it imports neither Ray nor ``mcp``, so a config schema can use it.

The shapes are typed as OpenAI checks them (probed 2026-12-07): no coercion, an
unknown key refused at any depth, ``null`` the same as leaving a field out.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Discriminator, StrictBool, StrictStr, Tag, ValidationError

from modelship.openai.protocol.responses.schemas import McpListToolsTool


class ToolFilter(BaseModel):
    """Tools picked by name, by the ``readOnlyHint`` annotation, or both."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tool_names: list[StrictStr] | None = None
    read_only: StrictBool | None = None


class ApprovalFilter(BaseModel):
    """``require_approval``'s object form: the tools that never or always need approval."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    never: ToolFilter | None = None
    always: ToolFilter | None = None


def _shape(value: Any) -> str | None:
    """Which form a policy field takes; None refuses the value as no form at all."""
    if isinstance(value, (dict, ToolFilter, ApprovalFilter)):
        return "object"
    if isinstance(value, list):
        return "names"
    if isinstance(value, str):
        return "mode"
    return None


AllowedTools = Annotated[
    Annotated[list[StrictStr], Tag("names")] | Annotated[ToolFilter, Tag("object")], Discriminator(_shape)
]
RequireApproval = Annotated[
    Annotated[Literal["always", "never"], Tag("mode")] | Annotated[ApprovalFilter, Tag("object")],
    Discriminator(_shape),
]


def _read_only(tool: McpListToolsTool) -> bool:
    annotations = tool.annotations or {}
    return bool(annotations.get("readOnlyHint") or annotations.get("read_only_hint"))


_TAGS = ("names", "object", "mode")


def _message(error: Any) -> str:
    """Today's 400 wording for a pydantic error on a policy field. The location
    holds the union tags and list indexes, which the field path leaves out."""
    loc = error["loc"]
    path = ".".join(part for part in loc if isinstance(part, str) and part not in _TAGS)
    kind = error["type"]
    if kind == "extra_forbidden":
        return f"unknown parameter '{path}'"
    if kind == "list_type" or isinstance(loc[-1], int):
        return f"'{path}' must be a list of strings"
    if path in ("allowed_tools", "require_approval"):
        return f"unsupported '{path}' shape"
    if kind == "model_type":
        return f"'{path}' must be an object"
    return f"'{path}' must be a boolean"


class ToolPolicy(BaseModel):
    """``allowed_tools`` and ``require_approval`` as a request or config sends them.
    :meth:`parse` refuses a malformed one; :meth:`filter` and
    :meth:`requires_approval` read it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    allowed_tools: AllowedTools | None = None
    require_approval: RequireApproval | None = None

    @classmethod
    def parse(cls, allowed_tools: Any = None, require_approval: Any = None) -> ToolPolicy:
        """The policy of the two raw fields; ``ValueError`` names the first malformed one."""
        try:
            return cls(allowed_tools=allowed_tools, require_approval=require_approval)
        except ValidationError as exc:
            raise ValueError(_message(exc.errors()[0])) from None

    def same_allowed_tools(self, stored: Any) -> bool:
        """Whether *stored*, a raw ``allowed_tools`` a listing was kept under, filters as this one does."""
        try:
            return ToolPolicy(allowed_tools=stored).allowed_tools == self.allowed_tools
        except ValidationError:
            return False

    def filter(self, tools: list[McpListToolsTool]) -> list[McpListToolsTool]:
        """The tools ``allowed_tools`` lets the model see: a name list, or a
        :class:`ToolFilter` whose ``tool_names`` and ``read_only`` both apply."""
        allowed = self.allowed_tools
        if allowed is None:
            return tools
        if isinstance(allowed, list):
            return [t for t in tools if t.name in allowed]
        if allowed.tool_names is not None:
            tools = [t for t in tools if t.name in allowed.tool_names]
        if allowed.read_only:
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
        never = setting.never or ToolFilter()
        always = setting.always or ToolFilter()
        if tool.name in (never.tool_names or []):
            return False
        if tool.name in (always.tool_names or []):
            return True
        return not (never.read_only and _read_only(tool))


__all__ = ["AllowedTools", "ApprovalFilter", "RequireApproval", "ToolFilter", "ToolPolicy"]
