"""The `mcp` entries of a session's `tools`: what makes a `session.update`'s entries invalid, and how the session
echoes them, with their credentials redacted."""

from collections.abc import Collection

from modelship.openai.mcp.egress import https_problem
from modelship.openai.protocol.realtime import McpTool, RealtimeError, Tool

_REDACTED = "<redacted>"


def check_tools(tools: list[Tool], configured: Collection[str]) -> RealtimeError | None:
    """Why the session can't take *tools*, or None; *configured* are the names of the configured servers, which no
    entry's label may be."""
    labels: set[str] = set()
    for index, tool in enumerate(tools):
        if not isinstance(tool, McpTool):
            continue
        where = f"session.tools[{index}]"
        if (problem := tool.problem(where, label_only=True)) is not None:
            return RealtimeError(message=problem.message, code=problem.code, param=problem.param)
        if tool.server_label in labels:
            return RealtimeError(
                message=f"Duplicate MCP tool server_label {tool.server_label!r}. Each MCP tool must have a unique "
                "server_label.",
                code="invalid_value",
                param="session.tools",
            )
        labels.add(tool.server_label)
        if tool.server_label in configured:
            return RealtimeError(
                message=f"server_label {tool.server_label!r} is the name of a configured mcp server.",
                code="invalid_value",
                param=f"{where}.server_label",
            )
        if tool.server_url is not None and (reason := https_problem(tool.server_url)) is not None:
            return RealtimeError(message=reason, code="invalid_value", param=f"{where}.server_url")
        # an entry by its label alone may leave `require_approval` unsaid: the listing it names keeps its own
        unsaid = tool.server_url is None and tool.require_approval is None
        if tool.require_approval != "never" and not unsaid:
            return RealtimeError(
                message="require_approval other than 'never' is not supported yet.",
                code="invalid_value",
                param=f"{where}.require_approval",
            )
    return None


def echoed(tools: list[Tool]) -> list[Tool]:
    """*tools* as the session reports them: every header value and the `authorization` of an `mcp` entry become
    `<redacted>`, and `authorization` also shows as the `Authorization` header, as OpenAI echoes it."""
    return [_echo(tool) if isinstance(tool, McpTool) else tool for tool in tools]


def _echo(tool: McpTool) -> McpTool:
    headers = {key: _REDACTED for key in tool.headers or {}}
    if tool.authorization is not None:
        headers["Authorization"] = _REDACTED
    return tool.model_copy(
        update={"headers": headers or None, "authorization": _REDACTED if tool.authorization is not None else None}
    )
