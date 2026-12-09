"""Parsing the Responses ``mcp`` tool type: no I/O here, just turning a request's
``tools[]`` dicts into :class:`~modelship.openai.mcp.servers.McpServer` objects,
and refusing a malformed one with a 400 worded as OpenAI words it.
"""

from __future__ import annotations

from http import HTTPStatus
from typing import Any

from pydantic import ValidationError

from modelship.openai.mcp.entry import ResponsesMcpEntry
from modelship.openai.mcp.servers import McpServer
from modelship.openai.protocol import create_error_response
from modelship.openai.utils.openai_errors import Problem, given, param_path, problem_of
from modelship.openai.utils.responses import ResponsesApiError

# the union members pydantic names in an error's location, which aren't part of the param path
_POLICY_TAGS = frozenset({"names", "object", "mode"})


def _refuse(message: str, *, param: str, code: str | None = None) -> ResponsesApiError:
    return ResponsesApiError(
        create_error_response(
            message, err_type="invalid_request_error", status_code=HTTPStatus.BAD_REQUEST, param=param, code=code
        )
    )


def _refuse_problem(problem: Problem) -> ResponsesApiError:
    return _refuse(problem.message, param=problem.param, code=problem.code)


def _invalid_entry(error: ValidationError, index: int) -> ResponsesApiError:
    """The 400 for the first problem pydantic found in the entry at *index*. A header whose value isn't a string is
    named by ``headers``, as OpenAI names it."""
    problem = error.errors()[0]
    loc = problem["loc"]
    if loc[:1] == ("headers",) and len(loc) > 1:
        param = f"tools[{index}].headers"
        message = f"Invalid type for {param!r}: expected string, but got {given(problem['input'])} instead."
        return _refuse(message, param=param, code="invalid_type")
    return _refuse_problem(problem_of(problem, param_path(f"tools[{index}]", loc, _POLICY_TAGS), list_of="strings"))


def _unsupported(index: int, key: str, message: str) -> ResponsesApiError:
    return _refuse(message, param=f"tools[{index}].{key}", code="unsupported_parameter")


def _checked(entry: ResponsesMcpEntry, index: int) -> str:
    """The URL of the server *entry* names, once the keys that go together or exclude one another are checked."""
    where = f"tools[{index}]"
    if entry.server_url is None:
        if entry.connector_id is not None:
            raise _unsupported(
                index,
                "connector_id",
                "OpenAI-hosted MCP connectors ('connector_id') are not supported; supply 'server_url'.",
            )
        if entry.tunnel_id is not None:
            raise _unsupported(index, "tunnel_id", "'tunnel_id' is not supported; supply 'server_url'.")
        raise _refuse(
            f"Missing mutually exclusive parameters: {where!r}. Ensure you are providing exactly one of: "
            "'server_url', 'connector_id', or 'tunnel_id'.",
            param=where,
            code="missing_mutually_exclusive_parameters",
        )
    for key in ("connector_id", "tunnel_id"):
        if getattr(entry, key) is not None:
            raise _refuse(
                f"Mutually exclusive parameters: {where!r}. Ensure you are only providing one of: 'server_url' or "
                f"{key!r}.",
                param=where,
                code="mutually_exclusive_parameters",
            )
    if entry.defer_loading:
        raise _unsupported(index, "defer_loading", "'defer_loading' is not supported.")
    if entry.allowed_callers is not None:
        raise _unsupported(index, "allowed_callers", "'allowed_callers' is not supported.")
    if entry.authorization is not None and any(key.lower() == "authorization" for key in entry.headers or {}):
        raise _refuse("Cannot specify both 'authorization' parameter and 'Authorization' header.", param="headers")
    return entry.server_url


def split_mcp_tools(tools: list[dict[str, Any]] | None) -> tuple[list[McpServer], list[dict[str, Any]]]:
    """Partition ``type: "mcp"`` tool dicts from the rest. Client ``function`` (and any
    other) tools pass through untouched in the second element."""
    if not tools:
        return [], []
    servers: list[McpServer] = []
    other: list[dict[str, Any]] = []
    for index, tool in enumerate(tools):
        if tool.get("type") != "mcp":
            other.append(tool)
            continue
        try:
            entry = ResponsesMcpEntry.model_validate(tool)
        except ValidationError as exc:
            raise _invalid_entry(exc, index) from exc
        server_url = _checked(entry, index)
        if any(server.label == entry.server_label for server in servers):
            raise _refuse(
                f"Duplicate MCP server_label {entry.server_label!r} found in 'tools' parameter.", param="tools"
            )
        servers.append(entry.server(server_url))
    return servers, other


__all__ = ["split_mcp_tools"]
