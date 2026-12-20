"""Parsing the Responses ``mcp`` tool type: no I/O here, just turning a request's
``tools[]`` dicts into :class:`~modelship.openai.mcp.servers.McpServer` objects,
and refusing a malformed one with a 400 worded as OpenAI words it; :func:`wants_mcp`
and :func:`mcp_labels` are what the gateway reads of them.
"""

from __future__ import annotations

from http import HTTPStatus
from typing import Any

from pydantic import ValidationError

from modelship.openai.mcp.entry import ResponsesMcpEntry
from modelship.openai.mcp.servers import McpServer
from modelship.openai.protocol import ResponsesRequest, create_error_response
from modelship.openai.responses.errors import ResponsesApiError
from modelship.openai.utils.openai_errors import first_problem, given

# the union members pydantic names in an error's location, which aren't part of the param path
_POLICY_TAGS = frozenset({"names", "object", "mode"})


def _refuse(message: str, *, param: str | None, code: str | None = None) -> ResponsesApiError:
    return ResponsesApiError(
        create_error_response(
            message, err_type="invalid_request_error", status_code=HTTPStatus.BAD_REQUEST, param=param, code=code
        )
    )


def _invalid_entry(error: ValidationError, index: int) -> ResponsesApiError:
    """The 400 for the first problem pydantic found in the entry at *index*. A header whose value isn't a string is
    named by ``headers``, as OpenAI names it."""
    errors = error.errors()
    problem = errors[0]
    loc = problem["loc"]
    if loc[:1] == ("headers",) and len(loc) > 1:
        param = f"tools[{index}].headers"
        message = f"Invalid type for {param!r}: expected string, but got {given(problem['input'])} instead."
        return _refuse(message, param=param, code="invalid_type")
    found = first_problem(errors, f"tools[{index}]", _POLICY_TAGS, list_of="strings")
    return _refuse(found.message, param=found.param, code=found.code)


def _checked(entry: ResponsesMcpEntry, index: int) -> str:
    """The URL of the server *entry* names, once the keys that go together or exclude one another are checked."""
    problem = entry.problem(f"tools[{index}]", label_only=False)
    if problem is not None:
        raise _refuse(problem.message, param=problem.param, code=problem.code)
    assert entry.server_url is not None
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


def wants_mcp(request: ResponsesRequest) -> bool:
    """Whether *request* declares at least one ``mcp`` tool."""
    return any(isinstance(t, dict) and t.get("type") == "mcp" for t in (request.tools or []))


def mcp_labels(request: ResponsesRequest) -> set[str]:
    """The ``server_label`` of every ``mcp`` tool *request* declares."""
    return {
        t["server_label"]
        for t in (request.tools or [])
        if isinstance(t, dict) and t.get("type") == "mcp" and isinstance(t.get("server_label"), str)
    }


__all__ = ["mcp_labels", "split_mcp_tools", "wants_mcp"]
