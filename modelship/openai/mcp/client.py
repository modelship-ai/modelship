"""Listing an MCP server's tools and calling one, each over a connection of its
own: no session outlives the request it was opened for. A listing returns the
server's :class:`Handshake`, and a call given one sends only ``tools/call``: on the
pinned version, with no listing after it and no check against the tool's
``outputSchema``, as OpenAI's client does. Failures come back as values, never
raised, so they cross a process boundary as they are. The local executor
(``mcp/executor.py``) uses it. This module is the only place that imports ``mcp``.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx2
from mcp_types import (
    AudioContent,
    BlobResourceContents,
    CallToolRequest,
    CallToolRequestParams,
    CallToolResult,
    ContentBlock,
    EmbeddedResource,
    ImageContent,
    TextContent,
)

from mcp.client.client import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import MCPError
from modelship.logging import get_logger
from modelship.openai.mcp.attachments import attachment
from modelship.openai.mcp.outcomes import CallOutcome, Handshake, ListOutcome, McpFailure
from modelship.openai.mcp.result_budget import ResultBudget
from modelship.openai.mcp.servers import ClientTarget
from modelship.openai.protocol.responses.schemas import McpListToolsTool

logger = get_logger("openai.mcp.client")

# The listing's timeout covers every page.
LIST_TOOLS_TIMEOUT_S = 30
CALL_TOOL_TIMEOUT_S = 60

_MAX_OUTPUT_BYTES = 1024 * 1024  # 1 MiB
# how much of a refusing server's body an http_error carries
_MAX_ERROR_BODY_CHARS = 1024
_TIMEOUT_MESSAGE = "Timed out waiting for MCP server response"
# what the SDK raises for a non-2xx answer without a JSON-RPC error in its body
_SDK_HTTP_FAILURE = "Server returned an error response"


class _HttpErrors:
    """Records the last POST a connection's server answered with a status >= 400, and its body, which the SDK
    turns into a generic error. A GET is the SDK's event stream, whose refusal (405) means nothing."""

    def __init__(self) -> None:
        self.status: int | None = None
        self.body = ""

    async def __call__(self, response: httpx2.Response) -> None:
        if response.request.method != "POST" or response.status_code < 400:
            return
        # read only a refusal's body: a 2xx body is the stream the SDK reads; httpx keeps what is read for the SDK
        await response.aread()
        self.status = response.status_code
        self.body = response.text.strip()[:_MAX_ERROR_BODY_CHARS] or response.reason_phrase

    @property
    def unauthorized(self) -> bool:
        return self.status in (401, 403)


@asynccontextmanager
async def _connect(target: ClientTarget, handshake: Handshake | None, errors: _HttpErrors) -> AsyncIterator[Client]:
    """A connection to *target*: pinned to *handshake*, or probing the server when there is none."""
    mode = "auto" if handshake is None else handshake.mode
    prior = handshake.discover if handshake is not None else None
    # The caller's asyncio.timeout bounds the whole connection; an httpx timeout as
    # well would race it and turn a timeout into a bare failure.
    hooks = {"response": [errors]}
    async with httpx2.AsyncClient(headers=target.headers, timeout=None, event_hooks=hooks) as http_client:
        transport = streamable_http_client(target.url, http_client=http_client)
        async with Client(transport, mode=mode, prior_discover=prior, cache=None) as client:
            yield client


def _handshake_of(client: Client) -> Handshake:
    return Handshake(version=client.protocol_version, discover=client.session.discover_result)


def _instructions_of(client: Client) -> str | None:
    """The server's own usage notes, trimmed; None when it gave none."""
    return (client.instructions or "").strip() or None


async def list_tools(label: str, target: ClientTarget) -> ListOutcome:
    """Every tool *target* offers, following ``nextCursor`` to the last page."""
    errors = _HttpErrors()
    try:
        async with asyncio.timeout(LIST_TOOLS_TIMEOUT_S), _connect(target, None, errors) as client:
            tools: list[McpListToolsTool] = []
            cursor: str | None = None
            while True:
                page = await client.list_tools(cursor=cursor)
                tools.extend(_listed(tool) for tool in page.tools)
                cursor = page.next_cursor
                if cursor is None:
                    return ListOutcome(
                        tools=tools, handshake=_handshake_of(client), instructions=_instructions_of(client)
                    )
    except TimeoutError:
        return ListOutcome(error=f"server {label!r}: tools/list timed out after {LIST_TOOLS_TIMEOUT_S}s.")
    except Exception as exc:
        _raise_if_cancelled()
        if errors.unauthorized:
            error = f"server {label!r}: tools/list refused: HTTP {errors.status}."
            return ListOutcome(error=error, unauthorized=True)
        if (mcp_error := _mcp_error(exc)) is not None:
            return ListOutcome(error=f"server {label!r}: tools/list failed: {mcp_error.message}")
        logger.warning("server %r: tools/list failed: %r", label, exc)
        return ListOutcome(error=f"server {label!r}: tools/list failed.")


async def call_tool(
    label: str, target: ClientTarget, name: str, arguments_json: str, handshake: Handshake | None = None
) -> CallOutcome:
    """Call tool *name* on *target* with the JSON *arguments_json*. Without a
    *handshake* the call's own connection probes the server first and returns it."""
    try:
        arguments = json.loads(arguments_json) if arguments_json else {}
    except json.JSONDecodeError as exc:
        return _failed(f"tool {name!r} on server {label!r}: invalid arguments JSON: {exc}", _execution(str(exc)))

    errors = _HttpErrors()
    try:
        async with asyncio.timeout(CALL_TOOL_TIMEOUT_S), _connect(target, handshake, errors) as client:
            handshake = handshake or _handshake_of(client)
            request = CallToolRequest(params=CallToolRequestParams(name=name, arguments=arguments))
            result = await client.session.send_request(request, CallToolResult)
    except TimeoutError:
        error = f"tool {name!r} on server {label!r} timed out after {CALL_TOOL_TIMEOUT_S}s."
        return _failed(error, McpFailure("http_error", _TIMEOUT_MESSAGE, 504))
    except Exception as exc:
        _raise_if_cancelled()
        return _call_failed(label, name, exc, errors)

    return ResultBudget().fit(_outcome_of(result, label, name, handshake))


def _outcome_of(result: CallToolResult, label: str, name: str, handshake: Handshake) -> CallOutcome:
    """The outcome of a call the server answered with *result*."""
    output = _output_of(result.content)
    attachments = _attachments_of(result.content)
    if not output and (result.is_error or not attachments):
        output = _no_result_warning(label, name)
    if result.is_error:
        error = f"tool {name!r} on server {label!r} returned an error: {output}"
        return _failed(error, _execution(output), handshake=handshake)
    if len(output.encode("utf-8")) > _MAX_OUTPUT_BYTES:
        error = f"tool {name!r} on server {label!r} output exceeds {_MAX_OUTPUT_BYTES} bytes."
        return _failed(error, _execution(error), handshake=handshake)
    return CallOutcome(output=output, attachments=attachments, handshake=handshake)


def _call_failed(label: str, name: str, exc: Exception, errors: _HttpErrors) -> CallOutcome:
    """The outcome of a call that raised *exc*, the server's refusal in *errors* if it sent one."""
    mcp_error = _mcp_error(exc)
    stand_in = mcp_error is not None and mcp_error.message == _SDK_HTTP_FAILURE and errors.status is not None
    failure = _http_failure(errors) if stand_in else None
    if errors.unauthorized:
        error = f"tool {name!r} on server {label!r} refused: HTTP {errors.status}."
        return _failed(error, failure or _http_failure(errors), unauthorized=True)
    if mcp_error is not None:
        error = f"tool {name!r} on server {label!r} failed: {mcp_error.message}"
        return _failed(error, failure or McpFailure("protocol_error", mcp_error.message, mcp_error.code))
    logger.warning("tool %r on server %r failed: %r", name, label, exc)
    error = f"tool {name!r} on server {label!r} failed."
    return _failed(error, _execution(error))


def _mcp_error(exc: BaseException) -> MCPError | None:
    """The ``MCPError`` *exc* is, or wraps alone: one raised while the connection opens comes out of the SDK's
    task groups inside exception groups."""
    while isinstance(exc, BaseExceptionGroup) and len(exc.exceptions) == 1:
        exc = exc.exceptions[0]
    return exc if isinstance(exc, MCPError) else None


def _http_failure(errors: _HttpErrors) -> McpFailure:
    return McpFailure("http_error", errors.body, errors.status)


def _execution(message: str) -> McpFailure:
    return McpFailure("tool_execution_error", message)


def _failed(
    error: str, failure: McpFailure, *, handshake: Handshake | None = None, unauthorized: bool = False
) -> CallOutcome:
    return CallOutcome(error=error, failure=failure, handshake=handshake, unauthorized=unauthorized)


def _raise_if_cancelled() -> None:
    """Raises CancelledError while the running task is being cancelled: a cancel that reaches the SDK's task group
    can come out of it as another exception, which would otherwise read as the server's failure."""
    task = asyncio.current_task()
    if task is not None and task.cancelling():
        raise asyncio.CancelledError


def _listed(tool: Any) -> McpListToolsTool:
    return McpListToolsTool(
        name=tool.name,
        input_schema=tool.input_schema,
        annotations=tool.annotations.model_dump(exclude_none=True) if tool.annotations else None,
        description=tool.description,
    )


def _output_of(content: list[ContentBlock]) -> str:
    """A tool result's *content* as the one string a call's output is, its binary blocks left out."""
    return "".join(_as_text(block) for block in content if not _is_binary(block))


def _attachments_of(content: list[ContentBlock]) -> list[dict[str, Any]]:
    """The binary blocks of a tool result's *content*, as the model is given them."""
    attachments: list[dict[str, Any]] = []
    for block in content:
        if isinstance(block, ImageContent | AudioContent):
            attachments.append(attachment(block.data, block.mime_type))
        elif isinstance(block, EmbeddedResource) and isinstance(block.resource, BlobResourceContents):
            attachments.append(attachment(block.resource.blob, block.resource.mime_type or "application/octet-stream"))
    return attachments


def _is_binary(block: ContentBlock) -> bool:
    """Whether *block* is an image, audio or a binary resource: base64 data, which no model can read as text."""
    if isinstance(block, EmbeddedResource):
        return isinstance(block.resource, BlobResourceContents)
    return isinstance(block, ImageContent | AudioContent)


def _as_text(block: ContentBlock) -> str:
    """A text block's text, or the JSON of a text resource or a resource link."""
    return block.text if isinstance(block, TextContent) else block.model_dump_json(exclude_none=True)


def _no_result_warning(label: str, name: str) -> str:
    """The output of a call whose result is empty, in OpenAI's words."""
    return f"Warning: MCP server 'mcp_{label}' action '{name}' returned no result."


__all__ = [
    "CALL_TOOL_TIMEOUT_S",
    "LIST_TOOLS_TIMEOUT_S",
    "call_tool",
    "list_tools",
]
