"""The gateway's side of a ``/v1/responses`` request with ``mcp`` tools: the MCP app runs it
(``mcp/loop.py``, ``infer/mcp_deployment.py``) and this relays its stream as what a model's stream gives the
gateway's three callers (HTTP, background, WebSocket): event dicts when ``request.stream`` is truthy, a single
``ResponseObject`` when falsy, an ``ErrorResponse`` first for a refusal.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncGenerator, AsyncIterator
from http import HTTPStatus
from typing import Any, cast

from ray.serve.handle import DeploymentHandle, DeploymentResponseGenerator

from modelship.infer import infer_config
from modelship.logging import get_logger
from modelship.openai.mcp.loop import McpLoopContext, McpOutcome
from modelship.openai.protocol import ErrorResponse, create_error_response
from modelship.openai.protocol.responses.schemas import ResponseObject, ResponsesRequest
from modelship.openai.protocol.responses.streaming import ending
from modelship.openai.utils.remote_stream import RemoteStream

logger = get_logger("openai.mcp.relay")

# How long the app may take to send its first item, `response.created` or a refusal: a replica's cold start, or a
# cluster with no node that can host one.
FIRST_ITEM_TIMEOUT_S = 30


def mcp_not_ready() -> ErrorResponse:
    return create_error_response("mcp not ready", err_type="api_error", status_code=HTTPStatus.SERVICE_UNAVAILABLE)


async def relay_events(
    stream: AsyncIterator[Any], request: ResponsesRequest, context: McpLoopContext
) -> AsyncGenerator[Any, None]:
    """*stream*'s items for the client: its :class:`McpOutcome` goes into *context*; a non-streamed request gets its
    terminal event's response as one ``ResponseObject``."""
    terminal: dict[str, Any] | None = None
    async for item in stream:
        if isinstance(item, McpOutcome):
            context.asked, context.servers, context.configured = item.asked, item.servers, item.configured
        elif request.stream:
            yield item
        elif isinstance(item, ErrorResponse):
            yield item
            return
        elif ending(item) is not None:
            terminal = item.get("response")
    if not request.stream and terminal is not None:
        yield ResponseObject.model_validate(terminal)


async def run_on_mcp_app(
    app: DeploymentHandle,
    model: DeploymentHandle,
    request: ResponsesRequest,
    context: McpLoopContext,
    headers: dict[str, str],
    registry: Any,
    req_id: str,
    identity: str,
    response_id: str | None = None,
) -> AsyncGenerator[Any, None]:
    """Runs *request* on the MCP *app* against *model* and relays it. The model's calls carry the disconnect
    *registry* (the shared one when None): when the app fails mid-response its model call has no caller left to
    cancel it, so *req_id* is marked there and the model stops."""
    registry = registry if registry is not None else infer_config.get_disconnect_registry()
    stream = cast(
        "DeploymentResponseGenerator[Any]",
        app.respond.options(stream=True).remote(
            request, model.app_name, context, headers, registry, req_id, identity, response_id
        ),
    )
    # once the client has the response's end, the app's stream is left to run out
    answered = False
    try:
        async with RemoteStream(stream, ended=lambda: answered) as items:
            try:
                first = await asyncio.wait_for(anext(items), FIRST_ITEM_TIMEOUT_S)
            except TimeoutError:
                logger.warning("MCP app sent nothing in %d s for request %s", FIRST_ITEM_TIMEOUT_S, req_id)
                # before the yield: a caller that stops at an error never resumes or closes this generator
                items.cancel()
                yield mcp_not_ready()
                return
            except StopAsyncIteration:
                return
            async for item in relay_events(_prepend(first, items), request, context):
                answered = answered or ending(item) is not None
                yield item
    except Exception:
        with contextlib.suppress(Exception):
            await registry.set.remote(req_id)
        raise


async def _prepend(first: Any, rest: AsyncIterator[Any]) -> AsyncGenerator[Any, None]:
    yield first
    async for item in rest:
        yield item


__all__ = ["FIRST_ITEM_TIMEOUT_S", "mcp_not_ready", "relay_events", "run_on_mcp_app"]
