"""`AppMcpCalls`: a replica's calls to the gateway's MCP app. No I/O; the app's handle is a fake."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from modelship.infer.callers import Caller
from modelship.infer.pipelines.realtime.mcp.app_calls import AppMcpCalls
from modelship.openai.mcp.client import CallOutcome, ListOutcome
from modelship.openai.mcp.executor import ServerListing
from modelship.openai.mcp.policy import ToolPolicy
from modelship.openai.mcp.route import McpRoute
from modelship.openai.mcp.servers import ClientServerRef, ClientTarget, ConfiguredServerRef

REF = ClientServerRef("home", ClientTarget("https://ha.example/mcp"))
CALLERS = (Caller("gateway-replica", "gateway-handle"), Caller("pipeline-replica", "pipeline-handle"))  # type: ignore[arg-type]


def _route(handle) -> MagicMock:
    route = MagicMock(spec=McpRoute)
    route.handle.return_value = handle
    route.servers.return_value = ["docs"]
    return route


@pytest.mark.asyncio
async def test_a_listing_asks_the_app():
    listing = ServerListing(ListOutcome(), ToolPolicy())
    handle = MagicMock()
    handle.list_tools.remote = AsyncMock(return_value=listing)
    assert await AppMcpCalls(_route(handle), CALLERS).list_tools(REF) is listing
    handle.list_tools.remote.assert_awaited_once_with(REF, callers=CALLERS)


@pytest.mark.asyncio
async def test_a_call_asks_the_app_with_the_handshake_and_the_callers():
    outcome = CallOutcome(output="done")
    handle = MagicMock()
    handle.call_tool.remote = AsyncMock(return_value=outcome)
    calls = AppMcpCalls(_route(handle), CALLERS)
    assert await calls.call_tool(ConfiguredServerRef("docs"), "read", "{}", None) is outcome
    handle.call_tool.remote.assert_awaited_once_with(ConfiguredServerRef("docs"), "read", "{}", None, callers=CALLERS)


@pytest.mark.asyncio
async def test_without_an_app_a_listing_and_a_call_fail_with_the_reason():
    calls = AppMcpCalls(_route(None))
    listing = await calls.list_tools(REF)
    outcome = await calls.call_tool(REF, "read", "{}", None)
    assert listing.outcome.error == "the MCP app isn't reachable."
    assert outcome.error == "the MCP app isn't reachable."
    assert outcome.failure is not None and outcome.failure.kind == "tool_execution_error"


@pytest.mark.asyncio
async def test_an_app_that_raises_fails_the_listing_and_the_call_without_raising():
    handle = MagicMock()
    handle.list_tools.remote = AsyncMock(side_effect=RuntimeError("replica died"))
    handle.call_tool.remote = AsyncMock(side_effect=RuntimeError("replica died"))
    calls = AppMcpCalls(_route(handle))
    assert (await calls.list_tools(REF)).outcome.error == "RuntimeError: replica died"
    assert (await calls.call_tool(REF, "read", "{}", None)).error == "RuntimeError: replica died"


def test_the_configured_servers_come_from_the_routing_snapshot():
    assert AppMcpCalls(_route(None)).configured_servers("qwen") == ["docs"]
