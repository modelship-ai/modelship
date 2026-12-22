"""`AppMcpCalls`: a pipeline replica's :class:`~modelship.infer.pipelines.realtime.mcp.port.McpCalls`, over the
gateway's Responses app."""

from modelship.deploy.responses_route import ResponsesRoute
from modelship.infer.callers import Caller
from modelship.infer.pipelines.realtime.mcp.port import McpCalls
from modelship.logging import get_logger
from modelship.openai.mcp.outcomes import CallOutcome, Handshake, ListOutcome, McpFailure, ServerListing
from modelship.openai.mcp.policy import ToolPolicy
from modelship.openai.mcp.servers import ServerRef

logger = get_logger("realtime")

_UNREACHABLE = "the Responses app isn't reachable."


class AppMcpCalls(McpCalls):
    """Lists and calls through the app *route* names; while it names none, or the app isn't ready, a listing or a call
    fails with that reason. Each carries *callers*, the replicas the session came through, so the app stops it once one
    dies."""

    def __init__(self, route: ResponsesRoute, callers: tuple[Caller, ...] = ()):
        self._route = route
        self._callers = callers

    def configured_servers(self, model: str) -> list[str]:
        return self._route.servers(model)

    async def list_tools(self, ref: ServerRef) -> ServerListing:
        handle = self._route.handle()
        if handle is None:
            return ServerListing(ListOutcome(error=_UNREACHABLE), ToolPolicy())
        try:
            return await handle.list_tools.remote(ref, callers=self._callers)
        except Exception as e:
            logger.exception("Listing an MCP server through the Responses app failed")
            return ServerListing(ListOutcome(error=f"{type(e).__name__}: {e}"), ToolPolicy())

    async def call_tool(self, ref: ServerRef, name: str, arguments: str, handshake: Handshake | None) -> CallOutcome:
        handle = self._route.handle()
        if handle is None:
            return CallOutcome(error=_UNREACHABLE, failure=McpFailure("tool_execution_error", _UNREACHABLE))
        try:
            return await handle.call_tool.remote(ref, name, arguments, handshake, callers=self._callers)
        except Exception as e:
            logger.exception("Calling an MCP tool through the Responses app failed")
            message = f"{type(e).__name__}: {e}"
            return CallOutcome(error=message, failure=McpFailure("tool_execution_error", message))
