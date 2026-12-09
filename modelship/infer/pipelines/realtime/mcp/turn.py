"""The MCP tools one response offers its model, and what becomes of the calls it makes to them."""

import json

from modelship.infer.pipelines.realtime.mcp.calls import PendingCall
from modelship.infer.pipelines.realtime.mcp.listings import McpListings
from modelship.openai.mcp.client import McpFailure
from modelship.openai.mcp.offer import Ask, CutOff, ForClient, McpOffer, Run
from modelship.openai.protocol.realtime import McpCall, RealtimeError, ToolChoiceMcp
from modelship.openai.protocol.responses.adapter import mcp_function_name

_NO_TOOL = "you cannot require a tool call for a tool that is not available"
_UNFINISHED = "The model didn't finish writing the call's arguments."
_FAILED_RESPONSE = "The response failed before the call could run."


def no_such_tool(param: str) -> RealtimeError:
    """The error for a forced choice of an MCP tool that isn't offered."""
    return RealtimeError(message=_NO_TOOL, code="invalid_value", param=param)


class McpTurn:
    """What *listings* offer a response that starts now: its tools as the functions the model sees, and each call
    the model makes to one."""

    def __init__(self, listings: McpListings):
        self._listings = listings
        self._offer: McpOffer = listings.offer()

    def functions(self) -> list[dict]:
        """The offered tools as `function` tools, named `mcp_<label>__<tool>`."""
        return self._offer.functions()

    def offers(self, choice: ToolChoiceMcp) -> bool:
        """Whether the tool a forced *choice* names is offered."""
        decided = self._offer.decide(mcp_function_name(choice.server_label, choice.name), complete=True)
        return not isinstance(decided, ForClient)

    def call(self, function: str, id: str) -> McpCall | None:
        """The `mcp_call` item for the model's call of *function*, None when it names no MCP tool, a client's."""
        match self._offer.decide(function, complete=True):
            case Run(server, tool) | Ask(server, tool) | CutOff(server, tool):
                return McpCall(id=id, type="mcp_call", server_label=server.label, name=tool)
            case ForClient():
                return None
        return None

    def pending(self, call: McpCall, response_id: str, index: int, *, response_failed: bool) -> PendingCall:
        """*call*, which its response ended with, as it runs: it fails at once when the response failed or the model
        left its arguments unfinished; else it runs on the listing it came from, as it is now."""
        listing = self._listings.listing(call.server_label)
        ref = listing.ref if listing is not None else None
        handshake = listing.handshake if listing is not None else None
        failure = None
        if response_failed:
            failure = McpFailure("tool_execution_error", _FAILED_RESPONSE)
        elif not _is_object(call.arguments) or call.status == "incomplete":
            failure = McpFailure("tool_execution_error", _UNFINISHED)
        elif ref is None:
            failure = McpFailure("tool_execution_error", f"The MCP server {call.server_label!r} is no longer listed.")
        return PendingCall(call, response_id, index, ref, handshake, failure)


def function_name(call: McpCall) -> str:
    """The name the model knows *call* by."""
    return mcp_function_name(call.server_label, call.name)


def _is_object(arguments: str) -> bool:
    try:
        return isinstance(json.loads(arguments), dict)
    except ValueError:
        return False
