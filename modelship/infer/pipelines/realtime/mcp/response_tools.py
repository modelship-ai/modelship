"""The MCP tools one response offers its model, and what becomes of the calls it makes to them."""

import json

from modelship.infer.pipelines.realtime.mcp.calls import PendingCall
from modelship.infer.pipelines.realtime.mcp.listings import McpListings
from modelship.openai.mcp.offer import Ask, CutOff, ForClient, Run
from modelship.openai.mcp.outcomes import McpFailure
from modelship.openai.protocol.realtime import McpApprovalRequest, McpCall, RealtimeError, ToolChoiceMcp
from modelship.openai.protocol.responses.adapter import mcp_function_name

_NO_TOOL = "you cannot require a tool call for a tool that is not available"
_UNFINISHED = "The model didn't finish writing the call's arguments."
_FAILED_RESPONSE = "The response failed before the call could run."
_NO_APPROVAL = "A response outside the conversation can't ask the client to approve a call."


def no_such_tool(param: str) -> RealtimeError:
    """The error for a forced choice of an MCP tool that isn't offered."""
    return RealtimeError(message=_NO_TOOL, code="invalid_value", param=param)


class ResponseMcpTools:
    """What *listings* offer a response that starts now: its tools as the functions the model sees, and each call
    the model makes to one, which runs on the servers as they were offered."""

    def __init__(self, listings: McpListings):
        self._offer, self._served = listings.offer()

    def collision(self, client_functions: list[dict]) -> RealtimeError | None:
        """The error for two tools of one name, among the offered ones and the client's *client_functions*."""
        found = self._offer.collision(client_functions)
        if found is None:
            return None
        kind = "server_error" if found.operator else "invalid_request_error"
        return RealtimeError(message=found.message, type=kind, code="mcp_tool_name_collision", param="session.tools")

    def functions(self) -> list[dict]:
        """The offered tools as `function` tools, named `mcp_<label>__<tool>`."""
        return self._offer.functions()

    def instructions(self, base: str | None) -> str | None:
        """*base*, the response's instructions, with what the offered servers say about themselves after it."""
        return self._offer.instructions(base)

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

    def pending(
        self, call: McpCall, response_id: str, index: int, *, response_failed: bool, in_conversation: bool
    ) -> PendingCall:
        """*call*, which its response ended with, as it runs: it fails at once when the response failed, the model left
        its arguments unfinished, or it needs the client's approval and the response is outside the conversation,
        which the client can't answer from; else it runs on the server it was offered from, once approved when its
        tool needs that."""
        served = self._served.get(call.server_label)
        ref = served.ref if served is not None else None
        handshake = served.handshake if served is not None else None
        failure = None
        if response_failed:
            failure = McpFailure("tool_execution_error", _FAILED_RESPONSE)
        elif not _is_object(call.arguments) or call.status == "incomplete":
            failure = McpFailure("tool_execution_error", _UNFINISHED)
        elif ref is None:
            failure = McpFailure("tool_execution_error", f"The MCP server {call.server_label!r} wasn't offered.")
        request = None
        if failure is None and isinstance(self._offer.decide(function_name(call), complete=True), Ask):
            if in_conversation:
                request = McpApprovalRequest(server_label=call.server_label, name=call.name, arguments=call.arguments)
            else:
                failure = McpFailure("tool_execution_error", _NO_APPROVAL)
        return PendingCall(call, response_id, index, ref, handshake, failure, request)


def function_name(call: McpCall) -> str:
    """The name the model knows *call* by."""
    return mcp_function_name(call.server_label, call.name)


def _is_object(arguments: str) -> bool:
    try:
        return isinstance(json.loads(arguments), dict)
    except ValueError:
        return False
