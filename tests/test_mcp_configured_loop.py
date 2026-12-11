"""The MCP loop with configured servers (`mcp/loop.py`): added after the client's own, never shadowed by a client
tool, skipped when they can't be listed, their listings reused by fingerprint, and an approval resumed only on the
kind of server that asked."""

import pytest

from modelship.openai.mcp import loop as mcp_loop
from modelship.openai.mcp.approvals import Approval, McpState
from modelship.openai.mcp.client import CallOutcome, ListOutcome
from modelship.openai.mcp.policy import ToolPolicy
from modelship.openai.mcp.servers import ClientTarget, Configured, McpServer
from modelship.openai.protocol import ErrorResponse
from modelship.openai.protocol.responses.schemas import McpListToolsTool, ResponsesRequest
from tests.conftest import run_mcp_in_process
from tests.test_mcp_loop import FakeHandle, _answer_turn, _calls_turn, _output

pytestmark = pytest.mark.asyncio

HOME_URL = "http://ha.lan:8123/api/mcp"


def _home(**configured) -> McpServer:
    return McpServer(
        "home",
        ClientTarget(HOME_URL),
        ToolPolicy.parse(None, "never"),
        Configured(**{"fingerprint": "fp1", "secret": "ha_token", **configured}),
    )


def _listed(*names: str) -> list[McpListToolsTool]:
    return [McpListToolsTool(name=n, input_schema={"type": "object"}, description=n) for n in names]


class _Executor:
    def __init__(
        self,
        tools_of: dict[str, list[McpListToolsTool]],
        failing: set[str] = frozenset(),
        instructions_of: dict[str, str] | None = None,
    ):
        self.tools_of, self.failing = tools_of, failing
        self.instructions_of = instructions_of or {}
        self.listed: list[str] = []
        self.called: list[tuple[str, str]] = []

    async def list_tools(self, server: McpServer) -> ListOutcome:
        self.listed.append(server.label)
        if server.label in self.failing:
            return ListOutcome(error=f"server {server.label!r}: tools/list refused: HTTP 401.", unauthorized=True)
        return ListOutcome(
            tools=self.tools_of.get(server.label, []), instructions=self.instructions_of.get(server.label)
        )

    async def call_tool(self, server: McpServer, name: str, arguments: str) -> CallOutcome:
        self.called.append((server.label, name))
        return CallOutcome(output="6")


def _req(tools=None, **overrides) -> ResponsesRequest:
    return ResponsesRequest(**{"model": "m", "input": "hi", "stream": True, "tools": tools or [], **overrides})


def _client_server(label: str = "mine", url: str = "https://mine.example/mcp") -> dict:
    return {"type": "mcp", "server_label": label, "server_url": url, "require_approval": "never"}


async def _run(handle, request, executor, configured, context=None) -> list:
    return [
        e
        async for e in run_mcp_in_process(
            handle, request, {}, None, "req_1", "unscoped", executor=executor, configured=configured, context=context
        )
    ]


def _model_tools(handle: FakeHandle, turn: int = 0) -> list[str]:
    request = handle.remote_calls[turn][0][0]
    return [tool.get("name") for tool in request.tools]


class TestChecks:
    async def test_a_client_server_named_like_a_configured_one_is_refused(self):
        handle = FakeHandle([[]])
        result = await _run(handle, _req([_client_server("home")]), _Executor({}), [_home()])
        assert len(result) == 1 and isinstance(result[0], ErrorResponse)
        assert result[0].error.message == "server_label 'home' is the name of a configured mcp server."
        assert result[0].error.type == "invalid_request_error"

    async def test_a_plain_http_client_server_is_refused(self):
        handle = FakeHandle([[]])
        result = await _run(handle, _req([_client_server(url="http://mine.example/mcp")]), _Executor({}), [])
        assert len(result) == 1 and isinstance(result[0], ErrorResponse)
        assert result[0].error.message == "mcp server_url must be https, got 'http'."

    async def test_a_configured_server_may_be_plain_http(self):
        handle = FakeHandle([_answer_turn("ok")])
        executor = _Executor({"home": _listed("turn_on")})
        result = await _run(handle, _req(), executor, [_home()])
        assert [o["type"] for o in _output(result)] == ["mcp_list_tools", "message"]


class TestTools:
    async def test_configured_tools_follow_the_clients_own(self):
        handle = FakeHandle([_answer_turn("ok")])
        executor = _Executor({"mine": _listed("mine_tool"), "home": _listed("turn_on")})
        request = _req([{"type": "function", "name": "client_fn", "parameters": {}}, _client_server()])
        await _run(handle, request, executor, [_home()])
        assert executor.listed == ["mine", "home"]
        assert _model_tools(handle) == ["client_fn", "mcp_mine__mine_tool", "mcp_home__turn_on"]

    async def test_a_declined_tool_is_never_offered(self):
        handle = FakeHandle([_answer_turn("ok")])
        executor = _Executor({"home": _listed("turn_on", "broadcast")})
        result = await _run(handle, _req(), executor, [_home(declined=frozenset({"broadcast"}))])
        assert _model_tools(handle) == ["mcp_home__turn_on"]
        assert [t["name"] for t in _output(result)[0]["tools"]] == ["turn_on"]

    async def test_a_configured_tool_runs_on_the_configured_server(self):
        handle = FakeHandle([_calls_turn("mcp_home__turn_on"), _answer_turn("done")])
        executor = _Executor({"home": _listed("turn_on")})
        result = await _run(handle, _req(), executor, [_home()])
        assert executor.called == [("home", "turn_on")]
        assert [o["type"] for o in _output(result)] == ["mcp_list_tools", "mcp_call", "message"]

    async def test_the_echoed_tools_never_hold_a_configured_server(self):
        handle = FakeHandle([_answer_turn("ok")])
        result = await _run(handle, _req(), _Executor({"home": _listed("turn_on")}), [_home()])
        terminal = next(e for e in result if e["type"] == "response.completed")["response"]
        assert terminal["tools"] == []
        assert HOME_URL not in str(result)

    async def test_a_tool_name_a_client_tool_shares_with_a_configured_one_is_offered_by_both(self):
        handle = FakeHandle([_answer_turn("ok")])
        executor = _Executor({"mine": _listed("roll_3"), "home": _listed("roll_6", "roll_3")})
        tools = [{"type": "function", "name": "roll_3", "parameters": {}}, _client_server()]
        await _run(handle, _req(tools), executor, [_home()])
        assert _model_tools(handle) == ["roll_3", "mcp_mine__roll_3", "mcp_home__roll_6", "mcp_home__roll_3"]

    async def test_a_call_runs_on_the_server_whose_label_the_function_name_carries(self):
        handle = FakeHandle([_calls_turn("mcp_home__roll_3"), _answer_turn("done")])
        executor = _Executor({"mine": _listed("roll_3"), "home": _listed("roll_3")})
        await _run(handle, _req([_client_server()]), executor, [_home()])
        assert executor.called == [("home", "roll_3")]

    async def test_two_servers_whose_labels_and_tools_run_together_fail_the_response(self):
        handle = FakeHandle([[]])
        other = McpServer("home_", ClientTarget("http://other/mcp"), configured=Configured("fp2"))
        executor = _Executor({"home": _listed("_x"), "home_": _listed("x")})
        result = await _run(handle, _req(), executor, [_home(), other])
        failed = next(e for e in result if e["type"] == "response.failed")["response"]["error"]
        assert failed["code"] == "server_error"
        assert "declined_tools" in failed["message"]
        assert handle.remote_calls == []


class TestFailures:
    async def test_a_configured_server_that_cant_be_listed_is_left_out(self):
        handle = FakeHandle([_answer_turn("ok")])
        executor = _Executor({"mine": _listed("mine_tool")}, failing={"home"})
        result = await _run(handle, _req([_client_server()]), executor, [_home()])
        output = _output(result)
        assert [o["type"] for o in output] == ["mcp_list_tools", "mcp_list_tools", "message"]
        assert output[1]["error"] == "server 'home': tools/list refused: HTTP 401."
        assert _model_tools(handle) == ["mcp_mine__mine_tool"]

    async def test_a_client_server_that_cant_be_listed_still_fails_the_response(self):
        handle = FakeHandle([[]])
        executor = _Executor({"home": _listed("turn_on")}, failing={"mine"})
        result = await _run(handle, _req([_client_server()]), executor, [_home()])
        assert any(e["type"] == "response.failed" for e in result)


class TestReuse:
    def _context(self, fingerprint: str) -> mcp_loop.McpLoopContext:
        listing = {"fingerprint": fingerprint, "tools": [t.model_dump(mode="json") for t in _listed("turn_on")]}
        return mcp_loop.McpLoopContext(mcp_listings={"home": listing})

    async def test_a_stored_listing_with_the_servers_fingerprint_is_reused(self):
        handle = FakeHandle([_answer_turn("ok")])
        executor = _Executor({"home": _listed("other")})
        result = await _run(handle, _req(), executor, [_home()], self._context("fp1"))
        assert executor.listed == []
        assert _model_tools(handle) == ["mcp_home__turn_on"]
        assert [o["type"] for o in _output(result)] == ["message"]

    async def test_a_changed_server_is_listed_again(self):
        handle = FakeHandle([_answer_turn("ok")])
        executor = _Executor({"home": _listed("other")})
        await _run(handle, _req(), executor, [_home()], self._context("fp0"))
        assert executor.listed == ["home"]

    async def test_a_client_servers_listing_is_never_reused_for_a_configured_one(self):
        handle = FakeHandle([_answer_turn("ok")])
        executor = _Executor({"home": _listed("turn_on")})
        listing = {"fingerprint": ClientTarget(HOME_URL).fingerprint(), "allowed_tools": None, "tools": []}
        await _run(handle, _req(), executor, [_home()], mcp_loop.McpLoopContext(mcp_listings={"home": listing}))
        assert executor.listed == ["home"]

    async def test_the_response_records_its_configured_servers(self):
        handle = FakeHandle([_answer_turn("ok")])
        context = mcp_loop.McpLoopContext()
        await _run(handle, _req(), _Executor({"home": _listed("turn_on")}), [_home()], context)
        assert (context.servers, context.configured) == ({"home": "fp1"}, ["home"])
        state = context.next_state()
        assert (state.servers, state.configured) == ({"home": "fp1"}, ["home"])


class TestServerInstructions:
    """What a server says about itself reaches the model, and a stored listing brings it back."""

    @staticmethod
    def _told(handle: FakeHandle) -> str | None:
        return handle.remote_calls[0][0][0].instructions

    async def test_a_listing_brings_the_servers_instructions_to_the_model_and_the_state(self):
        handle = FakeHandle([_answer_turn("ok")])
        executor = _Executor({"home": _listed("turn_on")}, instructions_of={"home": "Look up a name first."})
        context = mcp_loop.McpLoopContext()
        await _run(handle, _req(instructions="Be brief."), executor, [_home()], context)
        assert self._told(handle) == (
            "Be brief.\n\nAbout the MCP servers whose tools you can call:\n\n"
            "[home] tools named mcp_home__*\nLook up a name first."
        )
        assert context.next_state().instructions == {"home": "Look up a name first."}

    async def test_a_stored_listing_brings_its_instructions_without_listing_again(self):
        handle = FakeHandle([_answer_turn("ok")])
        executor = _Executor({"home": _listed("other")}, instructions_of={"home": "A newer note."})
        listing = {
            "fingerprint": "fp1",
            "tools": [t.model_dump(mode="json") for t in _listed("turn_on")],
            "instructions": "Look up a name first.",
        }
        context = mcp_loop.McpLoopContext(mcp_listings={"home": listing})
        await _run(handle, _req(), executor, [_home()], context)
        assert executor.listed == []
        assert self._told(handle) is not None and "Look up a name first." in self._told(handle)
        assert context.next_state().instructions == {"home": "Look up a name first."}

    async def test_a_changed_server_forgets_the_stored_instructions(self):
        handle = FakeHandle([_answer_turn("ok")])
        executor = _Executor({"home": _listed("turn_on")})
        listing = {"fingerprint": "fp0", "tools": [], "instructions": "Look up a name first."}
        context = mcp_loop.McpLoopContext(mcp_listings={"home": listing})
        await _run(handle, _req(), executor, [_home()], context)
        assert self._told(handle) is None
        assert context.next_state().instructions == {}

    async def test_a_server_without_instructions_leaves_the_requests_untouched(self):
        handle = FakeHandle([_answer_turn("ok")])
        await _run(handle, _req(instructions="Be brief."), _Executor({"home": _listed("turn_on")}), [_home()])
        assert self._told(handle) == "Be brief."


class TestApprovals:
    def _approval(self, configured: bool) -> Approval:
        asked = {"type": "mcp_approval_request", "id": "mcpr_1", "name": "turn_on", "arguments": "{}"}
        return Approval({**asked, "server_label": "home"}, approve=True, reason=None, configured=configured)

    async def test_an_approval_a_configured_server_asked_for_runs_there(self):
        handle = FakeHandle([_answer_turn("done")])
        executor = _Executor({"home": _listed("turn_on")})
        context = mcp_loop.McpLoopContext(approvals=[self._approval(configured=True)])
        await _run(handle, _req(previous_response_id="resp_1"), executor, [_home()], context)
        assert executor.called == [("home", "turn_on")]

    async def test_an_approval_a_client_server_asked_for_never_runs_on_a_configured_one(self):
        handle = FakeHandle([_answer_turn("done")])
        executor = _Executor({"home": _listed("turn_on")})
        context = mcp_loop.McpLoopContext(approvals=[self._approval(configured=False)])
        result = await _run(handle, _req(previous_response_id="resp_1"), executor, [_home()], context)
        assert executor.called == []
        call = next(o for o in _output(result) if o["type"] == "mcp_call")
        assert call["error"] is not None

    def test_the_state_says_which_servers_were_configured(self):
        state = McpState.from_dict(McpState(servers={"home": "fp1", "dice": "fp2"}, configured=["home"]).to_dict())
        assert (state.servers, state.configured) == ({"home": "fp1", "dice": "fp2"}, ["home"])
