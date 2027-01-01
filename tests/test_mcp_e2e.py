"""End-to-end test for the MCP loop against a real MCP server (an in-process
`MCPServer` served over streamable HTTP via uvicorn), unlike test_mcp_loop.py.
Only the loader side is scripted.

No external network or GPU/Ray, so this runs in the default (non-integration)
suite.
"""

import asyncio
import contextlib
import json
import threading

import pytest
import uvicorn
from mcp.server.lowlevel import Server
from mcp.server.mcpserver import MCPServer
from mcp_types import (
    AudioContent,
    BlobResourceContents,
    CallToolResult,
    ContentBlock,
    EmbeddedResource,
    ImageContent,
    ListToolsResult,
    TextContent,
    TextResourceContents,
    Tool,
)

from modelship.openai.mcp import attachments, result_budget
from modelship.openai.mcp import client as mcp_client
from modelship.openai.mcp.context import McpLoopContext
from modelship.openai.mcp.servers import ClientTarget
from modelship.openai.protocol.responses.schemas import ResponsesRequest
from tests.conftest import run_mcp_in_process
from tests.self_signed import SelfSigned

_PORT = 8933


async def _method_not_found(send, request_id) -> None:
    """Answer as a server on the older protocol answers ``server/discover``."""
    error = {"jsonrpc": "2.0", "id": request_id, "error": {"code": -32601, "message": "Method not found"}}
    await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/json")]})
    await send({"type": "http.response.body", "body": json.dumps(error).encode()})


@pytest.fixture(autouse=True)
def _plain_http(plain_http_mcp_servers):
    """The servers here are plain-http ones on 127.0.0.1."""


def _recording(app, seen: list[str], stall_first_call: bool, older_protocol: bool):
    async def wrapped(scope, receive, send):
        if scope["type"] != "http":
            await app(scope, receive, send)
            return
        messages = [await receive()]
        while messages[-1].get("more_body"):
            messages.append(await receive())
        body = b"".join(message.get("body", b"") for message in messages)
        message = json.loads(body) if body else {"method": scope["method"]}
        method = message.get("method")
        seen.append(method)
        if older_protocol and method == "server/discover":
            await _method_not_found(send, message["id"])
            return
        if stall_first_call and method == "tools/call" and seen.count("tools/call") == 1:
            await asyncio.sleep(2)

        async def replay():
            return messages.pop(0) if messages else await receive()

        await app(scope, replay, send)

    return wrapped


@contextlib.contextmanager
def _serve(
    server: MCPServer | Server,
    port: int,
    seen: list[str],
    *,
    stall_first_call: bool = False,
    older_protocol: bool = False,
    wrap=None,
    tls: SelfSigned | None = None,
):
    app = _recording(server.streamable_http_app(), seen, stall_first_call, older_protocol)
    if wrap is not None:
        app = wrap(app)
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
        ssl_certfile=tls.certfile if tls else None,
        ssl_keyfile=tls.keyfile if tls else None,
    )
    uv_server = uvicorn.Server(config)

    def run():
        asyncio.run(uv_server.serve())

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    for _ in range(100):
        if uv_server.started:
            break
        threading.Event().wait(0.05)
    assert uv_server.started, "test MCP server failed to start"
    try:
        yield f"{'https' if tls else 'http'}://127.0.0.1:{port}/mcp"
    finally:
        uv_server.should_exit = True
        thread.join(timeout=5)


def serve_dice(
    port: int,
    seen: list[str],
    *,
    stall_first_call: bool = False,
    older_protocol: bool = False,
    tls: SelfSigned | None = None,
):
    """Tool ``roll``. With *older_protocol* the server refuses ``server/discover``,
    so a client falls back to ``initialize``; with *tls* it serves https."""
    server = MCPServer("dice")

    @server.tool()
    def roll(num_dice: int) -> str:
        """Roll num_dice six-sided dice."""
        return f"total: {num_dice * 3}"

    return _serve(server, port, seen, stall_first_call=stall_first_call, older_protocol=older_protocol, tls=tls)


def _schema(**properties: str) -> dict:
    return {
        "type": "object",
        "properties": {name: {"type": kind} for name, kind in properties.items()},
        "required": list(properties),
    }


_PAGED_TOOLS = [
    Tool(name="meet", description="Wait for a second caller.", input_schema=_schema()),
    Tool(name="wait", description="Sleep.", input_schema=_schema(seconds="number")),
    Tool(name="echo", description="Echo text.", input_schema=_schema(text="string")),
]


def serve_paged(port: int, seen: list[str]):
    """Tools ``meet`` (answers once two calls are in it at once), ``wait`` (sleeps
    *seconds*) and ``echo``, listed one per page."""
    inside = 0
    both = asyncio.Event()

    async def meet() -> str:
        nonlocal inside
        inside += 1
        if inside == 2:
            both.set()
        try:
            await asyncio.wait_for(both.wait(), timeout=5)
        except TimeoutError:
            return "alone"
        return "met"

    async def list_tools(_ctx, params) -> ListToolsResult:
        start = int(params.cursor) if params is not None and params.cursor else 0
        more = start + 1 < len(_PAGED_TOOLS)
        return ListToolsResult(tools=_PAGED_TOOLS[start : start + 1], next_cursor=str(start + 1) if more else None)

    async def call_tool(_ctx, params) -> CallToolResult:
        arguments = params.arguments or {}
        if params.name == "meet":
            text = await meet()
        elif params.name == "wait":
            await asyncio.sleep(arguments["seconds"])
            text = "woke"
        else:
            text = arguments["text"]
        return CallToolResult(content=[TextContent(text=text)])

    return _serve(Server("paged", on_list_tools=list_tools, on_call_tool=call_tool), port, seen)


def serve_result(port: int, content: list[ContentBlock], *, is_error: bool = False):
    """Every tool call answers with *content*."""

    async def call_tool(_ctx, _params) -> CallToolResult:
        return CallToolResult(content=content, is_error=is_error)

    return _serve(Server("cam", on_call_tool=call_tool), port, [])


@pytest.fixture(scope="module")
def _dice():
    seen: list[str] = []
    with serve_dice(_PORT, seen) as url:
        yield url, seen


@pytest.fixture
def dice_server(_dice):
    return _dice[0]


@pytest.fixture
def dice_requests(_dice):
    _dice[1].clear()
    return _dice[1]


@pytest.fixture
def paged():
    seen: list[str] = []
    with serve_paged(8935, seen) as url:
        yield ClientTarget(url), seen


@pytest.fixture
def older_dice():
    seen: list[str] = []
    with serve_dice(8937, seen, older_protocol=True) as url:
        yield url, seen


@pytest.fixture
def stalling_dice():
    seen: list[str] = []
    with serve_dice(8936, seen, stall_first_call=True) as url:
        yield url, seen


def _created(inner_id: str):
    return {"type": "response.created", "sequence_number": 0, "response": {"id": inner_id, "output": []}}


def _in_progress(inner_id: str):
    return {"type": "response.in_progress", "sequence_number": 1, "response": {"id": inner_id, "output": []}}


def _roll_call_turn(*, oi: int = 0):
    fc_item = {
        "id": "fc_1",
        "type": "function_call",
        "call_id": "call_1",
        "name": "mcp_dice__roll",
        "arguments": "",
        "status": "in_progress",
    }
    completed_item = {**fc_item, "arguments": '{"num_dice": 2}', "status": "completed"}
    return [
        _created("i1"),
        _in_progress("i1"),
        {"type": "response.output_item.added", "sequence_number": 2, "output_index": oi, "item": fc_item},
        {
            "type": "response.function_call_arguments.delta",
            "sequence_number": 3,
            "item_id": "fc_1",
            "output_index": oi,
            "delta": '{"num_dice": 2}',
        },
        {
            "type": "response.function_call_arguments.done",
            "sequence_number": 4,
            "item_id": "fc_1",
            "output_index": oi,
            "arguments": '{"num_dice": 2}',
        },
        {"type": "response.output_item.done", "sequence_number": 5, "output_index": oi, "item": completed_item},
        {
            "type": "response.completed",
            "sequence_number": 6,
            "response": {
                "id": "i1",
                "output": [completed_item],
                "usage": {"input_tokens": 5, "output_tokens": 3, "total_tokens": 8},
            },
        },
    ]


def _final_answer_turn():
    msg_item = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": "The total is 6.", "annotations": []}],
    }
    return [
        _created("i2"),
        _in_progress("i2"),
        {
            "type": "response.output_item.added",
            "sequence_number": 2,
            "output_index": 0,
            "item": {**msg_item, "status": "in_progress"},
        },
        {
            "type": "response.output_text.delta",
            "sequence_number": 3,
            "item_id": "msg_1",
            "output_index": 0,
            "content_index": 0,
            "delta": "The total is 6.",
        },
        {"type": "response.output_item.done", "sequence_number": 4, "output_index": 0, "item": msg_item},
        {
            "type": "response.completed",
            "sequence_number": 5,
            "response": {
                "id": "i2",
                "output": [msg_item],
                "usage": {"input_tokens": 6, "output_tokens": 4, "total_tokens": 10},
            },
        },
    ]


class FakeGen:
    def __init__(self, items):
        self._items = items

    async def __aiter__(self):
        for item in self._items:
            yield item

    def cancel(self):
        pass


class FakeHandle:
    """Stands in for the Ray DeploymentHandle: the loader side stays scripted
    (no real model in this test), only the MCP server side is real."""

    def __init__(self, turns: list[list]):
        self._turns = turns
        self.calls = 0
        self.requests: list[ResponsesRequest] = []

    @property
    def respond(self):
        return self

    def options(self, stream=True, session_id=""):
        return self

    def remote(self, *args, **kwargs):
        items = self._turns[self.calls]
        self.calls += 1
        self.requests.append(args[0])
        return FakeGen(items)


class TestRealMcpServer:
    @pytest.mark.asyncio
    async def test_discovery_and_tool_call_against_real_server(self, dice_server):
        handle = FakeHandle([_roll_call_turn(), _final_answer_turn()])
        request = ResponsesRequest(
            model="m",
            input="roll 2 dice",
            stream=True,
            tools=[{"type": "mcp", "server_label": "dice", "server_url": dice_server, "require_approval": "never"}],
        )

        events = [e async for e in run_mcp_in_process(handle, request, {}, "req_1", "unscoped")]

        seqs = [e["sequence_number"] for e in events]
        assert seqs == list(range(len(seqs)))
        assert sum(1 for e in events if e["type"] == "response.created") == 1

        terminals = [e for e in events if e["type"] in ("response.completed", "response.incomplete")]
        assert len(terminals) == 1
        output = terminals[0]["response"]["output"]
        assert [o["type"] for o in output] == ["mcp_list_tools", "mcp_call", "message"]

        list_tools_item = output[0]
        assert list_tools_item["tools"][0]["name"] == "roll"

        mcp_call_item = output[1]
        assert mcp_call_item["status"] == "completed"
        # Real tool execution: the dice server actually ran and returned this.
        assert mcp_call_item["output"] == "total: 6"

    @pytest.mark.asyncio
    async def test_discovery_failure_against_unreachable_server(self):
        handle = FakeHandle([[]])
        request = ResponsesRequest(
            model="m",
            input="roll 2 dice",
            stream=True,
            tools=[{"type": "mcp", "server_label": "dice", "server_url": "http://127.0.0.1:1/mcp"}],
        )

        events = [e async for e in run_mcp_in_process(handle, request, {}, "req_1", "unscoped")]

        failed = [e for e in events if e["type"] == "response.failed"]
        assert len(failed) == 1
        assert failed[0]["response"]["error"] == {
            "code": "server_error",
            "message": "mcp server 'dice' discovery failed: server 'dice': tools/list failed.",
        }
        assert handle.calls == 0

    @pytest.mark.asyncio
    async def test_a_call_to_an_unreachable_server_fails_with_a_fixed_error(self):
        url = "http://127.0.0.1:1/mcp"
        handle = FakeHandle([_roll_call_turn(), _final_answer_turn()])

        output = await _output(handle, _request(url), context=_context(url))

        assert output[0]["error"] == "tool 'roll' on server 'dice' failed."


def _request(server_url: str) -> ResponsesRequest:
    tool = {"type": "mcp", "server_label": "dice", "server_url": server_url, "require_approval": "never"}
    return ResponsesRequest(model="m", input="roll 2 dice", stream=True, tools=[tool])


def _stored(server_url: str, overrides: dict | None = None) -> dict[str, dict]:
    tools = [{"name": "roll", "input_schema": {"type": "object"}, "description": "Roll num_dice six-sided dice."}]
    fingerprint = ClientTarget(server_url).fingerprint()
    return {"dice": {"fingerprint": fingerprint, "allowed_tools": None, "tools": tools, **(overrides or {})}}


def _context(server_url: str, overrides: dict | None = None) -> McpLoopContext:
    """A McpLoopContext whose stored MCP tool listings are what *server_url*'s turn produced."""
    return McpLoopContext(mcp_listings=_stored(server_url, overrides))


async def _output(handle: FakeHandle, request: ResponsesRequest, **kwargs) -> list[dict]:
    events = [e async for e in run_mcp_in_process(handle, request, {}, "req_1", "unscoped", **kwargs)]
    return next(e for e in events if e["type"] == "response.completed")["response"]["output"]


class TestConnectionsAndStoredListings:
    @pytest.mark.asyncio
    async def test_a_response_discovers_and_lists_once_then_only_calls(self, dice_server, dice_requests):
        handle = FakeHandle([_roll_call_turn(), _roll_call_turn(), _final_answer_turn()])

        output = await _output(handle, _request(dice_server))

        assert [o["type"] for o in output] == ["mcp_list_tools", "mcp_call", "mcp_call", "message"]
        assert dice_requests == ["server/discover", "tools/list", "tools/call", "tools/call"]

    @pytest.mark.asyncio
    async def test_a_server_on_the_older_protocol_gets_a_handshake_per_connection(self, older_dice):
        server_url, seen = older_dice
        handle = FakeHandle([_roll_call_turn(), _roll_call_turn(), _final_answer_turn()])

        output = await _output(handle, _request(server_url))

        assert [o.get("output") for o in output[1:3]] == ["total: 6", "total: 6"]
        assert seen.count("server/discover") == 1
        assert seen.count("initialize") == 3
        assert [m for m in seen if m.startswith("tools/")] == ["tools/list", "tools/call", "tools/call"]

    @pytest.mark.asyncio
    async def test_a_stored_listing_is_reused_without_contacting_the_server(self, dice_server, dice_requests):
        handle = FakeHandle([_final_answer_turn()])

        output = await _output(handle, _request(dice_server), context=_context(dice_server))

        assert [o["type"] for o in output] == ["message"]
        assert [tool["name"] for tool in handle.requests[0].tools] == ["mcp_dice__roll"]
        assert dice_requests == []

    @pytest.mark.asyncio
    async def test_a_reused_listing_still_executes_calls(self, dice_server, dice_requests):
        handle = FakeHandle([_roll_call_turn(), _final_answer_turn()])

        output = await _output(handle, _request(dice_server), context=_context(dice_server))

        assert [o["type"] for o in output] == ["mcp_call", "message"]
        assert output[0]["output"] == "total: 6"
        assert sorted(dice_requests) == ["server/discover", "tools/call"]

    @pytest.mark.parametrize(
        "changed",
        [
            {"fingerprint": ClientTarget("http://127.0.0.1:1/mcp").fingerprint()},
            {"fingerprint": ClientTarget("http://x", {"Authorization": "Bearer old"}).fingerprint()},
            {"allowed_tools": ["roll"]},
        ],
    )
    @pytest.mark.asyncio
    async def test_a_listing_stored_under_other_settings_is_fetched_again(self, dice_server, dice_requests, changed):
        handle = FakeHandle([_final_answer_turn()])

        output = await _output(handle, _request(dice_server), context=_context(dice_server, changed))

        assert [o["type"] for o in output] == ["mcp_list_tools", "message"]
        assert dice_requests == ["server/discover", "tools/list"]

    @pytest.mark.asyncio
    async def test_a_timed_out_call_leaves_the_next_call_working(self, stalling_dice, monkeypatch):
        server_url, _seen = stalling_dice
        monkeypatch.setattr(mcp_client, "CALL_TOOL_TIMEOUT_S", 0.5)
        handle = FakeHandle([_roll_call_turn(), _roll_call_turn(), _final_answer_turn()])

        output = await _output(handle, _request(server_url))

        assert [o["status"] for o in output[1:3]] == ["failed", "completed"]
        assert "timed out" in output[1]["error"]
        assert output[2]["output"] == "total: 6"


_DATA = "iVBORw0KGgo="  # a PNG file's first bytes
_PDF_DATA = "JVBERi0xLjQ="
_IMAGE = ImageContent(data=_DATA, mime_type="image/png")
_AUDIO = AudioContent(data=_PDF_DATA, mime_type="audio/wav")
_BLOB = EmbeddedResource(resource=BlobResourceContents(uri="cam://7.png", mime_type="image/png", blob=_DATA))
_PDF = EmbeddedResource(resource=BlobResourceContents(uri="mail://a.pdf", mime_type="application/pdf", blob=_PDF_DATA))


def _unsupported(mime_type: str) -> dict:
    return {"type": "input_text", "text": f'{{"error": "file_not_supported", "type": "{mime_type}"}}'}


_CAPTION = TextContent(text="camera 7")
_NO_RESULT = "Warning: MCP server 'mcp_cam' action 'look' returned no result."


class TestResultText:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("content", "output"),
        [
            pytest.param([_CAPTION, _IMAGE], "camera 7", id="text then image"),
            pytest.param([_IMAGE, _CAPTION], "camera 7", id="image then text"),
            pytest.param([_CAPTION, _AUDIO, _BLOB, TextContent(text=", north")], "camera 7, north", id="all the text"),
            pytest.param([_IMAGE], "", id="image alone"),
            pytest.param([_AUDIO], "", id="audio alone"),
            pytest.param([_PDF], "", id="other binary resource alone"),
            pytest.param([], _NO_RESULT, id="nothing"),
        ],
    )
    async def test_a_result_is_its_text_without_binary_data(self, content, output):
        with serve_result(8941, content) as url:
            outcome = await mcp_client.call_tool("cam", ClientTarget(url), "look", "{}")

        assert (outcome.output, outcome.error) == (output, None)

    @pytest.mark.asyncio
    async def test_its_files_come_beside_the_text(self):
        with serve_result(8941, [_CAPTION, _IMAGE, _AUDIO, _BLOB, _PDF]) as url:
            outcome = await mcp_client.call_tool("cam", ClientTarget(url), "look", "{}")

        image = {"type": "input_image", "image_url": f"data:image/png;base64,{_DATA}"}
        assert (outcome.output, outcome.attachments) == (
            "camera 7",
            [image, _unsupported("audio/wav"), image, _unsupported("application/pdf")],
        )

    @pytest.mark.parametrize("label", ["IMAGE/PNG", "image/jpeg", "application/octet-stream"])
    def test_an_image_is_known_by_its_content_not_its_label(self, label):
        image = {"type": "input_image", "image_url": f"data:image/png;base64,{_DATA}"}
        assert attachments.attachment(_DATA, label) == image
        assert attachments.attachment(_PDF_DATA, "image/png") == _unsupported("image/png")

    @pytest.mark.asyncio
    async def test_an_image_over_the_limit_is_a_notice(self, monkeypatch):
        monkeypatch.setattr(result_budget, "MAX_RESULT_BYTES", 4)
        with serve_result(8941, [_IMAGE]) as url:
            outcome = await mcp_client.call_tool("cam", ClientTarget(url), "look", "{}")

        assert [part["text"] for part in outcome.attachments] == ['{"error": "tool_results_too_large", "max_bytes": 4}']

    @pytest.mark.asyncio
    async def test_a_text_resource_is_kept(self):
        resource = EmbeddedResource(resource=TextResourceContents(uri="cam://log", text="motion at 7:02"))

        with serve_result(8941, [resource]) as url:
            outcome = await mcp_client.call_tool("cam", ClientTarget(url), "look", "{}")

        assert "motion at 7:02" in outcome.output

    @pytest.mark.asyncio
    async def test_an_error_carries_no_binary_data(self):
        with serve_result(8941, [_IMAGE], is_error=True) as url:
            outcome = await mcp_client.call_tool("cam", ClientTarget(url), "look", "{}")

        assert outcome.failure is not None
        assert outcome.failure.message == _NO_RESULT
        assert _DATA not in (outcome.error or "")


class TestClient:
    @pytest.mark.asyncio
    async def test_a_listing_follows_next_cursor_to_the_last_page(self, paged):
        target, seen = paged

        listing = await mcp_client.list_tools("paged", target)

        assert listing.error is None
        assert sorted(tool.name for tool in listing.tools) == ["echo", "meet", "wait"]
        assert seen.count("tools/list") == 3

    @pytest.mark.asyncio
    async def test_a_call_given_the_listings_handshake_sends_only_the_call(self, paged):
        target, seen = paged
        listing = await mcp_client.list_tools("paged", target)
        seen.clear()

        outcome = await mcp_client.call_tool("paged", target, "echo", '{"text": "hi"}', listing.handshake)

        assert (outcome.output, outcome.handshake) == ("hi", listing.handshake)
        assert seen == ["tools/call"]

    @pytest.mark.asyncio
    async def test_two_calls_to_one_server_run_at_once(self, paged):
        target, _seen = paged

        outcomes = await asyncio.gather(
            mcp_client.call_tool("paged", target, "meet", "{}"), mcp_client.call_tool("paged", target, "meet", "{}")
        )

        assert [o.output for o in outcomes] == ["met", "met"]

    @pytest.mark.asyncio
    async def test_a_call_timing_out_leaves_another_to_the_same_server_alone(self, paged, monkeypatch):
        target, _seen = paged
        monkeypatch.setattr(mcp_client, "CALL_TOOL_TIMEOUT_S", 0.5)

        slow, quick = await asyncio.gather(
            mcp_client.call_tool("paged", target, "wait", '{"seconds": 2}'),
            mcp_client.call_tool("paged", target, "echo", '{"text": "hi"}'),
        )

        assert slow.error == "tool 'wait' on server 'paged' timed out after 0.5s."
        assert (quick.output, quick.error) == ("hi", None)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("op", ["list", "call"])
    async def test_a_cancel_the_connection_turns_into_another_error_stays_a_cancel(self, monkeypatch, op):
        entered = asyncio.Event()

        @contextlib.asynccontextmanager
        async def connect(_target, _handshake, _refusals):
            entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                # as the SDK's task group does when its stream is torn down mid-cancel
                raise ExceptionGroup("unhandled errors in a TaskGroup", [RuntimeError("broken stream")]) from None
            yield

        monkeypatch.setattr(mcp_client, "_connect", connect)
        target = ClientTarget(url="http://127.0.0.1:1/mcp")
        coro = mcp_client.list_tools("s", target) if op == "list" else mcp_client.call_tool("s", target, "t", "{}")
        task = asyncio.create_task(coro)
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
