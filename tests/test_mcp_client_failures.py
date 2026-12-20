"""How a tool call's failure is typed (`McpFailure`, `mcp/client.py`), against real HTTP servers: a status the `mcp` SDK
turns into a generic error is read from the response, with its body, and a 401 or 403 is a refusal of the
credentials. Each case also checks the `error` text Responses shows."""

import contextlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from mcp.server.mcpserver import MCPServer

from modelship.openai.mcp import client
from modelship.openai.mcp.outcomes import McpFailure
from modelship.openai.mcp.servers import ClientTarget
from tests.test_mcp_e2e import _serve

pytestmark = pytest.mark.asyncio

_JSONRPC_ERROR = -32000


@contextlib.contextmanager
def _answering(status: int, body: bytes = b"denied", *, jsonrpc_error: bool = False, delay_s: float = 0):
    """A server answering every POST with *status* and *body*, or with a JSON-RPC error for the request."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            time.sleep(delay_s)
            payload, kind = body, "text/plain"
            if jsonrpc_error:
                error = {"code": _JSONRPC_ERROR, "message": "no such session"}
                payload = json.dumps({"jsonrpc": "2.0", "id": json.loads(request)["id"], "error": error}).encode()
                kind = "application/json"
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield ClientTarget(f"http://127.0.0.1:{server.server_address[1]}/mcp")
    finally:
        server.shutdown()
        server.server_close()


def _get_refused(app, seen: list[str]):
    """*app*, answering every GET with 405 and noting it in *seen*."""

    async def wrapped(scope, receive, send):
        if scope["type"] == "http" and scope["method"] == "GET":
            seen.append("GET")
            await send({"type": "http.response.start", "status": 405, "headers": []})
            await send({"type": "http.response.body", "body": b""})
            return
        await app(scope, receive, send)

    return wrapped


@pytest.fixture(scope="module")
def tools():
    """Tools ``roll`` and ``fail``, which raises, on a server of the older protocol, whose client opens a GET stream;
    the server answers every GET with 405."""
    server = MCPServer("tools", instructions="Roll first.")

    @server.tool()
    def roll(num_dice: int) -> str:
        """Roll num_dice six-sided dice."""
        return f"total: {num_dice * 3}"

    @server.tool()
    def fail() -> str:
        """Always fails."""
        raise ValueError("boom")

    seen: list[str] = []
    with _serve(server, 8938, seen, older_protocol=True, wrap=lambda app: _get_refused(app, seen)) as url:
        yield ClientTarget(url), seen


@pytest.mark.parametrize("status", [401, 403])
async def test_a_refused_listing_says_so(status):
    with _answering(status) as target:
        outcome = await client.list_tools("home", target)
    assert outcome.unauthorized
    assert outcome.error == f"server 'home': tools/list refused: HTTP {status}."


@pytest.mark.parametrize("status", [401, 403])
async def test_a_refused_call_is_an_http_error_with_the_body(status):
    with _answering(status) as target:
        outcome = await client.call_tool("home", target, "x", "{}")
    assert outcome.unauthorized
    assert outcome.error == f"tool 'x' on server 'home' refused: HTTP {status}."
    assert outcome.failure == McpFailure("http_error", "denied", status)


async def test_another_error_status_is_no_refusal():
    with _answering(500) as target:
        outcome = await client.list_tools("home", target)
    assert not outcome.unauthorized
    assert outcome.error is not None


async def test_an_empty_body_gives_the_reason_phrase():
    with _answering(503, b"") as target:
        outcome = await client.call_tool("home", target, "x", "{}")
    assert not outcome.unauthorized
    assert outcome.error == "tool 'x' on server 'home' failed: Server returned an error response"
    assert outcome.failure == McpFailure("http_error", "Service Unavailable", 503)


async def test_a_long_body_is_cut():
    with _answering(500, b"x" * 5000) as target:
        outcome = await client.call_tool("home", target, "x", "{}")
    assert outcome.failure == McpFailure("http_error", "x" * 1024, 500)


async def test_a_jsonrpc_error_in_a_400_is_a_protocol_error():
    with _answering(400, jsonrpc_error=True) as target:
        outcome = await client.call_tool("home", target, "x", "{}")
    assert outcome.error == "tool 'x' on server 'home' failed: no such session"
    assert outcome.failure == McpFailure("protocol_error", "no such session", _JSONRPC_ERROR)


async def test_a_404_is_a_protocol_error():
    with _answering(404, b"gone") as target:
        outcome = await client.call_tool("home", target, "x", "{}")
    assert outcome.failure is not None and outcome.failure.kind == "protocol_error"
    assert outcome.error == f"tool 'x' on server 'home' failed: {outcome.failure.message}"


async def test_a_timeout_is_a_504(monkeypatch):
    monkeypatch.setattr(client, "CALL_TOOL_TIMEOUT_S", 0.2)
    with _answering(200, delay_s=1) as target:
        outcome = await client.call_tool("home", target, "x", "{}")
    assert outcome.error == "tool 'x' on server 'home' timed out after 0.2s."
    assert outcome.failure == McpFailure("http_error", "Timed out waiting for MCP server response", 504)


async def test_an_unreachable_server_is_a_tool_execution_error():
    outcome = await client.call_tool("home", ClientTarget("http://127.0.0.1:1/mcp"), "x", "{}")
    assert outcome.error == "tool 'x' on server 'home' failed."
    assert outcome.failure == McpFailure("tool_execution_error", "tool 'x' on server 'home' failed.")


async def test_bad_arguments_json_is_a_tool_execution_error():
    outcome = await client.call_tool("home", ClientTarget("http://127.0.0.1:1/mcp"), "x", "{")
    assert outcome.error is not None and outcome.error.startswith("tool 'x' on server 'home': invalid arguments JSON: ")
    assert outcome.failure is not None and outcome.failure.kind == "tool_execution_error"
    assert outcome.error.endswith(outcome.failure.message)


async def test_a_refused_get_stream_is_no_failure(tools):
    target, seen = tools
    outcome = await client.call_tool("home", target, "roll", '{"num_dice": 2}')
    assert (outcome.output, outcome.error, outcome.failure) == ("total: 6", None, None)
    assert "GET" in seen, seen


async def test_a_server_of_the_older_protocol_gives_its_instructions_too(tools):
    target, _ = tools
    outcome = await client.list_tools("tools", target)
    assert outcome.error is None
    assert outcome.instructions == "Roll first."


async def test_a_tool_error_is_a_tool_execution_error_without_our_prefix(tools):
    target, _ = tools
    outcome = await client.call_tool("home", target, "fail", "{}")
    assert outcome.failure is not None and outcome.failure.kind == "tool_execution_error"
    assert outcome.failure.message == "Error executing tool fail"
    assert outcome.error == f"tool 'fail' on server 'home' returned an error: {outcome.failure.message}"
