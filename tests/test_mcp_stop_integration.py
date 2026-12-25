"""A `/v1/responses` request to a model with a configured MCP server runs in the gateway's Responses app: a client that
leaves, or cancels a background response, stops the app's MCP call and its model call; a gateway replica that dies
mid-response stops both too; and an app replica that dies mid-response fails the response, stops its model call and
is replaced for the next request."""

import asyncio
import contextlib
import json
import threading

import httpx
import psutil
import pytest
from mcp.server.mcpserver import MCPServer
from websockets.sync.client import connect

from tests.conftest import GATEWAY_APP, OPENAI_API_BASE, kill_replicas, serve_apps, wait_replaced
from tests.test_client_disconnect_integration import LLAMA, MAX_TOKENS, PROMPT, _llama_processing
from tests.test_cluster_join import _poll
from tests.test_mcp_integration import serve_mcp

_PORT = 8935
# well under the MCP client's own CALL_TOOL_TIMEOUT_S, which would also end the call
_CALL_ENDS_WITHIN_S = 15
_MODEL_STOPS_WITHIN_S = 10
_APP_REPLACED_WITHIN_S = 120
# what a test waits for a call nothing stopped to end by itself, so the next one starts clean: the tool sleeps 300 s
_LEFTOVERS_END_S = 600


class _SlowServer:
    """An MCP server whose one tool, `wait`, never answers in a test's time."""

    def __init__(self, url: str, started: threading.Event):
        self.url, self.started = url, started

    def open_calls(self) -> int:
        """The server's established connections: a call the Responses app hasn't closed."""
        return sum(
            conn.laddr.port == _PORT and conn.status == psutil.CONN_ESTABLISHED
            for conn in psutil.net_connections(kind="tcp")
        )


@pytest.fixture(scope="module")
def slow_server():
    server = MCPServer("slow")
    started = threading.Event()

    @server.tool()
    async def wait() -> str:
        """Wait for the job to finish."""
        started.set()
        await asyncio.sleep(300)
        return "done"

    with serve_mcp(server, _PORT) as url:
        yield _SlowServer(url, started)


def _calling(server: _SlowServer) -> dict:
    """A request whose model calls `wait` at once."""
    return {"model": LLAMA["name"], "input": "Call the wait tool.", "tool_choice": "required"}


def _generating(server: _SlowServer) -> dict:
    """A request whose model writes text for minutes, after the app lists the server's tools."""
    return {
        "model": LLAMA["name"],
        "input": PROMPT,
        "tool_choice": "none",
        "max_output_tokens": MAX_TOKENS[LLAMA["name"]],
        "temperature": 0,
    }


@contextlib.contextmanager
def _stream(body: dict):
    with httpx.stream("POST", f"{OPENAI_API_BASE}/responses", json={**body, "stream": True}, timeout=60) as resp:
        assert resp.status_code == 200, resp.read()
        # held: a dropped iterator closes the connection when it is collected
        lines = resp.iter_lines()
        next(line for line in lines if line.startswith("data: "))
        yield


@contextlib.contextmanager
def _websocket(body: dict):
    with connect(f"{OPENAI_API_BASE.replace('http', 'ws', 1)}/responses", max_queue=None) as ws:
        ws.send(json.dumps({"type": "response.create", **body}))
        ws.recv()
        yield


@contextlib.contextmanager
def _background(body: dict):
    resp = httpx.post(f"{OPENAI_API_BASE}/responses", json={**body, "background": True}, timeout=60)
    assert resp.status_code == 200, resp.text
    try:
        yield
    finally:
        httpx.post(f"{OPENAI_API_BASE}/responses/{resp.json()['id']}/cancel", timeout=30).raise_for_status()


def _responses_replica() -> dict:
    """The Responses app's one running replica."""
    (deployment,) = serve_apps()["modelship.responses"]["deployments"].values()
    (replica,) = (replica for replica in deployment["replicas"] if replica["state"] == "RUNNING")
    return replica


def _post_once_ready(body: dict) -> httpx.Response:
    """The response to *body*, sent again while the gateway answers 503: it does until the Responses app has a running
    replica."""
    answers: list[httpx.Response] = []

    def answered() -> bool:
        answers.append(httpx.post(f"{OPENAI_API_BASE}/responses", json=body, timeout=120))
        return answers[-1].status_code != 503

    _poll(answered, _APP_REPLACED_WITHIN_S)
    return answers[-1]


@pytest.mark.integration
@pytest.mark.llama_server
class TestAnMcpResponseStops:
    @pytest.fixture(autouse=True, scope="class")
    def _deploy(self, model_deployer, slow_server):
        server = {"name": "slow", "url": slow_server.url, "require_approval": "never"}
        model_deployer.deploy_document([{**LLAMA, "mcp_servers": ["slow"]}], {"servers": [server]}, slug="slow")

    @pytest.fixture(autouse=True)
    def _clean_after(self, slow_server):
        yield
        _poll(lambda: slow_server.open_calls() == 0 and _llama_processing() == 0, _LEFTOVERS_END_S)

    @pytest.mark.parametrize("drop", [_stream, _websocket, _background], ids=["stream", "websocket", "background"])
    def test_a_client_that_leaves_stops_the_mcp_call(self, slow_server, drop):
        slow_server.started.clear()
        with drop(_calling(slow_server)):
            assert slow_server.started.wait(60), "the model never called the tool"
            assert slow_server.open_calls() >= 1
        assert _poll(lambda: slow_server.open_calls() == 0, _CALL_ENDS_WITHIN_S), "the Responses app kept the call open"

    @pytest.mark.parametrize("drop", [_stream, _websocket, _background], ids=["stream", "websocket", "background"])
    def test_a_client_that_leaves_stops_the_model_call(self, slow_server, drop):
        with drop(_generating(slow_server)):
            assert _poll(lambda: _llama_processing() >= 1, 60), "the request never reached the engine"
        assert _poll(lambda: _llama_processing() == 0, _MODEL_STOPS_WITHIN_S), "the engine kept generating"

    def test_a_dead_gateway_replica_stops_the_mcp_call(self, slow_server):
        slow_server.started.clear()
        killed: set[str] = set()
        try:
            with _stream(_calling(slow_server)):
                assert slow_server.started.wait(60), "the model never called the tool"
                killed = kill_replicas(GATEWAY_APP)
                closed = _poll(lambda: slow_server.open_calls() == 0, _CALL_ENDS_WITHIN_S)
        finally:
            wait_replaced(GATEWAY_APP, killed, 2)
        assert closed, "the Responses app kept the call open for a dead gateway replica"

    def test_a_dead_gateway_replica_stops_the_model_call(self, slow_server):
        killed: set[str] = set()
        try:
            with _stream(_generating(slow_server)):
                assert _poll(lambda: _llama_processing() >= 1, 60), "the request never reached the engine"
                killed = kill_replicas(GATEWAY_APP)
                stopped = _poll(lambda: _llama_processing() == 0, _MODEL_STOPS_WITHIN_S)
        finally:
            wait_replaced(GATEWAY_APP, killed, 2)
        assert stopped, "the engine kept generating for a dead gateway replica"

    def test_a_killed_mcp_replica_fails_the_response_stops_the_model_and_is_replaced(self, slow_server):
        body = {**_generating(slow_server), "stream": True}
        with httpx.stream("POST", f"{OPENAI_API_BASE}/responses", json=body, timeout=60) as resp:
            assert resp.status_code == 200, resp.read()
            lines = resp.iter_lines()
            next(line for line in lines if line.startswith("data: "))
            assert _poll(lambda: _llama_processing() >= 1, 60), "the request never reached the engine"
            killed = _responses_replica()
            psutil.Process(killed["pid"]).kill()
            events = [line for line in lines if line.startswith("data: ")]
        assert not any('"response.completed"' in event for event in events), "a dead app's response completed"
        assert _poll(lambda: _llama_processing() == 0, _MODEL_STOPS_WITHIN_S), "the model kept generating"

        short = {**_generating(slow_server), "input": "hi", "max_output_tokens": 16}
        resp = _post_once_ready(short)
        assert resp.status_code == 200, resp.text
        assert resp.json()["output"][0]["type"] == "mcp_list_tools"
        assert _responses_replica()["replica_id"] != killed["replica_id"]
