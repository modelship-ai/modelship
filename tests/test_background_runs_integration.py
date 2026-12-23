"""A background response lives in the Responses app replica that runs it: it finishes when its gateway replica dies, with
MCP or without, and when Serve stops the app's replica, which waits for its runs; when the app's replica dies, its
model call stops and it's marked failed. `background: true` itself is covered by test_responses_integration.py."""

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
from mcp.server.mcpserver import MCPServer

from tests.conftest import GATEWAY_APP, OPENAI_API_BASE, kill_replicas, serve_apps, wait_replaced
from tests.test_client_disconnect_integration import LLAMA, _llama_processing, start_background
from tests.test_cluster_join import _poll
from tests.test_mcp_integration import serve_mcp

RESPONSES_APP = f"{GATEWAY_APP}.responses"
_PORT = 8936
_MODEL = {**LLAMA, "mcp_servers": ["job"]}
_ENGINE_STOPS_WITHIN_S = 10


class _JobServer:
    """An MCP server whose one tool, `wait`, answers "done" once the test sets `release`."""

    def __init__(self) -> None:
        self.started, self.release = threading.Event(), threading.Event()
        self.server = MCPServer("job")
        self.server.add_tool(self.wait)

    async def wait(self) -> str:
        """Wait for the job to finish."""
        self.started.set()
        while not self.release.is_set():
            await asyncio.sleep(0.1)
        return "done"

    def block(self) -> dict:
        return {"servers": [{"name": "job", "url": f"http://127.0.0.1:{_PORT}/mcp", "require_approval": "never"}]}


@pytest.fixture(scope="module")
def job_server():
    job = _JobServer()
    with serve_mcp(job.server, _PORT):
        yield job


def _get(response_id: str) -> dict:
    resp = httpx.get(f"{OPENAI_API_BASE}/responses/{response_id}", timeout=30)
    resp.raise_for_status()
    return resp.json()


def _finished(response_id: str) -> dict:
    """The response once it ended by itself, whole or at its token limit."""
    assert _poll(lambda: _get(response_id)["status"] not in ("queued", "in_progress"), deadline_s=300)
    response = _get(response_id)
    assert response["status"] in ("completed", "incomplete"), response
    return response


def _start_waiting(job: _JobServer) -> str:
    """Starts a background response that calls `wait`, and returns once the call reached the server."""
    job.started.clear()
    job.release.clear()
    fields = {"input": "Call the wait tool.", "tool_choice": "required", "max_output_tokens": 1000}
    response_id = start_background(_MODEL["name"], **fields)
    assert job.started.wait(60), "the model never called the tool"
    return response_id


def _tool_outputs(response: dict) -> list[str | None]:
    return [item["output"] for item in response["output"] if item["type"] == "mcp_call"]


def _replica_states() -> dict[str, str]:
    (deployment,) = serve_apps()[RESPONSES_APP]["deployments"].values()
    return {replica["replica_id"]: replica["state"] for replica in deployment["replicas"]}


def _replaced(old: str) -> bool:
    """Whether the app's replica *old* is stopping and another one runs."""
    states = _replica_states()
    return states.get(old) == "STOPPING" and "RUNNING" in states.values()


@pytest.mark.integration
@pytest.mark.llama_server
class TestABackgroundRun:
    @pytest.fixture(autouse=True, scope="class")
    def _deploy(self, model_deployer, job_server):
        model_deployer.deploy_document([_MODEL], job_server.block(), slug="job")

    @pytest.fixture(autouse=True)
    def _idle_after(self, job_server):
        yield
        job_server.release.set()
        _poll(lambda: _llama_processing() == 0, deadline_s=600)

    def test_finishes_when_its_gateway_replica_dies(self):
        # far longer than the kill takes, and short enough to wait for
        response_id = start_background(_MODEL["name"], tool_choice="none", max_output_tokens=2000)
        assert _poll(lambda: _llama_processing() >= 1, deadline_s=30), "the request never reached the engine"
        killed = kill_replicas(GATEWAY_APP)
        wait_replaced(GATEWAY_APP, killed, 2)

        assert _finished(response_id)["usage"]["output_tokens"] > 0

    def test_with_mcp_finishes_when_its_gateway_replica_dies(self, job_server):
        response_id = _start_waiting(job_server)
        killed = kill_replicas(GATEWAY_APP)
        wait_replaced(GATEWAY_APP, killed, 2)
        assert _get(response_id)["status"] in ("queued", "in_progress")

        job_server.release.set()
        assert _tool_outputs(_finished(response_id))[0] == "done"

    def test_finishes_in_an_app_replica_serve_is_stopping(self, model_deployer, job_server):
        response_id = _start_waiting(job_server)
        (old,) = (replica for replica, state in _replica_states().items() if state == "RUNNING")
        # a node_selector change is the one that replaces the app's replicas
        block = {**job_server.block(), "node_selector": {"modelship/os": "linux"}}
        with ThreadPoolExecutor(1) as pool:
            deploy = pool.submit(model_deployer.deploy_document, [_MODEL], block, slug="job-moved")
            try:
                assert _poll(lambda: _replaced(old), deadline_s=40), _replica_states()
                assert not deploy.done(), "the deploy didn't wait for the replica it stopped"
            finally:
                job_server.release.set()
            assert _tool_outputs(_finished(response_id))[0] == "done"
            deploy.result(timeout=120)
        assert old not in _replica_states()

    def test_fails_and_stops_its_model_call_when_its_app_replica_dies(self):
        response_id = start_background(_MODEL["name"], tool_choice="none")
        assert _poll(lambda: _llama_processing() >= 1, deadline_s=30), "the request never reached the engine"
        killed = kill_replicas(RESPONSES_APP)
        try:
            assert _poll(lambda: _llama_processing() == 0, _ENGINE_STOPS_WITHIN_S), "the engine kept generating"
        finally:
            wait_replaced(RESPONSES_APP, killed, 1)
        # its heartbeat key expires after 60 s, and a reader looks again 10 s later
        assert _poll(lambda: _get(response_id)["status"] == "failed", deadline_s=90), "it wasn't marked failed"
