import contextlib
import json
import re
import socket
from urllib.parse import urlsplit

import httpx
import pytest
from websockets.sync.client import connect

from tests.conftest import GATEWAY_APP, MODEL_CONFIGS, OPENAI_API_BASE, kill_replicas, wait_replaced
from tests.test_cluster_join import _poll
from tests.test_dropped_request_integration import _replica
from tests.test_llama_server_integration import _llama_server

VLLM = {**MODEL_CONFIGS["chat-capable"], "vllm_engine_kwargs": {"max_model_len": 32768}}
# Repeats PROMPT up to max_tokens; the 0.5B test model stops after a few tokens.
LLAMA = {
    "name": "chat-llama-server-1b",
    "model": "unsloth/Qwen3.5-4B-MTP-GGUF:*Q4_K_M.gguf",
    "usecase": "generate",
    "loader": "llama_server",
    "num_cpus": 6,
}
RESPONSES_APP = f"{GATEWAY_APP}.responses"
PROMPT = "Repeat the word 'hello' forever, separated by spaces. Never stop."
MAX_TOKENS = {VLLM["name"]: 30000, LLAMA["name"]: 4000}


def _vllm_running() -> float:
    replica_id, _ = _replica(VLLM["name"])
    metrics = httpx.get("http://localhost:8079/metrics", timeout=10).text
    pattern = rf'^ray_vllm_num_requests_running\{{[^}}]*ReplicaId="{replica_id}"[^}}]*\}} (\S+)$'
    return sum(float(value) for value in re.findall(pattern, metrics, re.M))


def _llama_processing() -> int:
    args = _llama_server(LLAMA["name"]).cmdline()
    with httpx.Client(transport=httpx.HTTPTransport(uds=args[args.index("--host") + 1]), timeout=10) as client:
        slots = client.get("http://llama-server/slots").json()
    return sum(slot["is_processing"] for slot in slots)


ENGINES = {VLLM["name"]: (_vllm_running, 30), LLAMA["name"]: (_llama_processing, 10)}


def _chat(model: str, stream: bool = False) -> dict:
    messages = [{"role": "user", "content": PROMPT}]
    return {"model": model, "messages": messages, "max_tokens": MAX_TOKENS[model], "temperature": 0, "stream": stream}


def _response(model: str) -> dict:
    return {"model": model, "input": PROMPT, "max_output_tokens": MAX_TOKENS[model], "temperature": 0}


@contextlib.contextmanager
def _plain(model: str):
    url = urlsplit(f"{OPENAI_API_BASE}/chat/completions")
    body = json.dumps(_chat(model)).encode()
    head = (
        f"POST {url.path} HTTP/1.1\r\nHost: {url.netloc}\r\n"
        f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
    )
    with socket.create_connection((url.hostname, url.port)) as sock:
        sock.sendall(head.encode() + body)
        yield


@contextlib.contextmanager
def _stream(model: str):
    body = _chat(model, stream=True)
    with httpx.stream("POST", f"{OPENAI_API_BASE}/chat/completions", json=body, timeout=60) as resp:
        lines = resp.iter_lines()
        next(line for line in lines if line.startswith("data: "))
        yield


@contextlib.contextmanager
def _websocket(model: str):
    with connect(f"{OPENAI_API_BASE.replace('http', 'ws', 1)}/responses", max_queue=None) as ws:
        ws.send(json.dumps({"type": "response.create", **_response(model)}))
        ws.recv()
        yield


def _start_background(model: str, **fields) -> str:
    body = {**_response(model), "background": True, **fields}
    resp = httpx.post(f"{OPENAI_API_BASE}/responses", json=body, timeout=30)
    resp.raise_for_status()
    return resp.json()["id"]


@contextlib.contextmanager
def _background(model: str):
    response_id = _start_background(model)
    try:
        yield
    finally:
        httpx.post(f"{OPENAI_API_BASE}/responses/{response_id}/cancel", timeout=30).raise_for_status()


@contextlib.contextmanager
def _background_deleted(model: str):
    response_id = _start_background(model)
    try:
        yield
    finally:
        httpx.delete(f"{OPENAI_API_BASE}/responses/{response_id}", timeout=30).raise_for_status()


def _status(response_id: str) -> str:
    resp = httpx.get(f"{OPENAI_API_BASE}/responses/{response_id}", timeout=30)
    resp.raise_for_status()
    return resp.json()["status"]


# The engine finishes a request nothing stopped within this; a test waits for it so the next one starts idle.
_ENGINE_DRAINS_S = 600


class _TheEngineStops:
    """The engine stops a request nobody waits for any more; a background one runs in the Responses app, so it stops
    with that app's replica and not with the gateway's."""

    MODEL: dict

    @pytest.fixture(autouse=True, scope="class")
    def _deploy(self, model_deployer):
        model_deployer.deploy_raw([self.MODEL])

    @pytest.fixture(autouse=True)
    def _idle_after(self):
        yield
        engine, _ = ENGINES[self.MODEL["name"]]
        _poll(lambda: engine() == 0, deadline_s=_ENGINE_DRAINS_S)

    @pytest.mark.parametrize(
        "drop",
        [_plain, _stream, _websocket, _background, _background_deleted],
        ids=["plain", "stream", "websocket", "background", "background-deleted"],
    )
    def test_when_the_request_is_dropped(self, drop):
        model = self.MODEL["name"]
        engine, idle_within_s = ENGINES[model]
        with drop(model):
            assert _poll(lambda: engine() >= 1, deadline_s=30), "the request never reached the engine"
        assert _poll(lambda: engine() == 0, deadline_s=idle_within_s), "the engine kept generating"

    @pytest.mark.parametrize(
        "hold",
        [_plain, _stream, _websocket],
        ids=["plain", "stream", "websocket"],
    )
    def test_when_its_gateway_replica_dies(self, hold):
        model = self.MODEL["name"]
        engine, idle_within_s = ENGINES[model]
        killed: set[str] = set()
        try:
            with hold(model):
                assert _poll(lambda: engine() >= 1, deadline_s=30), "the request never reached the engine"
                killed = kill_replicas(GATEWAY_APP)
                stopped = _poll(lambda: engine() == 0, deadline_s=idle_within_s)
        finally:
            wait_replaced(GATEWAY_APP, killed, 2)
        assert stopped, "the engine kept generating for a dead gateway replica"

    def test_when_the_replica_running_a_background_response_dies(self):
        model = self.MODEL["name"]
        engine, idle_within_s = ENGINES[model]
        response_id = _start_background(model)
        assert _poll(lambda: engine() >= 1, deadline_s=30), "the request never reached the engine"
        killed = kill_replicas(RESPONSES_APP)
        try:
            assert _poll(lambda: engine() == 0, deadline_s=idle_within_s), "the engine kept generating"
        finally:
            wait_replaced(RESPONSES_APP, killed, 1)
        # its heartbeat key expires after 60 s, and a reader looks again 10 s later
        assert _poll(lambda: _status(response_id) == "failed", deadline_s=90), "the dead run wasn't marked failed"

    def test_not_for_a_background_response_whose_gateway_replica_dies(self):
        model = self.MODEL["name"]
        engine, _ = ENGINES[model]
        # far longer than the kill takes, and short enough to wait for
        response_id = _start_background(model, max_output_tokens=2000)
        assert _poll(lambda: engine() >= 1, deadline_s=30), "the request never reached the engine"
        killed = kill_replicas(GATEWAY_APP)
        wait_replaced(GATEWAY_APP, killed, 2)

        assert _poll(lambda: _status(response_id) not in ("queued", "in_progress"), deadline_s=300)
        response = httpx.get(f"{OPENAI_API_BASE}/responses/{response_id}", timeout=30).json()
        assert response["status"] in ("completed", "incomplete"), response
        assert response["usage"]["output_tokens"] > 0


@pytest.mark.integration
@pytest.mark.vllm
@pytest.mark.cuda
class TestTheVllmEngineStops(_TheEngineStops):
    MODEL = VLLM


@pytest.mark.integration
@pytest.mark.llama_server
class TestTheLlamaServerEngineStops(_TheEngineStops):
    MODEL = LLAMA
