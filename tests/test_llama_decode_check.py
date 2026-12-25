"""The llama_server loader's lost-GPU check: a llama-server that fails every request is killed, which restarts the
replica; one that fails a single request is left alone."""

from __future__ import annotations

import asyncio
import json
import subprocess
import threading

import httpx
import pytest

from modelship.infer.infer_config import ModelUsecase
from modelship.infer.llama_server.decode_check import DecodeCheck
from modelship.infer.llama_server.llama_server_infer import _LlamaServerStreamError, _raw_stream_chunks
from modelship.infer.server_process import ServerProcess


class _Server:
    """Answers the check's test requests with `statuses` in turn, then 200, and records them."""

    def __init__(self, *statuses: int | Exception):
        self.statuses = list(statuses)
        self.tests: list[tuple[str, dict]] = []
        self.broken: list[str] = []
        self.client = httpx.AsyncClient(transport=httpx.MockTransport(self._answer), base_url="http://test")

    def _answer(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(json.loads(request.content)["status"])
        self.tests.append((request.url.path, json.loads(request.content)))
        status = self.statuses.pop(0) if self.statuses else 200
        if isinstance(status, Exception):
            raise status
        return httpx.Response(status)

    def check(self, usecase: ModelUsecase = ModelUsecase.generate) -> DecodeCheck:
        check = DecodeCheck(self.client, usecase, self.broken.append)
        self.client.event_hooks = {"response": [check.on_response]}
        return check


async def _settle(check: DecodeCheck) -> None:
    if check._task is not None:
        await asyncio.wait([check._task])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("statuses", "tests", "broken"),
    [
        ((500, 500), 2, True),
        ((200,), 1, False),
        ((500, 200), 2, False),  # another request's failure took the first test down with it
        ((httpx.ReadError("gone"),), 1, False),  # the process died: its exit watch reports that
    ],
)
async def test_only_a_server_that_fails_every_test_is_broken(statuses, tests, broken):
    server = _Server(*statuses)
    check = server.check()
    await server.client.post("/v1/chat/completions", json={"status": 500})
    await _settle(check)
    assert len(server.tests) == tests
    assert bool(server.broken) is broken


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [200, 400])
async def test_an_answer_or_a_refused_request_starts_no_check(status):
    server = _Server()
    check = server.check()
    await server.client.post("/v1/chat/completions", json={"status": status})
    assert check._task is None


@pytest.mark.asyncio
async def test_failures_during_a_check_start_no_other():
    server = _Server(500, 500)
    check = server.check()
    await asyncio.gather(*(server.client.post("/v1/chat/completions", json={"status": 500}) for _ in range(5)))
    await _settle(check)
    assert len(server.tests) == 2
    assert len(server.broken) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("usecase", "path"), [(ModelUsecase.generate, "/completion"), (ModelUsecase.embed, "/v1/embeddings")]
)
async def test_the_test_request_fits_the_model(usecase, path):
    server = _Server()
    check = server.check(usecase)
    check.start()
    await _settle(check)
    assert [sent for sent, _ in server.tests] == [path]


@pytest.mark.asyncio
@pytest.mark.parametrize(("code", "failures"), [(500, 1), (None, 1), (400, 0)])
async def test_a_stream_reports_a_server_error_in_its_body(code, failures):
    body = f"data: {json.dumps({'error': {'message': 'Compute error.', 'code': code}})}\n\n"
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, text=body)))
    reported: list[None] = []
    async with client.stream("POST", "http://test/") as upstream:
        stream = _raw_stream_chunks(
            client, upstream, model_name="m", request_id="r", on_server_error=lambda: reported.append(None)
        )
        with pytest.raises(_LlamaServerStreamError):
            await anext(stream)
    assert len(reported) == failures


@pytest.mark.asyncio
async def test_a_killed_server_reports_why_and_not_its_exit_code():
    exited, reasons = threading.Event(), []

    def on_exit(reason: str) -> None:
        reasons.append(reason)
        exited.set()

    server = ServerProcess("llama-server", "m", on_exit)
    await server.launch(["sleep", "60"])
    server.watch()
    server.kill("llama-server fails every request")
    assert await asyncio.to_thread(exited.wait, 10)
    assert reasons == ["llama-server fails every request"]


@pytest.mark.asyncio
async def test_a_stopped_server_is_not_killed_or_reported():
    reasons: list[str] = []
    server = ServerProcess("llama-server", "m", reasons.append)
    await server.launch(["sleep", "60"])
    server.watch()
    proc = server.proc
    assert isinstance(proc, subprocess.Popen)
    server.stop()
    server.kill("llama-server fails every request")
    await asyncio.to_thread(proc.wait, 10)
    assert reasons == []
