"""Finds a llama-server that answers `/health` but can no longer run its model, as after its GPU is lost: every decode
fails from then on and only a new process recovers. Used by `LlamaServerInfer`."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

import httpx

from modelship.infer.infer_config import ModelUsecase
from modelship.logging import get_logger

logger = get_logger("infer.llama_server.decode_check")

# llama-server fails every running request when one batch fails, so one failed test can be another request's fault.
_TESTS = 2


class DecodeCheck:
    """After a server error, sends one-token requests over `client` and calls `on_broken` once `_TESTS` in a row get a
    server error too. A test waits for a free slot like any request; no answer at all isn't judged."""

    def __init__(self, client: httpx.AsyncClient, usecase: ModelUsecase, on_broken: Callable[[str], Any]):
        self._client = client
        self._usecase = usecase
        self._on_broken = on_broken
        self._task: asyncio.Task[None] | None = None

    async def on_response(self, response: httpx.Response) -> None:
        """An httpx response hook."""
        if response.is_server_error:
            self.start()

    def start(self) -> None:
        """Does nothing while a check runs, which is also how the check's own failures don't start another."""
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run())

    def cancel(self) -> None:
        if self._task is not None:
            self._task.cancel()

    async def _run(self) -> None:
        for _ in range(_TESTS):
            try:
                response = await self._send_test()
            except httpx.HTTPError as e:
                logger.warning("llama-server didn't answer the test request: %s", e)
                return
            if not response.is_server_error:
                return
        self._on_broken("llama-server fails every request")

    async def _send_test(self) -> httpx.Response:
        if self._usecase == ModelUsecase.embed:
            return await self._client.post("/v1/embeddings", json={"input": "a"})
        return await self._client.post("/completion", json={"prompt": "a", "n_predict": 1, "cache_prompt": False})
