"""The WebSocket ping timeout modelship gives the uvicorn server inside Ray Serve's HTTP proxy."""

import asyncio
import inspect
import os

import pytest
import uvicorn
from ray.serve._private import constants, http_util, proxy
from ray.serve.config import HTTPOptions

from modelship.deploy.proxy_websockets import WS_PING_TIMEOUT_S, set_proxy_callback

CALLBACK_ENV = "RAY_SERVE_HTTP_PROXY_CALLBACK_IMPORT_PATH"


def test_replaces_a_callback_already_set(monkeypatch):
    monkeypatch.setenv(CALLBACK_ENV, "operator.module:callback")

    set_proxy_callback()

    assert os.environ[CALLBACK_ENV] == "modelship.deploy.proxy_websockets:raise_ping_timeout"


@pytest.mark.asyncio
async def test_rays_proxy_server_waits_longer_for_a_pong(monkeypatch):
    monkeypatch.setattr(uvicorn.Config, "__init__", uvicorn.Config.__init__)  # restored after the test
    monkeypatch.setenv(CALLBACK_ENV, "")
    set_proxy_callback()
    monkeypatch.setattr(http_util, "RAY_SERVE_HTTP_PROXY_CALLBACK_IMPORT_PATH", os.environ[CALLBACK_ENV])

    async def app(scope, receive, send):
        pass

    # what Ray's proxy does at start: run the callback, then build and start its server
    options = http_util.configure_http_middlewares(HTTPOptions(host="127.0.0.1", port=0))
    serving, server = await http_util.start_asgi_http_server(app, options, event_loop=asyncio.get_running_loop())
    try:
        assert server.config.ws_ping_timeout == WS_PING_TIMEOUT_S == 120
        assert server.config.ws_ping_interval == 20
    finally:
        server.should_exit = True
        await serving


class TestRayRunsTheProxyCallback:
    def test_ray_reads_the_callback_from_the_variable_we_set(self):
        assert f'"{CALLBACK_ENV}"' in inspect.getsource(constants)

    def test_the_proxy_runs_it_before_starting_its_server(self):
        source = inspect.getsource(proxy)

        assert 0 <= source.find("configure_http_middlewares(http_options)") < source.find("start_asgi_http_server(\n")
