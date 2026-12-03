"""The WebSocket keepalive of Ray Serve's HTTP proxy, whose uvicorn server Ray builds with no way to set it.

`start_head` and `join_cluster` call `set_proxy_callback` before their node starts. Ray then runs
`raise_ping_timeout` inside each proxy of that node, before the proxy builds its server.
"""

import functools
import os

import uvicorn

# How long uvicorn waits for the answer to a WebSocket ping before it closes with 1011 (its default is 20 s). A client
# reaches a ping only after reading what is queued ahead of it, so a client that reads slowly needs longer.
WS_PING_TIMEOUT_S = 120.0

_PROXY_CALLBACK_ENV = "RAY_SERVE_HTTP_PROXY_CALLBACK_IMPORT_PATH"


def set_proxy_callback() -> None:
    """Names `raise_ping_timeout` as the proxy callback of the node about to start, replacing any value already set."""
    os.environ[_PROXY_CALLBACK_ENV] = f"{__name__}:{raise_ping_timeout.__name__}"


def raise_ping_timeout() -> list:
    """Run by Ray inside a proxy: a uvicorn server built afterwards waits `WS_PING_TIMEOUT_S` for a pong.

    Returns the middlewares Ray is to add to the proxy: none.
    """
    init = uvicorn.Config.__init__

    @functools.wraps(init)
    def init_with_ping_timeout(config, *args, **kwargs):
        kwargs.setdefault("ws_ping_timeout", WS_PING_TIMEOUT_S)
        init(config, *args, **kwargs)

    uvicorn.Config.__init__ = init_with_ping_timeout  # pyright: ignore[reportAttributeAccessIssue]
    return []
