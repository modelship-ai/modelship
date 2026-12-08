"""A server that answers 401 or 403 is read as a refusal by its status code (`mcp/client.py`), which the `mcp` SDK
would turn into a generic error."""

import contextlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from modelship.openai.mcp import client
from modelship.openai.mcp.servers import ClientTarget

pytestmark = pytest.mark.asyncio


@contextlib.contextmanager
def _answering(status: int):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.send_response(status)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", "6")
            self.end_headers()
            self.wfile.write(b"denied")

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/mcp"
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("status", [401, 403])
async def test_a_refused_listing_says_so(status):
    with _answering(status) as url:
        outcome = await client.list_tools("home", ClientTarget(url))
    assert outcome.unauthorized
    assert outcome.error == f"server 'home': tools/list refused: HTTP {status}."


@pytest.mark.parametrize("status", [401, 403])
async def test_a_refused_call_says_so(status):
    with _answering(status) as url:
        outcome = await client.call_tool("home", ClientTarget(url), "x", "{}")
    assert outcome.unauthorized
    assert outcome.error == f"tool 'x' on server 'home' refused: HTTP {status}."


async def test_another_error_status_is_no_refusal():
    with _answering(500) as url:
        outcome = await client.list_tools("home", ClientTarget(url))
    assert not outcome.unauthorized
    assert outcome.error is not None
