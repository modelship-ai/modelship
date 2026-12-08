"""A configured MCP server behind a bearer token from the head's secrets file, end to end on the session cluster: the
file is missing at start, a deploy naming an unknown secret is refused naming the file, the file written later is
read with no restart, the replica sends the token, a rotated token is fetched again on the server's 401, a malformed
edit keeps the last good contents, and no token reaches a client or a log. Plus the request-side refusals: a client
server named like a configured one, and a plain-http client server."""

import threading
from pathlib import Path

import httpx
import pytest
from mcp.server.mcpserver import MCPServer

from tests.conftest import OPENAI_API_BASE, run_on_cluster
from tests.test_client_disconnect_integration import LLAMA
from tests.test_mcp_integration import serve_mcp

_PORT = 8936
_FIRST, _ROTATED = "first-token-6b1f0c", "rotated-token-93ad27"


class _Gate:
    """Lets through only requests carrying `Authorization: Bearer <token>`; answers 401 to the rest, as an MCP
    server behind a token does. Records the bearer of every request."""

    def __init__(self) -> None:
        self.token = _FIRST
        self.seen: list[str] = []
        self._lock = threading.Lock()

    def wrap(self, app):
        async def gated(scope, receive, send):
            if scope["type"] == "http":
                bearer = dict(scope["headers"]).get(b"authorization", b"").decode()
                with self._lock:
                    self.seen.append(bearer)
                if bearer != f"Bearer {self.token}":
                    await send({"type": "http.response.start", "status": 401, "headers": [(b"content-length", b"0")]})
                    await send({"type": "http.response.body", "body": b""})
                    return
            await app(scope, receive, send)

        return gated

    def tokens_seen(self) -> list[str]:
        with self._lock:
            return [bearer.removeprefix("Bearer ") for bearer in self.seen]


@pytest.fixture(scope="module")
def gated_server():
    server = MCPServer("home")

    @server.tool()
    def light_level(room: str) -> str:
        """The light level of a room, in percent."""
        return f"{room}: 42%"

    gate = _Gate()
    with serve_mcp(server, _PORT, gate.wrap) as url:
        yield url, gate


def _model() -> dict:
    return {**LLAMA, "mcp_servers": ["home"]}


def _block(url: str) -> dict:
    server = {"name": "home", "url": url, "authorization": {"secret": "home_token"}, "require_approval": "never"}
    return {"servers": [server]}


def _ask() -> dict:
    resp = httpx.post(
        f"{OPENAI_API_BASE}/responses",
        json={
            "model": LLAMA["name"],
            "input": "Use the light_level tool for the kitchen, then tell me the level.",
            "tool_choice": "required",
            "max_output_tokens": 256,
            "temperature": 0,
        },
        timeout=120,
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def _items(body: dict, kind: str) -> list[dict]:
    return [item for item in body["output"] if item["type"] == kind]


def _ray_logs_hold(*needles: str) -> list[str]:
    """Which of *needles* any log file of the session cluster's Ray holds."""
    found = run_on_cluster(
        f"""
        import pathlib
        logs = pathlib.Path(ray._private.worker.global_worker.node.get_logs_dir_path())
        needles = {list(needles)!r}
        hits = set()
        for path in logs.rglob("*"):
            if path.is_file():
                text = path.read_bytes()
                hits |= {{n for n in needles if n.encode() in text}}
        print(",".join(sorted(hits)))
        """
    )
    return [hit for hit in found.strip().splitlines()[-1].split(",") if hit] if found.strip() else []


@pytest.mark.integration
@pytest.mark.llama_server
class TestConfiguredServerWithASecret:
    """In order: each test leaves the cluster and the secrets file as the next expects."""

    def test_a_deploy_naming_a_secret_the_missing_file_lacks_is_refused_naming_the_file(
        self, model_deployer, secrets_file: Path, gated_server
    ):
        url, _ = gated_server
        assert not secrets_file.exists()
        log = model_deployer.deploy_document([_model()], _block(url), slug="secret-missing", expect_code=1)
        assert f"unknown secret 'home_token' (secrets file: {secrets_file}, not found)" in log

    def test_the_file_written_later_is_read_without_a_restart(self, model_deployer, secrets_file: Path, gated_server):
        url, _ = gated_server
        secrets_file.write_text(f'home_token: "{_FIRST}"\n')
        model_deployer.deploy_document([_model()], _block(url), slug="secret-written")

    def test_the_replica_sends_the_token_and_the_tool_runs(self, gated_server):
        _, gate = gated_server
        body = _ask()
        (listing,) = _items(body, "mcp_list_tools")
        assert listing["server_label"] == "home" and listing.get("error") is None
        assert [tool["name"] for tool in listing["tools"]] == ["light_level"]
        calls = _items(body, "mcp_call")
        assert calls and calls[0]["output"] == "kitchen: 42%", body["output"]
        assert set(gate.tokens_seen()) == {_FIRST}
        assert body["tools"] == []

    def test_a_rotated_token_is_fetched_again_on_the_servers_401(self, secrets_file: Path, gated_server):
        _, gate = gated_server
        gate.token = _ROTATED
        secrets_file.write_text(f'home_token: "{_ROTATED}"\n')
        before = len(gate.tokens_seen())
        body = _ask()
        (listing,) = _items(body, "mcp_list_tools")
        assert listing.get("error") is None, listing
        assert _items(body, "mcp_call")[0]["output"] == "kitchen: 42%"
        seen = gate.tokens_seen()[before:]
        assert seen[0] == _FIRST, "the replica fetched the secret before the server refused the one it held"
        # one MCP operation is several HTTP requests: the held token until the refusal, the rotated one after it
        rotated_from = seen.index(_ROTATED)
        assert set(seen[:rotated_from]) == {_FIRST} and set(seen[rotated_from:]) == {_ROTATED}, seen

    def test_a_malformed_edit_keeps_the_last_good_contents(self, model_deployer, secrets_file: Path, gated_server):
        url, _ = gated_server
        secrets_file.write_text("home_token: [unclosed\n")
        model_deployer.deploy_document([_model()], _block(url), slug="secret-malformed")
        body = _ask()
        assert _items(body, "mcp_call")[0]["output"] == "kitchen: 42%"
        secrets_file.write_text(f'home_token: "{_ROTATED}"\n')

    def test_a_token_the_server_refuses_leaves_the_server_out(self, gated_server):
        _, gate = gated_server
        gate.token = "a-token-nobody-has"
        try:
            resp = httpx.post(
                f"{OPENAI_API_BASE}/responses",
                json={"model": LLAMA["name"], "input": "Say hi.", "max_output_tokens": 16},
                timeout=120,
            )
        finally:
            gate.token = _ROTATED
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["status"] in {"completed", "incomplete"}, body
        (listing,) = _items(body, "mcp_list_tools")
        assert listing["error"] == "server 'home': tools/list refused: HTTP 401."

    def test_no_token_reaches_a_client_or_a_log(self, gated_server):
        url, _ = gated_server
        body = _ask()
        text = str(body)
        assert _FIRST not in text and _ROTATED not in text and url not in text
        assert _ray_logs_hold(_FIRST, _ROTATED) == []

    @pytest.mark.parametrize(
        ("tool", "message"),
        [
            (
                {"type": "mcp", "server_label": "home", "server_url": "https://elsewhere.example/mcp"},
                "server_label 'home' is the name of a configured mcp server.",
            ),
            (
                {"type": "mcp", "server_label": "mine", "server_url": "http://elsewhere.example/mcp"},
                "mcp server_url must be https, got 'http'.",
            ),
        ],
        ids=["configured-label", "plain-http"],
    )
    def test_a_client_server_it_may_not_name_is_refused(self, tool, message):
        resp = httpx.post(
            f"{OPENAI_API_BASE}/responses",
            json={"model": LLAMA["name"], "input": "hi", "tools": [tool]},
            timeout=120,
        )
        assert resp.status_code == 400, resp.text
        assert resp.json()["error"]["message"] == message
