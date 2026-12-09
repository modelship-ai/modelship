"""Tests for modelship.openai.mcp.servers: what makes a server the same one. No I/O."""

import pytest

from modelship.openai.mcp.policy import ToolPolicy
from modelship.openai.mcp.servers import ClientTarget, Configured, McpServer


def _client(url="https://x/mcp", headers=None, policy=None) -> McpServer:
    return McpServer(label="s", target=ClientTarget(url, headers or {}), policy=policy or ToolPolicy())


class TestFingerprint:
    def test_a_configured_server_has_its_own(self):
        server = McpServer(label="home", target=ClientTarget("http://h"), configured=Configured(fingerprint="fp1"))
        assert server.fingerprint == "fp1"

    def test_the_same_url_and_headers_give_the_same_one(self):
        assert _client(headers={"a": "1", "b": "2"}).fingerprint == _client(headers={"b": "2", "a": "1"}).fingerprint

    @pytest.mark.parametrize(
        "other",
        [
            _client(url="https://y/mcp"),
            _client(headers={"Authorization": "Bearer new"}),
        ],
    )
    def test_another_url_or_another_token_is_another_server(self, other):
        assert other.fingerprint != _client(headers={"Authorization": "Bearer old"}).fingerprint

    def test_allowed_tools_stay_outside_it(self):
        assert _client(policy=ToolPolicy(allowed_tools=["roll"])).fingerprint == _client().fingerprint

    def test_it_holds_no_token(self):
        assert "tok" not in _client(headers={"Authorization": "Bearer tok"}).fingerprint
