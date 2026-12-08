"""Tests for modelship.openai.mcp.egress: which MCP server URLs a client may name."""

import pytest

from modelship.openai.mcp.egress import EgressPolicy
from modelship.utils.config_schema import McpConfig

ANY = EgressPolicy()


class TestPermissiveDefaults:
    @pytest.mark.parametrize(
        "url", ["https://localhost:3000/mcp", "https://192.168.1.5:8000/mcp", "https://example.com/mcp"]
    )
    def test_allowed(self, url):
        assert ANY.check(url) is None


class TestRefused:
    @pytest.mark.parametrize(
        ("url", "reason"),
        [
            ("http://example.com/mcp", "must be https, got 'http'"),
            ("http://localhost:3000/mcp", "must be https, got 'http'"),
            ("ftp://example.com/mcp", "must be https, got 'ftp'"),
            ("https:///mcp", "missing a hostname"),
            ("https://169.254.169.254/mcp", "cloud metadata"),
            ("https://169.254.1.1/mcp", "cloud metadata"),
            ("https://[::ffff:169.254.169.254]/mcp", "cloud metadata"),
            ("https://169.254.169.254./mcp", "cloud metadata"),
            ("https://metadata.google.internal./mcp", "cloud metadata"),
            ("https://metadata.google.internal/mcp", "cloud metadata"),
        ],
    )
    def test_reason(self, url, reason):
        assert reason in (ANY.check(url) or "")

    def test_allowed_hosts_cannot_unblock_metadata(self):
        policy = EgressPolicy(frozenset({"169.254.169.254"}))
        assert "cloud metadata" in (policy.check("https://169.254.169.254/x") or "")


class TestAllowedHosts:
    POLICY = EgressPolicy(frozenset({"example.com", "other.com"}))

    def test_a_listed_host_passes(self):
        assert self.POLICY.check("https://example.com/mcp") is None

    def test_another_is_refused_naming_the_key(self):
        assert (
            self.POLICY.check("https://evil.com/mcp") == "mcp server_url host 'evil.com' is not in mcp.allowed_hosts."
        )

    def test_the_url_host_is_compared_case_blind(self):
        assert self.POLICY.check("https://Example.COM/mcp") is None


class TestFromTheBlock:
    def test_the_block_normalises_and_the_policy_reads_its_user_config(self):
        config = McpConfig(allowed_hosts=[" Example.COM", "example.com", "b.lan"])
        assert config.allowed_hosts == ["b.lan", "example.com"]
        assert EgressPolicy.from_user_config(config.user_config()) == EgressPolicy(frozenset({"b.lan", "example.com"}))

    def test_an_empty_host_is_refused(self):
        with pytest.raises(ValueError, match="can't be empty"):
            McpConfig(allowed_hosts=[" "])

    def test_no_block_allows_any_host(self):
        assert EgressPolicy.from_user_config(McpConfig().user_config()) == ANY
