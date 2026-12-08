"""Which MCP server URLs a client may name. The MCP app holds one :class:`EgressPolicy`, built from its block's
`user_config` (`McpDeployment.reconfigure`), and the MCP loop checks every client-named server against it before the
response starts.

Permissive by default: plain ``http://``, localhost and private IPs are allowed unless `mcp.allowed_hosts` narrows
them. Cloud metadata endpoints are blocked always. The check is on the hostname only; it doesn't stop DNS rebinding.
"""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass
from urllib.parse import urlsplit

_METADATA_HOSTS = frozenset({"metadata.google.internal", "metadata.goog"})
_METADATA_NETWORK = ipaddress.ip_network("169.254.0.0/16")


@dataclass(frozen=True)
class EgressPolicy:
    """The hosts a client-named server may be on; empty allows any but a cloud metadata endpoint. Hosts are
    lower-case, as `McpConfig` keeps them."""

    allowed_hosts: frozenset[str] = frozenset()

    @classmethod
    def from_user_config(cls, user_config: dict) -> EgressPolicy:
        return cls(frozenset(user_config.get("allowed_hosts", ())))

    def check(self, url: str) -> str | None:
        """Why *url* may not be reached, or None when it may."""
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https"):
            return f"mcp server_url must be http or https, got {parts.scheme!r}."
        hostname = parts.hostname or ""
        if not hostname:
            return f"mcp server_url {url!r} is missing a hostname."
        if hostname.lower() in _METADATA_HOSTS or _in_metadata_network(hostname):
            return f"mcp server_url host {hostname!r} is a cloud metadata endpoint and is always blocked."
        if self.allowed_hosts and hostname.lower() not in self.allowed_hosts:
            return f"mcp server_url host {hostname!r} is not in mcp.allowed_hosts."
        return None


def _in_metadata_network(hostname: str) -> bool:
    try:
        return ipaddress.ip_address(hostname) in _METADATA_NETWORK
    except ValueError:
        return False


__all__ = ["EgressPolicy"]
