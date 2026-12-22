"""Which MCP server URLs a client may name. The Responses app holds one :class:`EgressPolicy`, built from its block's
`user_config` (`ResponsesDeployment.reconfigure`), and the MCP loop checks every client-named server against it before
the response starts.

A client-named server must be ``https://``: its bearer and headers would otherwise cross the network in the clear.
Localhost and private IPs are allowed unless `mcp.allowed_hosts` narrows them; cloud metadata endpoints are blocked
always. The check is on the hostname only; it doesn't stop DNS rebinding. The operator's own `mcp.servers` aren't
checked here: they may be plain ``http://`` and on any host but a metadata endpoint (`McpServerConfig`).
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
        if (reason := https_problem(url)) is not None:
            return reason
        parts = urlsplit(url)
        hostname = parts.hostname or ""
        if not hostname:
            return f"mcp server_url {url!r} is missing a hostname."
        if is_metadata_host(hostname):
            return f"mcp server_url host {hostname!r} is a cloud metadata endpoint and is always blocked."
        if self.allowed_hosts and hostname.lower() not in self.allowed_hosts:
            return f"mcp server_url host {hostname!r} is not in mcp.allowed_hosts."
        return None


def https_problem(url: str) -> str | None:
    """Why a client-named server's *url* can't be used for its scheme, or None: no policy of the operator's changes it."""
    scheme = urlsplit(url).scheme
    return None if scheme == "https" else f"mcp server_url must be https, got {scheme!r}."


def is_metadata_host(hostname: str) -> bool:
    """Whether *hostname* is a cloud metadata endpoint, which no MCP server, client-named or configured, may be."""
    # a trailing root dot (`metadata.google.internal.`) names the same host
    hostname = hostname.lower().rstrip(".")
    if hostname in _METADATA_HOSTS:
        return True
    try:
        address = ipaddress.ip_address(hostname)
    except ValueError:
        return False
    # an IPv4-mapped IPv6 address (::ffff:169.254.169.254) reaches the IPv4 host it maps
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    return address in _METADATA_NETWORK


__all__ = ["EgressPolicy", "https_problem", "is_metadata_host"]
