"""An ``mcp`` tool entry as a client sends it, typed and checked as OpenAI checks it (probed 2026-12-07 to 12-09):
no coercion, an unknown key refused at any depth, ``null`` the same as leaving a field out. ``mcp/spec.py`` parses
a request's entries into servers with :class:`ResponsesMcpEntry` and answers its problems in OpenAI's words.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool

from modelship.openai.mcp.policy import AllowedTools, RequireApproval, ToolPolicy
from modelship.openai.mcp.servers import ClientTarget, McpServer
from modelship.openai.utils.openai_errors import Problem

# the keys that name a server OpenAI hosts or tunnels to, which modelship doesn't reach
_HOSTED = {
    "connector_id": "OpenAI-hosted MCP connectors ('connector_id') are not supported; supply 'server_url'.",
    "tunnel_id": "'tunnel_id' is not supported; supply 'server_url'.",
}


class McpEntry(BaseModel):
    """What an ``mcp`` entry holds on every API that takes one. ``connector_id``, ``tunnel_id``, ``defer_loading``
    and ``allowed_callers`` are OpenAI's keys that modelship doesn't act on: accepted at their default, refused
    otherwise by ``mcp/spec.py``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["mcp"]
    server_label: str
    server_url: str | None = Field(default=None, min_length=1)
    headers: dict[str, str] | None = None
    authorization: str | None = None
    allowed_tools: AllowedTools | None = None
    require_approval: RequireApproval | None = None
    connector_id: str | None = None
    tunnel_id: str | None = None
    defer_loading: StrictBool | None = None
    allowed_callers: list[str] | None = None
    server_description: str | None = None

    def server(self, url: str) -> McpServer:
        """The server the entry names at *url*: its headers, with the bearer from ``authorization``, and its policy."""
        headers = dict(self.headers or {})
        if self.authorization:
            headers["Authorization"] = f"Bearer {self.authorization}"
        policy = ToolPolicy(allowed_tools=self.allowed_tools, require_approval=self.require_approval)
        return McpServer(
            label=self.server_label,
            target=ClientTarget(url, headers),
            policy=policy,
            description=self.server_description or None,
        )

    def problem(self, where: str, *, label_only: bool) -> Problem | None:
        """The first problem with how the entry's keys go together, as OpenAI words it, or None; *where* is the
        entry's param path. An entry that names no server is a problem unless *label_only*, which reads it as the
        label of a server a listing is kept for."""
        if self.server_url is None:
            for key, message in _HOSTED.items():
                if getattr(self, key) is not None:
                    return Problem(message, "unsupported_parameter", f"{where}.{key}")
            if not label_only:
                message = (
                    f"Missing mutually exclusive parameters: {where!r}. Ensure you are providing exactly one of: "
                    "'server_url', 'connector_id', or 'tunnel_id'."
                )
                return Problem(message, "missing_mutually_exclusive_parameters", where)
        else:
            for key in _HOSTED:
                if getattr(self, key) is not None:
                    message = (
                        f"Mutually exclusive parameters: {where!r}. Ensure you are only providing one of: "
                        f"'server_url' or {key!r}."
                    )
                    return Problem(message, "mutually_exclusive_parameters", where)
        if self.defer_loading:
            return Problem("'defer_loading' is not supported.", "unsupported_parameter", f"{where}.defer_loading")
        if self.allowed_callers is not None:
            return Problem("'allowed_callers' is not supported.", "unsupported_parameter", f"{where}.allowed_callers")
        if self.authorization is not None and any(key.lower() == "authorization" for key in self.headers or {}):
            return Problem("Cannot specify both 'authorization' parameter and 'Authorization' header.", None, "headers")
        return None


class ResponsesMcpEntry(McpEntry):
    """An ``mcp`` entry of ``/v1/responses``: its label starts with a letter."""

    server_label: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]*$")


__all__ = ["McpEntry", "ResponsesMcpEntry"]
