"""An ``mcp`` tool entry as a client sends it, typed and checked as OpenAI checks it (probed 2026-12-07 to 12-09):
no coercion, an unknown key refused at any depth, ``null`` the same as leaving a field out. ``mcp/spec.py`` parses
a request's entries into servers with :class:`ResponsesMcpEntry` and answers its problems in OpenAI's words.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool

from modelship.openai.mcp.policy import AllowedTools, RequireApproval, ToolPolicy
from modelship.openai.mcp.servers import ClientTarget, McpServer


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

    def server(self, url: str) -> McpServer:
        """The server the entry names at *url*: its headers, with the bearer from ``authorization``, and its policy."""
        headers = dict(self.headers or {})
        if self.authorization:
            headers["Authorization"] = f"Bearer {self.authorization}"
        policy = ToolPolicy(allowed_tools=self.allowed_tools, require_approval=self.require_approval)
        return McpServer(label=self.server_label, target=ClientTarget(url, headers), policy=policy)


class ResponsesMcpEntry(McpEntry):
    """An ``mcp`` entry of ``/v1/responses``: its label starts with a letter, and it may carry a description."""

    server_label: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]*$")
    server_description: str | None = None


__all__ = ["McpEntry", "ResponsesMcpEntry"]
