"""An ``mcp`` tool entry as a client sends it, typed and checked as OpenAI checks it (probed 2026-12-07 to 12-09):
no coercion, an unknown key refused at any depth, ``null`` the same as leaving a field out. ``mcp/spec.py`` parses
a request's entries into servers with :class:`ResponsesMcpEntry`.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool

from modelship.openai.mcp.policy import AllowedTools, RequireApproval, ToolPolicy
from modelship.openai.mcp.servers import ClientTarget, McpServer
from modelship.openai.utils.openai_errors import InvalidRequestError

# the keys that name a server OpenAI hosts or tunnels to, which modelship doesn't reach
_HOSTED = {
    "connector_id": "OpenAI-hosted MCP connectors ('connector_id') are not supported; supply 'server_url'.",
    "tunnel_id": "'tunnel_id' is not supported; supply 'server_url'.",
}


class McpEntry(BaseModel):
    """What an ``mcp`` entry holds on every API that takes one. ``connector_id``, ``tunnel_id``, ``defer_loading``
    and ``allowed_callers`` are OpenAI's keys that modelship doesn't act on: accepted at their default, refused
    otherwise by ``check_keys``."""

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

    def check_keys(self, param: str, *, needs_server: bool) -> None:
        """Refuses keys that don't go together or that modelship doesn't act on; *param* is the entry's param path.
        Without *needs_server* an entry may name no server: it is then the label of one a listing is kept for."""
        hosted = next((key for key in _HOSTED if getattr(self, key) is not None), None)
        if self.server_url is None and hosted is not None:
            raise _unsupported(f"{param}.{hosted}", _HOSTED[hosted])
        if self.server_url is None and needs_server:
            raise InvalidRequestError(
                f"Missing mutually exclusive parameters: {param!r}. Ensure you are providing exactly one of: "
                "'server_url', 'connector_id', or 'tunnel_id'.",
                param=param,
                code="missing_mutually_exclusive_parameters",
            )
        if self.server_url is not None and hosted is not None:
            raise InvalidRequestError(
                f"Mutually exclusive parameters: {param!r}. Ensure you are only providing one of: 'server_url' or "
                f"{hosted!r}.",
                param=param,
                code="mutually_exclusive_parameters",
            )
        if self.defer_loading:
            raise _unsupported(f"{param}.defer_loading", "'defer_loading' is not supported.")
        if self.allowed_callers is not None:
            raise _unsupported(f"{param}.allowed_callers", "'allowed_callers' is not supported.")
        if self.authorization is not None and any(key.lower() == "authorization" for key in self.headers or {}):
            message = "Cannot specify both 'authorization' parameter and 'Authorization' header."
            raise InvalidRequestError(message, param="headers")


def _unsupported(param: str, message: str) -> InvalidRequestError:
    return InvalidRequestError(message, param=param, code="unsupported_parameter")


class ResponsesMcpEntry(McpEntry):
    """An ``mcp`` entry of ``/v1/responses``: its label starts with a letter."""

    server_label: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]*$")


__all__ = ["McpEntry", "ResponsesMcpEntry"]
