"""Where a response's MCP requests run. The MCP loop (``mcp/loop.py``) lists
and calls through an :class:`McpExecutor` and never reaches a server itself;
:class:`LocalExecutor` runs them in this process.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from typing import Protocol, TypeVar

from modelship.logging import get_logger
from modelship.openai.mcp import client
from modelship.openai.mcp.client import CallOutcome, Handshake, ListOutcome
from modelship.openai.mcp.credentials import Credentials
from modelship.openai.mcp.policy import ToolPolicy
from modelship.openai.mcp.servers import ClientTarget, McpServer

logger = get_logger("mcp")

_Outcome = TypeVar("_Outcome", ListOutcome, CallOutcome)


class McpExecutor(Protocol):
    """Lists a server's tools and calls one; a failure is in the outcome, never raised."""

    async def list_tools(self, server: McpServer) -> ListOutcome: ...

    async def call_tool(self, server: McpServer, name: str, arguments: str) -> CallOutcome: ...


@dataclass(frozen=True)
class ServerListing:
    """One listing of *server*: the tools it offers a response (its policy's allowed ones, less a configured
    server's declined ones) and the policy that decides which of them ask for approval; or why it couldn't be
    listed, in ``outcome``. ``description`` is the server's, which a caller outside the MCP app can't know for a
    configured server."""

    outcome: ListOutcome
    policy: ToolPolicy
    description: str | None = None


async def list_offered(executor: McpExecutor, server: McpServer) -> ServerListing:
    """Lists *server* through *executor* and keeps the tools it offers. The Responses loop and the MCP app's
    ``list_tools`` both list this way."""
    outcome = await executor.list_tools(server)
    if outcome.error is None:
        _warn_declined_unknown(server, outcome.tools)
        outcome = replace(outcome, tools=server.offered(outcome.tools))
    return ServerListing(outcome=outcome, policy=server.policy, description=server.description)


def _warn_declined_unknown(server: McpServer, tools: list) -> None:
    if server.configured is None:
        return
    if unknown := sorted(server.configured.declined - {tool.name for tool in tools}):
        logger.warning("mcp server %r offers no tool %s, which declined_tools names", server.label, ", ".join(unknown))


class LocalExecutor:
    """Runs each request from this process, over a connection of its own. One
    serves one response: it keeps each server's :class:`Handshake` from its listing
    or first call, so a later call sends only ``tools/call``.

    A configured server's bearer comes from *credentials*; when the server refuses
    it, the request runs once more if the secrets file holds another value by then."""

    def __init__(
        self, credentials: Credentials | None = None, *, handshakes: dict[str, Handshake] | None = None
    ) -> None:
        self._handshakes: dict[str, Handshake] = dict(handshakes or {})
        self._credentials = credentials

    async def list_tools(self, server: McpServer) -> ListOutcome:
        outcome = await self._authorized(server, lambda target: client.list_tools(server.label, target))
        self._remember(server, outcome.handshake)
        return outcome

    async def call_tool(self, server: McpServer, name: str, arguments: str) -> CallOutcome:
        handshake = self._handshakes.get(server.label)
        outcome = await self._authorized(
            server, lambda target: client.call_tool(server.label, target, name, arguments, handshake)
        )
        self._remember(server, outcome.handshake)
        return outcome

    async def _authorized(self, server: McpServer, run: Callable[[ClientTarget], Awaitable[_Outcome]]) -> _Outcome:
        secret = server.configured.secret if server.configured is not None else None
        if secret is None or self._credentials is None:
            return await run(server.target)
        token = await self._credentials.get(secret)
        outcome = await run(_with_bearer(server.target, token))
        if not outcome.unauthorized:
            return outcome
        fresh = await self._credentials.refresh(secret)
        if fresh == token:
            return outcome
        return await run(_with_bearer(server.target, fresh))

    def _remember(self, server: McpServer, handshake: Handshake | None) -> None:
        if handshake is not None:
            self._handshakes[server.label] = handshake


def _with_bearer(target: ClientTarget, token: str | None) -> ClientTarget:
    if token is None:
        return target
    return replace(target, headers={**target.headers, "Authorization": f"Bearer {token}"})


__all__ = ["LocalExecutor", "McpExecutor", "ServerListing", "list_offered"]
