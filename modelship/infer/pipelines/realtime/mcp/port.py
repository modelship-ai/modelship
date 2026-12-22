"""How a session reaches MCP servers: through the gateway's Responses app, which checks egress, holds the operator's
configured servers and their secrets, and does every request. The pipeline replica implements it
(`mcp/app_calls.py`), so a session never touches Ray."""

from abc import ABC, abstractmethod

from modelship.openai.mcp.outcomes import CallOutcome, Handshake, ServerListing
from modelship.openai.mcp.servers import ServerRef


class McpCalls(ABC):
    @abstractmethod
    def configured_servers(self, model: str) -> list[str]:
        """The names of the configured servers *model* selects."""

    @abstractmethod
    async def list_tools(self, ref: ServerRef) -> ServerListing:
        """The tools of the server *ref* names, or why it couldn't be listed."""

    @abstractmethod
    async def call_tool(self, ref: ServerRef, name: str, arguments: str, handshake: Handshake | None) -> CallOutcome:
        """Calls tool *name* of the server *ref* names with the JSON *arguments*; with the *handshake* its listing
        returned, the call sends only `tools/call`."""
