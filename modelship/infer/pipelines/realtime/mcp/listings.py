"""The listings of a session's MCP servers: each label's tools, listed through the Responses app and kept while the
server is the same one. A `session.update` lists its entries again, and a listing's events are the Realtime API's
`mcp_list_tools` item and its `in_progress`, `completed` and `failed` events."""

import asyncio
from collections.abc import Awaitable, Callable, Collection
from dataclasses import dataclass, field

from modelship.infer.pipelines.realtime.conversation import Conversation
from modelship.infer.pipelines.realtime.mcp.port import McpCalls
from modelship.infer.pipelines.realtime.tasks import BackgroundTasks
from modelship.logging import get_logger
from modelship.openai.mcp.offer import McpOffer
from modelship.openai.mcp.outcomes import Handshake
from modelship.openai.mcp.policy import ToolPolicy
from modelship.openai.mcp.servers import (
    ClientServerRef,
    ClientTarget,
    Configured,
    ConfiguredServerRef,
    McpServer,
    ServerRef,
)
from modelship.openai.protocol.realtime import ListedTool, McpListTools, McpTool, RealtimeError, Tool, server_event
from modelship.openai.protocol.responses.schemas import McpListToolsTool

logger = get_logger("realtime")

Send = Callable[[dict], Awaitable[None]]


@dataclass
class Listing:
    """What a session holds of one MCP server: how to reach it, the policy its tools follow, and its tools as the MCP
    app listed them. ``fingerprint`` says which server they are of (None for a configured server, which is listed once);
    ``item_id`` is the `mcp_list_tools` item they came with, None until a listing finishes; ``listing_item_id`` is the
    item of the listing in progress, which deleting stops the tools it kept from being the model's. ``description`` is
    the client's `server_description` for its server, or the operator's for a configured one (which its listing
    brings); ``instructions`` are what the server itself said about using its tools when it was listed."""

    ref: ServerRef
    policy: ToolPolicy
    fingerprint: str | None
    description: str | None = None
    instructions: str | None = None
    tools: list[McpListToolsTool] = field(default_factory=list)
    handshake: Handshake | None = None
    item_id: str | None = None
    listing_item_id: str | None = None

    def offered(self) -> list[McpListToolsTool]:
        """The tools the model may call: those the policy's `allowed_tools` lets through."""
        return self.policy.filter(self.tools)

    def server(self, label: str) -> McpServer:
        """The server as an offer names it. A configured server's address and credentials stay in the Responses app: the
        session knows its name and policy."""
        if isinstance(self.ref, ClientServerRef):
            return McpServer(label, self.ref.target, self.policy, description=self.description)
        return McpServer(
            label, ClientTarget(""), self.policy, configured=Configured(fingerprint=""), description=self.description
        )


@dataclass(frozen=True)
class Served:
    """Where a call to an offered server runs: the server and handshake of the listing the offer came from, which a
    later `session.update` that replaces the server doesn't change for a response already started."""

    ref: ServerRef
    handshake: Handshake | None


class McpListings:
    """The session's listings, by server label, and the work of listing them. *tasks* holds the listings still
    running, which the session cancels when its client leaves."""

    def __init__(self, calls: McpCalls, conversation: Conversation, send: Send, tasks: BackgroundTasks):
        self._calls = calls
        self._conversation = conversation
        self._send = send
        self._tasks = tasks
        self._listings: dict[str, Listing] = {}
        # the labels of the configured servers, listed once as the session opens
        self._configured: set[str] = set()
        # the entries with a `server_url` the latest `tools` holds, which every `session.update` lists again
        self._entries: dict[str, McpTool] = {}

    def listing(self, label: str) -> Listing | None:
        return self._listings.get(label)

    def check(self, tools: list[Tool]) -> RealtimeError | None:
        """The error for an entry that names only a label whose listing the session doesn't hold finished."""
        for tool in tools:
            if isinstance(tool, McpTool) and tool.server_url is None:
                listing = self._listings.get(tool.server_label)
                if listing is None or listing.item_id is None:
                    return RealtimeError(
                        message="MCP tool not found in cache, the session must have completed fetching the tools "
                        "from the MCP server before a cached version can be used.",
                        code="mcp_cached_tool_unavailable",
                    )
        return None

    def open(self, names: Collection[str]) -> None:
        """Lists the configured servers *names*, once, as the session opens."""
        for name in names:
            self._configured.add(name)
            listing = Listing(ConfiguredServerRef(name), ToolPolicy(), None)
            self._listings[name] = listing
            self._tasks.spawn(self._list(name, listing))

    def update(self, tools: list[Tool] | None) -> None:
        """Takes the `tools` of a `session.update`, None when it gave none, and lists every entry with a
        `server_url` again. A label no longer named loses its listing; one named by its label alone keeps it."""
        if tools is not None:
            given = [tool for tool in tools if isinstance(tool, McpTool)]
            self._entries = {tool.server_label: tool for tool in given if tool.server_url is not None}
            kept = {tool.server_label for tool in given} | self._configured
            self._listings = {label: listing for label, listing in self._listings.items() if label in kept}
            for tool in given:
                if tool.server_url is None:
                    self._apply_policy(tool)
        for label, entry in self._entries.items():
            self._begin(label, entry)

    def offer(self) -> tuple[McpOffer, dict[str, Served]]:
        """The tools a response made now offers its model, and where a call to each server runs: those of every server
        whose listing finished."""
        offer = McpOffer()
        served: dict[str, Served] = {}
        for label, listing in self._listings.items():
            if listing.item_id is None:
                continue
            offer.add(listing.server(label), listing.offered(), listing.instructions)
            served[label] = Served(listing.ref, listing.handshake)
        return offer, served

    def _apply_policy(self, entry: McpTool) -> None:
        """An entry by its label alone keeps the listing, and the fields it gives set the policy the listing's tools
        follow from now on, and its description."""
        listing = self._listings.get(entry.server_label)
        if listing is None:
            return
        given = {"allowed_tools", "require_approval"} & entry.model_fields_set
        if given:
            listing.policy = listing.policy.model_copy(update={key: getattr(entry, key) for key in given})
        if "server_description" in entry.model_fields_set:
            listing.description = entry.server_description or None

    def forget(self, item_id: str) -> None:
        """The client deleted the item *item_id*, the listing's or the one in progress: the tools they kept are no
        longer the model's."""
        for listing in self._listings.values():
            if item_id in (listing.item_id, listing.listing_item_id):
                listing.tools, listing.handshake, listing.item_id, listing.instructions = [], None, None, None

    def _begin(self, label: str, entry: McpTool) -> None:
        """Lists *entry*'s server again. The tools kept from the last listing stay the model's while it runs, but only
        if the server is the same one; a different server starts with none."""
        assert entry.server_url is not None
        server = entry.server(entry.server_url)
        # the app returns every tool: the session applies `allowed_tools`, so a changed filter applies at once
        ref = ClientServerRef(label, server.target, ToolPolicy(require_approval=server.policy.require_approval))
        previous = self._listings.get(label)
        listing = Listing(ref, server.policy, server.fingerprint, server.description)
        if previous is not None and previous.fingerprint == server.fingerprint:
            listing.tools, listing.handshake = previous.tools, previous.handshake
            listing.item_id, listing.instructions = previous.item_id, previous.instructions
        self._listings[label] = listing
        self._tasks.spawn(self._list(label, listing))

    async def _list(self, label: str, listing: Listing) -> None:
        item = McpListTools(type="mcp_list_tools", server_label=label)
        before = self._conversation.insert(item)
        listing.listing_item_id = item.id
        await self._send(server_event("conversation.item.added", previous_item_id=before, item=item))
        await self._send(server_event("mcp_list_tools.in_progress", item_id=item.id))
        try:
            listed = await self._calls.list_tools(listing.ref)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Listing the MCP server %r failed", label)
            await self._send(server_event("mcp_list_tools.failed", item_id=item.id))
            return
        # a later update replaced this listing while it ran, or the client deleted its item: its events are sent, its tools
        # aren't kept
        current = self._listings.get(label) is listing and self._conversation.get(item.id) is not None
        if listed.outcome.error is not None:
            logger.info("MCP server %r: listing failed: %s", label, listed.outcome.error)
            if current:
                listing.tools, listing.handshake, listing.item_id, listing.instructions = [], None, None, None
            await self._send(server_event("mcp_list_tools.failed", item_id=item.id))
            return
        if current:
            if listing.fingerprint is None:
                listing.policy, listing.description = listed.policy, listed.description
            listing.tools, listing.handshake, listing.item_id = listed.outcome.tools, listed.outcome.handshake, item.id
            listing.instructions = listed.outcome.instructions
        offered = listing.policy.filter(listed.outcome.tools)
        item.tools = [
            ListedTool(name=t.name, description=t.description, input_schema=t.input_schema, annotations=t.annotations)
            for t in offered
        ]
        await self._send(server_event("mcp_list_tools.completed", item_id=item.id))
        done = self._conversation.done_event(item.id)
        if done is not None:
            await self._send(done)
