"""`FakeMcpApp`: the gateway's Responses app as a realtime session sees it, answering from tools it was given.
No I/O."""

import asyncio
from dataclasses import dataclass, field

from modelship.infer.pipelines.realtime.mcp.port import McpCalls
from modelship.openai.mcp.outcomes import CallOutcome, Handshake, ListOutcome, ServerListing
from modelship.openai.mcp.policy import ToolPolicy
from modelship.openai.mcp.servers import ClientServerRef, ConfiguredServerRef, ServerRef
from modelship.openai.protocol.responses.schemas import McpListToolsTool


def tool(name: str, description: str = "", **annotations) -> McpListToolsTool:
    return McpListToolsTool(
        name=name,
        description=description or f"{name}.",
        input_schema={"type": "object"},
        annotations=annotations or None,
    )


@dataclass
class FakeMcpApp(McpCalls):
    """Lists each server by its label or name: *servers* are the tools it offers, or a string, the reason it can't be
    listed. *configured* are the names each model selects, *policies* the policy a configured server answers with.
    A server in *hold* answers once its event is set."""

    servers: dict[str, list[McpListToolsTool] | str] = field(default_factory=dict)
    configured: dict[str, list[str]] = field(default_factory=dict)
    policies: dict[str, ToolPolicy] = field(default_factory=dict)
    descriptions: dict[str, str] = field(default_factory=dict)
    instructions: dict[str, str] = field(default_factory=dict)
    hold: dict[str, asyncio.Event] = field(default_factory=dict)
    listed: list[ServerRef] = field(default_factory=list)
    called: list[tuple[ServerRef, str, str, Handshake | None]] = field(default_factory=list)
    results: dict[str, CallOutcome] = field(default_factory=dict)
    cancelled: list[str] = field(default_factory=list)

    def configured_servers(self, model: str) -> list[str]:
        return list(self.configured.get(model, []))

    async def list_tools(self, ref: ServerRef) -> ServerListing:
        self.listed.append(ref)
        name = ref.name if isinstance(ref, ConfiguredServerRef) else ref.label
        if name in self.hold:
            try:
                await self.hold[name].wait()
            except asyncio.CancelledError:
                self.cancelled.append(name)
                raise
        found = self.servers.get(name, "no such server")
        policy = self.policies.get(name, ToolPolicy())
        if isinstance(found, str):
            return ServerListing(ListOutcome(error=found), policy)
        handshake = Handshake(version="2026-07-28", discover=None)
        said = self.instructions.get(name)
        if isinstance(ref, ClientServerRef):
            return ServerListing(ListOutcome(tools=list(found), handshake=handshake, instructions=said), ref.policy)
        return ServerListing(
            ListOutcome(tools=policy.filter(found), handshake=handshake, instructions=said),
            policy,
            self.descriptions.get(name),
        )

    async def call_tool(self, ref: ServerRef, name: str, arguments: str, handshake: Handshake | None) -> CallOutcome:
        self.called.append((ref, name, arguments, handshake))
        return self.results.get(name, CallOutcome(output=f"{name} ran"))
