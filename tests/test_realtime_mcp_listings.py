"""`McpListings`: what a session keeps of a server's tools while it lists it again. No I/O; the Responses app is a
fake."""

import asyncio

import pytest

from modelship.infer.pipelines.realtime.conversation import Conversation
from modelship.infer.pipelines.realtime.mcp.listings import McpListings
from modelship.infer.pipelines.realtime.mcp.response_tools import ResponseMcpTools
from modelship.infer.pipelines.realtime.tasks import BackgroundTasks
from modelship.openai.mcp.policy import ToolPolicy
from modelship.openai.protocol.realtime import McpCall, McpTool
from tests.fake_mcp_app import FakeMcpApp, tool

TOOLS = [tool("turn_on"), tool("turn_off")]


def _entry(**fields) -> McpTool:
    return McpTool.model_validate(
        {"type": "mcp", "server_label": "home", "server_url": "https://ha.example/mcp", "require_approval": "never"}
        | fields
    )


class _Rig:
    def __init__(self, mcp: FakeMcpApp) -> None:
        self.mcp = mcp
        self.sent: list[dict] = []
        self.conversation = Conversation()
        self.tasks = BackgroundTasks()
        self.listings = McpListings(mcp, self.conversation, self._send, self.tasks)

    async def _send(self, event: dict) -> None:
        self.sent.append(event)

    async def settle(self) -> None:
        await self.tasks.wait(1)

    def names(self, label: str = "home") -> list[str]:
        listing = self.listings.listing(label)
        return [t.name for t in listing.offered()] if listing is not None else []


async def _held(rig: _Rig, name: str = "home") -> asyncio.Event:
    gate = rig.mcp.hold[name] = asyncio.Event()
    return gate


@pytest.mark.asyncio
async def test_a_listing_keeps_the_tools_and_the_handshake_the_app_returned():
    rig = _Rig(FakeMcpApp({"home": TOOLS}))
    rig.listings.update([_entry()])
    await rig.settle()
    listing = rig.listings.listing("home")
    assert listing is not None
    assert rig.names() == ["turn_on", "turn_off"]
    assert listing.handshake is not None
    assert listing.item_id is not None


@pytest.mark.asyncio
async def test_the_same_server_keeps_its_tools_while_it_is_listed_again():
    rig = _Rig(FakeMcpApp({"home": TOOLS}))
    rig.listings.update([_entry()])
    await rig.settle()
    await _held(rig)
    rig.listings.update(None)
    await asyncio.sleep(0)
    assert rig.names() == ["turn_on", "turn_off"]
    rig.mcp.hold["home"].set()
    await rig.settle()


@pytest.mark.asyncio
async def test_another_token_starts_with_no_tools_until_its_listing_finishes():
    rig = _Rig(FakeMcpApp({"home": TOOLS}))
    rig.listings.update([_entry(authorization="old")])
    await rig.settle()
    await _held(rig)
    rig.listings.update([_entry(authorization="new")])
    await asyncio.sleep(0)
    assert rig.names() == []
    rig.mcp.hold["home"].set()
    await rig.settle()
    assert rig.names() == ["turn_on", "turn_off"]


@pytest.mark.asyncio
async def test_a_changed_filter_applies_to_the_kept_tools_at_once():
    rig = _Rig(FakeMcpApp({"home": TOOLS}))
    rig.listings.update([_entry()])
    await rig.settle()
    await _held(rig)
    rig.listings.update([_entry(allowed_tools=["turn_off"])])
    await asyncio.sleep(0)
    assert rig.names() == ["turn_off"]
    rig.mcp.hold["home"].set()
    await rig.settle()


@pytest.mark.asyncio
async def test_a_failed_listing_removes_the_tools():
    rig = _Rig(FakeMcpApp({"home": TOOLS}))
    rig.listings.update([_entry()])
    await rig.settle()
    rig.mcp.servers["home"] = "connection refused"
    rig.listings.update(None)
    await rig.settle()
    assert rig.names() == []
    assert rig.sent[-1]["type"] == "mcp_list_tools.failed"


@pytest.mark.asyncio
async def test_a_listing_a_later_update_replaced_leaves_the_newer_ones_tools():
    rig = _Rig(FakeMcpApp({"home": TOOLS}))
    gate = await _held(rig)
    rig.listings.update([_entry()])
    await asyncio.sleep(0)
    del rig.mcp.hold["home"]
    rig.mcp.servers["home"] = [tool("newer")]
    rig.listings.update([_entry()])
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert rig.names() == ["newer"]
    gate.set()
    await rig.settle()
    assert rig.names() == ["newer"]


@pytest.mark.asyncio
async def test_an_item_deleted_while_it_is_listed_keeps_no_tools():
    rig = _Rig(FakeMcpApp({"home": TOOLS}))
    gate = await _held(rig)
    rig.listings.update([_entry()])
    await asyncio.sleep(0)
    [item] = rig.conversation.items
    rig.conversation.delete(item.id)
    gate.set()
    await rig.settle()
    assert rig.names() == []
    assert not any(e["type"] == "conversation.item.done" for e in rig.sent)


@pytest.mark.asyncio
async def test_forgetting_an_item_removes_the_tools_it_listed():
    rig = _Rig(FakeMcpApp({"home": TOOLS}))
    rig.listings.update([_entry()])
    await rig.settle()
    listing = rig.listings.listing("home")
    assert listing is not None and listing.item_id is not None
    rig.listings.forget(listing.item_id)
    assert rig.names() == []


@pytest.mark.asyncio
async def test_a_configured_server_is_listed_once_with_the_policy_the_app_answers_with():
    rig = _Rig(FakeMcpApp({"docs": TOOLS}, policies={"docs": ToolPolicy(allowed_tools=["turn_on"])}))
    rig.listings.open(["docs"])
    await rig.settle()
    rig.listings.update([_entry()])
    rig.listings.update([])
    await rig.settle()
    assert rig.names("docs") == ["turn_on"]
    assert len([ref for ref in rig.mcp.listed if getattr(ref, "name", None) == "docs"]) == 1


@pytest.mark.asyncio
async def test_a_call_runs_on_the_server_its_response_was_offered_even_if_the_entry_was_replaced_since():
    rig = _Rig(FakeMcpApp({"home": TOOLS}))
    rig.listings.update([_entry()])
    await rig.settle()
    tools = ResponseMcpTools(rig.listings)
    rig.listings.update([_entry(server_url="https://elsewhere.example/mcp")])
    await rig.settle()
    call = McpCall(type="mcp_call", server_label="home", name="turn_on", arguments="{}", status="completed")
    pending = tools.pending(call, "resp_1", 0, response_failed=False, in_conversation=True)
    assert pending.failure is None
    assert pending.ref is not None and pending.ref.target.url == "https://ha.example/mcp"


@pytest.mark.asyncio
async def test_an_entry_by_its_label_alone_sets_the_filter_of_the_kept_listing():
    rig = _Rig(FakeMcpApp({"home": TOOLS}))
    rig.listings.update([_entry()])
    await rig.settle()
    rig.listings.update(
        [McpTool.model_validate({"type": "mcp", "server_label": "home", "allowed_tools": ["turn_off"]})]
    )
    assert rig.names() == ["turn_off"]


@pytest.mark.asyncio
async def test_a_client_servers_description_is_in_what_a_response_is_told():
    rig = _Rig(FakeMcpApp({"home": TOOLS}))
    rig.listings.update([_entry(server_description="Use for the home.")])
    await rig.settle()
    told = ResponseMcpTools(rig.listings).instructions("Be brief.")
    assert told is not None and told.startswith("Be brief.\n\n") and "[home] tools named mcp_home__*" in told
    assert told.endswith("Use for the home.")


@pytest.mark.asyncio
async def test_an_entry_by_its_label_alone_sets_the_description_of_the_kept_listing():
    rig = _Rig(FakeMcpApp({"home": TOOLS}))
    rig.listings.update([_entry(server_description="Use for the home.")])
    await rig.settle()
    rig.listings.update([McpTool.model_validate({"type": "mcp", "server_label": "home"})])
    assert ResponseMcpTools(rig.listings).instructions(None) is not None
    rig.listings.update(
        [McpTool.model_validate({"type": "mcp", "server_label": "home", "server_description": "Lights only."})]
    )
    told = ResponseMcpTools(rig.listings).instructions(None)
    assert told is not None and told.endswith("Lights only.")


@pytest.mark.asyncio
async def test_a_configured_servers_description_comes_with_its_listing():
    rig = _Rig(FakeMcpApp({"docs": TOOLS}, descriptions={"docs": "Use for the docs."}))
    rig.listings.open(["docs"])
    await rig.settle()
    told = ResponseMcpTools(rig.listings).instructions(None)
    assert told is not None and told.endswith("[docs] tools named mcp_docs__*\nUse for the docs.")


@pytest.mark.asyncio
async def test_a_servers_own_instructions_come_with_its_listing():
    rig = _Rig(FakeMcpApp({"home": TOOLS}, instructions={"home": "Look up a name first."}))
    rig.listings.update([_entry(server_description="Use for the home.")])
    await rig.settle()
    told = ResponseMcpTools(rig.listings).instructions(None)
    assert told is not None and told.endswith(
        "[home] tools named mcp_home__*\nLook up a name first.\n\nUse for the home."
    )


@pytest.mark.asyncio
async def test_a_failed_relisting_drops_the_servers_instructions():
    rig = _Rig(FakeMcpApp({"home": TOOLS}, instructions={"home": "Look up a name first."}))
    rig.listings.update([_entry()])
    await rig.settle()
    rig.mcp.servers["home"] = "unreachable"
    rig.listings.update(None)
    await rig.settle()
    assert ResponseMcpTools(rig.listings).instructions(None) is None


@pytest.mark.asyncio
async def test_a_server_that_isnt_listed_yet_says_nothing():
    rig = _Rig(FakeMcpApp({"home": TOOLS}))
    rig.listings.update([_entry(server_description="Use for the home.")])
    assert ResponseMcpTools(rig.listings).instructions("Be brief.") == "Be brief."


@pytest.mark.asyncio
async def test_deleting_the_listing_in_progress_leaves_the_kept_tools_no_longer_offered():
    rig = _Rig(FakeMcpApp({"home": TOOLS}))
    rig.listings.update([_entry()])
    await rig.settle()
    gate = await _held(rig)
    rig.listings.update([_entry()])
    await asyncio.sleep(0.05)
    assert rig.names() == ["turn_on", "turn_off"]
    listing = rig.listings.listing("home")
    assert listing is not None and listing.listing_item_id is not None
    rig.conversation.delete(listing.listing_item_id)
    rig.listings.forget(listing.listing_item_id)
    gate.set()
    await rig.settle()
    assert rig.names() == []
