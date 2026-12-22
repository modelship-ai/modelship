"""A realtime session's MCP listings, through the gateway's relay to a pipeline held in-process: the `mcp` entries of a
`session.update`, their listing events, what a later update keeps, and the configured servers a session lists as it
opens. The Responses app is a fake."""

import asyncio

import pytest

from modelship.openai.mcp.policy import ToolPolicy
from modelship.openai.mcp.servers import ClientServerRef, ConfiguredServerRef
from tests.fake_mcp_app import FakeMcpApp, tool
from tests.test_realtime_session import REALTIME, _client, _Llm, _open, _route

HOME = {"type": "mcp", "server_label": "home", "server_url": "https://ha.example/mcp", "require_approval": "never"}
LIGHTS = [tool("turn_on", "Turn a light on."), tool("turn_off", "Turn a light off.")]


def _session(mcp: FakeMcpApp):
    return _client(_route(REALTIME), llm=_Llm(), mcp=mcp).websocket_connect("/v1/realtime?model=assistant")


def _update(ws, **session) -> dict:
    ws.send_json({"type": "session.update", "session": session})
    return ws.receive_json()


def _listing(ws) -> list[dict]:
    """The events of a listing that finishes: its item added, in progress, completed and done."""
    events = [ws.receive_json() for _ in range(4)]
    assert [e["type"] for e in events] == [
        "conversation.item.added",
        "mcp_list_tools.in_progress",
        "mcp_list_tools.completed",
        "conversation.item.done",
    ]
    return events


class TestListing:
    def test_an_entry_is_echoed_redacted_and_its_server_listed(self):
        mcp = FakeMcpApp({"home": LIGHTS})
        entry = {**HOME, "authorization": "tok", "headers": {"X-Room": "kitchen"}}
        with _session(mcp) as ws:
            _open(ws)
            updated = _update(ws, tools=[entry])
            added, progress, completed, done = _listing(ws)
        [echoed] = updated["session"]["tools"]
        assert echoed["authorization"] == "<redacted>"
        assert echoed["headers"] == {"X-Room": "<redacted>", "Authorization": "<redacted>"}
        assert echoed["server_url"] == HOME["server_url"]
        assert added["item"] == {
            "id": added["item"]["id"],
            "type": "mcp_list_tools",
            "server_label": "home",
            "tools": [],
        }
        assert added["previous_item_id"] is None
        assert progress["item_id"] == completed["item_id"] == added["item"]["id"]
        assert [t["name"] for t in done["item"]["tools"]] == ["turn_on", "turn_off"]
        assert done["item"]["tools"][0]["description"] == "Turn a light on."
        [ref] = mcp.listed
        assert isinstance(ref, ClientServerRef)
        assert (ref.label, ref.target.url) == ("home", HOME["server_url"])
        assert ref.target.headers == {"X-Room": "kitchen", "Authorization": "Bearer tok"}
        assert ref.policy == ToolPolicy(require_approval="never")

    def test_allowed_tools_filter_the_listing_the_item_shows(self):
        mcp = FakeMcpApp({"home": LIGHTS})
        with _session(mcp) as ws:
            _open(ws)
            _update(ws, tools=[{**HOME, "allowed_tools": ["turn_on"]}])
            *_, done = _listing(ws)
        assert [t["name"] for t in done["item"]["tools"]] == ["turn_on"]

    def test_a_server_that_cant_be_listed_fails_alone(self):
        mcp = FakeMcpApp({"home": "connection refused"})
        with _session(mcp) as ws:
            _open(ws)
            _update(ws, tools=[HOME])
            events = [ws.receive_json() for _ in range(3)]
            _update(ws, instructions="Be quick.")
        assert [e["type"] for e in events] == [
            "conversation.item.added",
            "mcp_list_tools.in_progress",
            "mcp_list_tools.failed",
        ]
        assert events[2]["item_id"] == events[0]["item"]["id"]

    def test_every_update_lists_the_servers_again(self):
        mcp = FakeMcpApp({"home": LIGHTS})
        with _session(mcp) as ws:
            _open(ws)
            _update(ws, tools=[HOME])
            first = _listing(ws)
            _update(ws, instructions="Be quick.")
            second = _listing(ws)
        assert first[0]["item"]["id"] != second[0]["item"]["id"]
        assert second[0]["previous_item_id"] == first[0]["item"]["id"]
        assert len(mcp.listed) == 2

    def test_an_entry_by_its_label_alone_reuses_the_listing_and_lists_nothing(self):
        mcp = FakeMcpApp({"home": LIGHTS})
        with _session(mcp) as ws:
            _open(ws)
            _update(ws, tools=[HOME])
            _listing(ws)
            updated = _update(ws, tools=[{"type": "mcp", "server_label": "home"}])
            ws.send_json({"type": "session.update", "session": {"instructions": "Hi."}})
            ws.receive_json()
        assert updated["type"] == "session.updated"
        assert len(mcp.listed) == 1

    def test_a_label_alone_without_a_finished_listing_is_refused(self):
        with _session(FakeMcpApp({"home": LIGHTS})) as ws:
            _open(ws)
            error = _update(ws, tools=[{"type": "mcp", "server_label": "home"}])["error"]
        assert error["code"] == "mcp_cached_tool_unavailable"

    def test_dropping_an_entry_drops_its_listing(self):
        with _session(FakeMcpApp({"home": LIGHTS})) as ws:
            _open(ws)
            _update(ws, tools=[HOME])
            _listing(ws)
            _update(ws, tools=[])
            error = _update(ws, tools=[{"type": "mcp", "server_label": "home"}])["error"]
        assert error["code"] == "mcp_cached_tool_unavailable"


class TestEntriesTheSessionRefuses:
    @pytest.mark.parametrize(
        ("entries", "code", "param"),
        [
            ([HOME, HOME], "invalid_value", "session.tools"),
            (
                [{**HOME, "require_approval": {"never": {"read_only": True}}}],
                "missing_required_parameter",
                "session.tools[0].require_approval.never.tool_names",
            ),
            (
                [{**HOME, "require_approval": {"sometimes": {"tool_names": ["x"]}}}],
                "unknown_parameter",
                "session.tools[0].require_approval.sometimes",
            ),
            ([{**HOME, "headers": {"authorization": "x"}, "authorization": "y"}], None, "headers"),
            ([{**HOME, "connector_id": "c"}], "mutually_exclusive_parameters", "session.tools[0]"),
            ([{**HOME, "colour": "red"}], "unknown_parameter", "session.tools[0].colour"),
            ([{**HOME, "server_label": "my server"}], "invalid_value", "session.tools[0].server_label"),
        ],
    )
    def test_an_entry_the_session_cant_take(self, entries, code, param):
        mcp = FakeMcpApp({"home": LIGHTS})
        with _session(mcp) as ws:
            _open(ws)
            error = _update(ws, tools=entries)["error"]
        assert (error["code"], error["param"]) == (code, param)
        assert mcp.listed == []

    def test_a_client_server_url_must_be_https(self):
        mcp = FakeMcpApp({"home": LIGHTS})
        with _session(mcp) as ws:
            _open(ws)
            error = _update(ws, tools=[{**HOME, "server_url": "http://ha.example/mcp"}])["error"]
        assert (error["code"], error["param"]) == ("invalid_value", "session.tools[0].server_url")
        assert mcp.listed == []

    def test_a_configured_servers_name_is_not_a_label(self):
        mcp = FakeMcpApp({"home": LIGHTS, "docs": LIGHTS}, configured={"qwen": ["docs"]})
        with _session(mcp) as ws:
            _open(ws)
            for _ in range(4):
                ws.receive_json()
            error = _update(ws, tools=[{**HOME, "server_label": "docs"}])["error"]
        assert error["param"] == "session.tools[0].server_label"


class TestConfiguredServers:
    def test_a_session_lists_the_servers_its_model_selects_as_it_opens(self):
        mcp = FakeMcpApp({"docs": LIGHTS}, configured={"qwen": ["docs"]})
        with _session(mcp) as ws:
            _open(ws)
            *_, done = _listing(ws)
        assert done["item"]["server_label"] == "docs"
        assert [t["name"] for t in done["item"]["tools"]] == ["turn_on", "turn_off"]
        assert mcp.listed == [ConfiguredServerRef("docs")]

    def test_a_configured_server_is_not_in_the_sessions_tools(self):
        mcp = FakeMcpApp({"docs": LIGHTS}, configured={"qwen": ["docs"]})
        with _session(mcp) as ws:
            _open(ws)
            _listing(ws)
            updated = _update(ws, instructions="Hi.")
        assert not updated["session"].get("tools")

    def test_a_configured_server_that_cant_be_listed_fails_alone(self):
        mcp = FakeMcpApp({"docs": "not found"}, configured={"qwen": ["docs"]})
        with _session(mcp) as ws:
            _open(ws)
            events = [ws.receive_json() for _ in range(3)]
        assert events[2]["type"] == "mcp_list_tools.failed"

    def test_a_server_no_model_selects_is_not_listed(self):
        mcp = FakeMcpApp({"docs": LIGHTS}, configured={"other": ["docs"]})
        with _session(mcp) as ws:
            _open(ws)
            _update(ws, instructions="Hi.")
        assert mcp.listed == []


class TestDeletingAListing:
    def test_a_deleted_listing_item_leaves_the_session_without_its_tools(self):
        mcp = FakeMcpApp({"home": LIGHTS})
        with _session(mcp) as ws:
            _open(ws)
            _update(ws, tools=[HOME])
            *_, done = _listing(ws)
            ws.send_json({"type": "conversation.item.delete", "item_id": done["item"]["id"]})
            assert ws.receive_json()["type"] == "conversation.item.deleted"
            error = _update(ws, tools=[{"type": "mcp", "server_label": "home"}])["error"]
        assert error["code"] == "mcp_cached_tool_unavailable"


class TestClientLeaving:
    def test_a_listing_still_running_when_the_client_leaves_is_cancelled(self):
        mcp = FakeMcpApp({"home": LIGHTS}, hold={"home": asyncio.Event()})
        with _session(mcp) as ws:
            _open(ws)
            _update(ws, tools=[HOME])
            ws.receive_json()
            ws.receive_json()
        assert mcp.cancelled == ["home"]
