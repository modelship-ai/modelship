"""Tests for the /v1/responses conversation-state domain layer — record round-trip,
history rebuild, identity scoping, TTL, and availability-vs-absent semantics.

Runs against every backend the store supports, so the layer is proven on the default
memory:// and on the durable redis:// alike.
"""

import asyncio

import pytest

from modelship.openai.mcp.approvals import McpState
from modelship.openai.state import responses as responses_state
from modelship.state import MemoryStoreActor, StateStoreUnavailableError
from modelship.state.redis import RedisStateStore

_MemoryStore = MemoryStoreActor.__ray_metadata__.modified_class


def _fake_redis_store():
    fakeredis = pytest.importorskip("fakeredis")
    server = fakeredis.FakeServer()
    s = RedisStateStore("redis://fake")
    s._sync_client = fakeredis.FakeRedis(server=server, decode_responses=True)
    s._async_client = fakeredis.FakeAsyncRedis(server=server, decode_responses=True)
    return s


@pytest.fixture(params=["memory", "redis"])
def store(request):
    if request.param == "memory":
        return _MemoryStore()
    return _fake_redis_store()


def _response(response_id: str = "resp_1", output: list | None = None) -> dict:
    return {
        "id": response_id,
        "object": "response",
        "status": "completed",
        "output": output if output is not None else [{"type": "message", "role": "assistant", "content": []}],
    }


def _without_ids(items: list[dict]) -> list[dict]:
    return [{k: v for k, v in item.items() if k != "id"} for item in items]


async def _write(store, identity="u1", response_id="resp_1", *, response=None, parent=None, input_items=(), mcp=None):
    await responses_state.write_async(
        store,
        identity,
        response_id,
        response=response or _response(response_id),
        parent=parent,
        input_items=list(input_items),
        mcp=mcp or McpState(),
    )


class TestRoundTrip:
    @pytest.mark.asyncio
    async def test_write_then_read(self, store):
        await _write(store, input_items=[{"type": "message", "role": "user"}])
        record = await responses_state.read_async(store, "u1", "resp_1")
        assert record is not None
        assert record["response"] == _response()
        items = await responses_state.input_items_async(store, "u1", record)
        assert _without_ids(items) == [{"type": "message", "role": "user"}]

    @pytest.mark.asyncio
    async def test_absent_returns_none(self, store):
        assert await responses_state.read_async(store, "u1", "nope") is None

    @pytest.mark.asyncio
    async def test_delete(self, store):
        await _write(store)
        await responses_state.delete_async(store, "u1", "resp_1")
        assert await responses_state.read_async(store, "u1", "resp_1") is None
        # idempotent — deleting an absent record is not an error
        await responses_state.delete_async(store, "u1", "resp_1")


class TestIdentityScoping:
    """A bare response_id would let any caller fetch another's conversation."""

    @pytest.mark.asyncio
    async def test_other_identity_cannot_read(self, store):
        await _write(store)
        assert await responses_state.read_async(store, "u2", "resp_1") is None

    @pytest.mark.asyncio
    async def test_same_id_different_identities_are_independent(self, store):
        await _write(store, "u1", response=_response("a"))
        await _write(store, "u2", response=_response("b"))
        u1 = await responses_state.read_async(store, "u1", "resp_1")
        u2 = await responses_state.read_async(store, "u2", "resp_1")
        assert u1 is not None and u2 is not None
        assert u1["response"]["id"] == "a"
        assert u2["response"]["id"] == "b"


class TestHistory:
    @pytest.mark.asyncio
    async def test_rebuild_is_input_then_output(self, store):
        await _write(
            store,
            response=_response(output=[{"type": "message", "role": "assistant", "content": "yo"}]),
            input_items=[{"type": "message", "role": "user", "content": "hi"}],
        )
        record = await responses_state.read_async(store, "u1", "resp_1", with_output=False)
        history = await responses_state.history_async(store, "u1", record)
        assert [(item["role"], item["content"]) for item in history.items] == [("user", "hi"), ("assistant", "yo")]
        assert history.position == {"log": "resp_1", "depth": 1}

    @pytest.mark.asyncio
    async def test_accumulates_across_turns(self, store):
        await _write(store, response=_response(output=[{"o": 1}]), input_items=[{"i": 1}])
        await _write(
            store,
            response_id="resp_2",
            response=_response("resp_2", output=[{"o": 2}]),
            parent={"log": "resp_1", "depth": 1},
            input_items=[{"i": 2}],
        )
        record = await responses_state.read_async(store, "u1", "resp_2", with_output=False)
        history = await responses_state.history_async(store, "u1", record)
        assert _without_ids(history.items) == [{"i": 1}, {"o": 1}, {"i": 2}, {"o": 2}]


_ASKED = {
    "type": "mcp_approval_request",
    "id": "mcpr_1",
    "name": "roll",
    "arguments": '{"n":2}',
    "server_label": "dice",
}


class TestApprovalState:
    """Each response's approval state is stored in its record, beside the turn,
    and read back with its history; never part of the response a client reads."""

    @pytest.mark.asyncio
    async def test_the_state_a_turn_stores_comes_back_with_its_history(self, store):
        state = McpState(pending=dict(_ASKED), answered=["mcpr_0"])
        await _write(store, response=_response("resp_1", output=[dict(_ASKED)]), mcp=state)

        history = await _resolve(store, "resp_1")

        assert history.mcp == state
        record = await responses_state.read_async(store, "u1", "resp_1")
        assert record is not None
        assert "mcp" not in record["response"]

    @pytest.mark.asyncio
    async def test_a_record_without_a_state_reads_as_empty(self, store):
        record = {"response": _response("resp_1", output=[]), "log": "resp_1", "depth": 1}
        await store.append_and_set_async(
            "responses-log/u1/resp_1",
            1,
            {"response_id": "resp_1", "input": [], "output": []},
            "responses/u1/resp_1",
            record,
        )

        assert (await _resolve(store, "resp_1")).mcp == McpState()

    @pytest.mark.asyncio
    async def test_a_background_run_finished_without_the_loop_stores_the_placeholders_state(self, store):
        state = McpState(answered=["mcpr_1"])
        queued = {**_response("resp_1", output=[]), "status": "queued"}
        await responses_state.write_background(
            store, "u1", "resp_1", response=queued, parent=None, input_items=[], mcp=state
        )
        failed = {**_response("resp_1", output=[]), "status": "failed"}

        await responses_state.write_terminal_if_not_terminal(store, "u1", "resp_1", response=failed)

        assert (await _resolve(store, "resp_1")).mcp == state

    @pytest.mark.asyncio
    async def test_a_background_run_stores_the_state_it_finished_with(self, store):
        queued = {**_response("resp_1", output=[]), "status": "queued"}
        await responses_state.write_background(
            store, "u1", "resp_1", response=queued, parent=None, input_items=[], mcp=McpState()
        )
        asked = McpState(pending=dict(_ASKED))

        await responses_state.write_terminal_if_not_terminal(
            store, "u1", "resp_1", response=_response("resp_1", output=[dict(_ASKED)]), mcp=asked
        )

        assert (await _resolve(store, "resp_1")).mcp == asked


_LISTING = {"type": "mcp_list_tools", "server_label": "dice", "tools": [{"name": "roll", "input_schema": {}}]}


def _mcp_turn(response_id: str, output: list[dict], **tool) -> dict:
    mcp_tool = {"type": "mcp", "server_label": "dice", "server_url": "http://dice/mcp", **tool}
    return {**_response(response_id, output=output), "tools": [mcp_tool]}


class TestMcpListings:
    @pytest.mark.asyncio
    async def test_the_newest_listing_comes_with_the_tool_that_produced_it(self, store):
        await _write(
            store,
            response=_mcp_turn("resp_1", [_LISTING], allowed_tools=["roll"]),
            mcp=McpState(servers={"dice": "fp1"}),
        )
        await _write(
            store, response_id="resp_2", response=_mcp_turn("resp_2", []), parent={"log": "resp_1", "depth": 1}
        )
        await _write(store, response_id="resp_3", parent={"log": "resp_1", "depth": 2})

        history = await _resolve(store, "resp_3")

        assert history.mcp_listings == {
            "dice": {"fingerprint": "fp1", "allowed_tools": ["roll"], "tools": _LISTING["tools"]}
        }

    @pytest.mark.asyncio
    async def test_the_listing_comes_with_the_instructions_its_response_stored(self, store):
        await _write(
            store,
            response=_mcp_turn("resp_1", [_LISTING], allowed_tools=["roll"]),
            mcp=McpState(servers={"dice": "fp1"}, instructions={"dice": "Roll first."}),
        )
        await _write(
            store, response_id="resp_2", response=_mcp_turn("resp_2", []), parent={"log": "resp_1", "depth": 1}
        )

        history = await _resolve(store, "resp_2")

        assert history.mcp_listings["dice"]["instructions"] == "Roll first."

    @pytest.mark.asyncio
    async def test_a_failed_listing_hides_the_older_one(self, store):
        await _write(store, response=_mcp_turn("resp_1", [_LISTING]))
        failed = {**_LISTING, "tools": [], "error": "unreachable"}
        await _write(
            store, response_id="resp_2", response=_mcp_turn("resp_2", [failed]), parent={"log": "resp_1", "depth": 1}
        )

        history = await _resolve(store, "resp_2")

        assert history.mcp_listings == {}

    @pytest.mark.asyncio
    async def test_a_listing_sent_in_the_input_is_ignored(self, store):
        await _write(store, response=_mcp_turn("resp_1", []), input_items=[_LISTING])

        history = await _resolve(store, "resp_1")

        assert history.mcp_listings == {}


class TestTerminalRace:
    @pytest.mark.parametrize("parent", [None, {"log": "resp_0", "depth": 1}])
    @pytest.mark.asyncio
    async def test_record_and_output_come_from_one_writer(self, store, monkeypatch, parent):
        if parent is not None:
            await _write(store, response_id="resp_0")
        await responses_state.write_background(
            store,
            "u1",
            "resp_1",
            response={**_response(output=[]), "status": "queued"},
            parent=parent,
            input_items=[],
            mcp=McpState(),
        )
        both_read = asyncio.Barrier(2)
        get_async = store.get_async

        async def get_after_both(key):
            value = await get_async(key)
            await both_read.wait()
            return value

        monkeypatch.setattr(store, "get_async", get_after_both)
        cancelled = {**_response(output=[]), "status": "cancelled"}
        completed = _response(output=[{"type": "message", "role": "assistant", "content": "done"}])
        await asyncio.gather(
            responses_state.write_terminal_if_not_terminal(store, "u1", "resp_1", response=cancelled),
            responses_state.write_terminal_if_not_terminal(store, "u1", "resp_1", response=completed),
        )
        monkeypatch.undo()

        record = await responses_state.read_async(store, "u1", "resp_1")
        assert record is not None
        assert record["response"] in (cancelled, completed)

    @pytest.mark.parametrize("parent", [None, {"log": "resp_0", "depth": 1}])
    @pytest.mark.asyncio
    async def test_a_record_deleted_after_the_read_stays_deleted(self, store, monkeypatch, parent):
        if parent is not None:
            await _write(store, response_id="resp_0")
        await responses_state.write_background(
            store,
            "u1",
            "resp_1",
            response={**_response(output=[]), "status": "queued"},
            parent=parent,
            input_items=[],
            mcp=McpState(),
        )
        read, deleted = asyncio.Event(), asyncio.Event()
        get_async = store.get_async

        async def get_until_deleted(key):
            value = await get_async(key)
            read.set()
            await deleted.wait()
            return value

        monkeypatch.setattr(store, "get_async", get_until_deleted)
        write = asyncio.create_task(
            responses_state.write_terminal_if_not_terminal(store, "u1", "resp_1", response=_response())
        )
        await read.wait()
        await responses_state.delete_async(store, "u1", "resp_1")
        deleted.set()
        await write
        monkeypatch.undo()

        assert await responses_state.read_async(store, "u1", "resp_1") is None
        assert await store.read_range_async("responses-log/u1/resp_1") == []
        assert len(await store.read_range_async("responses-log/u1/resp_0")) == (0 if parent is None else 1)


class TestMalformedRecord:
    @pytest.mark.parametrize(
        "value",
        [
            {"input_items": []},
            {"response": {"id": "resp_1"}, "input_items": []},
            {"response": {"id": "resp_1"}, "log": "resp_1"},
        ],
    )
    @pytest.mark.asyncio
    async def test_treated_as_missing(self, store, value):
        await store.set_async("responses/u1/resp_1", value)
        assert await responses_state.read_async(store, "u1", "resp_1") is None


class TestUnavailableVsAbsent:
    """A store outage must 503, never look like an unknown id."""

    @pytest.mark.asyncio
    async def test_unavailable_propagates(self):
        class Down:
            async def get_async(self, *a, **k):
                raise StateStoreUnavailableError("down")

        with pytest.raises(StateStoreUnavailableError):
            await responses_state.read_async(Down(), "u1", "resp_1")


class TestStreamBuffer:
    @pytest.mark.asyncio
    async def test_append_then_read_roundtrips(self, store):
        await responses_state.append_stream_events(
            store,
            "u1",
            "resp_1",
            [
                {"type": "response.created", "sequence_number": 0},
                {"type": "response.output_text.delta", "sequence_number": 1},
            ],
        )
        events = await responses_state.read_stream_events_after(store, "u1", "resp_1", -1)
        assert [e["sequence_number"] for e in events] == [0, 1]

    @pytest.mark.asyncio
    async def test_read_after_sequence_excludes_seen(self, store):
        await responses_state.append_stream_events(store, "u1", "resp_1", [{"sequence_number": 0}])
        await responses_state.append_stream_events(store, "u1", "resp_1", [{"sequence_number": 1}])
        events = await responses_state.read_stream_events_after(store, "u1", "resp_1", 0)
        assert [e["sequence_number"] for e in events] == [1]

    @pytest.mark.asyncio
    async def test_read_absent_buffer_returns_empty(self, store):
        assert await responses_state.read_stream_events_after(store, "u1", "nope", -1) == []

    @pytest.mark.asyncio
    async def test_discard_removes_buffer(self, store):
        await responses_state.append_stream_events(store, "u1", "resp_1", [{"sequence_number": 0}])
        await responses_state.discard_stream_buffer(store, "u1", "resp_1")
        assert await responses_state.read_stream_events_after(store, "u1", "resp_1", -1) == []
        # idempotent — discarding an absent buffer is not an error
        await responses_state.discard_stream_buffer(store, "u1", "resp_1")

    @pytest.mark.asyncio
    async def test_scoped_by_identity(self, store):
        await responses_state.append_stream_events(store, "u1", "resp_1", [{"sequence_number": 0}])
        assert await responses_state.read_stream_events_after(store, "u2", "resp_1", -1) == []


class TestStreamBufferTtl:
    def test_defaults_to_600s(self, monkeypatch):
        monkeypatch.delenv("MSHIP_RESPONSES_STREAM_BUFFER_TTL_S", raising=False)
        assert responses_state.stream_buffer_ttl_seconds() == 600.0

    def test_env_override(self, monkeypatch):
        monkeypatch.setenv("MSHIP_RESPONSES_STREAM_BUFFER_TTL_S", "30")
        assert responses_state.stream_buffer_ttl_seconds() == 30.0

    def test_non_positive_falls_back_to_default(self, monkeypatch):
        monkeypatch.setenv("MSHIP_RESPONSES_STREAM_BUFFER_TTL_S", "0")
        assert responses_state.stream_buffer_ttl_seconds() == 600.0

    def test_bad_value_falls_back_to_default(self, monkeypatch):
        monkeypatch.setenv("MSHIP_RESPONSES_STREAM_BUFFER_TTL_S", "soon")
        assert responses_state.stream_buffer_ttl_seconds() == 600.0


class TestStaleSeconds:
    def test_defaults_to_60s(self, monkeypatch):
        monkeypatch.delenv("MSHIP_RESPONSES_STALE_S", raising=False)
        assert responses_state.stale_seconds() == 60.0

    def test_env_override(self, monkeypatch):
        monkeypatch.setenv("MSHIP_RESPONSES_STALE_S", "15")
        assert responses_state.stale_seconds() == 15.0

    def test_non_positive_falls_back_to_default(self, monkeypatch):
        monkeypatch.setenv("MSHIP_RESPONSES_STALE_S", "0")
        assert responses_state.stale_seconds() == 60.0

    def test_bad_value_falls_back_to_default(self, monkeypatch):
        monkeypatch.setenv("MSHIP_RESPONSES_STALE_S", "soon")
        assert responses_state.stale_seconds() == 60.0


class TestHeartbeat:
    @pytest.mark.asyncio
    async def test_a_run_is_alive_once_it_writes_its_key(self, store):
        assert not await responses_state.is_alive(store, "u1", "resp_1")
        await responses_state.heartbeat(store, "u1", "resp_1")
        assert await responses_state.is_alive(store, "u1", "resp_1")

    @pytest.mark.asyncio
    async def test_the_key_is_scoped_by_identity(self, store):
        await responses_state.heartbeat(store, "u1", "resp_1")
        assert not await responses_state.is_alive(store, "u2", "resp_1")

    @pytest.mark.asyncio
    async def test_the_key_expires_unless_rewritten(self, monkeypatch):
        monkeypatch.setenv("MSHIP_RESPONSES_STALE_S", "60")
        clock = {"t": 1000.0}
        monkeypatch.setattr("time.time", lambda: clock["t"])
        store = _MemoryStore()
        await responses_state.heartbeat(store, "u1", "resp_1")
        clock["t"] = 1050.0
        await responses_state.heartbeat(store, "u1", "resp_1")
        clock["t"] = 1100.0
        assert await responses_state.is_alive(store, "u1", "resp_1")
        clock["t"] = 1110.0
        assert not await responses_state.is_alive(store, "u1", "resp_1")

    @pytest.mark.asyncio
    async def test_a_rewrite_resets_the_redis_expiry(self, monkeypatch):
        monkeypatch.setenv("MSHIP_RESPONSES_STALE_S", "60")
        store = _fake_redis_store()
        key = "modelship/state/responses-heartbeat/u1/resp_1"
        await responses_state.heartbeat(store, "u1", "resp_1")
        assert 0 < store._sync_client.pttl(key) <= 60_000
        store._sync_client.pexpire(key, 1_000)
        await responses_state.heartbeat(store, "u1", "resp_1")
        assert store._sync_client.pttl(key) > 1_000


class TestTtl:
    def test_defaults_to_30_days(self, monkeypatch):
        monkeypatch.delenv("MSHIP_RESPONSES_TTL_S", raising=False)
        assert responses_state.ttl_seconds() == 30 * 24 * 60 * 60

    def test_env_override(self, monkeypatch):
        monkeypatch.setenv("MSHIP_RESPONSES_TTL_S", "172800")
        assert responses_state.ttl_seconds() == 172800

    def test_under_a_day_is_raised_to_a_day(self, monkeypatch):
        monkeypatch.setenv("MSHIP_RESPONSES_TTL_S", "60")
        assert responses_state.ttl_seconds() == 86400

    def test_non_positive_disables_expiry(self, monkeypatch):
        monkeypatch.setenv("MSHIP_RESPONSES_TTL_S", "0")
        assert responses_state.ttl_seconds() is None

    def test_bad_value_falls_back_to_default(self, monkeypatch):
        monkeypatch.setenv("MSHIP_RESPONSES_TTL_S", "soon")
        assert responses_state.ttl_seconds() == 30 * 24 * 60 * 60

    @pytest.mark.asyncio
    async def test_record_expires(self, monkeypatch):
        monkeypatch.setenv("MSHIP_RESPONSES_TTL_S", "86400")
        clock = {"t": 1000.0}
        monkeypatch.setattr("time.time", lambda: clock["t"])
        store = _MemoryStore()
        await _write(store)
        assert await responses_state.read_async(store, "u1", "resp_1") is not None
        clock["t"] = 87401.0
        assert await responses_state.read_async(store, "u1", "resp_1") is None


async def _resolve(store, response_id):
    record = await responses_state.read_async(store, "u1", response_id, with_output=False)
    return None if record is None else await responses_state.history_async(store, "u1", record)


class TestRetention:
    @pytest.fixture
    def clock(self, monkeypatch):
        monkeypatch.setenv("MSHIP_RESPONSES_TTL_S", "86400")
        clock = {"t": 0.0}
        monkeypatch.setattr("time.time", lambda: clock["t"])
        return clock

    @pytest.mark.asyncio
    async def test_the_parent_log_survives_the_childs_generation(self, store, clock):
        await _write(store, response_id="resp_a")
        clock["t"] = 19 * 3600.0
        history = await _resolve(store, "resp_a")
        clock["t"] = 26 * 3600.0
        await _write(store, response_id="resp_b", parent=history.position)
        clock["t"] = 29 * 3600.0
        assert await _resolve(store, "resp_b") is not None
