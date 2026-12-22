"""The routing table gateway and pipeline replicas follow (`modelship/deploy/routes.py`)."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from modelship.deploy import app_handles, gateway_coordinator
from modelship.deploy.routes import GatewayRoutes, RoutingObserver
from tests.conftest import route_models

SNAPSHOT = {"models": {"gw.qwen-0123456789": "qwen"}, "expected": ["qwen", "kokoro"], "generation": 5, "routing": 2}


async def _settle() -> None:
    for _ in range(20):
        await asyncio.sleep(0)


class _Coordinator:
    """The gateway coordinator: one table, at generation 5 and routing seq 2."""

    def __init__(self, snapshot: dict) -> None:
        self.snapshot = snapshot
        self.polls: list[tuple] = []
        self.wait_for_change = MagicMock()
        self.wait_for_change.remote = self._wait
        self.get_routing = MagicMock()
        self.get_routing.remote = AsyncMock(return_value=snapshot)

    async def _wait(self, gateway, generation, *, replica_id, routing):
        self.polls.append((gateway, generation, replica_id, routing))
        if generation == self.snapshot["generation"]:
            await asyncio.Event().wait()
        return self.snapshot["generation"]


class _Observer(RoutingObserver):
    def __init__(self) -> None:
        self.applied_count = 0
        self.failed_count = 0

    def applied(self) -> None:
        self.applied_count += 1

    def poll_failed(self) -> None:
        self.failed_count += 1


def _unreachable(monkeypatch) -> None:
    def get_app_handle(app):
        raise RuntimeError("not yet")

    monkeypatch.setattr(app_handles.serve, "get_app_handle", get_app_handle)


class TestFollowing:
    @pytest.mark.asyncio
    async def test_it_follows_the_gateways_table_and_reports_what_it_holds(self, monkeypatch):
        coordinator = _Coordinator(SNAPSHOT)
        monkeypatch.setattr(gateway_coordinator, "get_or_create_gateway_coordinator", lambda: coordinator)
        handle = MagicMock()
        monkeypatch.setattr(app_handles.serve, "get_app_handle", lambda app: handle)
        observer = _Observer()
        routes = GatewayRoutes("gw", "p1", observer)
        routes.start()
        assert await routes.ready()
        await _settle()
        assert routes.handle("qwen") is handle
        assert [routes.state(model) for model in ("qwen", "kokoro", "nope")] == ["serving", "starting", "unknown"]
        assert coordinator.polls == [("gw", 0, "p1", None), ("gw", 5, "p1", 2)]
        assert observer.applied_count == 1
        await routes.close()

    @pytest.mark.asyncio
    async def test_a_failed_poll_drops_the_coordinator_and_is_counted(self, monkeypatch):
        coordinator = _Coordinator(SNAPSHOT)
        lookups = [RuntimeError("coordinator restarting"), coordinator]

        def get_or_create():
            found = lookups.pop(0)
            if isinstance(found, BaseException):
                raise found
            return found

        monkeypatch.setattr(gateway_coordinator, "get_or_create_gateway_coordinator", get_or_create)
        monkeypatch.setattr(app_handles.serve, "get_app_handle", lambda app: MagicMock())
        monkeypatch.setattr("modelship.deploy.routes._RETRY_S", 0)
        observer = _Observer()
        routes = GatewayRoutes("gw", "p1", observer)
        routes.start()
        assert await routes.ready()
        assert (observer.failed_count, lookups) == (1, [])
        await routes.close()

    @pytest.mark.asyncio
    async def test_ready_is_false_while_no_table_came(self, monkeypatch):
        monkeypatch.setattr("modelship.deploy.routes._FIRST_TABLE_S", 0.01)
        assert await GatewayRoutes("gw", "p1").ready() is False


class TestApply:
    def test_an_app_not_reachable_yet_stays_out_and_the_table_is_asked_for_again(self, monkeypatch):
        _unreachable(monkeypatch)
        observer = _Observer()
        routes = GatewayRoutes("gw", "p1", observer)
        with pytest.raises(RuntimeError, match="not reachable yet"):
            routes.apply(SNAPSHOT)
        assert routes.handle("qwen") is None
        assert routes.state("qwen") == "starting"
        assert (routes._generation, routes._routing, observer.applied_count) == (0, None, 0)

    def test_the_apps_that_can_be_reached_are_routed_while_another_isnt(self):
        routes = GatewayRoutes("gw", "p1")
        good = MagicMock()
        with pytest.raises(RuntimeError, match="kokoro-app"):
            route_models(routes, {"qwen": good, "kokoro": RuntimeError("lag")}, generation=1)
        assert routes.handle("qwen") is good
        assert routes.models() == ["qwen"]
        route_models(routes, {"qwen": good, "kokoro": MagicMock()}, generation=1, routing=3)
        assert routes.models() == ["kokoro", "qwen"]
        assert (routes._generation, routes._routing) == (1, 3)

    def test_it_takes_the_snapshots_responses_entry_even_while_a_model_app_isnt_reachable(self, monkeypatch):
        _unreachable(monkeypatch)
        routes = GatewayRoutes("gw", "p1")
        entry = {"app": "gw.responses", "ready": True, "servers": {"qwen": ["home"]}}
        with pytest.raises(RuntimeError, match="not reachable yet"):
            routes.apply({**SNAPSHOT, "responses": entry})
        assert routes.responses.servers("qwen") == ["home"]

    def test_a_kept_app_keeps_its_handle(self, monkeypatch):
        first = MagicMock()
        lookups = MagicMock(side_effect=[first, MagicMock()])
        monkeypatch.setattr(app_handles.serve, "get_app_handle", lookups)
        routes = GatewayRoutes("gw", "p1")
        routes.apply(SNAPSHOT)
        routes.apply({**SNAPSHOT, "generation": 6})
        assert routes.handle("qwen") is first
        lookups.assert_called_once_with("gw.qwen-0123456789")

    def test_a_replaced_or_dropped_app_is_let_go(self, monkeypatch):
        routes = GatewayRoutes("gw", "p1")
        route_models(routes, {"qwen": MagicMock(), "kokoro": MagicMock()}, expected=["qwen", "kokoro"])
        monkeypatch.setattr(app_handles.serve, "get_app_handle", lambda app: MagicMock())
        routes.apply({"models": {"gw.qwen-new": "qwen"}, "expected": ["qwen"], "generation": 2})
        assert routes.models() == ["qwen"]
        assert routes.state("kokoro") == "unknown"
        assert not routes._handles.held("qwen-app")
        assert not routes._handles.held("kokoro-app")
        assert routes._handles.held("gw.qwen-new")

    def test_pipelines_and_their_handles(self, monkeypatch):
        routes = GatewayRoutes("gw", "p1")
        pipelines = {
            "assistant": {"config": {}, "app": "gw.assistant-p0", "ready": True},
            "voice": {"config": {}, "app": "gw.voice-p0", "ready": False},
        }
        route_models(routes, {}, pipelines=pipelines)
        handle = MagicMock()
        monkeypatch.setattr(app_handles.serve, "get_app_handle", MagicMock(return_value=handle))
        assert routes.pipeline_handle("assistant") is handle
        assert routes.pipeline_handle("voice") is None
        assert routes.pipeline_handle("nope") is None
        _unreachable(monkeypatch)
        routes.apply({"models": {}, "pipelines": {"x": {"config": {}, "app": "gw.x-p0", "ready": True}}})
        assert routes.pipeline_handle("x") is None
