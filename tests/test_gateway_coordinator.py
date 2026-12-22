"""The gateway coordinator's passes: each gateway's model table from its routing version, its generation,
the long-poll API gateway replicas use, and the switch check a deploy runs on their reports. Exercises the
undecorated class in-process, with Serve's status and the deploy coordinator faked."""

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock, create_autospec

import pytest
from ray.serve._private.client import ServeControllerClient
from ray.serve.context import _get_global_client
from ray.serve.schema import (
    ApplicationStatus,
    ApplicationStatusOverview,
    DeploymentStatus,
    DeploymentStatusOverview,
    DeploymentStatusTrigger,
)

from modelship.deploy import gateway_coordinator
from modelship.deploy.gateway_coordinator import GatewayCoordinator
from modelship.deploy.ledger import Served
from modelship.infer.infer_config import ModelshipModelConfig
from tests.conftest import serve_details

# The plain class behind @ray.remote — its async methods are ordinary coroutines,
# so it can be exercised in-process without a Ray cluster.
_Coord = GatewayCoordinator.__ray_metadata__.modified_class


def _raw(name: str, **overrides) -> dict:
    return {"name": name, "model": f"org/{name}", "usecase": "generate", "loader": "llama_server", **overrides}


def _app_name(raw: dict, gateway: str = "gw") -> str:
    return ModelshipModelConfig.model_validate(raw).deployment_name(gateway)


def _app(status=ApplicationStatus.RUNNING, running=1, deployed_at=0.0):
    deployment = DeploymentStatusOverview(
        status=DeploymentStatus.HEALTHY,
        status_trigger=DeploymentStatusTrigger.CONFIG_UPDATE_COMPLETED,
        replica_states={"RUNNING": running} if running else {"STARTING": 1},
        message="",
    )
    return ApplicationStatusOverview(
        status=status, message="", last_deployed_time_s=deployed_at, deployments={"d": deployment}
    )


OLD, NEW = _raw("a", num_cpus=1), _raw("a", num_cpus=2)
LOADING = _app(ApplicationStatus.DEPLOYING, running=0, deployed_at=1)
VOICE = {"name": "voice", "type": "realtime", "realtime_config": {"stt": "m"}}


@pytest.fixture(autouse=True)
def no_logging_setup(monkeypatch):
    # the actor configures logging for its whole process, here pytest's
    monkeypatch.setattr(gateway_coordinator, "configure_logging", lambda: None)


class _Cluster:
    """The Serve apps a gateway coordinator reads, and the routing versions the deploy coordinator gives it."""

    def __init__(self, monkeypatch):
        self.apps = {"gw": _app()}
        self.versions: dict[str, dict] = {}
        self.running: dict[str, set[str]] = {}
        self.unreachable = False
        self._seq = 0
        monkeypatch.setattr(gateway_coordinator, "_read_serve", lambda: (dict(self.apps), dict(self.running)))
        self.exists = True
        monkeypatch.setattr(gateway_coordinator, "find_coordinator", lambda: self if self.exists else None)

    @property
    def routing_versions(self):
        return SimpleNamespace(remote=self._routing_versions)

    async def _routing_versions(self, gateways):
        if self.unreachable:
            raise RuntimeError("deploy coordinator restarting")
        return {g: self.versions.get(g, {"seq": 0, "apps": {}}) for g in gateways}

    def configure(self, *raws: dict, gateway: str = "gw") -> int:
        """Routes *gateway* by *raws* under a new seq, which it returns."""
        self._seq += 1
        self.versions[gateway] = {"seq": self._seq, "apps": Served(list(raws)).apps(gateway)}
        return self._seq


@pytest.fixture
def cluster(monkeypatch):
    return _Cluster(monkeypatch)


def _coordinator(*watched: str):
    """A gateway coordinator whose passes are run by hand; call from within a running loop."""
    coord = _Coord()
    coord._passes.cancel()
    coord._watched |= set(watched)
    return coord


async def _pass(coord) -> None:
    await coord._compute()


class TestTables:
    @pytest.mark.asyncio
    async def test_each_model_is_routed_to_its_routing_versions_app(self, cluster):
        cluster.configure(NEW)
        cluster.apps[_app_name(NEW)] = _app()
        coord = _coordinator()
        await _pass(coord)
        routing = await coord.get_routing("gw")
        assert routing["models"] == {_app_name(NEW): "a"}
        assert routing["expected"] == ["a"]

    @pytest.mark.asyncio
    async def test_an_app_that_cannot_serve_leaves_its_model_out_even_with_another_app(self, cluster):
        cluster.configure(NEW)
        cluster.apps |= {_app_name(OLD): _app(), _app_name(NEW): LOADING}
        coord = _coordinator()
        await _pass(coord)
        routing = await coord.get_routing("gw")
        assert (routing["models"], routing["expected"]) == ({}, ["a"])

    @pytest.mark.asyncio
    async def test_a_gateway_without_a_committed_version_routes_nothing(self, cluster):
        cluster.apps[_app_name(NEW)] = _app()
        coord = _coordinator()
        await _pass(coord)
        routing = await coord.get_routing("gw")
        assert (routing["models"], routing["expected"]) == ({}, [])

    @pytest.mark.asyncio
    async def test_a_gateway_is_found_through_its_apps(self, cluster):
        cluster.configure(NEW, gateway="edge")
        cluster.apps |= {"edge": _app(), _app_name(NEW, "edge"): _app()}
        coord = _coordinator()
        await _pass(coord)
        assert coord._routing["edge"].models == {_app_name(NEW, "edge"): "a"}

    @pytest.mark.asyncio
    async def test_a_gateway_missing_from_serve_keeps_its_last_table(self, cluster):
        cluster.configure(NEW)
        cluster.apps[_app_name(NEW)] = _app()
        coord = _coordinator("gw")
        await _pass(coord)
        del cluster.apps["gw"]
        del cluster.apps[_app_name(NEW)]
        await _pass(coord)
        assert (await coord.get_routing("gw"))["models"] == {_app_name(NEW): "a"}

    @pytest.mark.asyncio
    async def test_a_gateway_never_computed_gets_an_empty_table(self, cluster):
        coord = _coordinator()
        await _pass(coord)
        routing = await coord.get_routing("elsewhere")
        assert (routing["models"], routing["expected"]) == ({}, [])

    @pytest.mark.asyncio
    async def test_a_failed_status_read_keeps_the_last_tables(self, cluster, monkeypatch):
        cluster.configure(NEW)
        cluster.apps[_app_name(NEW)] = _app()
        coord = _coordinator()
        await _pass(coord)

        def unavailable():
            raise RuntimeError("controller restarting")

        monkeypatch.setattr(gateway_coordinator, "_read_serve", unavailable)
        with pytest.raises(RuntimeError):
            await coord._compute()
        assert (await coord.get_routing("gw"))["models"] == {_app_name(NEW): "a"}

    @pytest.mark.asyncio
    async def test_without_a_deploy_coordinator_nothing_is_routed(self, cluster, caplog):
        cluster.exists = False
        cluster.configure(NEW)
        cluster.apps[_app_name(NEW)] = _app()
        coord = _coordinator()
        await _pass(coord)
        routing = await coord.get_routing("gw")
        assert (routing["models"], routing["expected"]) == ({}, [])
        assert caplog.messages == []

    @pytest.mark.asyncio
    async def test_an_unreachable_deploy_coordinator_keeps_the_last_routing_versions(self, cluster, caplog):
        cluster.configure(NEW)
        cluster.apps[_app_name(NEW)] = _app()
        coord = _coordinator()
        await _pass(coord)
        cluster.unreachable = True
        cluster.configure(OLD)
        cluster.apps[_app_name(OLD)] = _app()
        await _pass(coord)
        await _pass(coord)
        assert (await coord.get_routing("gw"))["models"] == {_app_name(NEW): "a"}
        assert caplog.messages.count("Could not read routing versions from the deploy coordinator") == 1


class TestGeneration:
    @pytest.mark.asyncio
    async def test_an_unchanged_table_keeps_the_generation(self, cluster):
        coord = _coordinator("gw")
        await _pass(coord)
        before = (await coord.get_routing("gw"))["generation"]
        await _pass(coord)
        assert (await coord.get_routing("gw"))["generation"] == before

    @pytest.mark.asyncio
    async def test_a_changed_table_advances_it(self, cluster):
        cluster.configure(NEW)
        coord = _coordinator("gw")
        await _pass(coord)
        before = (await coord.get_routing("gw"))["generation"]
        cluster.apps[_app_name(NEW)] = _app()
        await _pass(coord)
        assert (await coord.get_routing("gw"))["generation"] == before + 1

    @pytest.mark.asyncio
    async def test_a_new_routing_seq_advances_it_even_with_the_same_table(self, cluster):
        cluster.configure(NEW)
        coord = _coordinator("gw")
        await _pass(coord)
        before = await coord.get_routing("gw")
        seq = cluster.configure(NEW)
        await _pass(coord)
        after = await coord.get_routing("gw")
        assert (after["generation"], after["routing"]) == (before["generation"] + 1, seq)

    @pytest.mark.asyncio
    async def test_it_is_per_gateway(self, cluster):
        cluster.apps["edge"] = _app()
        cluster.configure(NEW, gateway="edge")
        coord = _coordinator("gw", "edge")
        await _pass(coord)
        gw, edge = (await coord.get_routing("gw"))["generation"], (await coord.get_routing("edge"))["generation"]
        cluster.apps[_app_name(NEW, "edge")] = _app()
        await _pass(coord)
        assert (await coord.get_routing("gw"))["generation"] == gw
        assert (await coord.get_routing("edge"))["generation"] == edge + 1

    @pytest.mark.asyncio
    async def test_a_new_coordinator_starts_from_the_clock(self, cluster, monkeypatch):
        monkeypatch.setattr(gateway_coordinator.time, "time", lambda: 1000.0)
        coord = _coordinator()
        assert coord._first_generation == 1_000_000


class TestGetRouting:
    @pytest.mark.asyncio
    async def test_waits_for_the_first_pass(self, cluster):
        coord = _coordinator()
        read = asyncio.create_task(coord.get_routing("gw"))
        await asyncio.sleep(0)
        assert not read.done()
        await _pass(coord)
        assert (await read)["models"] == {}

    @pytest.mark.asyncio
    async def test_raises_when_no_pass_completes_in_time(self, cluster, monkeypatch):
        monkeypatch.setattr(gateway_coordinator, "_FIRST_PASS_TIMEOUT_S", 0.01)
        coord = _coordinator()
        with pytest.raises(TimeoutError):
            await coord.get_routing("gw")

    @pytest.mark.asyncio
    async def test_carries_the_routing_seq_its_table_came_from(self, cluster):
        seq = cluster.configure(NEW)
        coord = _coordinator("gw")
        await _pass(coord)
        assert (await coord.get_routing("gw"))["routing"] == seq


class TestWaitForChange:
    @pytest.mark.asyncio
    async def test_returns_at_once_when_the_generation_differs(self, cluster):
        coord = _coordinator()
        await _pass(coord)
        current = (await coord.get_routing("gw"))["generation"]
        assert await coord.wait_for_change("gw", 0, timeout=5) == current

    @pytest.mark.asyncio
    async def test_blocks_then_wakes_on_a_change(self, cluster):
        cluster.configure(NEW)
        coord = _coordinator()
        await _pass(coord)
        current = (await coord.get_routing("gw"))["generation"]
        waiter = asyncio.create_task(coord.wait_for_change("gw", current, timeout=5))
        await asyncio.sleep(0)
        assert not waiter.done()
        cluster.apps[_app_name(NEW)] = _app()
        await _pass(coord)
        assert await asyncio.wait_for(waiter, 1) == current + 1

    @pytest.mark.asyncio
    async def test_times_out_returning_the_same_generation(self, cluster):
        coord = _coordinator()
        await _pass(coord)
        current = (await coord.get_routing("gw"))["generation"]
        assert await coord.wait_for_change("gw", current, timeout=0.01) == current

    @pytest.mark.asyncio
    async def test_reports_no_change_before_the_first_pass(self, cluster):
        coord = _coordinator()
        assert await coord.wait_for_change("gw", 7, timeout=0.01) == 7

    @pytest.mark.asyncio
    async def test_records_the_replicas_routing_seq_and_generation(self, cluster):
        coord = _coordinator()
        await coord.wait_for_change("gw", 7, timeout=0.01, replica_id="r1", routing=3)
        assert coord._reports["gw"]["r1"][:2] == (3, 7)


class TestWaitSwitched:
    async def _two_replicas(self, cluster):
        cluster.apps["gw"] = _app(running=2)
        cluster.running["gw"] = {"r1", "r2"}
        seq = cluster.configure(NEW)
        coord = _coordinator("gw")
        await _pass(coord)
        return coord, seq

    @pytest.mark.asyncio
    async def test_true_once_every_running_replica_reports_the_seq(self, cluster):
        coord, seq = await self._two_replicas(cluster)
        for replica in ("r1", "r2"):
            await coord.wait_for_change("gw", 0, timeout=0.01, replica_id=replica, routing=seq)
        assert await coord.wait_switched("gw", seq, 1.0)

    @pytest.mark.asyncio
    async def test_false_after_the_timeout_while_a_replica_has_not(self, cluster):
        coord, seq = await self._two_replicas(cluster)
        await coord.wait_for_change("gw", 0, timeout=0.01, replica_id="r1", routing=seq)
        await coord.wait_for_change("gw", 0, timeout=0.01, replica_id="r2", routing=seq - 1)
        assert not await coord.wait_switched("gw", seq, 0.05)

    @pytest.mark.asyncio
    async def test_a_report_arriving_during_the_wait_completes_it(self, cluster):
        coord, seq = await self._two_replicas(cluster)
        await coord.wait_for_change("gw", 0, timeout=0.01, replica_id="r1", routing=seq)
        waiting = asyncio.create_task(coord.wait_switched("gw", seq, 1.0))
        await asyncio.sleep(0.02)
        await coord.wait_for_change("gw", 0, timeout=0.01, replica_id="r2", routing=seq)
        assert await waiting

    @pytest.mark.asyncio
    async def test_a_stopping_replica_on_the_seq_does_not_stand_in_for_a_running_one(self, cluster):
        coord, seq = await self._two_replicas(cluster)
        cluster.apps["gw"] = _app(running=1)
        cluster.running["gw"] = {"r1"}
        await _pass(coord)
        await coord.wait_for_change("gw", 0, timeout=0.01, replica_id="r1", routing=seq - 1)
        await coord.wait_for_change("gw", 0, timeout=0.01, replica_id="r2", routing=seq)
        assert not await coord.wait_switched("gw", seq, 0.05)

    @pytest.mark.asyncio
    async def test_a_stale_report_does_not_count(self, cluster, monkeypatch):
        coord, seq = await self._two_replicas(cluster)
        for replica in ("r1", "r2"):
            await coord.wait_for_change("gw", 0, timeout=0.01, replica_id=replica, routing=seq)
        _, generation, at = coord._reports["gw"]["r2"]
        coord._reports["gw"]["r2"] = (seq, generation, at - gateway_coordinator._REPORT_TTL_S - 1)
        assert not await coord.wait_switched("gw", seq, 0.05)

    @pytest.mark.asyncio
    async def test_false_until_a_pass_has_picked_up_the_seq(self, cluster):
        coord, _ = await self._two_replicas(cluster)
        newer = cluster.configure(OLD)
        for replica in ("r1", "r2"):
            await coord.wait_for_change("gw", 0, timeout=0.01, replica_id=replica, routing=newer)
        assert not await coord.wait_switched("gw", newer, 0.05)
        await _pass(coord)
        assert await coord.wait_switched("gw", newer, 0.05)

    @pytest.mark.asyncio
    async def test_a_gateway_with_no_running_replica_is_switched_once_the_seq_is_picked_up(self, cluster):
        cluster.apps["gw"] = _app(running=0)
        seq = cluster.configure(NEW)
        coord = _coordinator("gw")
        await _pass(coord)
        assert await coord.wait_switched("gw", seq, 0.05)


class TestReplicasBehind:
    @pytest.fixture
    def behind(self, monkeypatch):
        gauge = MagicMock()
        monkeypatch.setattr(gateway_coordinator, "GATEWAY_REPLICAS_BEHIND", gauge)
        return gauge

    async def _two_replicas(self, cluster):
        cluster.apps["gw"] = _app(running=2)
        cluster.running["gw"] = {"r1", "r2"}
        seq = cluster.configure(NEW)
        coord = _coordinator("gw")
        await _pass(coord)
        return coord, seq, (await coord.get_routing("gw"))["generation"]

    @pytest.mark.asyncio
    async def test_zero_when_every_running_replica_holds_the_current_generation(self, cluster, behind):
        coord, seq, generation = await self._two_replicas(cluster)
        for replica in ("r1", "r2"):
            await coord.wait_for_change("gw", generation, timeout=0.01, replica_id=replica, routing=seq)
        await _pass(coord)
        behind.set.assert_called_with(0, tags={"gateway": "gw"})

    @pytest.mark.asyncio
    async def test_counts_a_replica_on_an_older_generation(self, cluster, behind):
        coord, seq, generation = await self._two_replicas(cluster)
        await coord.wait_for_change("gw", generation, timeout=0.01, replica_id="r1", routing=seq)
        await coord.wait_for_change("gw", generation - 1, timeout=0.01, replica_id="r2", routing=seq)
        await _pass(coord)
        behind.set.assert_called_with(1, tags={"gateway": "gw"})

    @pytest.mark.asyncio
    async def test_counts_a_replica_that_has_not_reported(self, cluster, behind):
        coord, seq, generation = await self._two_replicas(cluster)
        await coord.wait_for_change("gw", generation, timeout=0.01, replica_id="r1", routing=seq)
        await _pass(coord)
        behind.set.assert_called_with(1, tags={"gateway": "gw"})

    @pytest.mark.asyncio
    async def test_counts_a_replica_whose_report_is_stale(self, cluster, behind):
        coord, seq, generation = await self._two_replicas(cluster)
        for replica in ("r1", "r2"):
            await coord.wait_for_change("gw", generation, timeout=0.01, replica_id=replica, routing=seq)
        _, held, at = coord._reports["gw"]["r2"]
        coord._reports["gw"]["r2"] = (seq, held, at - gateway_coordinator._REPORT_TTL_S - 1)
        await _pass(coord)
        behind.set.assert_called_with(1, tags={"gateway": "gw"})

    @pytest.mark.asyncio
    async def test_a_new_generation_leaves_every_replica_behind_until_it_polls_again(self, cluster, behind):
        coord, seq, generation = await self._two_replicas(cluster)
        for replica in ("r1", "r2"):
            await coord.wait_for_change("gw", generation, timeout=0.01, replica_id=replica, routing=seq)
        newer = cluster.configure(OLD)
        await _pass(coord)
        behind.set.assert_called_with(2, tags={"gateway": "gw"})
        current = (await coord.get_routing("gw"))["generation"]
        for replica in ("r1", "r2"):
            await coord.wait_for_change("gw", current, timeout=0.01, replica_id=replica, routing=newer)
        await _pass(coord)
        behind.set.assert_called_with(0, tags={"gateway": "gw"})

    @pytest.mark.asyncio
    async def test_ignores_a_report_from_a_replica_serve_no_longer_lists(self, cluster, behind):
        coord, seq, generation = await self._two_replicas(cluster)
        for replica in ("r1", "r2"):
            await coord.wait_for_change("gw", generation, timeout=0.01, replica_id=replica, routing=seq)
        cluster.apps["gw"] = _app(running=1)
        cluster.running["gw"] = {"r1"}
        await _pass(coord)
        behind.set.assert_called_with(0, tags={"gateway": "gw"})

    @pytest.mark.asyncio
    async def test_a_stopping_replica_on_the_current_generation_does_not_hide_a_running_one_behind(
        self, cluster, behind
    ):
        coord, seq, generation = await self._two_replicas(cluster)
        cluster.apps["gw"] = _app(running=1)
        cluster.running["gw"] = {"r1"}
        await coord.wait_for_change("gw", generation - 1, timeout=0.01, replica_id="r1", routing=seq)
        await coord.wait_for_change("gw", generation, timeout=0.01, replica_id="r2", routing=seq)
        await _pass(coord)
        behind.set.assert_called_with(1, tags={"gateway": "gw"})

    @pytest.mark.asyncio
    async def test_a_gateway_missing_from_serve_is_no_longer_set(self, cluster, behind):
        coord, _, _ = await self._two_replicas(cluster)
        behind.set.reset_mock()
        del cluster.apps["gw"]
        await _pass(coord)
        behind.set.assert_not_called()


class TestModelUp:
    @pytest.fixture
    def up(self, monkeypatch):
        gauge = MagicMock()
        monkeypatch.setattr(gateway_coordinator, "MODEL_UP", gauge)
        return gauge

    @pytest.mark.asyncio
    async def test_one_for_a_model_whose_app_can_serve(self, cluster, up):
        cluster.configure(NEW)
        cluster.apps[_app_name(NEW)] = _app()
        await _pass(_coordinator("gw"))
        up.set.assert_called_once_with(1, tags={"gateway": "gw", "model": "a"})

    @pytest.mark.asyncio
    async def test_zero_for_a_model_whose_app_has_no_running_replica(self, cluster, up):
        cluster.configure(NEW)
        cluster.apps[_app_name(NEW)] = _app(ApplicationStatus.UNHEALTHY, running=0)
        await _pass(_coordinator("gw"))
        up.set.assert_called_once_with(0, tags={"gateway": "gw", "model": "a"})

    @pytest.mark.asyncio
    async def test_zero_while_only_an_app_outside_the_routing_version_can_serve(self, cluster, up):
        cluster.configure(OLD)
        cluster.apps[_app_name(OLD)] = _app(ApplicationStatus.UNHEALTHY, running=0)
        cluster.apps[_app_name(NEW)] = _app()
        await _pass(_coordinator("gw"))
        up.set.assert_called_once_with(0, tags={"gateway": "gw", "model": "a"})

    @pytest.mark.asyncio
    async def test_nothing_while_the_routed_app_is_missing(self, cluster, up):
        cluster.configure(OLD)
        cluster.apps[_app_name(NEW)] = LOADING
        await _pass(_coordinator("gw"))
        up.set.assert_not_called()

    @pytest.mark.asyncio
    async def test_nothing_while_the_routed_app_deploys_with_no_running_replica(self, cluster, up):
        cluster.configure(NEW)
        cluster.apps[_app_name(NEW)] = LOADING
        await _pass(_coordinator("gw"))
        up.set.assert_not_called()

    @pytest.mark.asyncio
    async def test_one_while_the_routed_app_deploys_with_a_running_replica(self, cluster, up):
        cluster.configure(NEW)
        cluster.apps[_app_name(NEW)] = _app(ApplicationStatus.DEPLOYING, running=1)
        await _pass(_coordinator("gw"))
        up.set.assert_called_once_with(1, tags={"gateway": "gw", "model": "a"})

    @pytest.mark.asyncio
    async def test_nothing_for_a_gateway_with_no_models(self, cluster, up):
        cluster.configure()
        await _pass(_coordinator("gw"))
        up.set.assert_not_called()


class TestReadServe:
    @pytest.fixture
    def client(self, monkeypatch):
        client = MagicMock()
        monkeypatch.setattr(
            gateway_coordinator, "_get_global_client", create_autospec(_get_global_client, return_value=client)
        )
        return client

    def test_each_apps_status_and_running_replicas_come_from_one_call(self, client):
        client.get_serve_details.return_value = serve_details({"gw": {"r1": "RUNNING", "r2": "STOPPING"}})
        apps, running = gateway_coordinator._read_serve()
        assert apps["gw"].deployments["d"].replica_states == {"RUNNING": 1, "STOPPING": 1}
        assert running == {"gw": {"r1"}}
        client.get_serve_details.assert_called_once_with()

    def test_nothing_before_serve_has_started(self, monkeypatch):
        monkeypatch.setattr(gateway_coordinator, "_get_global_client", lambda **_: None)
        assert gateway_coordinator._read_serve() == ({}, {})

    @pytest.mark.asyncio
    async def test_a_pass_reads_serve_once(self, monkeypatch):
        reads = []
        monkeypatch.setattr(gateway_coordinator, "_read_serve", lambda: reads.append(1) or ({}, {}))
        await _pass(_coordinator("gw"))
        assert reads == [1]

    def test_serve_still_has_the_calls_it_reads(self):
        assert hasattr(ServeControllerClient, "get_serve_details")


def test_get_or_create_sets_max_restarts(monkeypatch):
    options = {}

    class _Options:
        def remote(self):
            return None

    def fake_options(**kwargs):
        options.update(kwargs)
        return _Options()

    monkeypatch.setattr(GatewayCoordinator, "options", fake_options)
    gateway_coordinator.get_or_create_gateway_coordinator()
    assert options["max_restarts"] == -1
    assert options["lifetime"] == "detached"


class TestPipelines:
    @pytest.mark.asyncio
    async def test_get_routing_carries_the_pipelines_and_a_change_bumps_the_generation(self, cluster):
        cluster.configure(NEW)
        app = "gw.voice-p0123456789"
        cluster.apps[app] = _app()
        pipelines = {"voice": {"config": VOICE, "app": app}}
        coord = _coordinator("gw")
        await _pass(coord)
        before = (await coord.get_routing("gw"))["generation"]
        cluster.versions["gw"] = {**cluster.versions["gw"], "pipelines": pipelines}
        await _pass(coord)
        routing = await coord.get_routing("gw")
        assert routing["pipelines"] == {"voice": {**pipelines["voice"], "ready": True}}
        assert routing["generation"] > before

    @pytest.mark.asyncio
    async def test_a_gateway_found_only_through_a_pipeline_app_is_computed(self, cluster):
        cluster.apps["gw.voice-p0123456789"] = _app()
        cluster.configure()
        coord = _coordinator()
        await _pass(coord)
        assert "gw" in coord._routing

    @pytest.mark.asyncio
    async def test_a_switch_waits_for_the_pipelines_replicas_too(self, cluster):
        app = "gw.voice-p0123456789"
        cluster.apps["gw"] = _app(running=1)
        cluster.running["gw"] = {"r1"}
        cluster.apps[app] = _app(running=1)
        cluster.running[app] = {"p1"}
        seq = cluster.configure(NEW)
        voice = {"config": VOICE, "app": app}
        cluster.versions["gw"] = {**cluster.versions["gw"], "pipelines": {"voice": voice}}
        coord = _coordinator("gw")
        await _pass(coord)
        await coord.wait_for_change("gw", 0, timeout=0.01, replica_id="r1", routing=seq)
        assert not await coord.wait_switched("gw", seq, 0.05)
        await coord.wait_for_change("gw", 0, timeout=0.01, replica_id="p1", routing=seq)
        assert await coord.wait_switched("gw", seq, 0.05)


class TestResponsesApp:
    APP = "gw.responses"

    @pytest.mark.asyncio
    async def test_get_routing_carries_the_responses_app_and_a_change_bumps_the_generation(self, cluster):
        cluster.configure(NEW)
        cluster.apps[self.APP] = _app()
        coord = _coordinator("gw")
        await _pass(coord)
        before = await coord.get_routing("gw")
        assert before["responses"] is None
        cluster.versions["gw"] = {**cluster.versions["gw"], "responses": {"app": self.APP}}
        await _pass(coord)
        routing = await coord.get_routing("gw")
        assert routing["responses"] == {"app": self.APP, "ready": True}
        assert routing["generation"] > before["generation"]

    @pytest.mark.asyncio
    async def test_a_switch_does_not_wait_for_its_replicas(self, cluster):
        cluster.apps["gw"] = _app(running=1)
        cluster.running["gw"] = {"r1"}
        cluster.apps[self.APP] = _app(running=1)
        cluster.running[self.APP] = {"m1"}
        seq = cluster.configure(NEW)
        cluster.versions["gw"] = {**cluster.versions["gw"], "responses": {"app": self.APP}}
        coord = _coordinator("gw")
        await _pass(coord)
        await coord.wait_for_change("gw", 0, timeout=0.01, replica_id="r1", routing=seq)
        assert await coord.wait_switched("gw", seq, 0.05)
