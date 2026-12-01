"""Serve's replicas as the deploy coordinator reads them (`read_serve_snapshot`, `SnapshotReader`), and the Ray
names it relies on."""

import asyncio
import inspect
import threading
from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest
import ray
import ray.serve.context
from ray.serve.context import _get_global_client
from ray.serve.exceptions import RayServeException

from modelship.deploy import replica_listing
from modelship.deploy.replica_listing import (
    ListedDeployment,
    ListedReplica,
    ServeSnapshot,
    SnapshotReader,
    read_serve_snapshot,
)


def _deployment(replicas=(), dead=(), target=1, config=None) -> dict:
    return {
        "status": "UPDATING",
        "target_num_replicas": target,
        "deployment_config": config or {"num_replicas": 1},
        "replicas": list(replicas),
        "recent_dead_replicas": list(dead),
    }


def _app(status="RUNNING", **deployments) -> dict:
    return {"status": status, "deployments": deployments}


@pytest.fixture
def serve(monkeypatch) -> dict:
    """Serve's details, as the private client returns them."""
    details: dict = {"applications": {}}
    client = SimpleNamespace(get_serve_details=lambda: details)
    # Autospec: a call the real signature rejects fails here too.
    monkeypatch.setattr(
        "ray.serve.context._get_global_client", create_autospec(_get_global_client, return_value=client)
    )
    return details


class TestReadServeSnapshot:
    def test_each_deployment_with_its_replicas_target_ceiling_and_status(self, serve):
        serve["applications"]["g.a-1"] = _app(
            "DEPLOYING",
            ModelDeployment=_deployment(
                replicas=[
                    {"replica_id": "r1", "state": "RUNNING", "node_id": "n1"},
                    {"replica_id": "r2", "state": "STARTING"},
                ],
                target=2,
                config={"num_replicas": 2},
            ),
        )
        assert read_serve_snapshot() == ServeSnapshot(
            [
                ListedDeployment(
                    "g.a-1",
                    "ModelDeployment",
                    "DEPLOYING",
                    "UPDATING",
                    2,
                    [ListedReplica("r1", "RUNNING", "n1"), ListedReplica("r2", "STARTING", None)],
                    [],
                )
            ]
        )

    def test_an_autoscaled_deployments_ceiling_is_its_max_replicas(self, serve):
        config = {"autoscaling_config": {"min_replicas": 0, "max_replicas": 4}}
        serve["applications"]["g.a-1"] = _app(ModelDeployment=_deployment(target=0, config=config))
        (listed,) = read_serve_snapshot().deployments
        assert listed.ceiling == 4

    def test_dead_replicas_are_listed_with_their_node(self, serve):
        dead = [{"replica_id": "r0", "state": "STOPPED", "node_id": "n2"}]
        serve["applications"]["g.a-1"] = _app(ModelDeployment=_deployment(dead=dead))
        assert read_serve_snapshot().deployments[0].dead == [ListedReplica("r0", "STOPPED", "n2")]

    def test_no_controller_raises(self, monkeypatch):
        # Ray's own lookup, with no controller registered and no client cached
        monkeypatch.setattr(ray.serve.context, "_global_client", None)
        monkeypatch.setattr(ray, "is_initialized", lambda: True)

        def no_actor(name, namespace=None):
            raise ValueError(f"Failed to look up actor with name '{name}'")

        monkeypatch.setattr(ray, "get_actor", no_actor)
        with pytest.raises(RayServeException, match="There is no Serve instance running"):
            read_serve_snapshot()

    def test_replica_states_lists_every_live_replica(self, serve):
        serve["applications"] = {
            "g.a-1": _app(
                ModelDeployment=_deployment(
                    replicas=[
                        {"replica_id": "r1", "state": "RUNNING", "node_id": "n1"},
                        {"replica_id": "r2", "state": "STARTING"},
                    ],
                    dead=[{"replica_id": "r0", "state": "STOPPED", "node_id": "n1"}],
                )
            ),
            "g": _app(ModelshipAPI=_deployment()),
        }
        assert read_serve_snapshot().replica_states() == {
            ("g.a-1", "ModelDeployment", "r1"): "RUNNING",
            ("g.a-1", "ModelDeployment", "r2"): "STARTING",
        }


class _Reads:
    """A Serve read that counts its calls, each returning a new snapshot; `gate`, when set, holds each call until set."""

    def __init__(self):
        self.calls = 0
        self.gate: threading.Event | None = None
        self.error: Exception | None = None

    def __call__(self) -> ServeSnapshot:
        self.calls += 1
        if self.gate is not None:
            self.gate.wait(2)
        if self.error is not None:
            raise self.error
        return ServeSnapshot([])


@pytest.mark.asyncio
class TestSnapshotReader:
    async def test_a_fresh_enough_snapshot_is_reused_and_an_older_one_read_again(self, monkeypatch):
        reads = _Reads()
        reader = SnapshotReader(reads)
        now = [100.0]
        monkeypatch.setattr(replica_listing.time, "monotonic", lambda: now[0])
        first = await reader.read(2.0)
        now[0] += 1.5
        assert await reader.read(2.0) is first
        assert reads.calls == 1
        now[0] += 1.0
        assert await reader.read(2.0) is not first
        assert reads.calls == 2

    async def test_max_age_zero_always_reads(self):
        reads = _Reads()
        reader = SnapshotReader(reads)
        await reader.read(0)
        await reader.read(0)
        assert reads.calls == 2

    async def test_concurrent_reads_share_one_call(self):
        reads = _Reads()
        reads.gate = threading.Event()
        reader = SnapshotReader(reads)
        waiting = asyncio.gather(*(reader.read(0) for _ in range(3)))
        await asyncio.sleep(0.05)
        reads.gate.set()
        first, second, third = await waiting
        assert first is second is third
        assert reads.calls == 1

    async def test_a_failed_read_raises_to_every_waiter_and_the_next_call_reads_again(self):
        reads = _Reads()
        reads.gate = threading.Event()
        reads.error = RuntimeError("controller restarting")
        reader = SnapshotReader(reads)
        waiting = asyncio.gather(*(reader.read(2.0) for _ in range(2)), return_exceptions=True)
        await asyncio.sleep(0.05)
        reads.gate.set()
        assert [type(e) for e in await waiting] == [RuntimeError, RuntimeError]
        reads.error = None
        await reader.read(2.0)
        assert reads.calls == 2

    async def test_reads_serve_by_default(self, monkeypatch):
        monkeypatch.setattr(replica_listing, "read_serve_snapshot", lambda: ServeSnapshot([]))
        assert await SnapshotReader().read(0) == ServeSnapshot([])


class TestServeStillListsReplicas:
    """Fails loudly if a Ray bump changes what the deploy coordinator reads of Serve's replicas."""

    def test_the_details_it_reads(self):
        from ray.serve._private.client import ServeControllerClient
        from ray.serve._private.controller import ServeController
        from ray.serve.schema import DeploymentDetails, ReplicaDetails

        assert hasattr(ServeControllerClient, "get_serve_details")
        assert hasattr(ServeController, "get_serve_instance_details")
        assert {"replica_id", "state", "node_id"} <= set(ReplicaDetails.model_fields)
        assert {"status", "deployment_config", "replicas", "recent_dead_replicas"} <= set(
            DeploymentDetails.model_fields
        )

    def test_dead_replicas_are_kept_and_listed(self):
        from ray.serve._private.deployment_state import DeploymentState, DeploymentStateManager

        assert "recent_dead_replicas=deployment_state.list_recent_dead_replicas()" in inspect.getsource(
            DeploymentStateManager.get_deployment_details
        )
        assert "self._recent_dead_replicas.append(" in inspect.getsource(
            DeploymentState._check_and_update_transitioning_replicas
        )

    def test_a_dead_replica_still_dumps_its_id_and_node(self):
        from ray.serve._private.common import ReplicaState
        from ray.serve.schema import ReplicaDetails

        replica = ReplicaDetails(
            replica_id="r", state=ReplicaState.STARTING, node_id="n", log_file_path="/x", start_time_s=1.0
        )
        dumped = replica.model_copy(update={"state": ReplicaState.STOPPED}).model_dump(exclude_unset=True)
        assert {"replica_id", "node_id", "state"} <= dumped.keys()

    def test_serve_gives_up_by_itself_only_before_a_replica_has_started(self):
        from ray.serve._private.deployment_state import DeploymentState

        assert "not self._replica_has_started" in inspect.getsource(DeploymentState._terminally_failed)

    def test_healthy_is_where_serve_resets_its_own_failed_starts(self):
        from ray.serve._private.common import DeploymentStatus
        from ray.serve._private.deployment_state import DeploymentState

        assert DeploymentStatus.HEALTHY.value == "HEALTHY"
        source = inspect.getsource(DeploymentState.check_curr_status)
        healthy = source.index("trigger=DeploymentStatusInternalTrigger.HEALTHY")
        assert "self._replica_failure_count = 0" in source[healthy : healthy + 300]

    def test_serve_calls_the_destructor_of_every_replica_it_stops_even_while_loading(self):
        # a replica's stopping report comes from its __del__ (replica_reports.report_stopping)
        from ray.serve._private.replica import Replica, UserCallableWrapper

        initialize = inspect.getsource(UserCallableWrapper.initialize_callable)
        created = initialize.index("self._callable = self._deployment_def.__new__(self._deployment_def)")
        assert created < initialize.index("self._callable.__init__")
        assert "await self.shutdown()" in inspect.getsource(Replica._perform_graceful_shutdown)
        assert "await self._user_callable_wrapper.call_destructor()" in inspect.getsource(Replica.shutdown)
        assert "self._callable.__del__" in inspect.getsource(UserCallableWrapper.call_destructor)

    def test_a_replica_is_listed_with_its_node_before_its_constructor_runs(self):
        # the node leases' GPU-first check finds a loading GPU replica's node from the listing (gpu_first.py)
        from ray.serve._private.deployment_state import ActorReplicaWrapper, DeploymentReplica

        assert "assert self._node_id is not None" in inspect.getsource(ActorReplicaWrapper.check_ready)
        assert "node_id=self._actor.node_id" in inspect.getsource(DeploymentReplica.check_started)

    def test_the_replica_states_it_tells_apart(self):
        from ray.serve._private.common import ReplicaState

        states = {"STARTING", "UPDATING", "RECOVERING", "RUNNING", "STOPPING", "PENDING_MIGRATION"}
        assert states <= {state.value for state in ReplicaState}
