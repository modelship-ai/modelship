"""Serve's replicas as the deploy coordinator reads them (`read_serve_snapshot`), and the Ray names it relies on."""

import inspect
from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest
import ray
import ray.serve.context
from ray.serve.context import _get_global_client
from ray.serve.exceptions import RayServeException

from modelship.deploy.replica_listing import ListedDeployment, ListedReplica, ServeSnapshot, read_serve_snapshot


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

    def test_the_replica_states_it_tells_apart(self):
        from ray.serve._private.common import ReplicaState

        states = {"STARTING", "UPDATING", "RECOVERING", "RUNNING", "STOPPING", "PENDING_MIGRATION"}
        assert states <= {state.value for state in ReplicaState}
