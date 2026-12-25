"""Serve's replicas as the deploy coordinator reads them (`read_serve_snapshot`), and the Ray names it relies on."""

import inspect
from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest
import ray
import ray.serve.context
from ray.serve._private.common import DeploymentID
from ray.serve.context import _get_global_client
from ray.serve.exceptions import RayServeException

from modelship.deploy.replica_listing import ListedDeployment, ListedReplica, ServeSnapshot, read_serve_snapshot


def _deployment(replicas=(), target=1, config=None) -> dict:
    return {
        "status": "UPDATING",
        "target_num_replicas": target,
        "deployment_config": config or {"num_replicas": 1},
        "replicas": list(replicas),
    }


def _app(status="RUNNING", **deployments) -> dict:
    return {"status": status, "deployments": deployments}


@pytest.fixture
def failed_starts(monkeypatch) -> dict:
    """(app, deployment) -> the failed starts Serve's controller holds and the last one's error."""
    monkeypatch.setattr(ray, "get", lambda ref: ref)
    return {}


class _Controller:
    """Serve's controller handle: runs what it is sent on a stand-in controller holding *failed_starts*."""

    def __init__(self, failed_starts: dict):
        self._failed_starts = failed_starts
        self.__ray_call__ = SimpleNamespace(remote=self._run)

    def _run(self, fn):
        states = {
            DeploymentID(name=deployment, app_name=app): SimpleNamespace(
                _replica_failure_count=count, _replica_failure_message=message
            )
            for (app, deployment), (count, message) in self._failed_starts.items()
        }
        return fn(SimpleNamespace(deployment_state_manager=SimpleNamespace(_deployment_states=states)))


@pytest.fixture
def serve(monkeypatch, failed_starts) -> dict:
    """Serve's details, as the private client returns them."""
    details: dict = {"applications": {}}
    client = SimpleNamespace(get_serve_details=lambda: details, _controller=_Controller(failed_starts))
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
                    [ListedReplica("r1", "RUNNING"), ListedReplica("r2", "STARTING")],
                    0,
                    None,
                )
            ]
        )

    def test_an_autoscaled_deployments_ceiling_is_its_max_replicas(self, serve):
        config = {"autoscaling_config": {"min_replicas": 0, "max_replicas": 4}}
        serve["applications"]["g.a-1"] = _app(ModelDeployment=_deployment(target=0, config=config))
        (listed,) = read_serve_snapshot().deployments
        assert listed.ceiling == 4

    def test_each_deployments_failed_starts_come_from_the_controller(self, serve, failed_starts):
        for app in ("g.a-1", "g.b-1"):
            serve["applications"][app] = _app(ModelDeployment=_deployment())
        failed_starts["g.b-1", "ModelDeployment"] = (4, "ActorDiedError()")
        assert [(d.app, d.failed_starts, d.last_failure) for d in read_serve_snapshot().deployments] == [
            ("g.a-1", 0, None),
            ("g.b-1", 4, "ActorDiedError()"),
        ]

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
        assert {"replica_id", "state"} <= set(ReplicaDetails.model_fields)
        assert {"status", "deployment_config", "replicas"} <= set(DeploymentDetails.model_fields)

    def test_the_replica_states_it_tells_apart(self):
        from ray.serve._private.common import ReplicaState

        states = {"STARTING", "UPDATING", "RECOVERING", "RUNNING", "STOPPING", "PENDING_MIGRATION"}
        assert states <= {state.value for state in ReplicaState}


class TestServeStillCountsFailedStarts:
    """Fails loudly if a Ray bump changes the count of failed starts the deploy coordinator reads in Serve's
    controller, or what Serve counts."""

    def test_the_names_it_reads(self):
        from ray.actor import ActorHandle
        from ray.serve._private.client import ServeControllerClient
        from ray.serve._private.controller import ServeController
        from ray.serve._private.deployment_state import DeploymentState, DeploymentStateManager

        assert "def __ray_call__(" in inspect.getsource(inspect.getmodule(ActorHandle))
        assert "self._controller" in inspect.getsource(ServeControllerClient.__init__)
        assert "self.deployment_state_manager = " in inspect.getsource(inspect.unwrap(ServeController.__init__))
        assert "self._deployment_states: " in inspect.getsource(DeploymentStateManager.__init__)
        source = inspect.getsource(DeploymentState.__init__)
        assert "self._replica_failure_count: int = 0" in source
        assert "self._replica_failure_message: Optional[str] = None" in source

    def test_a_failed_start_counts_whether_or_not_a_replica_has_run(self):
        from ray.serve._private.deployment_state import DeploymentState

        assert "self.record_replica_startup_failure(" in inspect.getsource(DeploymentState._check_startup_replicas)
        source = inspect.getsource(DeploymentState.record_replica_startup_failure)
        assert source.index("self._record_replica_failure(") < source.index("self._replica_has_started")
        assert "self._replica_failure_count += 1" in inspect.getsource(DeploymentState._record_replica_failure)

    def test_a_replica_serve_stops_is_not_a_failed_start(self):
        from ray.serve._private.deployment_state import DeploymentState

        for stop in (DeploymentState._stop_replica, DeploymentState.stop_replicas):
            assert "failure" not in inspect.getsource(stop)

    def test_serve_gives_up_by_itself_only_before_a_replica_has_started(self):
        from ray.serve._private.deployment_state import DeploymentState

        assert "not self._replica_has_started" in inspect.getsource(DeploymentState._terminally_failed)

    def test_healthy_is_where_serve_restarts_the_count(self):
        from ray.serve._private.common import DeploymentStatus
        from ray.serve._private.deployment_state import DeploymentState

        assert DeploymentStatus.HEALTHY.value == "HEALTHY"
        source = inspect.getsource(DeploymentState.check_curr_status)
        healthy = source.index("trigger=DeploymentStatusInternalTrigger.HEALTHY")
        assert "self._replica_failure_count = 0" in source[healthy : healthy + 300]
