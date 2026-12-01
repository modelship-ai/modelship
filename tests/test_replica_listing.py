"""Serve's replicas as the deploy coordinator reads them (`read_serve_snapshot`), and the Ray names it relies on."""

import inspect
from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest
import ray
import ray.serve.context
from ray.serve.context import _get_global_client
from ray.serve.exceptions import RayServeException

from modelship.deploy import replica_listing
from modelship.deploy.replica_listing import ListedDeployment, ListedReplica, ServeSnapshot, read_serve_snapshot


def _deployment(replicas=(), dead=(), target=1, config=None) -> dict:
    return {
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


@pytest.fixture
def nodes(monkeypatch) -> SimpleNamespace:
    state = SimpleNamespace(calls=0, alive=["n1"], dead=["n2"], draining={"n3": 0}, error=None)

    def list_nodes():
        state.calls += 1
        if state.error:
            raise state.error
        return [{"NodeID": n, "Alive": True} for n in state.alive] + [{"NodeID": n, "Alive": False} for n in state.dead]

    monkeypatch.setattr(replica_listing.ray, "nodes", list_nodes)
    monkeypatch.setattr(ray._private.state.state, "get_draining_nodes", lambda: state.draining)
    return state


class TestReadServeSnapshot:
    def test_each_deployment_with_its_replicas_target_ceiling_and_status(self, serve, nodes):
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
                    2,
                    2,
                    [ListedReplica("r1", "RUNNING", "n1"), ListedReplica("r2", "STARTING", None)],
                    [],
                )
            ]
        )
        assert nodes.calls == 0

    def test_an_autoscaled_deployments_ceiling_is_its_max_replicas(self, serve, nodes):
        config = {"autoscaling_config": {"min_replicas": 0, "max_replicas": 4}}
        serve["applications"]["g.a-1"] = _app(ModelDeployment=_deployment(target=0, config=config))
        (listed,) = read_serve_snapshot().deployments
        assert (listed.target, listed.ceiling) == (0, 4)

    def test_dead_replicas_bring_the_nodes(self, serve, nodes):
        dead = [{"replica_id": "r0", "state": "STOPPED", "node_id": "n2"}]
        serve["applications"]["g.a-1"] = _app(ModelDeployment=_deployment(dead=dead))
        snapshot = read_serve_snapshot()
        assert snapshot.deployments[0].dead == [ListedReplica("r0", "STOPPED", "n2")]
        assert (snapshot.alive_nodes, snapshot.draining_nodes) == (frozenset({"n1"}), frozenset({"n3"}))
        assert snapshot.nodes_error is None

    def test_unreadable_nodes_are_marked_unknown(self, serve, nodes):
        nodes.error = RuntimeError("gcs down")
        dead = [{"replica_id": "r0", "state": "STOPPED", "node_id": "n2"}]
        serve["applications"]["g.a-1"] = _app(ModelDeployment=_deployment(dead=dead))
        assert read_serve_snapshot().nodes_error == "RuntimeError: gcs down"

    def test_no_controller_raises(self, monkeypatch):
        # Ray's own lookup, with no controller registered and no client cached
        monkeypatch.setattr(ray.serve.context, "_global_client", None)
        monkeypatch.setattr(ray, "is_initialized", lambda: True)

        def no_actor(name, namespace=None):
            raise ValueError(f"Failed to look up actor with name '{name}'")

        monkeypatch.setattr(ray, "get_actor", no_actor)
        with pytest.raises(RayServeException, match="There is no Serve instance running"):
            read_serve_snapshot()

    def test_replica_states_lists_every_live_replica(self, serve, nodes):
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
        assert {"status", "target_num_replicas", "deployment_config", "replicas", "recent_dead_replicas"} <= set(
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

    def test_the_replica_states_it_tells_apart(self):
        from ray.serve._private.common import ReplicaState

        states = {"STARTING", "UPDATING", "RECOVERING", "RUNNING", "STOPPING", "PENDING_MIGRATION"}
        assert states <= {state.value for state in ReplicaState}

    def test_draining_nodes_can_be_read(self):
        assert "get_draining_nodes" in dir(ray._private.state.GlobalState)
        assert "accessor.get_draining_nodes()" in inspect.getsource(ray._private.state.GlobalState.get_draining_nodes)
