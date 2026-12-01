"""Serve's replicas as the deploy coordinator reads them.

One read of Serve's details per deploy coordinator check: each deployment's live replicas, the replicas Serve
stopped lately (`recent_dead_replicas`), its target and its replica ceiling, plus which nodes are alive or
draining when some deployment lists a dead replica. `get_serve_details` and `get_draining_nodes` are private
Ray calls; `TestServeStillListsReplicas` fails loudly if a Ray bump changes them. Used by the deploy
coordinator's lease check and its replica-death count (`replica_deaths.py`).
"""

from dataclasses import dataclass
from typing import NamedTuple

import ray


class ListedReplica(NamedTuple):
    # Serve's replica id (ReplicaID.unique_id)
    replica: str
    # a ReplicaState value
    state: str
    # None until Serve has placed the replica's actor
    node_id: str | None


class ListedDeployment(NamedTuple):
    app: str
    deployment: str
    app_status: str
    # target_num_replicas
    target: int
    # max_replicas, or num_replicas
    ceiling: int
    replicas: list[ListedReplica]
    # recent_dead_replicas: stopped replicas that had been placed on a node
    dead: list[ListedReplica]


@dataclass(frozen=True)
class ServeSnapshot:
    deployments: list[ListedDeployment]
    # empty when no deployment lists a dead replica
    alive_nodes: frozenset[str] = frozenset()
    draining_nodes: frozenset[str] = frozenset()
    # why the nodes could not be read; None when they were, or weren't needed
    nodes_error: str | None = None

    def replica_states(self) -> dict[tuple[str, str, str], str]:
        """(app, deployment, replica id) -> state, for every live replica Serve lists."""
        return {
            (listed.app, listed.deployment, replica.replica): replica.state
            for listed in self.deployments
            for replica in listed.replicas
        }


def read_serve_snapshot() -> ServeSnapshot:
    """Serve's deployments and replicas, and the nodes' liveness when some deployment lists a dead replica;
    an empty snapshot while no Serve controller runs."""
    from ray.serve.context import _get_global_client

    client = _get_global_client(raise_if_no_controller_running=False)
    if client is None:
        return ServeSnapshot([])
    deployments = [
        _listed(app, app_details["status"], deployment, details)
        for app, app_details in client.get_serve_details().get("applications", {}).items()
        for deployment, details in app_details.get("deployments", {}).items()
    ]
    if not any(listed.dead for listed in deployments):
        return ServeSnapshot(deployments)
    from ray._private.state import state as gcs_state

    try:
        alive = frozenset(node["NodeID"] for node in ray.nodes() if node["Alive"])
        draining = frozenset(gcs_state.get_draining_nodes())
    except Exception as e:
        return ServeSnapshot(deployments, nodes_error=f"{type(e).__name__}: {e}")
    return ServeSnapshot(deployments, alive, draining)


def replica_ceiling(scaling: dict) -> int:
    """The most replicas *scaling* (a deployment's replica-count fields, as `set_scaling` gives them) allows."""
    return scaling.get("max_replicas", scaling.get("num_replicas")) or 0


def _listed(app: str, app_status: str, deployment: str, details: dict) -> ListedDeployment:
    from modelship.deploy.strategy import set_scaling

    return ListedDeployment(
        app,
        deployment,
        app_status,
        details.get("target_num_replicas", 0),
        replica_ceiling(set_scaling(details)),
        [_replica(replica) for replica in details.get("replicas", [])],
        [_replica(replica) for replica in details.get("recent_dead_replicas", [])],
    )


def _replica(replica: dict) -> ListedReplica:
    return ListedReplica(replica["replica_id"], replica["state"], replica.get("node_id"))
