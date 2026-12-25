"""Serve's replicas as the deploy coordinator reads them.

One read of Serve per deploy coordinator check: each deployment's live replicas, its status, its replica ceiling and
how many of its replicas failed to start. Serve keeps that last count for itself, so it is read inside Serve's
controller. It and `get_serve_details` are private to Ray; `TestServeStillListsReplicas` and
`TestServeStillCountsFailedStarts` fail loudly if a Ray bump changes them. Used by the deploy coordinator's lease
check and its replica-death count (`replica_deaths.py`).
"""

from dataclasses import dataclass
from typing import NamedTuple


class ListedReplica(NamedTuple):
    # Serve's replica id (ReplicaID.unique_id)
    replica: str
    # a ReplicaState value
    state: str


class ListedDeployment(NamedTuple):
    app: str
    deployment: str
    app_status: str
    # a DeploymentStatus value; HEALTHY once every target replica runs and nothing else is starting or stopping
    status: str
    # max_replicas, or num_replicas
    ceiling: int
    replicas: list[ListedReplica]
    # replicas that failed to start since the deployment was last HEALTHY or submitted, and the last one's error
    failed_starts: int
    last_failure: str | None


@dataclass(frozen=True)
class ServeSnapshot:
    deployments: list[ListedDeployment]

    def replica_states(self) -> dict[tuple[str, str, str], str]:
        """(app, deployment, replica id) -> state, for every live replica Serve lists."""
        return {
            (listed.app, listed.deployment, replica.replica): replica.state
            for listed in self.deployments
            for replica in listed.replicas
        }


def read_serve_snapshot() -> ServeSnapshot:
    """Serve's deployments and replicas. Raises when Serve can't be read, so the caller keeps what it knows rather
    than reading an empty cluster."""
    from ray.serve.context import _get_global_client

    client = _get_global_client()
    assert client is not None
    failed_starts = _read_failed_starts(client._controller)
    return ServeSnapshot(
        [
            _listed(app, app_details["status"], deployment, details, *failed_starts.get((app, deployment), (0, None)))
            for app, app_details in client.get_serve_details().get("applications", {}).items()
            for deployment, details in app_details.get("deployments", {}).items()
        ]
    )


def _read_failed_starts(controller) -> dict[tuple[str, str], tuple[int, str | None]]:
    """(app, deployment) -> Serve's count of failed starts and the last one's error."""
    import ray

    # Nested, so Ray sends it by value and the controller imports nothing of modelship's.
    def read(serve_controller):
        return {
            (deployment.app_name, deployment.name): (state._replica_failure_count, state._replica_failure_message)
            for deployment, state in serve_controller.deployment_state_manager._deployment_states.items()
        }

    return ray.get(controller.__ray_call__.remote(read))


def replica_ceiling(scaling: dict) -> int:
    """The most replicas *scaling* (a deployment's replica-count fields, as `set_scaling` gives them) allows."""
    return scaling.get("max_replicas", scaling.get("num_replicas")) or 0


def _listed(
    app: str, app_status: str, deployment: str, details: dict, failed_starts: int, last_failure: str | None
) -> ListedDeployment:
    from modelship.deploy.strategy import set_scaling

    return ListedDeployment(
        app,
        deployment,
        app_status,
        details["status"],
        replica_ceiling(set_scaling(details)),
        [ListedReplica(replica["replica_id"], replica["state"]) for replica in details.get("replicas", [])],
        failed_starts,
        last_failure,
    )
