"""Serve's replicas as the deploy coordinator reads them.

One read of Serve's details: each deployment's live replicas with their nodes, the replicas Serve stopped lately
(`recent_dead_replicas`), its status and its replica ceiling. `get_serve_details` is a private Ray call;
`TestServeStillListsReplicas` fails loudly if a Ray bump changes it. The deploy coordinator reads it through one
`SnapshotReader`, for its lease check and its replica-death count (`replica_deaths.py`) every 10 s and for the
node leases' GPU-first check (`node_leases.py`) on demand.
"""

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple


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
    # a DeploymentStatus value; HEALTHY once every target replica runs and nothing else is starting or stopping
    status: str
    # max_replicas, or num_replicas
    ceiling: int
    replicas: list[ListedReplica]
    # recent_dead_replicas: stopped replicas that had been placed on a node
    dead: list[ListedReplica]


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
    return ServeSnapshot(
        [
            _listed(app, app_details["status"], deployment, details)
            for app, app_details in client.get_serve_details().get("applications", {}).items()
            for deployment, details in app_details.get("deployments", {}).items()
        ]
    )


class SnapshotReader:
    """Reads Serve's replicas for the deploy coordinator: one read in flight at a time, which concurrent callers
    share, and the last read kept for callers that accept it."""

    def __init__(self, read: Callable[[], ServeSnapshot] | None = None):
        # None: `read_serve_snapshot`, looked up at each read
        self._read = read
        # (monotonic time the read started, its snapshot)
        self._last: tuple[float, ServeSnapshot] | None = None
        self._in_flight: asyncio.Task[ServeSnapshot] | None = None

    async def read(self, max_age: float) -> ServeSnapshot:
        """A snapshot whose read started less than *max_age* seconds ago, or the read in flight, or a new read.
        Raises like `read_serve_snapshot`, to every caller sharing the read."""
        if self._last is not None and time.monotonic() - self._last[0] < max_age:
            return self._last[1]
        if self._in_flight is None:
            self._in_flight = asyncio.create_task(self._fetch())
        # A caller cancelled while waiting doesn't cancel the read the others share.
        return await asyncio.shield(self._in_flight)

    async def _fetch(self) -> ServeSnapshot:
        started = time.monotonic()
        try:
            snapshot = await asyncio.to_thread(self._read or read_serve_snapshot)
        finally:
            self._in_flight = None
        self._last = (started, snapshot)
        return snapshot


def replica_ceiling(scaling: dict) -> int:
    """The most replicas *scaling* (a deployment's replica-count fields, as `set_scaling` gives them) allows."""
    return scaling.get("max_replicas", scaling.get("num_replicas")) or 0


def _listed(app: str, app_status: str, deployment: str, details: dict) -> ListedDeployment:
    from modelship.deploy.strategy import set_scaling

    return ListedDeployment(
        app,
        deployment,
        app_status,
        details["status"],
        replica_ceiling(set_scaling(details)),
        [_replica(replica) for replica in details.get("replicas", [])],
        [_replica(replica) for replica in details.get("recent_dead_replicas", [])],
    )


def _replica(replica: dict) -> ListedReplica:
    return ListedReplica(replica["replica_id"], replica["state"], replica.get("node_id"))
