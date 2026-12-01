"""The deploy coordinator's side of the per-node deploy lease.

A replica asks for its node's lease before it loads its model (`deploy_leases.py` is the replica's side), so
replicas sharing a node load one at a time. The lease is freed once its replica reports it finished loading, Serve
lists it RUNNING, or Serve doesn't list it on `_UNLISTED_CHECKS` checks in a row. Leases live in the state store
and are read back by a restarted deploy coordinator.
"""

import asyncio
from typing import NamedTuple

from modelship.logging import get_logger
from modelship.state.base import StateStore

logger = get_logger("node_leases")

POLL_SECONDS = 2.0
# checks in a row that don't list a lease's replica before it is freed
_UNLISTED_CHECKS = 2
_LEASE_NAMESPACE = "deploy-leases"


class NodeLease(NamedTuple):
    # the holder's Serve replica
    app: str
    deployment: str
    replica: str
    label: str


def _lease_key(node_id: str) -> str:
    return f"{_LEASE_NAMESPACE}/{node_id}"


class NodeLeases:
    """Grants and frees each node's deploy lease; owned by the deploy coordinator, which feeds it Serve's replica
    states and the replicas' reports that they finished loading."""

    def __init__(self, store: StateStore):
        self._store = store
        self._leases: dict[str, NodeLease] = {}
        # node -> checks in a row that didn't list its lease's replica
        self._unlisted: dict[str, int] = {}
        self.loaded = asyncio.create_task(self._load())

    async def acquire(self, key: str, holder: dict) -> str | None:
        """Grants node *key*'s deploy lease to *holder* (app, deployment, replica, label) and stores it.
        None when granted, else what holds the node up."""
        if not self.loaded.done():
            return "deploy lease service starting"
        lease = NodeLease(**holder)
        held = self._leases.get(key)
        if held is not None:
            return None if held == lease else f"held by {held.label}"
        self._leases[key] = lease
        self._unlisted.pop(key, None)
        try:
            await self._store.set_async(_lease_key(key), lease._asdict())
        except Exception as e:
            logger.warning("Could not store the deploy lease on node %s: %s", key, e)
            if self._leases.get(key) == lease:
                del self._leases[key]
            return "deploy lease store unavailable"
        return None

    async def check(self, states: dict[tuple[str, str, str], str]) -> None:
        """Frees each lease whose replica *states* lists RUNNING, or hasn't listed on `_UNLISTED_CHECKS` checks."""
        for key, lease in list(self._leases.items()):
            state = states.get((lease.app, lease.deployment, lease.replica))
            if state is None:
                self._unlisted[key] = self._unlisted.get(key, 0) + 1
                if self._unlisted[key] < _UNLISTED_CHECKS:
                    continue
                logger.info("Freeing the deploy lease on node %s: %s is gone", key, lease.label)
            elif state != "RUNNING":
                self._unlisted.pop(key, None)
                continue
            await self.release(key, lease)

    async def release_holder(self, app: str, replica: str) -> None:
        """Frees the lease *replica* of *app* holds, if any: it finished loading."""
        for key, lease in list(self._leases.items()):
            if lease.app == app and lease.replica == replica:
                await self.release(key, lease)

    async def release(self, key: str, lease: NodeLease) -> None:
        # the store key goes first, so a grant during the delete is refused rather than deleted
        try:
            await self._store.delete_async(_lease_key(key))
        except Exception as e:
            logger.warning("Could not delete the deploy lease on node %s from the store: %s", key, e)
        if self._leases.get(key) == lease:
            del self._leases[key]
        self._unlisted.pop(key, None)

    async def _load(self) -> None:
        """Reads back the stored deploy leases, retrying until the store answers."""
        while True:
            try:
                keys = await self._store.list_async(_LEASE_NAMESPACE)
                for key in keys:
                    value = await self._store.get_async(key)
                    if not isinstance(value, dict):
                        continue
                    try:
                        self._leases[key.removeprefix(f"{_LEASE_NAMESPACE}/")] = NodeLease(**value)
                    except TypeError:
                        logger.warning("Ignoring an unreadable deploy lease at %s: %r", key, value)
                return
            except Exception as e:
                logger.warning("Could not read the deploy leases, retrying: %s", e)
                await asyncio.sleep(POLL_SECONDS)
