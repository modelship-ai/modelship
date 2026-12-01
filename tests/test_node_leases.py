"""The deploy coordinator's per-node deploy lease (`NodeLeases`), driven directly with an in-memory store."""

import pytest

from modelship.deploy.node_leases import NodeLease, NodeLeases
from modelship.state import MemoryStoreActor
from modelship.state.base import StateStoreUnavailableError

_MemoryStore = MemoryStoreActor.__ray_metadata__.modified_class


def _holder(replica: str = "r1", app: str = "g.a-1") -> dict:
    return {"app": app, "deployment": "ModelDeployment", "replica": replica, "label": f"a/{replica}"}


def _replica(holder: dict) -> tuple[str, str, str]:
    return holder["app"], holder["deployment"], holder["replica"]


async def _loaded(store=None) -> NodeLeases:
    leases = NodeLeases(store or _MemoryStore())
    await leases.loaded
    return leases


@pytest.mark.asyncio
class TestGrants:
    async def test_granted_once_the_stored_leases_are_read_back(self):
        leases = NodeLeases(_MemoryStore())
        assert await leases.acquire("node", _holder()) == "deploy lease service starting"
        await leases.loaded
        assert await leases.acquire("node", _holder()) is None

    async def test_one_holder_per_node(self):
        leases = await _loaded()
        assert await leases.acquire("node", _holder("r1")) is None
        assert await leases.acquire("node", _holder("r2")) == "held by a/r1"
        assert await leases.acquire("other-node", _holder("r2")) is None

    async def test_the_holders_retry_is_granted(self):
        leases = await _loaded()
        await leases.acquire("node", _holder())
        assert await leases.acquire("node", _holder()) is None

    async def test_a_grant_is_stored(self):
        store = _MemoryStore()
        leases = await _loaded(store)
        await leases.acquire("node", _holder())
        assert store.get("deploy-leases/node") == _holder()

    async def test_a_failed_store_write_refuses_and_leaves_the_node_free(self, monkeypatch):
        store = _MemoryStore()
        leases = await _loaded(store)

        async def unavailable(*args, **kwargs):
            raise StateStoreUnavailableError("down")

        monkeypatch.setattr(store, "set_async", unavailable)
        assert await leases.acquire("node", _holder("r1")) == "deploy lease store unavailable"
        monkeypatch.undo()
        assert await leases.acquire("node", _holder("r2")) is None

    async def test_leases_read_back_after_a_restart_hold(self):
        store = _MemoryStore()
        first = await _loaded(store)
        await first.acquire("node", _holder("r1"))
        restarted = await _loaded(store)
        assert await restarted.acquire("node", _holder("r2")) == "held by a/r1"


@pytest.mark.asyncio
class TestReleaseHolder:
    async def test_a_replica_that_finished_loading_frees_its_nodes_lease(self):
        store = _MemoryStore()
        leases = await _loaded(store)
        await leases.acquire("node", _holder("r1"))
        await leases.release_holder("g.a-1", "r1")
        assert store.get("deploy-leases/node") is None
        assert await leases.acquire("node", _holder("r2")) is None

    async def test_another_replica_finishing_frees_nothing(self):
        leases = await _loaded()
        await leases.acquire("node", _holder("r1"))
        await leases.release_holder("g.a-1", "r2")
        assert await leases.acquire("node", _holder("r3")) == "held by a/r1"


@pytest.mark.asyncio
class TestChecks:
    async def test_a_running_replica_frees_its_lease(self):
        store = _MemoryStore()
        leases = await _loaded(store)
        await leases.acquire("node", _holder("r1"))
        await leases.check({_replica(_holder("r1")): "RUNNING"})
        assert store.get("deploy-leases/node") is None
        assert await leases.acquire("node", _holder("r2")) is None

    @pytest.mark.parametrize("state", ["STARTING", "RECOVERING", "STOPPING"])
    async def test_a_replica_still_loading_keeps_its_lease(self, state):
        leases = await _loaded()
        await leases.acquire("node", _holder("r1"))
        await leases.check({_replica(_holder("r1")): state})
        await leases.check({_replica(_holder("r1")): state})
        assert await leases.acquire("node", _holder("r2")) == "held by a/r1"

    async def test_an_unlisted_replica_is_freed_on_the_second_check(self):
        leases = await _loaded()
        await leases.acquire("node", _holder("r1"))
        await leases.check({})
        assert await leases.acquire("node", _holder("r2")) == "held by a/r1"
        await leases.check({})
        assert await leases.acquire("node", _holder("r2")) is None

    async def test_a_replica_listed_again_between_checks_is_kept(self):
        leases = await _loaded()
        await leases.acquire("node", _holder("r1"))
        await leases.check({})
        await leases.check({_replica(_holder("r1")): "STARTING"})
        await leases.check({})
        assert await leases.acquire("node", _holder("r2")) == "held by a/r1"

    async def test_a_lease_read_back_after_a_restart_is_freed_by_a_check(self):
        store = _MemoryStore()
        await (await _loaded(store)).acquire("node", _holder("r1"))
        restarted = await _loaded(store)
        await restarted.check({_replica(_holder("r1")): "RUNNING"})
        assert await restarted.acquire("node", _holder("r2")) is None

    async def test_release_only_frees_the_lease_it_names(self):
        leases = await _loaded()
        await leases.acquire("node", _holder("r1"))
        await leases.release("node", NodeLease(**_holder("r0")))
        assert await leases.acquire("node", _holder("r2")) == "held by a/r1"
