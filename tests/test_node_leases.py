"""The deploy coordinator's per-node deploy lease (`NodeLeases`), driven directly with an in-memory store, a fake
Serve read and a fake classifier."""

import asyncio

import pytest

from modelship.deploy import node_leases
from modelship.deploy.gpu_first import GpuFirst
from modelship.deploy.node_leases import NodeLease, NodeLeases
from modelship.deploy.replica_listing import ListedDeployment, ListedReplica, ServeSnapshot
from modelship.state import MemoryStoreActor
from modelship.state.base import StateStoreUnavailableError

_MemoryStore = MemoryStoreActor.__ray_metadata__.modified_class

_CPU_APP = "g.kokoro-0123456789"
_GPU_APP = "g.qwen-gpu-0123456789"


class _Serve:
    """Stands in for `SnapshotReader`: each read returns the replicas listed now, or raises."""

    def __init__(self):
        # app -> [(replica, state, node_id)]
        self.replicas: dict[str, list[tuple[str, str, str | None]]] = {}
        self.error: Exception | None = None
        # the max_age of each read
        self.reads: list[float] = []

    async def read(self, max_age: float) -> ServeSnapshot:
        self.reads.append(max_age)
        if self.error is not None:
            raise self.error
        return ServeSnapshot(
            [
                ListedDeployment(
                    app, "ModelDeployment", "DEPLOYING", "UPDATING", 1, [ListedReplica(*r) for r in rs], []
                )
                for app, rs in self.replicas.items()
            ]
        )


class _Leases:
    """A `NodeLeases` with its fakes: `serve`, `gpu` (app -> GPU model?) and `initialised` replica ids."""

    def __init__(self, store=None):
        self.store = store or _MemoryStore()
        self.serve = _Serve()
        self.gpu = {_CPU_APP: False, _GPU_APP: True, "g.a-1": False}
        self.initialised: set[str] = set()

        async def classify(app):
            return self.gpu.get(app)

        self.leases = NodeLeases(self.store, self.serve, GpuFirst(self.initialised.__contains__, classify))


def _holder(replica: str = "r1", app: str = "g.a-1") -> dict:
    return {"app": app, "deployment": "ModelDeployment", "replica": replica, "label": f"a/{replica}"}


def _replica(holder: dict) -> tuple[str, str, str]:
    return holder["app"], holder["deployment"], holder["replica"]


async def _loaded(store=None) -> NodeLeases:
    return (await _with_fakes(store)).leases


async def _with_fakes(store=None) -> _Leases:
    fakes = _Leases(store)
    await fakes.leases.loaded
    return fakes


@pytest.mark.asyncio
class TestGrants:
    async def test_granted_once_the_stored_leases_are_read_back(self):
        leases = _Leases().leases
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


def _cpu(replica: str = "c1") -> dict:
    return _holder(replica, _CPU_APP) | {"label": f"kokoro/{replica}"}


def _gpu(replica: str = "g1") -> dict:
    return _holder(replica, _GPU_APP) | {"label": f"qwen-gpu/{replica}"}


@pytest.mark.asyncio
class TestGpuFirst:
    async def test_a_cpu_model_waits_while_a_gpu_model_loads_on_its_node(self):
        fakes = await _with_fakes()
        fakes.serve.replicas[_GPU_APP] = [("g1", "STARTING", "node")]
        assert await fakes.leases.acquire("node", _cpu()) == "GPU model qwen-gpu loads first"
        assert fakes.store.get("deploy-leases/node") is None
        assert fakes.serve.reads == [node_leases.POLL_SECONDS]

    async def test_granted_once_the_gpu_replica_reports_it_loaded(self):
        fakes = await _with_fakes()
        fakes.serve.replicas[_GPU_APP] = [("g1", "STARTING", "node")]
        assert await fakes.leases.acquire("node", _cpu()) is not None
        fakes.initialised.add("g1")
        assert await fakes.leases.acquire("node", _cpu()) is None

    @pytest.mark.parametrize(
        ("state", "node"),
        [
            ("RUNNING", "node"),
            ("STOPPING", "node"),
            ("PENDING_MIGRATION", "node"),
            ("STARTING", "other"),
            ("STARTING", None),
        ],
    )
    async def test_a_gpu_replica_that_isnt_loading_on_the_node_holds_nothing_back(self, state, node):
        fakes = await _with_fakes()
        fakes.serve.replicas[_GPU_APP] = [("g1", state, node)]
        assert await fakes.leases.acquire("node", _cpu()) is None

    @pytest.mark.parametrize("state", ["UPDATING", "RECOVERING"])
    async def test_every_loading_state_holds_back(self, state):
        fakes = await _with_fakes()
        fakes.serve.replicas[_GPU_APP] = [("g1", state, "node")]
        assert await fakes.leases.acquire("node", _cpu()) is not None

    async def test_a_replacement_after_a_load_death_holds_back_again(self):
        fakes = await _with_fakes()
        fakes.serve.replicas[_GPU_APP] = [("g1", "STARTING", "node")]
        assert await fakes.leases.acquire("node", _cpu()) is not None
        fakes.serve.replicas[_GPU_APP] = [("g2", "STARTING", "node")]
        assert await fakes.leases.acquire("node", _cpu()) == "GPU model qwen-gpu loads first"

    async def test_every_gpu_model_loading_is_named(self):
        fakes = await _with_fakes()
        other = "g.llama-0123456789"
        fakes.gpu[other] = True
        fakes.serve.replicas[_GPU_APP] = [("g1", "STARTING", "node")]
        fakes.serve.replicas[other] = [("g2", "STARTING", "node"), ("g3", "STARTING", "node")]
        assert await fakes.leases.acquire("node", _cpu()) == "GPU models llama, qwen-gpu load first"

    async def test_a_gpu_model_is_granted_without_reading_serve(self):
        fakes = await _with_fakes()
        fakes.serve.replicas[_GPU_APP] = [("g1", "STARTING", "node")]
        assert await fakes.leases.acquire("node", _gpu("g2")) is None
        assert fakes.serve.reads == []

    async def test_an_unclassifiable_asker_is_granted(self):
        fakes = await _with_fakes()
        del fakes.gpu[_CPU_APP]
        fakes.serve.replicas[_GPU_APP] = [("g1", "STARTING", "node")]
        assert await fakes.leases.acquire("node", _cpu()) is None

    async def test_a_held_node_answers_without_reading_serve(self):
        fakes = await _with_fakes()
        await fakes.leases.acquire("node", _gpu())
        assert await fakes.leases.acquire("node", _cpu()) == "held by qwen-gpu/g1"
        assert fakes.serve.reads == []

    async def test_granted_as_before_when_serve_cant_be_read(self, caplog):
        fakes = await _with_fakes()
        fakes.serve.error = RuntimeError("controller restarting")
        assert await fakes.leases.acquire("node", _cpu("c1")) is None
        await fakes.leases.release_holder(_CPU_APP, "c1")
        assert await fakes.leases.acquire("node", _cpu("c2")) is None
        warnings = [r for r in caplog.records if r.levelname == "WARNING" and "GPU-first" in r.getMessage()]
        assert len(warnings) == 1

    async def test_a_node_taken_during_the_read_is_held(self, monkeypatch):
        fakes = await _with_fakes()
        read = fakes.serve.read

        async def taken_meanwhile(max_age):
            await fakes.leases.acquire("node", _gpu())
            return await read(max_age)

        monkeypatch.setattr(fakes.serve, "read", taken_meanwhile)
        assert await fakes.leases.acquire("node", _cpu()) == "held by qwen-gpu/g1"
        assert fakes.store.get("deploy-leases/node") == _gpu()

    async def test_a_cpu_holder_keeps_its_lease_when_a_gpu_model_starts_loading(self):
        fakes = await _with_fakes()
        assert await fakes.leases.acquire("node", _cpu()) is None
        fakes.serve.replicas[_GPU_APP] = [("g1", "STARTING", "node")]
        assert await fakes.leases.acquire("node", _cpu()) is None
        assert await fakes.leases.acquire("node", _gpu()) == "held by kokoro/c1"

    async def test_a_restarted_deploy_coordinator_keeps_its_leases_and_the_order(self):
        store = _MemoryStore()
        await (await _loaded(store)).acquire("node", _gpu())
        restarted = await _with_fakes(store)
        restarted.serve.replicas[_GPU_APP] = [("g1", "STARTING", "node")]
        assert await restarted.leases.acquire("node", _cpu()) == "held by qwen-gpu/g1"
        await restarted.leases.release_holder(_GPU_APP, "g1")
        assert await restarted.leases.acquire("node", _cpu()) == "GPU model qwen-gpu loads first"
        restarted.serve.replicas[_GPU_APP] = [("g1", "RUNNING", "node")]
        assert await restarted.leases.acquire("node", _cpu()) is None

    async def test_concurrent_askers_get_one_grant(self):
        fakes = await _with_fakes()
        answers = await asyncio.gather(*(fakes.leases.acquire("node", _cpu(f"c{i}")) for i in range(3)))
        assert answers.count(None) == 1
