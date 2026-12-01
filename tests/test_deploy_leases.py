"""The deploy-lease holder's side: waiting for the node's lease."""

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from ray.exceptions import ActorUnavailableError

from modelship.deploy import deploy_coordinator, deploy_leases, replica_listing, strategy
from modelship.deploy.deploy_leases import DeployLeaseError, wait_for_deploy_lease
from modelship.deploy.node_leases import NodeLease
from modelship.deploy.replica_listing import ListedDeployment, ListedReplica, ServeSnapshot
from modelship.deploy.strategy import LiveApp
from modelship.infer.infer_config import ModelshipModelConfig
from modelship.state import MemoryStoreActor
from modelship.utils.config_schema import FINGERPRINT_LEN

_Coord = deploy_coordinator.DeployCoordinator.__ray_metadata__.modified_class
_MemoryStore = MemoryStoreActor.__ray_metadata__.modified_class

_HOLDER = {"app": "g.qwen-1", "deployment": "ModelDeployment", "replica": "r1", "label": "qwen/r1"}


@pytest.fixture(autouse=True)
def no_logging_setup(monkeypatch):
    # the actor configures logging for its whole process, here pytest's
    monkeypatch.setattr(deploy_coordinator, "configure_logging", lambda: None)
    # Serve holds no app, so the node leases can't tell a model's class (gpu_first.is_gpu_model)
    monkeypatch.setattr(strategy, "live_app", lambda app: None)
    monkeypatch.setattr(deploy_coordinator, "get_state_store", _MemoryStore)


async def _leases():
    leases = _Coord()
    leases._watcher.cancel()
    await leases._leases.loaded
    return leases


class _FakeHandle:
    """Stands in for the actor handle: `.remote()` calls resolve as awaited futures."""

    def __init__(self, leases):
        self._leases = leases
        self.calls = []

    def __getattr__(self, name):
        method = getattr(self._leases, name)
        remote = MagicMock()
        remote.remote = lambda *args: asyncio.ensure_future(self._record(name, method, args))
        return remote

    async def _record(self, name, method, args):
        self.calls.append((name, args))
        return await method(*args)


@pytest.mark.asyncio
class TestWaitForDeployLease:
    @pytest.fixture(autouse=True)
    def _no_ray(self, monkeypatch):
        ctx = MagicMock()
        ctx.get_node_id.return_value = "node-a"
        monkeypatch.setattr(deploy_leases.ray, "get_runtime_context", lambda: ctx)
        replica = SimpleNamespace(
            app_name="g.qwen-1", deployment="ModelDeployment", replica_id=SimpleNamespace(unique_id="r1")
        )
        monkeypatch.setattr(deploy_leases.serve, "get_replica_context", lambda: replica)
        monkeypatch.setattr(deploy_leases, "POLL_SECONDS", 0.01)

    async def test_asks_for_the_nodes_lease_as_its_replica(self, monkeypatch):
        leases = await _leases()
        handle = _FakeHandle(leases)
        monkeypatch.setattr(deploy_leases, "find_coordinator", lambda: handle)
        await wait_for_deploy_lease("qwen")
        assert handle.calls == [("acquire", ("node-a", _HOLDER))]
        assert await leases.acquire("node-a", _HOLDER | {"replica": "r2"}) == "held by qwen/r1"

    async def test_waits_while_the_node_is_held(self, monkeypatch):
        leases = await _leases()
        monkeypatch.setattr(deploy_leases, "find_coordinator", lambda: _FakeHandle(leases))
        incumbent = _HOLDER | {"replica": "r0", "label": "other/r0"}
        await leases.acquire("node-a", incumbent)
        waiting = asyncio.ensure_future(wait_for_deploy_lease("qwen"))
        await asyncio.sleep(0.05)
        assert not waiting.done()
        await leases._leases.release("node-a", NodeLease(**incumbent))
        await asyncio.wait_for(waiting, 1)

    async def test_an_unreachable_deploy_coordinator_is_retried_then_raises(self, monkeypatch):
        lookups = []

        def unreachable():
            handle = MagicMock()
            handle.acquire.remote.side_effect = ActorUnavailableError("gone", None)
            lookups.append(handle)
            return handle

        monkeypatch.setattr(deploy_leases, "find_coordinator", unreachable)
        with pytest.raises(DeployLeaseError, match="unreachable"):
            await wait_for_deploy_lease("qwen")
        assert len(lookups) == deploy_leases._MAX_LOOKUPS

    async def test_a_missing_deploy_coordinator_is_looked_up_again_then_raises(self, monkeypatch):
        lookups = []
        monkeypatch.setattr(deploy_leases, "find_coordinator", lambda: lookups.append(None))
        with pytest.raises(DeployLeaseError, match="no deploy coordinator on this cluster"):
            await wait_for_deploy_lease("qwen")
        assert len(lookups) == deploy_leases._MAX_LOOKUPS

    async def test_a_deploy_coordinator_found_on_a_later_lookup_grants(self, monkeypatch):
        leases = await _leases()
        found = iter([None, _FakeHandle(leases)])
        monkeypatch.setattr(deploy_leases, "find_coordinator", lambda: next(found))
        await wait_for_deploy_lease("qwen")
        assert await leases.acquire("node-a", _HOLDER | {"replica": "r2"}) == "held by qwen/r1"

    async def test_a_cpu_model_waits_for_a_gpu_model_loading_on_its_node(self, monkeypatch, caplog):
        gpu_app = f"g.qwen-gpu-{'0' * FINGERPRINT_LEN}"
        configs = {
            "g.qwen-1": ModelshipModelConfig.model_validate(
                {"name": "qwen", "model": "org/qwen", "usecase": "generate", "loader": "llama_server", "num_gpus": 0}
            ),
            gpu_app: ModelshipModelConfig.model_validate(
                {"name": "qwen-gpu", "model": "org/q", "usecase": "generate", "loader": "llama_server", "num_gpus": 1}
            ),
        }
        monkeypatch.setattr(strategy, "live_app", lambda app: LiveApp(configs[app], {}, "v1"))
        gpu_replica = ListedReplica("g1", "STARTING", "node-a")
        listed = ListedDeployment(gpu_app, "ModelDeployment", "DEPLOYING", "UPDATING", 1, [gpu_replica], [])
        monkeypatch.setattr(replica_listing, "read_serve_snapshot", lambda: ServeSnapshot([listed]))
        leases = await _leases()
        monkeypatch.setattr(deploy_leases, "find_coordinator", lambda: _FakeHandle(leases))
        caplog.set_level("INFO", logger="modelship.deploy_leases")
        waiting = asyncio.ensure_future(wait_for_deploy_lease("qwen"))
        await asyncio.sleep(0.1)
        assert not waiting.done()
        assert "qwen: waiting to load on this node (GPU model qwen-gpu loads first)" in caplog.messages
        await leases.replica_initialised(gpu_app, "g1")
        await asyncio.wait_for(waiting, 1)
