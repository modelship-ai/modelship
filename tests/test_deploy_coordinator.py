"""The deploy coordinator, driven directly: node leases, replica-death counts and stops, and the per-gateway
deploy queue with fake workers. Placement options live in test_actor_placement.py."""

import asyncio
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest
from ray.exceptions import RayActorError
from ray.serve.schema import ApplicationStatus, LoggingConfig

from modelship.deploy import deploy_coordinator, strategy
from modelship.deploy import worker as worker_module
from modelship.deploy.ledger import DeployRequest, Served, Version, commit_version, read_versions
from modelship.deploy.replica_deaths import DEATHS_PER_REPLICA
from modelship.deploy.replica_listing import ListedDeployment, ListedReplica, ServeSnapshot
from modelship.deploy.strategy import ServeApp
from modelship.infer.infer_config import ModelshipModelConfig
from modelship.state import MemoryStoreActor
from modelship.state.base import StateStoreUnavailableError
from modelship.utils.config_schema import McpConfig, parse_pipeline

# The plain class behind @ray.remote; its methods are ordinary coroutines.
_Coord = deploy_coordinator.DeployCoordinator.__ray_metadata__.modified_class
_MemoryStore = MemoryStoreActor.__ray_metadata__.modified_class


@pytest.fixture(autouse=True)
def no_logging_setup(monkeypatch):
    # the actor configures logging for its whole process, here pytest's
    monkeypatch.setattr(deploy_coordinator, "configure_logging", lambda: None)


@pytest.fixture
def metrics(monkeypatch) -> SimpleNamespace:
    mocks = SimpleNamespace(
        requests=MagicMock(), changed=MagicMock(), load_failures=MagicMock(), deaths=MagicMock(), stops=MagicMock()
    )
    monkeypatch.setattr(deploy_coordinator, "DEPLOY_REQUESTS_TOTAL", mocks.requests)
    monkeypatch.setattr(deploy_coordinator, "DEPLOY_MODELS_CHANGED_TOTAL", mocks.changed)
    monkeypatch.setattr(deploy_coordinator, "MODEL_LOAD_FAILURES_TOTAL", mocks.load_failures)
    monkeypatch.setattr(deploy_coordinator, "BACKEND_DEATHS_TOTAL", mocks.deaths)
    monkeypatch.setattr(deploy_coordinator, "STOPS_TOTAL", mocks.stops)
    return mocks


def _fresh():
    coord = _Coord()
    coord._watcher.cancel()
    coord._store = _MemoryStore()
    return coord


async def _loaded(coord=None):
    """A fresh deploy coordinator once its stored leases are read back."""
    coord = coord or _fresh()
    await coord._leases_loaded
    return coord


def _holder(replica: str = "r1") -> dict:
    return {"app": "g.a-1", "deployment": "ModelDeployment", "replica": replica, "label": f"a/{replica}"}


def _replica(holder: dict) -> tuple[str, str, str]:
    return holder["app"], holder["deployment"], holder["replica"]


@pytest.mark.asyncio
class TestGrants:
    async def test_granted_once_the_stored_leases_are_read_back(self):
        coord = _fresh()
        assert await coord.acquire("node", _holder()) == "deploy lease service starting"
        await _loaded(coord)
        assert await coord.acquire("node", _holder()) is None

    async def test_one_holder_per_node(self):
        coord = await _loaded()
        assert await coord.acquire("node", _holder("r1")) is None
        assert await coord.acquire("node", _holder("r2")) == "held by a/r1"
        assert await coord.acquire("other-node", _holder("r2")) is None

    async def test_the_holders_retry_is_granted(self):
        coord = await _loaded()
        await coord.acquire("node", _holder())
        assert await coord.acquire("node", _holder()) is None

    async def test_a_grant_is_stored(self):
        coord = await _loaded()
        await coord.acquire("node", _holder())
        assert coord._store.get("deploy-leases/node") == _holder()

    async def test_a_failed_store_write_refuses_and_leaves_the_node_free(self, monkeypatch):
        coord = await _loaded()

        async def unavailable(*args, **kwargs):
            raise StateStoreUnavailableError("down")

        monkeypatch.setattr(coord._store, "set_async", unavailable)
        assert await coord.acquire("node", _holder("r1")) == "deploy lease store unavailable"
        monkeypatch.undo()
        assert await coord.acquire("node", _holder("r2")) is None


def _snapshot(states: dict) -> ServeSnapshot:
    """A snapshot listing each (app, deployment, replica) of *states* in its state."""
    deployments: dict[tuple[str, str], list[ListedReplica]] = {}
    for (app, deployment, replica), state in states.items():
        deployments.setdefault((app, deployment), []).append(ListedReplica(replica, state))
    return ServeSnapshot(
        [
            ListedDeployment(app, deployment, "RUNNING", "UPDATING", len(replicas), replicas, 0, None)
            for (app, deployment), replicas in deployments.items()
        ]
    )


@pytest.mark.asyncio
class TestReplicaReports:
    async def test_a_replica_that_finished_loading_frees_its_nodes_lease(self):
        coord = await _loaded()
        await coord.acquire("node", _holder("r1"))
        await coord.replica_initialised("g.a-1", "r1")
        assert coord._store.get("deploy-leases/node") is None
        assert await coord.acquire("node", _holder("r2")) is None
        assert coord._deaths._loaded == {"r1"}

    async def test_another_replica_finishing_frees_nothing(self):
        coord = await _loaded()
        await coord.acquire("node", _holder("r1"))
        await coord.replica_initialised("g.a-1", "r2")
        assert await coord.acquire("node", _holder("r3")) == "held by a/r1"


@pytest.mark.asyncio
class TestLeaseChecks:
    @pytest.fixture
    def replicas(self, monkeypatch) -> dict:
        states: dict = {}
        monkeypatch.setattr(deploy_coordinator, "read_serve_snapshot", lambda: _snapshot(states))
        return states

    async def test_a_running_replica_frees_its_lease(self, replicas):
        coord = await _loaded()
        await coord.acquire("node", _holder("r1"))
        replicas[_replica(_holder("r1"))] = "RUNNING"
        await coord._watch_replicas()
        assert coord._store.get("deploy-leases/node") is None
        assert await coord.acquire("node", _holder("r2")) is None

    @pytest.mark.parametrize("state", ["STARTING", "RECOVERING", "STOPPING"])
    async def test_a_replica_still_loading_keeps_its_lease(self, replicas, state):
        coord = await _loaded()
        await coord.acquire("node", _holder("r1"))
        replicas[_replica(_holder("r1"))] = state
        await coord._watch_replicas()
        await coord._watch_replicas()
        assert await coord.acquire("node", _holder("r2")) == "held by a/r1"

    async def test_an_unlisted_replica_is_freed_on_the_second_check(self, replicas):
        coord = await _loaded()
        await coord.acquire("node", _holder("r1"))
        await coord._watch_replicas()
        assert await coord.acquire("node", _holder("r2")) == "held by a/r1"
        await coord._watch_replicas()
        assert await coord.acquire("node", _holder("r2")) is None

    async def test_a_replica_listed_again_between_checks_is_kept(self, replicas):
        coord = await _loaded()
        await coord.acquire("node", _holder("r1"))
        await coord._watch_replicas()
        replicas[_replica(_holder("r1"))] = "STARTING"
        await coord._watch_replicas()
        del replicas[_replica(_holder("r1"))]
        await coord._watch_replicas()
        assert await coord.acquire("node", _holder("r2")) == "held by a/r1"

    async def test_a_failed_read_frees_nothing(self, monkeypatch):
        coord = await _loaded()
        await coord.acquire("node", _holder("r1"))

        def unreadable():
            raise RuntimeError("controller restarting")

        monkeypatch.setattr(deploy_coordinator, "read_serve_snapshot", unreadable)
        await coord._watch_replicas()
        await coord._watch_replicas()
        assert await coord.acquire("node", _holder("r2")) == "held by a/r1"

    async def test_serve_is_read_while_no_lease_is_held(self, monkeypatch):
        # the replica deaths are counted from the same read
        reads = []
        monkeypatch.setattr(deploy_coordinator, "read_serve_snapshot", lambda: reads.append(1) or _snapshot({}))
        await (await _loaded())._watch_replicas()
        assert reads == [1]

    async def test_a_restarted_deploy_coordinator_keeps_the_leases_it_reads_back(self, replicas):
        first = await _loaded()
        await first.acquire("node", _holder("r1"))
        restarted = _Coord()
        restarted._watcher.cancel()
        restarted._store = first._store
        await _loaded(restarted)
        assert await restarted.acquire("node", _holder("r2")) == "held by a/r1"
        replicas[_replica(_holder("r1"))] = "RUNNING"
        await restarted._watch_replicas()
        assert await restarted.acquire("node", _holder("r2")) is None


@pytest.mark.asyncio
class TestReplicaDeathReports:
    async def test_a_report_alone_deletes_nothing(self, monkeypatch):
        monkeypatch.setattr(deploy_coordinator.serve, "delete", lambda *a, **k: pytest.fail("deleted an app"))
        coord = _fresh()
        for replica in range(DEATHS_PER_REPLICA + 2):
            await coord.report_replica_death("qwen-aaaa", 1, "engine died", f"r{replica}")
        assert await coord.crash_looping(["qwen-aaaa"]) == {"qwen-aaaa": "engine died"}

    async def test_a_death_is_counted_for_its_gateway_and_model(self, metrics):
        await _fresh().report_replica_death(_app_name(_raw("qwen")), 1, "engine died", "r1")
        metrics.deaths.inc.assert_called_once_with(tags={"gateway": "g", "model": "qwen"})

    async def test_forgetting_resets_the_count(self):
        coord = _fresh()
        for replica in range(DEATHS_PER_REPLICA):
            await coord.report_replica_death("qwen-aaaa", 1, "engine died", f"r{replica}")
        await coord.forget_deaths(["qwen-aaaa"])
        assert await coord.crash_looping(["qwen-aaaa"]) == {}


@pytest.mark.asyncio
class TestLoadFailures:
    @pytest.mark.parametrize(("fatal", "label"), [(True, "true"), (False, "false")])
    async def test_counted_for_its_gateway_model_and_loader(self, metrics, fatal, label):
        _fresh().report_load_failure(_app_name(_raw("qwen")), "llama_server", "boom", fatal)
        metrics.load_failures.inc.assert_called_once_with(
            tags={"gateway": "g", "model": "qwen", "loader": "llama_server", "fatal": label}
        )

    async def test_only_a_sizing_refusal_is_left_out_of_the_death_count(self, metrics):
        coord = _fresh()
        app = _app_name(_raw("qwen"))
        coord.report_load_failure(app, "llama_server", "bad weights", True)
        assert app not in coord._deaths._apps
        coord.report_load_failure(app, "llama_server", "could not be sized", True, refused=True)
        assert coord._deaths._apps[app].refused == 1

    async def test_only_a_fatal_reason_is_kept_for_the_worker(self, metrics):
        coord = _fresh()
        app = _app_name(_raw("qwen"))
        coord.report_load_failure(app, "llama_server", "network blip", False)
        assert coord.pop_fatal_error(app) is None
        coord.report_load_failure(app, "llama_server", "bad weights", True)
        assert coord.pop_fatal_error(app) == "bad weights"


def _raw(name: str, **overrides) -> dict:
    return {"name": name, "model": f"org/{name}", "usecase": "generate", "loader": "llama_server", **overrides}


def _app_name(raw: dict, gateway: str = "g") -> str:
    return ModelshipModelConfig.model_validate(raw).deployment_name(gateway)


def _request(gateway: str = "g", models=None, mode="additive") -> DeployRequest:
    return DeployRequest(gateway, mode, "blue_green", models if models is not None else [_raw("a")], {})


class _Worker:
    """A deploy worker whose run the test finishes; a kill ends it with RayActorError."""

    def __init__(self, workers: "_Workers"):
        self.run_future: asyncio.Future = asyncio.get_running_loop().create_future()
        self.runs: list[DeployRequest] = []
        self.killed = False
        self.run = SimpleNamespace(remote=self._run)
        self.roll_back = SimpleNamespace(remote=lambda *args: workers.record_rollback(args))

    def _run(self, request, switch_timeout):
        self.runs.append(request)
        return self.run_future

    def finish(self, state: str = "succeeded", actions: dict | None = None) -> None:
        outcome = {
            "id": self.runs[0].id,
            "state": state,
            "reason": "",
            "models": {},
            "diff": [],
            "version": None,
            "actions": actions or {},
        }
        self.run_future.set_result(outcome)


class _Workers:
    def __init__(self):
        self.created: list[_Worker] = []
        self.rollbacks: list[tuple] = []
        # when set, a rollback routes back through it as the real worker does
        self.ledger = None
        # what each rollback's reset_routing returned
        self.resets: list[int] = []
        # when set, a rollback waits for it after its reset
        self.hold: asyncio.Event | None = None

    def create(self, coordinator):
        worker = _Worker(self)
        self.created.append(worker)
        return worker

    def record_rollback(self, args):
        self.rollbacks.append(args)
        return asyncio.ensure_future(self._roll_back(args[0]))

    async def _roll_back(self, gateway_name):
        if self.ledger is not None:
            self.resets.append(await self.ledger.reset_routing(gateway_name))
        if self.hold is not None:
            await self.hold.wait()
        return []

    def kill(self, handle):
        handle.killed = True
        if isinstance(handle, _Worker) and not handle.run_future.done():
            handle.run_future.set_exception(RayActorError())
            # retrieved here too: a kill from a cancelled task has no awaiter
            handle.run_future.add_done_callback(lambda future: future.exception())


@pytest.fixture
def workers(monkeypatch):
    fakes = _Workers()
    monkeypatch.setattr(worker_module, "create_worker", fakes.create)
    monkeypatch.setattr(deploy_coordinator.ray, "kill", fakes.kill)
    return fakes


def _ledger():
    """A fresh deploy coordinator whose calls to its own handle run in-process."""
    coord = _fresh()
    coord._self = lambda: SimpleNamespace(
        wait=SimpleNamespace(remote=lambda rid: asyncio.ensure_future(coord.wait(rid)))
    )
    return coord


@pytest.fixture(autouse=True)
def serve_apps(monkeypatch):
    """Serve's app list as the recovery reads it."""
    apps: list[str] = []
    monkeypatch.setattr(deploy_coordinator.serve, "status", lambda: SimpleNamespace(applications=dict.fromkeys(apps)))
    return apps


async def _until(predicate, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "condition not met in time"
        await asyncio.sleep(0.005)


def _hold_commits(monkeypatch) -> threading.Event:
    """Store writes by commit wait until the returned event is set."""
    release = threading.Event()

    def held(store, gateway_name, served):
        release.wait(2)
        return commit_version(store, gateway_name, served)

    monkeypatch.setattr(deploy_coordinator, "commit_version", held)
    return release


async def _settle() -> None:
    """Lets queued work, store reads included, run."""
    await asyncio.sleep(0.05)


@pytest.mark.asyncio
class TestQueue:
    async def test_a_request_runs_in_a_worker_and_its_outcome_is_returned(self, workers):
        coord = _ledger()
        receipt = await coord.submit(_request())
        assert receipt["behind"] is None
        await _settle()
        (worker,) = workers.created
        assert worker.runs[0].id == receipt["id"]
        worker.finish()
        outcome = await receipt["outcome"]
        assert outcome["id"] == receipt["id"]
        assert outcome["state"] == "succeeded"
        assert worker.killed

    async def test_requests_on_one_gateway_run_one_after_another(self, workers):
        coord = _ledger()
        first = await coord.submit(_request())
        second = await coord.submit(_request())
        assert second["behind"] == first["id"]
        await _settle()
        assert len(workers.created) == 1
        workers.created[0].finish()
        await first["outcome"]
        await _settle()
        assert len(workers.created) == 2
        workers.created[1].finish()
        await second["outcome"]

    async def test_requests_on_different_gateways_run_side_by_side(self, workers):
        coord = _ledger()
        await coord.submit(_request("g"))
        await coord.submit(_request("edge"))
        await _settle()
        assert len(workers.created) == 2

    async def test_the_outcome_is_forgotten_once_collected(self, workers):
        coord = _ledger()
        receipt = await coord.submit(_request())
        await _settle()
        workers.created[0].finish()
        await receipt["outcome"]
        assert coord._requests == {}

    async def test_recovery_runs_before_the_first_request(self, workers, serve_apps):
        serve_apps.extend(["g", _app_name(_raw("a"))])
        coord = _ledger()
        await coord.submit(_request())
        await _settle()
        assert workers.rollbacks == [("g", True, 60.0)]
        assert len(workers.created) == 2


@pytest.mark.asyncio
class TestDeployMetrics:
    @pytest.mark.parametrize("state", ["succeeded", "failed", "cancelled"])
    async def test_each_outcome_is_counted_once(self, workers, metrics, state):
        coord = _ledger()
        receipt = await coord.submit(_request())
        await _settle()
        workers.created[0].finish(state)
        await receipt["outcome"]
        metrics.requests.inc.assert_called_once_with(tags={"gateway": "g", "outcome": state})

    async def test_a_request_cancelled_in_the_queue_is_counted(self, workers, metrics):
        coord = _ledger()
        await coord.submit(_request())
        queued = await coord.submit(_request())
        await coord.cancel(queued["id"])
        metrics.requests.inc.assert_called_once_with(tags={"gateway": "g", "outcome": "cancelled"})

    async def test_a_request_whose_worker_dies_is_counted_as_failed(self, workers, metrics):
        coord = _ledger()
        receipt = await coord.submit(_request())
        await _settle()
        workers.kill(workers.created[0])
        await receipt["outcome"]
        metrics.requests.inc.assert_called_once_with(tags={"gateway": "g", "outcome": "failed"})

    async def test_the_workers_model_changes_are_counted_by_action(self, workers, metrics):
        coord = _ledger()
        receipt = await coord.submit(_request())
        await _settle()
        workers.created[0].finish(actions={"add": 1, "remove": 2})
        await receipt["outcome"]
        assert metrics.changed.inc.call_args_list == [
            call(1, tags={"gateway": "g", "action": "add"}),
            call(2, tags={"gateway": "g", "action": "remove"}),
        ]


@pytest.mark.asyncio
class TestCancel:
    async def test_a_queued_request_is_dropped(self, workers):
        coord = _ledger()
        await coord.submit(_request())
        queued = await coord.submit(_request())
        result = await coord.cancel(queued["id"])
        assert (result["cancelled"], result["message"]) == (True, f"deploy {queued['id']} cancelled")
        assert result["outcome"] is queued["outcome"]
        assert (await queued["outcome"])["state"] == "cancelled"
        await _until(lambda: workers.created)
        workers.created[0].finish()
        await _settle()
        assert len(workers.created) == 1

    async def test_a_running_request_is_flagged_for_its_worker(self, workers):
        coord = _ledger()
        receipt = await coord.submit(_request())
        await _settle()
        assert (await coord.cancel(receipt["id"]))["outcome"] is receipt["outcome"]
        assert await coord.is_cancelled(receipt["id"])
        assert coord._requests[receipt["id"]].cancel_seen

    async def test_a_worker_that_does_not_stop_within_the_grace_is_killed_and_rolled_back(self, workers):
        coord = _ledger()
        coord._cancel_grace = 0.01
        receipt = await coord.submit(_request())
        await _settle()
        await coord.cancel(receipt["id"])
        outcome = await asyncio.wait_for(receipt["outcome"], 1)
        assert outcome["state"] == "cancelled"
        assert workers.rollbacks == [("g", False, 60.0)]

    async def test_a_worker_that_saw_the_cancel_is_left_to_roll_back(self, workers):
        coord = _ledger()
        coord._cancel_grace = 0.01
        receipt = await coord.submit(_request())
        await _until(lambda: workers.created)
        await coord.cancel(receipt["id"])
        await coord.is_cancelled(receipt["id"])
        await asyncio.sleep(0.05)
        assert not workers.created[0].killed
        workers.created[0].finish("cancelled")
        await receipt["outcome"]

    async def test_a_committed_request_cannot_be_cancelled(self, workers):
        coord = _ledger()
        receipt = await coord.submit(_request())
        await _settle()
        await coord.switch(receipt["id"], "g", Served([_raw("a")]))
        await coord.commit(receipt["id"], "g", Served([_raw("a")]))
        result = await coord.cancel(receipt["id"])
        assert not result["cancelled"]
        assert "already committed" in result["message"]

    async def test_an_unknown_request(self, workers):
        assert await _ledger().cancel("nope") == {"cancelled": False, "message": "no queued or running deploy nope"}

    async def test_a_request_rolling_itself_back_cannot_be_cancelled(self, workers):
        coord = _ledger()
        receipt = await coord.submit(_request())
        await _settle()
        await coord.rolling_back(receipt["id"], "g")
        result = await coord.cancel(receipt["id"])
        assert result == {
            "cancelled": False,
            "message": f"deploy {receipt['id']} failed and is already being rolled back",
        }
        assert not await coord.is_cancelled(receipt["id"])

    async def test_a_cancelled_request_rolling_back_can_be_cancelled_again(self, workers):
        coord = _ledger()
        receipt = await coord.submit(_request())
        await _settle()
        await coord.cancel(receipt["id"])
        await coord.is_cancelled(receipt["id"])
        await coord.rolling_back(receipt["id"], "g")
        assert (await coord.cancel(receipt["id"]))["cancelled"]

    async def test_a_worker_rolling_back_is_not_killed_for_a_cancel_it_missed(self, workers):
        coord = _ledger()
        coord._cancel_grace = 0.01
        receipt = await coord.submit(_request())
        await _settle()
        await coord.cancel(receipt["id"])
        await coord.rolling_back(receipt["id"], "g")
        await asyncio.sleep(0.05)
        assert not workers.created[0].killed
        workers.created[0].finish("failed")
        assert (await receipt["outcome"])["state"] == "failed"

    async def test_a_dead_workers_rollback_cannot_be_cancelled(self, workers):
        coord = _ledger()
        workers.hold = asyncio.Event()
        receipt = await coord.submit(_request())
        await _settle()
        workers.kill(workers.created[0])
        await _until(lambda: workers.rollbacks)
        assert not (await coord.cancel(receipt["id"]))["cancelled"]
        workers.hold.set()
        assert (await receipt["outcome"])["state"] == "failed"


@pytest.mark.asyncio
class TestWorkerDeath:
    async def test_a_worker_that_dies_fails_the_request_and_rolls_it_back(self, workers):
        coord = _ledger()
        receipt = await coord.submit(_request())
        await _settle()
        await coord.switch(receipt["id"], "g", Served([_raw("a")]))
        workers.kill(workers.created[0])
        outcome = await receipt["outcome"]
        assert outcome["state"] == "failed"
        assert outcome["reason"].startswith("the deploy worker died")
        assert workers.rollbacks == [("g", True, 60.0)]

    async def test_a_worker_that_dies_during_a_slow_commit_succeeds_once_the_write_lands(self, workers, monkeypatch):
        coord = _ledger()
        workers.ledger = coord
        release = _hold_commits(monkeypatch)
        receipt = await coord.submit(_request())
        await _settle()
        await coord.switch(receipt["id"], "g", Served([_raw("a")]))
        commit = asyncio.ensure_future(coord.commit(receipt["id"], "g", Served([_raw("a")])))
        await _until(lambda: coord._requests[receipt["id"]].state == "committing")
        workers.kill(workers.created[0])
        await _settle()
        release.set()
        assert (await receipt["outcome"])["state"] == "succeeded"
        assert await commit == 1

    async def test_a_reset_during_a_commit_routes_by_the_version_it_writes(self, workers, monkeypatch):
        coord = _ledger()
        release = _hold_commits(monkeypatch)
        receipt = await coord.submit(_request())
        await _settle()
        await coord.switch(receipt["id"], "g", Served([_raw("a")]))
        commit = asyncio.ensure_future(coord.commit(receipt["id"], "g", Served([_raw("a")])))
        await _until(lambda: coord._requests[receipt["id"]].state == "committing")
        reset = asyncio.ensure_future(coord.reset_routing("g"))
        await _settle()
        release.set()
        await reset
        assert (await coord.routing_versions(["g"]))["g"]["apps"] == {"a": _app_name(_raw("a"))}
        await commit

    async def test_a_commit_that_reaches_a_rollback_after_its_reset_is_refused(self, workers):
        coord = _ledger()
        workers.ledger = coord
        workers.hold = asyncio.Event()
        commit_version(coord._store, "g", Served([_raw("a")]))
        receipt = await coord.submit(_request(models=[_raw("b")]))
        await _settle()
        await coord.switch(receipt["id"], "g", Served([_raw("b")]))
        workers.kill(workers.created[0])
        await _until(lambda: workers.resets)
        with pytest.raises(ValueError, match="being rolled back"):
            await coord.commit(receipt["id"], "g", Served([_raw("b")]))
        workers.hold.set()
        assert (await receipt["outcome"])["state"] == "failed"
        assert (await coord.routing_versions(["g"]))["g"]["apps"] == {"a": _app_name(_raw("a"))}
        assert read_versions(coord._store, "g")[0] == Version(1, Served([_raw("a")]))

    async def test_a_switch_that_reaches_a_rollback_after_its_reset_is_refused(self, workers):
        coord = _ledger()
        workers.ledger = coord
        workers.hold = asyncio.Event()
        commit_version(coord._store, "g", Served([_raw("a")]))
        receipt = await coord.submit(_request(models=[_raw("b")]))
        await _settle()
        workers.kill(workers.created[0])
        await _until(lambda: workers.resets)
        with pytest.raises(ValueError, match="being rolled back"):
            await coord.switch(receipt["id"], "g", Served([_raw("b")]))
        workers.hold.set()
        assert (await receipt["outcome"])["state"] == "failed"
        assert (await coord.routing_versions(["g"]))["g"]["apps"] == {"a": _app_name(_raw("a"))}

    async def test_a_worker_that_dies_rolling_back_a_switch_waits_for_the_switch_back(self, workers):
        coord = _ledger()
        receipt = await coord.submit(_request())
        await _settle()
        await coord.switch(receipt["id"], "g", Served([_raw("a")]))
        await coord.rolling_back(receipt["id"], "g")
        workers.kill(workers.created[0])
        assert (await receipt["outcome"])["state"] == "failed"
        assert workers.rollbacks == [("g", True, 60.0)]

    async def test_a_worker_that_dies_after_the_commit_still_succeeds(self, workers):
        coord = _ledger()
        receipt = await coord.submit(_request())
        await _settle()
        await coord.switch(receipt["id"], "g", Served([_raw("a")]))
        await coord.commit(receipt["id"], "g", Served([_raw("a")]))
        workers.kill(workers.created[0])
        assert (await receipt["outcome"])["state"] == "succeeded"
        assert workers.rollbacks == [("g", False, 60.0)]


@pytest.mark.asyncio
async def test_the_deploy_coordinator_reports_its_cluster_settings(monkeypatch):
    monkeypatch.setenv("MSHIP_STATE_STORE", "redis://head:6379/0")
    monkeypatch.setenv("MSHIP_METRICS", "false")
    monkeypatch.setenv("MSHIP_GATEWAY_MAX_REPLICAS", "8")
    settings = await _fresh().cluster_settings()
    assert settings["env"]["MSHIP_STATE_STORE"] == "redis://head:6379/0"
    assert settings["env"]["MSHIP_METRICS"] == "false"
    assert isinstance(settings["serve_logging_config"], LoggingConfig)
    assert settings["gateway_sizing"]["autoscaling_config"]["max_replicas"] == 8


@pytest.mark.asyncio
class TestRouting:
    async def test_a_gateway_routes_by_its_committed_version(self, workers):
        coord = _ledger()
        commit_version(coord._store, "g", Served([_raw("a")]))
        versions = await coord.routing_versions(["g"])
        assert versions["g"]["apps"] == {"a": _app_name(_raw("a"))}

    async def test_a_gateway_without_a_version_has_an_empty_table(self, workers):
        assert (await _ledger().routing_versions(["g"]))["g"]["apps"] == {}

    async def test_a_gateway_routes_by_its_committed_pipelines(self, workers):
        coord = _ledger()
        voice = {"name": "voice", "type": "realtime", "realtime_config": {"stt": "a"}}
        chat = {"name": "chat", "type": "realtime", "realtime_config": {"llm": "a"}}
        commit_version(coord._store, "g", Served([_raw("a")], [voice, chat]))
        pipelines = (await coord.routing_versions(["g"]))["g"]["pipelines"]
        assert pipelines == {
            "voice": {"config": voice, "app": parse_pipeline(voice).deployment_name("g")},
            "chat": {"config": chat, "app": parse_pipeline(chat).deployment_name("g")},
        }

    async def test_a_switch_and_commit_carry_the_pipelines(self, workers):
        coord = _ledger()
        voice = {"name": "voice", "type": "realtime", "realtime_config": {"stt": "b"}}
        receipt = await coord.submit(_request())
        await _settle()
        await coord.switch(receipt["id"], "g", Served([_raw("b")], [voice]))
        assert (await coord.routing_versions(["g"]))["g"]["pipelines"]["voice"]["config"] == voice
        await coord.commit(receipt["id"], "g", Served([_raw("b")], [voice]))
        assert read_versions(coord._store, "g")[0] == Version(1, Served([_raw("b")], [voice]))

    async def test_a_switch_routes_by_the_proposed_models_under_a_new_seq(self, workers):
        coord = _ledger()
        before = (await coord.routing_versions(["g"]))["g"]["seq"]
        receipt = await coord.submit(_request())
        await _settle()
        seq = await coord.switch(receipt["id"], "g", Served([_raw("b")]))
        assert seq > before
        assert await coord.routing_versions(["g"]) == {
            "g": {
                "seq": seq,
                "apps": {"b": _app_name(_raw("b"))},
                "pipelines": {},
                "responses": {"app": McpConfig().deployment_name("g"), "servers": {}},
            }
        }
        assert coord._running["g"].state == "switching"

    async def test_a_reset_routes_back_under_another_seq(self, workers):
        coord = _ledger()
        receipt = await coord.submit(_request())
        await _settle()
        seq = await coord.switch(receipt["id"], "g", Served([_raw("b")]))
        assert await coord.reset_routing("g") > seq
        assert (await coord.routing_versions(["g"]))["g"]["apps"] == {}

    async def test_a_reset_on_the_committed_version_keeps_the_seq(self, workers):
        coord = _ledger()
        seq = (await coord.routing_versions(["g"]))["g"]["seq"]
        assert await coord.reset_routing("g") == seq

    async def test_only_the_running_request_can_switch(self, workers):
        coord = _ledger()
        with pytest.raises(ValueError, match="not running"):
            await coord.switch("nope", "g", Served([]))


@pytest.mark.asyncio
class TestCommit:
    async def test_writes_the_next_version(self, workers):
        coord = _ledger()
        receipt = await coord.submit(_request())
        await _settle()
        assert await coord.commit(receipt["id"], "g", Served([_raw("a")])) == 1
        assert read_versions(coord._store, "g")[0] == Version(1, Served([_raw("a")]))
        assert coord._running["g"].state == "retiring"

    async def test_a_cancelled_request_commits_nothing(self, workers):
        coord = _ledger()
        receipt = await coord.submit(_request())
        await _settle()
        await coord.cancel(receipt["id"])
        assert await coord.commit(receipt["id"], "g", Served([_raw("a")])) is None
        assert read_versions(coord._store, "g") == (None, None)


@pytest.mark.asyncio
class TestDiff:
    @pytest.fixture
    def held(self, monkeypatch) -> dict:
        apps: dict = {}
        monkeypatch.setattr(strategy, "serve_apps", lambda: apps)
        return apps

    async def test_the_running_requests_diff_against_the_committed_version_and_serve(self, workers, held):
        coord = _ledger()
        b = _raw("b", llama_server_config={"n_ctx": 4096})
        commit_version(coord._store, "g", Served([_raw("a"), b]))
        held[_app_name(_raw("a"))] = ServeApp(ApplicationStatus.RUNNING, {"num_replicas": 1})
        held[_app_name(b)] = ServeApp(ApplicationStatus.RUNNING, {"num_replicas": 1})
        receipt = await coord.submit(_request(models=[_raw("a"), {**b, "num_replicas": 2}, _raw("c")]))
        await _settle()
        diff = await coord.diff(receipt["id"], "g")
        assert diff.actions == {"a": "keep", "b": "rescale", "c": "add"}

    async def test_the_running_request_owns_the_apps_its_diff_touches(self, workers, held):
        coord = _ledger()
        receipt = await coord.submit(_request(models=[_raw("c")]))
        await _settle()
        diff = await coord.diff(receipt["id"], "g")
        responses_app = McpConfig().deployment_name("g")
        assert coord._running["g"].apps == diff.touched_apps() == {_app_name(_raw("c")), responses_app}

    async def test_only_the_running_request_has_a_diff(self, workers, held):
        with pytest.raises(ValueError, match="not running"):
            await _ledger().diff("nope", "g")

    async def test_a_rollback_diff_takes_the_apps_back_to_the_committed_version(self, workers, held):
        coord = _ledger()
        commit_version(coord._store, "g", Served([_raw("a")]))
        held[_app_name(_raw("a"))] = ServeApp(ApplicationStatus.RUNNING, {"num_replicas": 2})
        held[_app_name(_raw("b"))] = ServeApp(ApplicationStatus.RUNNING, {"num_replicas": 1})
        diff = await coord.rollback_diff("g")
        assert diff.leftovers == [_app_name(_raw("b"))]
        assert [rescale.app for rescale in diff.scale_downs] == [_app_name(_raw("a"))]
        assert diff.commits is False

    async def test_none_while_serve_cannot_be_read(self, workers, monkeypatch):
        def unreadable():
            raise RuntimeError("serve controller unreachable")

        monkeypatch.setattr(strategy, "serve_apps", unreadable)
        coord = _ledger()
        receipt = await coord.submit(_request())
        await _settle()
        assert await coord.diff(receipt["id"], "g") is None
        assert await coord.rollback_diff("g") is None


_STOPPED = _app_name(_raw("a"))


@pytest.fixture
def deletes(monkeypatch) -> list:
    """The apps the deploy coordinator deletes, each with its `_blocking`."""
    calls: list = []
    monkeypatch.setattr(
        deploy_coordinator.serve, "delete", lambda name, _blocking=True: calls.append((name, _blocking))
    )
    return calls


@pytest.fixture
def listed(monkeypatch) -> list[ServeSnapshot]:
    """Serve's replicas as the next read returns them: the app `_STOPPED` with one replica loading."""
    snapshots = [_snapshot({(_STOPPED, "ModelDeployment", "r9"): "STARTING"})]
    monkeypatch.setattr(deploy_coordinator, "read_serve_snapshot", lambda: snapshots[0])
    return snapshots


async def _at_limit(coord) -> None:
    """*coord*, recovered, with `_STOPPED` at its death limit."""
    coord._start_recovery()
    await coord._recovery
    await _die(coord)


async def _die(coord) -> None:
    """Three replicas of `_STOPPED` load and then lose their backend."""
    for replica in range(DEATHS_PER_REPLICA):
        await coord.replica_initialised(_STOPPED, f"r{replica}")
        await coord.report_replica_death(_STOPPED, 1, "engine died", f"r{replica}")


async def _watch(coord) -> None:
    """One check, and the deletes it starts."""
    await coord._watch_replicas()
    for tasks in list(coord._stopping.values()):
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
class TestStops:
    async def test_one_read_feeds_the_leases_and_the_deaths(self, workers, listed, deletes, monkeypatch):
        reads = []
        monkeypatch.setattr(deploy_coordinator, "read_serve_snapshot", lambda: reads.append(1) or listed[0])
        coord = await _loaded(_ledger())
        await _at_limit(coord)
        await coord.acquire("node", {**_holder("r9"), "app": _STOPPED})
        await _watch(coord)
        assert reads == [1]
        assert deletes == [(_STOPPED, False)]

    async def test_an_app_at_its_limit_is_deleted_logged_and_counted(self, workers, listed, deletes, metrics, caplog):
        coord = _ledger()
        await _at_limit(coord)
        await _watch(coord)
        assert deletes == [(_STOPPED, False)]
        metrics.stops.inc.assert_called_once_with(tags={"gateway": "g", "name": "a", "kind": "model"})
        assert any(r.levelname == "ERROR" and r.getMessage().startswith(f"Stopping {_STOPPED}") for r in caplog.records)

    async def test_a_failed_delete_is_retried_at_the_next_check(self, workers, listed, monkeypatch):
        calls = []

        def delete(name, _blocking=True):
            calls.append(name)
            if len(calls) == 1:
                raise RuntimeError("controller busy")

        monkeypatch.setattr(deploy_coordinator.serve, "delete", delete)
        coord = _ledger()
        await _at_limit(coord)
        await _watch(coord)
        await _watch(coord)
        assert calls == [_STOPPED, _STOPPED]

    async def test_nothing_is_stopped_before_the_recovery_has_run(self, workers, listed, deletes):
        coord = _ledger()
        await _die(coord)
        await _watch(coord)
        assert deletes == []

    @pytest.mark.parametrize(
        ("apps", "stopped"), [(None, False), (frozenset({"other"}), True), (frozenset({_STOPPED}), False)]
    )
    async def test_a_running_request_owns_the_apps_its_diff_touches(self, workers, listed, deletes, apps, stopped):
        coord = _ledger()
        await _at_limit(coord)
        coord._running["g"] = deploy_coordinator._Entry(_request(), apps=apps)
        await _watch(coord)
        assert bool(deletes) is stopped

    async def test_a_request_begun_during_the_read_keeps_the_app(self, workers, listed, deletes, monkeypatch):
        coord = _ledger()
        await _at_limit(coord)

        def read():
            coord._request_starts["g"] += 1
            return listed[0]

        monkeypatch.setattr(deploy_coordinator, "read_serve_snapshot", read)
        await _watch(coord)
        assert deletes == []

    async def test_a_rollback_gives_the_whole_gateway_to_the_request(self, workers):
        coord = _ledger()
        receipt = await coord.submit(_request())
        await _settle()
        entry = coord._running["g"]
        entry.apps = frozenset({"g.a-1"})
        await coord.rolling_back(receipt["id"], "g")
        assert entry.apps is None

    async def test_a_request_waits_for_the_deletes_on_its_gateway(self, workers, listed, monkeypatch):
        release = threading.Event()
        monkeypatch.setattr(deploy_coordinator.serve, "delete", lambda name, _blocking=True: release.wait(2))
        coord = _ledger()
        await _at_limit(coord)
        await coord._watch_replicas()
        await coord.submit(_request())
        await _settle()
        assert workers.created == []
        release.set()
        await _until(lambda: workers.created)


class TestFindCoordinator:
    def test_none_when_nothing_created_it(self, monkeypatch):
        def missing(name, namespace):
            raise ValueError(f"Failed to look up actor {name}")

        monkeypatch.setattr(deploy_coordinator.ray, "get_actor", missing)
        assert deploy_coordinator.find_coordinator() is None

    def test_the_named_actor(self, monkeypatch):
        monkeypatch.setattr(deploy_coordinator.ray, "get_actor", lambda name, namespace: (name, namespace))
        assert deploy_coordinator.find_coordinator() == ("modelship-deploy-coordinator", "modelship")


class _FakeCoordinatorHandle:
    def __init__(self, path):
        self.path = path
        self.secrets_file = SimpleNamespace(remote=lambda: self.path)


class TestGetOrCreateCoordinator:
    """A coordinator kept from an earlier head reads the secrets file its runtime_env named when it was created."""

    @pytest.fixture
    def cluster(self, monkeypatch, tmp_path):
        monkeypatch.setenv("MSHIP_SECRETS_FILE", str(tmp_path / "now.yaml"))
        state = SimpleNamespace(created=[], killed=[], live=None)

        def actor(path):
            if state.live is None:
                state.live = _FakeCoordinatorHandle(path)
                state.created.append(path)
            return state.live

        def kill(handle):
            state.killed.append(handle.path)
            state.live = None

        monkeypatch.setattr(deploy_coordinator, "_coordinator_actor", actor)
        monkeypatch.setattr(deploy_coordinator.ray, "get", lambda path: path)
        monkeypatch.setattr(deploy_coordinator.ray, "kill", kill)
        monkeypatch.setattr(deploy_coordinator, "find_coordinator", lambda: state.live)
        return state

    def test_a_new_coordinator_reads_the_starts_file(self, cluster, tmp_path):
        handle = deploy_coordinator.get_or_create_coordinator()
        assert handle.path == str(tmp_path / "now.yaml")
        assert cluster.killed == []

    def test_a_kept_one_reading_that_file_is_kept(self, cluster, tmp_path):
        kept = cluster.live = _FakeCoordinatorHandle(str(tmp_path / "now.yaml"))
        assert deploy_coordinator.get_or_create_coordinator() is kept
        assert cluster.created == []

    def test_a_kept_one_reading_another_file_is_replaced(self, cluster, tmp_path):
        cluster.live = _FakeCoordinatorHandle(str(tmp_path / "before.yaml"))
        handle = deploy_coordinator.get_or_create_coordinator()
        assert cluster.killed == [str(tmp_path / "before.yaml")]
        assert handle.path == str(tmp_path / "now.yaml")


class TestRoutingVersionMcpServers:
    def test_it_carries_each_models_configured_servers(self):
        selecting = {"name": "a", "model": "org/a", "usecase": "generate", "loader": "llama_server"}
        served = Served([{**selecting, "mcp_servers": ["home", "docs"]}, {**selecting, "name": "b"}])
        version = deploy_coordinator._routing_version(deploy_coordinator._routing(1, served, "g"), "g")
        assert version["responses"] == {"app": McpConfig().deployment_name("g"), "servers": {"a": ["home", "docs"]}}

    def test_none_without_a_committed_version(self):
        version = deploy_coordinator._routing_version(deploy_coordinator._routing(1, None, "g"), "g")
        assert version["responses"]["servers"] == {}
