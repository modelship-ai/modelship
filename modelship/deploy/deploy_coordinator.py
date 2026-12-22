"""Cluster-wide bookkeeping for model deploys.

`DeployCoordinator` is a detached, named Ray actor on the head node, created by
the first caller and looked up by name afterwards. It holds what no single driver
or replica can:

- each gateway's deploy queue: requests run one at a time per gateway, each in its
  own worker actor (`deploy/worker.py`), and a gateway's version is committed only
  when one succeeds;
- each gateway's routing version, which the gateway coordinator routes by;
- one deploy lease per node, granted to a replica and freed once it reports it
  finished loading, or Serve lists it RUNNING or no longer lists it, so loads on
  one node run one at a time (the replica's side is `deploy_leases.py`);
- a per-app count of replicas that die before running, shared with backend deaths; at 3 per replica an app
  no request owns is deleted (`replica_deaths.py`), and a deploy bringing it up fails;
- fatal init errors, reported by a replica and read back by the worker, which
  is how a permanently-broken model is told apart from a transient failure.

Requests and routing versions live in memory: after a restart every gateway with
model apps is rolled back to its committed version. Deploy leases live in the state
store and are read back.
"""

import asyncio
import contextlib
import os
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple

import ray
from ray import serve
from ray.exceptions import RayActorError

from modelship.deploy.gateway_sizing import GATEWAY_SIZING_ENV_VARS, gateway_sizing
from modelship.deploy.ledger import DeployRequest, Served, Version, commit_version, read_versions
from modelship.deploy.replica_deaths import ReplicaDeaths, Stop
from modelship.deploy.replica_listing import ServeSnapshot, read_serve_snapshot
from modelship.deploy.secrets import SECRETS_FILE_ENV, SecretsFile, secrets_path
from modelship.logging import configure_logging, get_logger, serve_logging_config
from modelship.metrics import (
    BACKEND_DEATHS_TOTAL,
    DEPLOY_MODELS_CHANGED_TOTAL,
    DEPLOY_REQUESTS_TOTAL,
    MODEL_LOAD_FAILURES_TOTAL,
    STOPS_TOTAL,
)
from modelship.state import get_state_store, state_store_env_var
from modelship.utils import head_node_options, random_uuid
from modelship.utils.config_schema import parse_deployment_name, parse_gateway_app_name, responses_app_name
from modelship.utils.runtime_env import (
    DEPLOY_COORDINATOR_ENV_VARS,
    build_env_vars,
    cluster_env_vars,
    shared_actor_runtime_env,
)

if TYPE_CHECKING:
    from modelship.deploy.diff import Diff

logger = get_logger("deploy_coordinator")

_NAME_RELEASE_TIMEOUT_S = 30

COORDINATOR_ACTOR_NAME = "modelship-deploy-coordinator"
COORDINATOR_NAMESPACE = "modelship"

POLL_SECONDS = 2.0
_WATCH_SECONDS = 10.0
# checks in a row that don't list a lease's replica before it is freed
_UNLISTED_CHECKS = 2
_LEASE_NAMESPACE = "deploy-leases"
_SWITCH_TIMEOUT_ENV = "MSHIP_DEPLOY_SWITCH_TIMEOUT_S"
_CANCEL_GRACE_ENV = "MSHIP_DEPLOY_CANCEL_GRACE_S"
_DEFAULT_SWITCH_TIMEOUT_S = 60.0
_DEFAULT_CANCEL_GRACE_S = 30.0


class _Lease(NamedTuple):
    # the holder's Serve replica
    app: str
    deployment: str
    replica: str
    label: str


class _Routing(NamedTuple):
    # changes on every switch and switch back, and never repeats
    seq: int
    # what the gateway routes by; None: the gateway has no committed version
    served: Served | None
    # model -> app, from served; empty without a committed version
    apps: dict[str, str]


@dataclass
class _Entry:
    request: DeployRequest
    done: asyncio.Future = field(default_factory=lambda: asyncio.get_running_loop().create_future())
    # queued | applying | switching | committing | retiring | rolling_back
    state: str = "queued"
    cancelled: bool = False
    # set once the worker has been told of the cancel
    cancel_seen: bool = False
    # set once the gateway has been switched to the request's models
    switched: bool = False
    worker: Any = None
    # the request's outcome, from its own wait call
    outcome: Any = None
    # the apps the request's diff deletes, submits or rescales; None (the whole gateway) until the diff is built
    # and while rolling back
    apps: frozenset[str] | None = None


def _seconds_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    try:
        value = float(raw) if raw else default
    except ValueError:
        value = 0.0
    if value <= 0:
        logger.warning("Ignoring %s=%r, not a positive number; using %s", name, raw, default)
        return default
    return value


def _routing(seq: int, served: Served | None, gateway_name: str) -> _Routing:
    return _Routing(seq, served, served.apps(gateway_name) if served is not None else {})


def _routing_version(routing: _Routing, gateway_name: str) -> dict:
    """What the gateway coordinator routes *routing* by: its seq, model -> app table, pipelines (each its raw
    config and app) and Responses app ({"app", "servers": model -> the configured MCP servers it selects}), which every
    gateway has."""
    served = routing.served or Served([])
    apps = served.pipeline_apps(gateway_name)
    pipelines = {raw["name"]: {"config": raw, "app": apps[raw["name"]]} for raw in served.pipelines}
    servers = {raw["name"]: list(raw["mcp_servers"]) for raw in served.models if raw.get("mcp_servers")}
    return {
        "seq": routing.seq,
        "apps": routing.apps,
        "pipelines": pipelines,
        "responses": {"app": responses_app_name(gateway_name), "servers": servers},
    }


def _outcome(entry: _Entry, state: str, reason: str) -> dict:
    return {
        "id": entry.request.id,
        "state": state,
        "reason": reason,
        "models": {},
        "diff": [],
        "version": None,
        "actions": {},
    }


def _model_tags(deployment_name: str) -> dict[str, str] | None:
    parsed = parse_deployment_name(deployment_name)
    return {"gateway": parsed[0], "model": parsed[1]} if parsed is not None else None


def _lease_key(node_id: str) -> str:
    return f"{_LEASE_NAMESPACE}/{node_id}"


def _kill(handle) -> None:
    with contextlib.suppress(Exception):
        ray.kill(handle)


@ray.remote(num_cpus=0)
class DeployCoordinator:
    """Cluster-wide deploy bookkeeping: per-gateway deploy queues and routing versions, per-node
    deploy leases, per-app counts of replicas that die before running, and fatal errors. A lease is
    freed once its replica reports it finished loading, Serve lists it RUNNING, or doesn't list it on
    `_UNLISTED_CHECKS` checks in a row; at 3 deaths per replica an app no request owns is deleted (`replica_deaths.py`)."""

    def __init__(self):
        # nothing else configures logging in this process
        configure_logging()
        self._store = get_state_store()
        # read only here: replicas ask for one value at a time (`secret`), and a deploy is checked against its names
        self._secrets = SecretsFile(secrets_path())
        self._fatal_errors: dict[str, str] = {}
        self._deaths = ReplicaDeaths()
        # per gateway: the deletes of the apps this coordinator stopped, each task named for its app
        self._stopping: defaultdict[str, set[asyncio.Task]] = defaultdict(set)
        # per gateway: the requests begun, so a stop decided from a read that predates one is dropped
        self._request_starts: defaultdict[str, int] = defaultdict(int)
        self._serve_unreadable = False
        self._leases: dict[str, _Lease] = {}
        # node -> checks in a row that didn't list its lease's replica
        self._unlisted: dict[str, int] = {}
        self._leases_loaded = asyncio.create_task(self._load_leases())
        self._watcher = asyncio.create_task(self._watch_replicas_forever())
        self._switch_timeout = _seconds_env(_SWITCH_TIMEOUT_ENV, _DEFAULT_SWITCH_TIMEOUT_S)
        self._cancel_grace = _seconds_env(_CANCEL_GRACE_ENV, _DEFAULT_CANCEL_GRACE_S)
        # queued and running requests by id, until their outcome is collected
        self._requests: dict[str, _Entry] = {}
        self._queues: dict[str, deque[_Entry]] = {}
        self._running: dict[str, _Entry] = {}
        self._drainers: dict[str, asyncio.Task] = {}
        self._routing: dict[str, _Routing] = {}
        # per gateway: held while a commit writes the store, so a rollback reads the version it lands
        self._version_locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        # nanosecond clock, so a restarted deploy coordinator never repeats a routing seq
        self._seq = time.time_ns()
        self._recovery: asyncio.Task | None = None
        self._tasks: set[asyncio.Task] = set()

    async def acquire(self, key: str, holder: dict) -> str | None:
        """Grants node *key*'s deploy lease to *holder* (app, deployment, replica, label) and stores it.
        None when granted, else what holds the node up."""
        if not self._leases_loaded.done():
            return "deploy lease service starting"
        lease = _Lease(**holder)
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

    async def _load_leases(self) -> None:
        """Reads back the stored deploy leases, retrying until the store answers."""
        while True:
            try:
                keys = await self._store.list_async(_LEASE_NAMESPACE)
                for key in keys:
                    value = await self._store.get_async(key)
                    if not isinstance(value, dict):
                        continue
                    try:
                        self._leases[key.removeprefix(f"{_LEASE_NAMESPACE}/")] = _Lease(**value)
                    except TypeError:
                        logger.warning("Ignoring an unreadable deploy lease at %s: %r", key, value)
                return
            except Exception as e:
                logger.warning("Could not read the deploy leases, retrying: %s", e)
                await asyncio.sleep(POLL_SECONDS)

    async def _watch_replicas_forever(self) -> None:
        await self._leases_loaded
        while True:
            await asyncio.sleep(_WATCH_SECONDS)
            await self._watch_replicas()

    async def _watch_replicas(self) -> None:
        """Reads Serve's replicas once, checks the deploy leases against them, counts the replicas that died
        while loading and stops the apps at their limit."""
        starts = dict(self._request_starts)
        snapshot = await self._read_serve()
        if snapshot is None:
            return
        await self._check_leases(snapshot.replica_states())
        # The decisions and the stops' registration run with no await between them, so `_drain` waits for
        # every delete it could race.
        for stop in self._deaths.observe(snapshot, in_flight=lambda app: self._in_flight(app, starts)):
            self._stop(stop)

    async def _read_serve(self) -> ServeSnapshot | None:
        try:
            snapshot = await asyncio.to_thread(read_serve_snapshot)
        except Exception as e:
            if not self._serve_unreadable:
                logger.warning("Could not read Serve's replicas; retrying every %.0f s: %s", _WATCH_SECONDS, e)
            self._serve_unreadable = True
            return None
        if self._serve_unreadable:
            logger.info("Serve's replicas can be read again")
        self._serve_unreadable = False
        return snapshot

    def _in_flight(self, app: str, starts: dict[str, int]) -> bool:
        """Whether a deploy request owns *app*, or may since *starts* was taken; every app is until the
        start-up rollback has run."""
        if self._recovery is None or not self._recovery.done():
            return True
        parsed = parse_gateway_app_name(app)
        assert parsed is not None
        gateway = parsed[0]
        if self._request_starts.get(gateway, 0) != starts.get(gateway, 0):
            return True
        entry = self._running.get(gateway)
        return entry is not None and (entry.apps is None or app in entry.apps)

    def _stop(self, stop: Stop) -> None:
        """Deletes *stop*'s app; its deaths are dropped once Serve lists it deleting."""
        tasks = self._stopping[stop.gateway]
        if any(task.get_name() == stop.app for task in tasks):
            return
        logger.error(
            "Stopping %s on gateway %s: %d of its replicas died before running (limit %d, 3 per replica); "
            "last: %s. It stays configured and answers 503; 'mship deploy' brings it back.",
            stop.app,
            stop.gateway,
            stop.count,
            stop.limit,
            stop.reason,
        )
        STOPS_TOTAL.inc(tags={"gateway": stop.gateway, "name": stop.name, "kind": stop.kind})
        task = asyncio.create_task(self._delete(stop.app), name=stop.app)
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    async def _delete(self, app: str) -> None:
        try:
            await asyncio.to_thread(serve.delete, app, _blocking=False)
        except Exception as e:
            logger.warning("Could not delete %s; retrying at the next check: %s", app, e)

    async def _check_leases(self, states: dict[tuple[str, str, str], str]) -> None:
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
            await self._release(key, lease)

    async def _release(self, key: str, lease: _Lease) -> None:
        # the store key goes first, so a grant during the delete is refused rather than deleted
        try:
            await self._store.delete_async(_lease_key(key))
        except Exception as e:
            logger.warning("Could not delete the deploy lease on node %s from the store: %s", key, e)
        if self._leases.get(key) == lease:
            del self._leases[key]
        self._unlisted.pop(key, None)

    async def submit(self, request: DeployRequest) -> dict:
        """Queues *request* on its gateway. Returns its id, the request it waits behind, and a ref to its outcome."""
        request.id = random_uuid()[:12]
        entry = _Entry(request)
        self._requests[request.id] = entry
        queue = self._queues.setdefault(request.gateway, deque())
        running = self._running.get(request.gateway)
        behind = queue[-1].request.id if queue else (running.request.id if running else None)
        queue.append(entry)
        if request.gateway not in self._drainers:
            self._drainers[request.gateway] = asyncio.create_task(self._drain(request.gateway))
        logger.info(
            "Deploy %s queued on gateway %s (%s, %s)", request.id, request.gateway, request.mode, request.strategy
        )
        entry.outcome = self._self().wait.remote(request.id)
        return {"id": request.id, "behind": behind, "outcome": entry.outcome}

    async def wait(self, request_id: str) -> dict:
        """The request's outcome, once it has finished."""
        entry = self._requests[request_id]
        try:
            return await asyncio.shield(entry.done)
        finally:
            self._requests.pop(request_id, None)

    async def cancel(self, request_id: str) -> dict:
        """Drops a queued request, or rolls back a running one that hasn't committed. Returns whether it did,
        a message saying what happened and, when it did, a ref to the request's outcome."""
        entry = self._requests.get(request_id)
        if entry is None or entry.done.done():
            return {"cancelled": False, "message": f"no queued or running deploy {request_id}"}
        if entry.state == "queued":
            self._queues[entry.request.gateway].remove(entry)
            DEPLOY_REQUESTS_TOTAL.inc(tags={"gateway": entry.request.gateway, "outcome": "cancelled"})
            entry.done.set_result(_outcome(entry, "cancelled", "cancelled before it started"))
            logger.info("Deploy %s cancelled before it started", request_id)
            return {"cancelled": True, "message": f"deploy {request_id} cancelled", "outcome": entry.outcome}
        if entry.state in ("committing", "retiring"):
            return {"cancelled": False, "message": f"deploy {request_id} is already committed and can't be cancelled"}
        if entry.state == "rolling_back" and not entry.cancelled:
            return {"cancelled": False, "message": f"deploy {request_id} failed and is already being rolled back"}
        if not entry.cancelled:
            entry.cancelled = True
            logger.info("Cancelling deploy %s", request_id)
            self._spawn(self._kill_unless_seen(entry))
        return {
            "cancelled": True,
            "message": f"deploy {request_id} is being cancelled and rolled back",
            "outcome": entry.outcome,
        }

    async def is_cancelled(self, request_id: str) -> bool:
        entry = self._requests.get(request_id)
        if entry is None:
            return True
        if entry.cancelled:
            entry.cancel_seen = True
        return entry.cancelled

    async def rolling_back(self, request_id: str, gateway_name: str) -> None:
        """Marks the running request as rolling back; a later switch or commit is refused, and so is a first cancel."""
        entry = self._running.get(gateway_name)
        if entry is not None and entry.request.id == request_id:
            entry.state = "rolling_back"
            entry.apps = None

    async def switch(self, request_id: str, gateway_name: str, served: Served) -> int:
        """Routes the gateway by *served* while the request confirms its replicas follow; returns the routing seq."""
        entry = self._running_entry(request_id, gateway_name)
        entry.state = "switching"
        entry.switched = True
        self._routing[gateway_name] = _routing(self._next_seq(), served, gateway_name)
        logger.info("Deploy %s: switching gateway %s to its new models", request_id, gateway_name)
        return self._routing[gateway_name].seq

    async def diff(self, request_id: str, gateway_name: str) -> "Diff | None":
        """The running request's diff against its gateway's committed version and Serve's apps; None when
        Serve can't be read."""
        entry = self._running_entry(request_id, gateway_name)
        diff = await self._diff(entry.request)
        if diff is not None and entry.state != "rolling_back":
            entry.apps = diff.touched_apps()
        return diff

    async def rollback_diff(self, gateway_name: str) -> "Diff | None":
        """The diff that takes the gateway's apps back to its committed version; None when Serve can't be read."""
        return await self._diff(DeployRequest(gateway_name, "bare", "blue_green", None, {}))

    async def _diff(self, request: DeployRequest) -> "Diff | None":
        from modelship.deploy.diff import build_diff
        from modelship.deploy.strategy import serve_apps

        async with self._version_locks[request.gateway]:
            committed = await self._committed_version(request.gateway)
        try:
            apps = await asyncio.to_thread(serve_apps)
        except Exception:
            logger.debug("Could not read Serve's apps", exc_info=True)
            return None
        return build_diff(request, committed.served if committed is not None else None, apps, self._secrets)

    async def secret(self, name: str) -> str | None:
        """The secrets file's value for *name*, as it reads now; None when it has none. Only the Responses app's
        replicas ask, for the secrets their configured servers name."""
        return self._secrets.value(name)

    async def secrets_file(self) -> str:
        """The path of the secrets file this coordinator reads; `get_or_create_coordinator` compares it."""
        return self._secrets.path

    async def reset_routing(self, gateway_name: str) -> int:
        """Routes the gateway by its committed version again; returns the routing seq."""
        async with self._version_locks[gateway_name]:
            committed = await self._committed_version(gateway_name)
        served = committed.served if committed is not None else None
        current = self._routing.get(gateway_name)
        if current is None or current.served != served:
            self._routing[gateway_name] = _routing(self._next_seq(), served, gateway_name)
        return self._routing[gateway_name].seq

    async def commit(self, request_id: str, gateway_name: str, served: Served) -> int | None:
        """Writes *served* as the gateway's next version; None, writing nothing, for a cancelled request."""
        entry = self._running_entry(request_id, gateway_name)
        if entry.cancelled:
            return None
        entry.state = "committing"
        async with self._version_locks[gateway_name]:
            version = await asyncio.to_thread(commit_version, self._store, gateway_name, served)
        entry.state = "retiring"
        logger.info("Deploy %s committed version %d of gateway %s", request_id, version.number, gateway_name)
        return version.number

    async def routing_versions(self, gateway_names: list[str]) -> dict[str, dict]:
        """Each gateway's routing version (`_routing_version`); empty tables and no Responses app without a committed
        version."""
        self._start_recovery()
        versions = {}
        for name in gateway_names:
            if name not in self._routing:
                committed = await self._committed_version(name)
                served = committed.served if committed is not None else None
                self._routing.setdefault(name, _routing(self._next_seq(), served, name))
            versions[name] = _routing_version(self._routing[name], name)
        return versions

    async def cluster_settings(self) -> dict:
        """The cluster-wide and state-store env vars and gateway sizing `mship start` created this actor with,
        and Serve's LoggingConfig at its level."""
        return {
            "env": cluster_env_vars() | state_store_env_var(),
            "serve_logging_config": serve_logging_config(),
            "gateway_sizing": gateway_sizing(),
        }

    def _running_entry(self, request_id: str, gateway_name: str) -> _Entry:
        entry = self._running.get(gateway_name)
        if entry is None or entry.request.id != request_id:
            raise ValueError(f"deploy {request_id} is not running on gateway {gateway_name}")
        if entry.state == "rolling_back":
            raise ValueError(f"deploy {request_id} is being rolled back")
        return entry

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _self(self):
        return ray.get_runtime_context().current_actor

    def _spawn(self, coro) -> None:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _committed_version(self, gateway_name: str) -> Version | None:
        committed, _ = await asyncio.to_thread(read_versions, self._store, gateway_name)
        return committed

    async def _drain(self, gateway_name: str) -> None:
        """Runs the gateway's queued requests one at a time."""
        queue = self._queues[gateway_name]
        try:
            self._start_recovery()
            assert self._recovery is not None
            await asyncio.shield(self._recovery)
            while queue:
                entry = queue.popleft()
                self._request_starts[gateway_name] += 1
                self._running[gateway_name] = entry
                entry.state = "applying"
                try:
                    # A request's diff is built only after the deletes the coordinator issued on its gateway have
                    # reached Serve.
                    await asyncio.gather(*self._stopping[gateway_name], return_exceptions=True)
                    outcome = await self._apply(entry)
                except Exception as e:
                    logger.exception("Deploy %s failed", entry.request.id)
                    outcome = _outcome(entry, "failed", f"{type(e).__name__}: {e}")
                finally:
                    del self._running[gateway_name]
                DEPLOY_REQUESTS_TOTAL.inc(tags={"gateway": gateway_name, "outcome": outcome["state"]})
                for action, count in outcome["actions"].items():
                    DEPLOY_MODELS_CHANGED_TOTAL.inc(count, tags={"gateway": gateway_name, "action": action})
                entry.done.set_result(outcome)
        finally:
            del self._drainers[gateway_name]

    async def _apply(self, entry: _Entry) -> dict:
        from modelship.deploy.worker import create_worker

        gateway = entry.request.gateway
        entry.worker = create_worker(self._self())
        try:
            return await entry.worker.run.remote(entry.request, self._switch_timeout)
        except RayActorError as e:
            logger.warning(
                "Deploy %s's worker stopped while %s; rolling back gateway %s", entry.request.id, entry.state, gateway
            )
            switching = entry.switched and entry.state != "retiring"
            if entry.state not in ("committing", "retiring"):
                # refuses a switch or commit the dead worker sent before it died
                entry.state = "rolling_back"
            entry.apps = None
            await self._roll_back(gateway, switching=switching)
            # after the rollback, which waits out a commit in flight
            if entry.state == "retiring":
                return _outcome(entry, "succeeded", "")
            if entry.cancelled:
                return _outcome(entry, "cancelled", "cancelled")
            return _outcome(entry, "failed", f"the deploy worker died: {e}")
        finally:
            _kill(entry.worker)

    async def _roll_back(self, gateway_name: str, switching: bool) -> None:
        """Routes the gateway back to its committed version and deletes the apps that version doesn't name."""
        from modelship.deploy.worker import create_worker

        worker = create_worker(self._self())
        try:
            await worker.roll_back.remote(gateway_name, switching, self._switch_timeout)
        except Exception:
            logger.exception("Could not roll back gateway %s; the next deploy to it deletes what's left", gateway_name)
        finally:
            _kill(worker)

    async def _kill_unless_seen(self, entry: _Entry) -> None:
        await asyncio.sleep(self._cancel_grace)
        if (
            not entry.cancel_seen
            and entry.state != "rolling_back"
            and not entry.done.done()
            and entry.worker is not None
        ):
            logger.warning(
                "Deploy %s did not stop within %.0f s; killing its worker", entry.request.id, self._cancel_grace
            )
            _kill(entry.worker)

    def _start_recovery(self) -> None:
        if self._recovery is None:
            self._recovery = asyncio.create_task(self._recover())

    async def _recover(self) -> None:
        """Rolls every gateway with model apps back to its committed version."""
        try:
            apps = await asyncio.to_thread(lambda: list(serve.status().applications))
            gateways = sorted({parsed[0] for name in apps if (parsed := parse_gateway_app_name(name)) is not None})
            await asyncio.gather(*(self._roll_back(gateway, switching=True) for gateway in gateways))
        except Exception:
            logger.exception("Could not check for leftover deployments")

    async def report_replica_death(self, deployment_name: str, replica_ceiling: int, reason: str, replica: str) -> None:
        """Count *replica*'s backend death against `deployment_name`; at 3 times `replica_ceiling` a deploy bringing
        it up fails, and the app is stopped once no request owns it. The reporting replica exits whatever this
        returns."""
        if (tags := _model_tags(deployment_name)) is not None:
            BACKEND_DEATHS_TOTAL.inc(tags=tags)
        deaths, limit = self._deaths.record_reported_death(deployment_name, replica, replica_ceiling, reason)
        if deaths < limit:
            logger.warning("Replica death %d of %d for %s: %s", deaths, limit, deployment_name, reason)
        else:
            logger.error("%s's backend has died %d time(s); last: %s", deployment_name, deaths, reason)

    async def crash_looping(self, deployment_names: list[str]) -> dict[str, str]:
        """Each of *deployment_names* at its death limit, with its last death's reason."""
        return self._deaths.crash_looping(deployment_names)

    async def forget_deaths(self, deployment_names: list[str]) -> None:
        self._deaths.forget(deployment_names)

    def report_load_failure(
        self,
        deployment_name: str,
        loader: str,
        reason: str,
        fatal: bool,
        replica: str,
        refused: bool = False,
    ) -> None:
        """Counts a replica's failed load; a fatal reason is kept for the worker, and a sizing refusal
        (*refused*) excuses *replica*'s death from the death count."""
        if (tags := _model_tags(deployment_name)) is not None:
            MODEL_LOAD_FAILURES_TOTAL.inc(tags={**tags, "loader": loader, "fatal": str(fatal).lower()})
        if fatal:
            self._fatal_errors[deployment_name] = reason
        self._deaths.note_load_failure(replica, reason, refused)

    async def replica_initialised(self, deployment_name: str, replica: str) -> None:
        """*replica* finished loading: its death is no load death, and the node lease it holds is freed."""
        self._deaths.note_initialised(replica)
        for key, lease in list(self._leases.items()):
            if lease.app == deployment_name and lease.replica == replica:
                await self._release(key, lease)

    def replica_stopping(self, deployment_name: str, replica: str) -> None:
        """Serve is stopping *replica*: a death it reports nothing else about is Serve's doing."""
        self._deaths.note_stopping(replica)

    def pop_fatal_error(self, deployment_name: str) -> str | None:
        return self._fatal_errors.pop(deployment_name, None)


def find_coordinator() -> Any:
    """The deploy coordinator's handle, or None when nothing has created it yet."""
    try:
        return ray.get_actor(COORDINATOR_ACTOR_NAME, namespace=COORDINATOR_NAMESPACE)
    except ValueError:
        return None


def get_or_create_coordinator():
    """Return the cluster-wide deploy coordinator handle, creating it on the head node if absent. One kept from an
    earlier head (a Redis-backed GCS) that reads another secrets file is replaced, since its path came from the
    runtime_env it was created with, which a restart keeps."""
    # resolved here, where `mship start --secrets-file` and MSHIP_HOME apply
    path = secrets_path()
    handle = _coordinator_actor(path)
    kept = ray.get(handle.secrets_file.remote())
    if kept == path:
        return handle
    logger.info(
        "Replacing the deploy coordinator kept from the last head: it reads secrets file %s, not %s", kept, path
    )
    _kill(handle)
    _wait_until_gone()
    return _coordinator_actor(path)


def _coordinator_actor(secrets_file: str):
    return DeployCoordinator.options(
        name=COORDINATOR_ACTOR_NAME,
        namespace=COORDINATOR_NAMESPACE,
        get_if_exists=True,
        lifetime="detached",
        num_cpus=0,
        max_restarts=-1,
        runtime_env=shared_actor_runtime_env(
            build_env_vars(DEPLOY_COORDINATOR_ENV_VARS + GATEWAY_SIZING_ENV_VARS)
            | cluster_env_vars()
            | state_store_env_var()
            | {SECRETS_FILE_ENV: secrets_file}
        ),
        **head_node_options(),
    ).remote()


def _wait_until_gone() -> None:
    """Wait for a killed coordinator's name to be released, so the next create makes a new actor."""
    deadline = time.monotonic() + _NAME_RELEASE_TIMEOUT_S
    while find_coordinator() is not None:
        if time.monotonic() > deadline:
            raise RuntimeError(f"The killed deploy coordinator still holds its name after {_NAME_RELEASE_TIMEOUT_S} s")
        time.sleep(0.1)
