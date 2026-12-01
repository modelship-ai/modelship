"""Counts each model's and pipeline's replicas that die before running, and decides which apps to stop.

Used by the deploy coordinator. A replica counts once, whether its backend death is reported or its death is seen
in Serve's list. Serve gives up on a deployment by itself only until one of its replicas has run; after that it
restarts a replica that dies in its constructor forever, so the deploy coordinator stops an app no request owns
once `DEATHS_PER_REPLICA` times its replica ceiling of its replicas died.

A death seen in Serve's list is not counted when the replica:
- was seen running, or was recovered after a Serve controller restart;
- was stopped at the read its deployment's target dropped (a scale-down);
- was lost with its node, or stopped on a draining one;
- belongs to an app a running deploy request owns;
- reported a sizing refusal (`ModelNotSizedError`), which is retried until it fits.

The count resets once every target replica of the app runs.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum

from modelship.deploy.replica_listing import ListedDeployment, ListedReplica, ServeSnapshot
from modelship.logging import get_logger
from modelship.utils.config_schema import parse_gateway_app_name, parse_pipeline_app_name

logger = get_logger("replica_deaths")

DEATHS_PER_REPLICA = 3

_STARTING = "STARTING"
_STARTED_STATES = frozenset({"RUNNING", "UPDATING", "PENDING_MIGRATION"})
_RECOVERING = "RECOVERING"
_STOPPING = "STOPPING"
_DELETING = "DELETING"
_DEPLOY_FAILED = "DEPLOY_FAILED"
_UNREPORTED = "exited without reporting an error (killed, e.g. out of memory, or crashed)"


class Lifecycle(Enum):
    """What this deploy coordinator saw of a live replica."""

    STARTING = "starting"
    # its constructor finished
    STARTED = "started"
    # seen RECOVERING and never started: its state before a Serve controller restart is unknown
    RECOVERED = "recovered"


@dataclass
class _AppDeaths:
    limit: int = DEATHS_PER_REPLICA
    # replica ids
    counted: set[str] = field(default_factory=set)
    # the last counted death's reason
    reason: str = ""
    # the last reported load failure, not yet matched to a death
    pending_reason: str | None = None
    # replicas that reported a sizing refusal
    refused: set[str] = field(default_factory=set)
    # whether reaching the limit while a request owns the app was logged
    owned_logged: bool = False

    def count(self, replica: str, reason: str) -> None:
        self.counted.add(replica)
        self.reason = reason

    def reset(self) -> None:
        self.counted.clear()
        self.reason = ""
        self.owned_logged = False


@dataclass(frozen=True)
class Stop:
    app: str
    gateway: str
    # the model's or pipeline's name
    name: str
    # model | pipeline
    kind: str
    count: int
    limit: int
    reason: str


def _limit(ceiling: int) -> int:
    return DEATHS_PER_REPLICA * max(ceiling, 1)


class ReplicaDeaths:
    """Per-app counts of replicas that died before running; see the module docstring."""

    def __init__(self):
        self._lifecycles: dict[str, Lifecycle] = {}
        # dead replica ids already classified, counted or not
        self._judged: set[str] = set()
        # (app, deployment) -> target_num_replicas at the last read
        self._targets: dict[tuple[str, str], int] = {}
        self._apps: dict[str, _AppDeaths] = {}
        # the first read only marks what's already dead as judged
        self._baselined = False
        self._nodes_unknown = False

    def observe(self, snapshot: ServeSnapshot, in_flight: Callable[[str], bool]) -> list[Stop]:
        """Counts the load deaths *snapshot* shows; the apps to stop, none of them *in_flight*."""
        baseline = not self._baselined
        self._baselined = True
        nodes_known = self._check_nodes(snapshot)
        listed_ids: set[str] = set()
        unhealthy: set[str] = set()
        apps: set[str] = set()
        for listed in snapshot.deployments:
            if parse_gateway_app_name(listed.app) is None:
                continue
            listed_ids |= {replica.replica for replica in (*listed.replicas, *listed.dead)}
            if listed.app_status == _DELETING:
                # A deleted app's dead replicas never count, should Serve keep its list for a resubmit.
                self._apps.pop(listed.app, None)
                self._judged |= {replica.replica for replica in listed.dead}
                continue
            apps.add(listed.app)
            deaths = self._apps.setdefault(listed.app, _AppDeaths())
            deaths.limit = _limit(listed.ceiling)
            self._observe_deployment(listed, deaths, baseline, nodes_known, snapshot, in_flight)
            if not _healthy(listed):
                unhealthy.add(listed.app)
        stops = []
        for app in sorted(apps):
            deaths = self._apps[app]
            if app not in unhealthy and deaths.counted:
                logger.debug("%s has all its replicas running; its death count restarts", app)
                deaths.reset()
            if (stop := self._stop(app, deaths, snapshot, in_flight)) is not None:
                stops.append(stop)
        self._prune(listed_ids, apps)
        return stops

    def record_reported_death(self, app: str, replica: str, ceiling: int, reason: str) -> tuple[int, int]:
        """Counts *replica*'s reported backend death, in flight too: a request's worker reads the count.
        Returns the app's count and limit."""
        deaths = self._apps.setdefault(app, _AppDeaths())
        deaths.limit = _limit(ceiling)
        if replica not in deaths.counted:
            deaths.count(replica, reason)
        return len(deaths.counted), deaths.limit

    def note_load_failure(self, app: str, replica: str | None, reason: str, refused: bool) -> None:
        """Keeps a replica's reported load failure: a sizing refusal excuses its death, any other gives the
        app's next counted death its reason."""
        deaths = self._apps.setdefault(app, _AppDeaths())
        if refused:
            if replica is not None:
                deaths.refused.add(replica)
            return
        deaths.pending_reason = reason.splitlines()[0] if reason else _UNREPORTED

    def crash_looping(self, apps: list[str]) -> dict[str, str]:
        """Each of *apps* at its death limit, with its last counted death's reason."""
        return {
            app: deaths.reason
            for app in apps
            if (deaths := self._apps.get(app)) is not None and len(deaths.counted) >= deaths.limit
        }

    def forget(self, apps: list[str]) -> None:
        """Restarts the count of each of *apps*; what was seen of its replicas is kept."""
        for app in apps:
            if (deaths := self._apps.get(app)) is not None:
                deaths.reset()
                deaths.pending_reason = None

    def _check_nodes(self, snapshot: ServeSnapshot) -> bool:
        if snapshot.nodes_error is None:
            if self._nodes_unknown:
                logger.info("Ray's nodes can be read again; counting replica deaths")
            self._nodes_unknown = False
            return True
        if not self._nodes_unknown:
            logger.warning(
                "Could not read Ray's nodes; not counting replica deaths until it can: %s", snapshot.nodes_error
            )
        self._nodes_unknown = True
        return False

    def _observe_deployment(
        self,
        listed: ListedDeployment,
        deaths: _AppDeaths,
        baseline: bool,
        nodes_known: bool,
        snapshot: ServeSnapshot,
        in_flight: Callable[[str], bool],
    ) -> None:
        key = (listed.app, listed.deployment)
        previous = self._targets.get(key)
        scaled_down = previous is not None and listed.target < previous
        self._targets[key] = listed.target
        for replica in listed.replicas:
            lifecycle = self._see(replica)
            # Serve stops starting replicas first on a scale-down, so a loading one stopped now is not a death.
            if scaled_down and lifecycle in (Lifecycle.STARTING, None):
                self._judged.add(replica.replica)
            # A replica already stopping when this deploy coordinator started has an unknown past.
            if baseline and replica.state == _STOPPING:
                self._judged.add(replica.replica)
        for replica in listed.dead:
            if replica.replica in self._judged:
                continue
            if baseline or scaled_down:
                self._judged.add(replica.replica)
                continue
            if not nodes_known:
                # classified at the next read that can tell where it died
                continue
            self._judged.add(replica.replica)
            self._judge(listed.app, replica, deaths, snapshot, in_flight)

    def _see(self, replica: ListedReplica) -> Lifecycle | None:
        lifecycle = self._lifecycles.get(replica.replica)
        if replica.state in _STARTED_STATES:
            lifecycle = Lifecycle.STARTED
        elif replica.state == _RECOVERING and lifecycle is not Lifecycle.STARTED:
            lifecycle = Lifecycle.RECOVERED
        elif replica.state == _STARTING and lifecycle is None:
            lifecycle = Lifecycle.STARTING
        if lifecycle is not None:
            self._lifecycles[replica.replica] = lifecycle
        return lifecycle

    def _judge(
        self,
        app: str,
        replica: ListedReplica,
        deaths: _AppDeaths,
        snapshot: ServeSnapshot,
        in_flight: Callable[[str], bool],
    ) -> None:
        """Counts *replica*'s death unless one of the module docstring's exclusions applies."""
        # A STARTED replica finished its constructor, so its death is not a load death.
        if self._lifecycles.get(replica.replica) not in (None, Lifecycle.STARTING):
            return
        if replica.node_id not in snapshot.alive_nodes:
            logger.info("%s: replica %s was lost with its node %s; not counted", app, replica.replica, replica.node_id)
            return
        if replica.node_id in snapshot.draining_nodes:
            logger.info(
                "%s: replica %s stopped on draining node %s; not counted", app, replica.replica, replica.node_id
            )
            return
        # Only a death outside a request is acted on; the request's worker owns its apps.
        if in_flight(app) or replica.replica in deaths.counted:
            return
        if replica.replica in deaths.refused:
            logger.debug("%s: replica %s refused to load (could not be sized); not counted", app, replica.replica)
            return
        reason = deaths.pending_reason or _UNREPORTED
        deaths.pending_reason = None
        deaths.count(replica.replica, reason)
        logger.warning(
            "%s: replica %s died while loading on node %s (%d of %d): %s",
            app,
            replica.replica,
            replica.node_id,
            len(deaths.counted),
            deaths.limit,
            reason,
        )

    def _stop(
        self, app: str, deaths: _AppDeaths, snapshot: ServeSnapshot, in_flight: Callable[[str], bool]
    ) -> Stop | None:
        if len(deaths.counted) < deaths.limit:
            return None
        # Serve starts no more replicas of a DEPLOY_FAILED app by itself.
        if any(listed.app == app and listed.app_status == _DEPLOY_FAILED for listed in snapshot.deployments):
            return None
        if in_flight(app):
            if not deaths.owned_logged:
                logger.info("%s has reached its limit of %d replica deaths; a deploy owns it", app, deaths.limit)
                deaths.owned_logged = True
            return None
        parsed = parse_gateway_app_name(app)
        assert parsed is not None
        kind = "pipeline" if parse_pipeline_app_name(app) is not None else "model"
        return Stop(app, parsed[0], parsed[1], kind, len(deaths.counted), deaths.limit, deaths.reason)

    def _prune(self, listed_ids: set[str], apps: set[str]) -> None:
        """Drops what this snapshot no longer lists."""
        self._lifecycles = {replica: seen for replica, seen in self._lifecycles.items() if replica in listed_ids}
        self._judged &= listed_ids
        self._targets = {key: target for key, target in self._targets.items() if key[0] in apps}
        self._apps = {app: deaths for app, deaths in self._apps.items() if app in apps}
        for deaths in self._apps.values():
            deaths.refused &= listed_ids


def _healthy(listed: ListedDeployment) -> bool:
    """Every target replica runs and none is loading; a target of 0 counts as healthy."""
    running = sum(replica.state == "RUNNING" for replica in listed.replicas)
    return running >= listed.target and not any(replica.state == _STARTING for replica in listed.replicas)
