"""Counts each model's and pipeline's replicas that die before running, and decides which apps to stop.

Used by the deploy coordinator. Serve gives up on a deployment by itself only until one of its replicas has run;
after that it restarts a replica that dies in its constructor forever, so the deploy coordinator stops an app no
request owns once `DEATHS_PER_REPLICA` times its replica ceiling of its replicas died before running.

A replica tells the deploy coordinator what happened to it (`replica_reports.py`): that it finished loading, that
its load failed or was refused, or that Serve is stopping it (Serve calls `__del__` on every replica it stops, even
one still in `__init__`). A replica Serve lists as dead is judged by what it told:

- finished loading: not a load death;
- a sizing refusal (`ModelNotSizedError`): not counted, retried until it fits;
- any other load failure: counted;
- stopping, and nothing else: Serve stopped it (a scale-down, a delete, a drain): not counted;
- nothing: it crashed, was killed (e.g. out of memory) or was lost with its node: counted. A load that takes its
  node down is the model's fault, and a node lost for another reason adds at most one count per app.

`GpuFirst` (`gpu_first.py`) reads whether a replica reported it finished loading (`initialised`).

A backend death a replica reports counts too, once per replica whichever way it is seen. A death in an app a
running deploy request owns is not counted, since the request's worker owns it. The count resets once Serve
reports the app's deployment HEALTHY: every target replica runs.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

from modelship.deploy.replica_listing import ListedDeployment, ListedReplica, ServeSnapshot
from modelship.logging import get_logger
from modelship.utils.config_schema import parse_gateway_app_name, parse_pipeline_app_name

logger = get_logger("replica_deaths")

DEATHS_PER_REPLICA = 3

_DELETING = "DELETING"
_DEPLOY_FAILED = "DEPLOY_FAILED"
_HEALTHY = "HEALTHY"
_UNREPORTED = "exited without reporting an error (crashed, killed, e.g. out of memory, or lost with its node)"


@dataclass
class _Reported:
    """What a replica told the deploy coordinator about itself."""

    initialised: bool = False
    # the first line of a load failure's reason
    failure: str | None = None
    refused: bool = False
    stopping: bool = False
    # whether a read listed it dead with nothing reported
    seen_silent: bool = False


@dataclass
class _AppDeaths:
    limit: int = DEATHS_PER_REPLICA
    # replica ids
    counted: set[str] = field(default_factory=set)
    # the last counted death's reason
    reason: str = ""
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
        self._reported: dict[str, _Reported] = {}
        # dead replica ids already judged, counted or not
        self._judged: set[str] = set()
        self._apps: dict[str, _AppDeaths] = {}
        # the first read only marks what's already dead as judged
        self._baselined = False

    def observe(self, snapshot: ServeSnapshot, in_flight: Callable[[str], bool]) -> list[Stop]:
        """Counts the load deaths *snapshot* shows; the apps to stop, none of them *in_flight*."""
        baseline = not self._baselined
        self._baselined = True
        listed_ids: set[str] = set()
        unhealthy: set[str] = set()
        apps: set[str] = set()
        for listed in snapshot.deployments:
            if parse_gateway_app_name(listed.app) is None:
                continue
            listed_ids |= {replica.replica for replica in (*listed.replicas, *listed.dead)}
            if listed.app_status == _DELETING or baseline:
                # A deleted app's dead replicas never count, should Serve keep its list for a resubmit.
                self._judged |= {replica.replica for replica in listed.dead}
            if listed.app_status == _DELETING:
                self._apps.pop(listed.app, None)
                continue
            apps.add(listed.app)
            deaths = self._apps.setdefault(listed.app, _AppDeaths())
            deaths.limit = _limit(listed.ceiling)
            for replica in listed.dead:
                if replica.replica not in self._judged:
                    self._judge(listed.app, replica, deaths, in_flight)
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

    def note_initialised(self, replica: str) -> None:
        self._reported.setdefault(replica, _Reported()).initialised = True

    def initialised(self, replica: str) -> bool:
        """Whether *replica* reported it finished loading."""
        reported = self._reported.get(replica)
        return reported is not None and reported.initialised

    def note_stopping(self, replica: str) -> None:
        self._reported.setdefault(replica, _Reported()).stopping = True

    def note_load_failure(self, replica: str, reason: str, refused: bool) -> None:
        reported = self._reported.setdefault(replica, _Reported())
        if refused:
            reported.refused = True
        else:
            reported.failure = reason.splitlines()[0] if reason.strip() else _UNREPORTED

    def record_reported_death(self, app: str, replica: str, ceiling: int, reason: str) -> tuple[int, int]:
        """Counts *replica*'s reported backend death, in flight too: a request's worker reads the count.
        Returns the app's count and limit."""
        deaths = self._apps.setdefault(app, _AppDeaths())
        deaths.limit = _limit(ceiling)
        if replica not in deaths.counted:
            deaths.count(replica, reason)
        return len(deaths.counted), deaths.limit

    def crash_looping(self, apps: list[str]) -> dict[str, str]:
        """Each of *apps* at its death limit, with its last counted death's reason."""
        return {
            app: deaths.reason
            for app in apps
            if (deaths := self._apps.get(app)) is not None and len(deaths.counted) >= deaths.limit
        }

    def forget(self, apps: list[str]) -> None:
        """Restarts the count of each of *apps*."""
        for app in apps:
            if (deaths := self._apps.get(app)) is not None:
                deaths.reset()

    def _judge(self, app: str, replica: ListedReplica, deaths: _AppDeaths, in_flight: Callable[[str], bool]) -> None:
        """Counts *replica*'s death unless what it reported says it isn't a load death; see the module docstring."""
        reported = self._reported.setdefault(replica.replica, _Reported())
        silent = not (reported.initialised or reported.failure or reported.refused or reported.stopping)
        if silent and not reported.seen_silent:
            # Its stopping report is sent from `__del__` without waiting, so it may land after Serve lists it dead;
            # a silent death is judged at the next read.
            reported.seen_silent = True
            return
        self._judged.add(replica.replica)
        # Only a death outside a request is acted on; the request's worker owns its apps.
        if reported.initialised or in_flight(app) or replica.replica in deaths.counted:
            return
        if reported.refused:
            logger.debug("%s: replica %s refused to load (could not be sized); not counted", app, replica.replica)
            return
        if reported.failure is None and reported.stopping:
            logger.debug("%s: replica %s was stopped by Serve while loading; not counted", app, replica.replica)
            return
        reason = reported.failure or _UNREPORTED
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
        self._reported = {replica: reported for replica, reported in self._reported.items() if replica in listed_ids}
        self._judged &= listed_ids
        self._apps = {app: deaths for app, deaths in self._apps.items() if app in apps}


def _healthy(listed: ListedDeployment) -> bool:
    """Serve's own word that every target replica runs; Serve resets its count of failed starts there too."""
    return listed.status == _HEALTHY
