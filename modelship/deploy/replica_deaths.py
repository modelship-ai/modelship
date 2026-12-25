"""Counts how often the replicas of each model, pipeline and Responses app die before running, and decides which
apps to stop.

Used by the deploy coordinator. Serve gives up on a deployment by itself only until one of its replicas has run;
after that it restarts a replica that dies in its constructor forever, so the deploy coordinator stops an app no
request owns once `DEATHS_PER_REPLICA` times its replica ceiling of its replicas died before running.

Serve counts the failed starts itself (`replica_listing.py` reads its count): a load that raised, crashed, was killed
(e.g. out of memory) or was lost with its node, but no replica Serve stopped while it loaded. It restarts that count
once every target replica runs. An app's deaths are Serve's count, changed in three ways:

- a sizing refusal (`ModelNotSizedError`), which the replica reports, is left out: it is retried until it fits;
- a failed start while a running deploy request owns the app is left out, since the request's worker owns it. So is
  one from before the deploy coordinator started, since its refusals are unknown;
- a backend death a replica reports after it finished loading is added. One reported while loading is a failed start
  already.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

from modelship.deploy.replica_listing import ListedDeployment, ServeSnapshot
from modelship.logging import get_logger
from modelship.utils.config_schema import app_kind, parse_gateway_app_name

logger = get_logger("replica_deaths")

DEATHS_PER_REPLICA = 3

_DELETING = "DELETING"
_DEPLOY_FAILED = "DEPLOY_FAILED"
# Serve's own word that every target replica runs
_HEALTHY = "HEALTHY"
_ACTOR_DIED = ("ActorDiedError", "ray.exceptions.ActorDiedError")
_UNREPORTED = "exited without reporting an error (crashed, killed, e.g. out of memory, or lost with its node)"


@dataclass
class _AppDeaths:
    limit: int = DEATHS_PER_REPLICA
    # Serve's count of failed starts at the last read, and the part of it that isn't counted here
    serve_count: int = 0
    uncounted: int = 0
    # the sizing refusals in the rest of it
    refused: int = 0
    # the replicas whose backend died, and whether each had finished loading
    backend: dict[str, bool] = field(default_factory=dict)
    # the last death's reason
    reason: str = ""
    # whether the next read starts the count afresh
    restart: bool = False
    # whether reaching the limit while a request owns the app was logged
    owned_logged: bool = False

    @property
    def count(self) -> int:
        failed_starts = self.serve_count - self.uncounted - self.refused
        # A refusal is reported just before Serve counts it.
        return max(failed_starts, 0) + sum(self.backend.values())

    def read(self, serve_count: int) -> None:
        """Takes Serve's count of failed starts as of this read."""
        if serve_count < self.serve_count:
            # Serve restarted its count since the last read; which refusals came after that is unknown.
            self.uncounted = 0
            self.refused = min(self.refused, serve_count)
        self.serve_count = serve_count

    def start_from(self, serve_count: int) -> None:
        """Leaves out every failed start Serve has counted so far."""
        self.serve_count = self.uncounted = serve_count
        self.refused = 0
        self.restart = False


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
        self._apps: dict[str, _AppDeaths] = {}
        # the replicas that finished loading, while Serve lists them
        self._loaded: set[str] = set()
        self._first_read = True

    def observe(self, snapshot: ServeSnapshot, in_flight: Callable[[str], bool]) -> list[Stop]:
        """Takes the failed starts *snapshot* shows; the apps to stop, none of them *in_flight*."""
        stops = []
        apps: set[str] = set()
        for listed in snapshot.deployments:
            if parse_gateway_app_name(listed.app) is None or listed.app_status == _DELETING:
                continue
            apps.add(listed.app)
            deaths = self._apps.setdefault(listed.app, _AppDeaths())
            deaths.limit = _limit(listed.ceiling)
            owned = in_flight(listed.app)
            self._read(listed, deaths, owned)
            if (stop := self._stop(listed, deaths, owned)) is not None:
                stops.append(stop)
        self._first_read = False
        self._apps = {app: deaths for app, deaths in self._apps.items() if app in apps}
        self._loaded &= {replica for _, _, replica in snapshot.replica_states()}
        return stops

    def note_initialised(self, replica: str) -> None:
        self._loaded.add(replica)

    def note_refusal(self, app: str) -> None:
        """A replica of *app* refused to load because the model doesn't fit its node."""
        self._apps.setdefault(app, _AppDeaths()).refused += 1

    def record_backend_death(self, app: str, replica: str, ceiling: int, reason: str) -> tuple[int, int]:
        """Counts *replica*'s reported backend death, in flight too: a request's worker reads the count.
        Returns the app's count of backend deaths and its limit."""
        deaths = self._apps.setdefault(app, _AppDeaths())
        deaths.limit = _limit(ceiling)
        if replica not in deaths.backend:
            deaths.backend[replica] = replica in self._loaded
            deaths.reason = reason
        return len(deaths.backend), deaths.limit

    def crash_looping(self, apps: list[str]) -> dict[str, str]:
        """Each of *apps* whose backend deaths reached its limit, with the last death's reason."""
        return {
            app: deaths.reason
            for app in apps
            if (deaths := self._apps.get(app)) is not None and len(deaths.backend) >= deaths.limit
        }

    def forget(self, apps: list[str]) -> None:
        """Restarts the count of each of *apps*."""
        for app in apps:
            if app in self._apps:
                self._apps[app] = _AppDeaths(restart=True)

    def _read(self, listed: ListedDeployment, deaths: _AppDeaths, owned: bool) -> None:
        """Updates *deaths* from Serve's count of failed starts."""
        before = deaths.count
        if listed.status == _HEALTHY:
            if before:
                logger.debug("%s has all its replicas running; its death count restarts", listed.app)
            deaths.backend.clear()
            deaths.owned_logged = False
            deaths.start_from(listed.failed_starts)
        elif self._first_read or deaths.restart or owned:
            deaths.start_from(listed.failed_starts)
        else:
            deaths.read(listed.failed_starts)
            if deaths.count > before:
                deaths.reason = _failed_start_reason(listed.last_failure)
                logger.warning(
                    "%s: %d of its replicas died before running (limit %d); last: %s",
                    listed.app,
                    deaths.count,
                    deaths.limit,
                    deaths.reason,
                )

    def _stop(self, listed: ListedDeployment, deaths: _AppDeaths, owned: bool) -> Stop | None:
        # Serve starts no more replicas of a DEPLOY_FAILED app by itself.
        if deaths.count < deaths.limit or listed.app_status == _DEPLOY_FAILED:
            return None
        app = listed.app
        if owned:
            if not deaths.owned_logged:
                logger.info("%s has reached its limit of %d replica deaths; a deploy owns it", app, deaths.limit)
                deaths.owned_logged = True
            return None
        parsed, kind = parse_gateway_app_name(app), app_kind(app)
        assert parsed is not None and kind is not None
        return Stop(app, parsed[0], parsed[1], kind.value, deaths.count, deaths.limit, deaths.reason)


def _failed_start_reason(message: str | None) -> str:
    """The error in Serve's *message* on a failed start: a traceback's last line. A replica that died without raising
    leaves only Ray's `ActorDiedError`, whose own text says nothing of the cause."""
    lines = (message or "").strip().splitlines()
    if not lines or any(line.startswith(_ACTOR_DIED) for line in lines):
        return _UNREPORTED
    return lines[-1].strip()
