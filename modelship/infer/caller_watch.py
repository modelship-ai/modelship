"""`CallerWatch`: tells the calls running in this process when a replica they came through dies.

Nothing else tells them. Ray leaves an actor call running when its caller is killed, and Serve's cancel is sent by
the caller, so a dead one sends none. So this process pings each replica its calls came through once a second
(`__ray_ready__`, which Ray answers outside the replica's event loop, so a busy replica still answers). Only
`ActorDiedError` counts as a death: Ray raises it only for an actor that is gone for good, and Serve never reuses a
replica id. Any other answer (a slow or unreachable replica, a head restarting) proves nothing, and the replica is
pinged again a second later.

A call watches its callers through `CallerGuard` (`caller_guard.py`), never through this class directly.
"""

import asyncio
import contextlib
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass, field
from typing import Any, cast

from ray.actor import ActorHandle
from ray.exceptions import ActorDiedError

from modelship.infer.callers import Caller
from modelship.logging import get_logger

logger = get_logger("callers")

PING_INTERVAL_S = 1.0
# a ping unanswered this long proves nothing, as an unreachable replica's doesn't; the next one goes out regardless
_PING_TIMEOUT_S = 30.0
# how many dead replicas are remembered, so a call that arrives after its caller died is told at once
_RECENTLY_DEAD_MAX = 1024

PingFn = Callable[[ActorHandle], Awaitable[Any]]
# told the replica id of the caller that died
OnDeath = Callable[[str], None]


async def _ping_actor(handle: ActorHandle) -> None:
    # every actor has the method; Ray's stubs don't declare it
    await cast(Any, handle).__ray_ready__.remote()


@dataclass
class _WatchedCaller:
    caller: Caller
    # one callback per call watching this caller
    on_death: list[OnDeath] = field(default_factory=list)
    # at most one ping per caller at a time, so pings never queue up behind a slow replica
    ping_in_flight: asyncio.Task | None = None


class CallerWatch:
    """Calls each watching call's callback once its caller dies. However many calls came through one replica, that
    replica gets one ping a second, and every watched replica is pinged by the same loop."""

    def __init__(self, ping: PingFn = _ping_actor, interval_s: float = PING_INTERVAL_S):
        self._ping = ping
        self._interval_s = interval_s
        # only replicas that some call is watching right now
        self._watched_by_replica_id: dict[str, _WatchedCaller] = {}
        # replica ids found dead, oldest first
        self._recently_dead: OrderedDict[str, None] = OrderedDict()
        self._ping_loop: asyncio.Task | None = None

    @contextlib.contextmanager
    def watch(self, caller: Caller, on_death: OnDeath) -> Iterator[None]:
        """Calls *on_death* with *caller*'s replica id if it dies while the block runs, or at once if it's already
        known dead."""
        replica_id = caller.replica_id
        if replica_id in self._recently_dead:
            on_death(replica_id)
            yield
            return
        watched = self._watched_by_replica_id.get(replica_id)
        if watched is None:
            watched = self._watched_by_replica_id[replica_id] = _WatchedCaller(caller)
        watched.on_death.append(on_death)
        if self._ping_loop is None or self._ping_loop.done():
            self._ping_loop = asyncio.ensure_future(self._ping_every_interval())
        try:
            yield
        finally:
            watched.on_death.remove(on_death)
            if not watched.on_death and self._watched_by_replica_id.get(replica_id) is watched:
                del self._watched_by_replica_id[replica_id]
                if watched.ping_in_flight is not None:
                    watched.ping_in_flight.cancel()

    async def _ping_every_interval(self) -> None:
        # exits in the same step that finds nothing watched, so a watch that starts afterwards starts a new loop
        while self._watched_by_replica_id:
            await asyncio.sleep(self._interval_s)
            for watched in list(self._watched_by_replica_id.values()):
                if watched.ping_in_flight is None or watched.ping_in_flight.done():
                    watched.ping_in_flight = asyncio.ensure_future(self._ping_once(watched))

    async def _ping_once(self, watched: _WatchedCaller) -> None:
        try:
            await asyncio.wait_for(self._ping(watched.caller.handle), _PING_TIMEOUT_S)
        except ActorDiedError:
            self._mark_dead(watched)
        except Exception as e:  # proves nothing; the next ping goes out a second later
            logger.debug("caller replica %s didn't answer its ping: %r", watched.caller.replica_id, e)

    def _mark_dead(self, watched: _WatchedCaller) -> None:
        replica_id = watched.caller.replica_id
        logger.info("caller replica %s died", replica_id)
        self._recently_dead[replica_id] = None
        while len(self._recently_dead) > _RECENTLY_DEAD_MAX:
            self._recently_dead.popitem(last=False)
        if self._watched_by_replica_id.get(replica_id) is watched:
            del self._watched_by_replica_id[replica_id]
        for on_death in list(watched.on_death):
            on_death(replica_id)


_shared: CallerWatch | None = None


def shared_caller_watch() -> CallerWatch:
    """The one CallerWatch every call in this process uses."""
    global _shared
    if _shared is None:
        _shared = CallerWatch()
    return _shared
