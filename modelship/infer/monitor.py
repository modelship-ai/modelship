"""Which of the replicas this process's calls came through are still alive.

A call's work in another replica is never stopped when the replica that sent it dies: Ray leaves an actor call running
when its caller is gone, and Serve's own cancel is sent by the caller. So a replica asks: one `Monitor` per process
pings each caller that has calls here once a second (`__ray_ready__`, answered outside the caller's event loop), and
sets that caller's event when Ray answers `ActorDiedError`, which it reports only for an actor that is gone for good;
Serve never reuses a replica id. Any other answer, a slow or unreachable caller or a head restarting, is unknown and
asked again at the next tick. `Scope` (`scope.py`) is what a call watches its callers through.
"""

import asyncio
import contextlib
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass
from typing import Any, cast

from ray.actor import ActorHandle
from ray.exceptions import ActorDiedError

from modelship.infer.callers import Caller
from modelship.logging import get_logger

logger = get_logger("monitor")

PING_INTERVAL_S = 1.0
# a ping unanswered this long is unknown, as an unreachable caller's is; the next tick asks again
_PING_TIMEOUT_S = 30.0
# the dead callers remembered, so a call that arrives after its caller died is stopped at once
_DEAD_KEPT = 1024

Ping = Callable[[ActorHandle], Awaitable[Any]]


async def _ray_ready(handle: ActorHandle) -> None:
    # every actor has the method; Ray's stubs don't declare it
    await cast(Any, handle).__ray_ready__.remote()


@dataclass
class _Watched:
    caller: Caller
    died: asyncio.Event
    watchers: int = 0
    # the ping in flight; at most one per caller, so a slow caller never queues them up
    pinging: asyncio.Task | None = None


class Monitor:
    """This process's view of its callers: `watch` gives the event a caller's death sets. Every call from one caller
    shares its event and its one ping a second, and the pings of every caller go out in the same tick."""

    def __init__(self, ping: Ping = _ray_ready, interval_s: float = PING_INTERVAL_S):
        self._ping = ping
        self._interval_s = interval_s
        # replica id -> what this process watches of it, while any call watches it
        self._watched: dict[str, _Watched] = {}
        self._dead: OrderedDict[str, None] = OrderedDict()
        self._ticker: asyncio.Task | None = None

    @contextlib.contextmanager
    def watch(self, caller: Caller) -> Iterator[asyncio.Event]:
        """The event set once *caller* has died, watched while the block runs; already set for a caller known dead."""
        if caller.replica in self._dead:
            died = asyncio.Event()
            died.set()
            yield died
            return
        watched = self._watched.get(caller.replica)
        if watched is None:
            watched = self._watched[caller.replica] = _Watched(caller, asyncio.Event())
        watched.watchers += 1
        if self._ticker is None or self._ticker.done():
            self._ticker = asyncio.ensure_future(self._tick_forever())
        try:
            yield watched.died
        finally:
            watched.watchers -= 1
            if watched.watchers == 0 and self._watched.get(caller.replica) is watched:
                del self._watched[caller.replica]
                if watched.pinging is not None:
                    watched.pinging.cancel()

    async def _tick_forever(self) -> None:
        # ends in the same step that finds nothing watched, so a watch that starts later starts a new ticker
        while self._watched:
            await asyncio.sleep(self._interval_s)
            for watched in list(self._watched.values()):
                if watched.pinging is None or watched.pinging.done():
                    watched.pinging = asyncio.ensure_future(self._ask(watched))

    async def _ask(self, watched: _Watched) -> None:
        try:
            await asyncio.wait_for(self._ping(watched.caller.handle), _PING_TIMEOUT_S)
        except ActorDiedError:
            self._died(watched)
        except Exception as e:  # anything but a death is unknown, and asked again at the next tick
            logger.debug("caller %s didn't answer its ping: %r", watched.caller.replica, e)

    def _died(self, watched: _Watched) -> None:
        replica = watched.caller.replica
        logger.info("caller replica %s died", replica)
        self._dead[replica] = None
        while len(self._dead) > _DEAD_KEPT:
            self._dead.popitem(last=False)
        if self._watched.get(replica) is watched:
            del self._watched[replica]
        watched.died.set()


_monitor: Monitor | None = None


def process_monitor() -> Monitor:
    """This process's one Monitor."""
    global _monitor
    if _monitor is None:
        _monitor = Monitor()
    return _monitor
