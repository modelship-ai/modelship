"""The replicas a call came through. Each replica that forwards a call adds itself (`CallContext.via`), so the callee
knows every replica its call depends on and stops it when one dies (`caller_guard.py`, `caller_watch.py`)."""

from dataclasses import dataclass

import ray
from ray import serve
from ray.actor import ActorHandle
from ray.exceptions import RaySystemError
from ray.serve.exceptions import RayServeException


@dataclass(frozen=True)
class Caller:
    """A replica a call came through: Serve's replica id, and its actor handle, which a callee pings."""

    replica_id: str
    handle: ActorHandle


_this: Caller | None = None


def this_replica() -> Caller | None:
    """This Serve replica as a caller; None outside one (a driver, a test)."""
    global _this
    if _this is None:
        try:
            replica = serve.get_replica_context().replica_id.unique_id
            handle = ray.get_runtime_context().current_actor
        except (RayServeException, RaySystemError, RuntimeError):
            return None
        _this = Caller(replica, handle)
    return _this


def callers_from_here() -> tuple[Caller, ...]:
    """The callers of a call this replica starts: itself, or none outside a replica."""
    caller = this_replica()
    return (caller,) if caller is not None else ()
