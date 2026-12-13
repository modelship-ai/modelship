"""The two exceptions a model replica raises to its caller. The caller runs in the base env and can't unpickle a
type that only the replica's env has, so every exception leaving a replica becomes one of these."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager


class ReplicaRequestError(ValueError):
    """The request was wrong. A `ValueError`, so the caller answers it with a 400 (`validation_error_of`)."""

    def __init__(self, message: str, parameter: str | None = None):
        super().__init__(message)
        self.parameter = parameter


class ReplicaError(RuntimeError):
    """Any other failure of a replica; its message starts with the original type's name."""


def replica_error(exc: Exception) -> ReplicaRequestError | ReplicaError:
    """What a caller gets for *exc*: `ReplicaRequestError` for a `ValueError`, else `ReplicaError`."""
    message = exc.args[0] if exc.args and isinstance(exc.args[0], str) else str(exc)
    if isinstance(exc, ValueError):
        return ReplicaRequestError(message, getattr(exc, "parameter", None))
    return ReplicaError(f"{type(exc).__name__}: {message}")


@contextmanager
def replica_errors() -> Iterator[None]:
    """Raises what leaves the block as `replica_error` of it, keeping the original in the replica's log."""
    try:
        yield
    except Exception as exc:
        raise replica_error(exc) from exc
