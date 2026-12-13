"""Exceptions leaving a model replica. A caller runs in the base env and can't unpickle a type that only the
replica's env has, so such an exception crosses as its nearest builtin ancestor. A `ValueError` stays one: the
gateway answers it with a 400 (`validation_error_of`)."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager

# Packages every env has at the same version.
_SHARED_PACKAGES = frozenset({"modelship", "pydantic", "pydantic_core", "ray"}) | sys.stdlib_module_names


def portable_exception(exc: Exception) -> Exception:
    """*exc* when every env has its type, else a builtin exception with its message and `parameter`."""
    if type(exc).__module__.partition(".")[0] in _SHARED_PACKAGES:
        return exc
    message = exc.args[0] if exc.args and isinstance(exc.args[0], str) else str(exc)
    for cls in type(exc).__mro__:
        if cls.__module__ != "builtins":
            continue
        try:
            portable = cls(message)
        except TypeError:
            # a builtin with more required arguments, e.g. UnicodeDecodeError
            continue
        if (parameter := getattr(exc, "parameter", None)) is not None:
            portable.parameter = parameter  # type: ignore[attr-defined]
        return portable
    return RuntimeError(message)


@contextmanager
def portable_errors() -> Iterator[None]:
    """Raises what leaves the block as `portable_exception` of it, keeping the original in the replica's log."""
    try:
        yield
    except Exception as exc:
        portable = portable_exception(exc)
        if portable is exc:
            raise
        raise portable from exc
