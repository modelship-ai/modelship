"""Generic, pluggable state stores. See base.StateStore.

A store is selected by a connection URI whose **scheme** picks the backend and
whose body carries that backend's connection:

    memory://                     dict shared cluster-wide via a Ray actor (default)
    redis://host:6379/0           one JSON value per key in Redis (rediss:// = TLS)
    redis://host:6379/0?namespace=ns   the same, keys under modelship/state/ns/

One arg covers a full Redis connection, and a new backend is one entry in
``_BUILDERS`` with zero new flags. ``get_state_store()`` reads the configured URI
from ``MSHIP_STATE_STORE``.
"""

from __future__ import annotations

import os
import re
import time
from urllib.parse import ParseResult, parse_qs, quote, urlencode, urlparse, urlsplit, urlunsplit

from modelship.metrics import STATE_STORE_OPERATION_DURATION_SECONDS, STATE_STORE_OPERATIONS_TOTAL
from modelship.state.base import JsonValue, LogEntry, StateStore, StateStoreUnavailableError
from modelship.state.memory import MemoryStateStore, MemoryStoreActor

__all__ = [
    "JsonValue",
    "LogEntry",
    "MemoryStateStore",
    "MemoryStoreActor",
    "StateStore",
    "StateStoreUnavailableError",
    "check_state_store_uri",
    "get_state_store",
    "reject_inline_password",
    "resolve_state_store_uri",
    "state_store_env_var",
    "state_store_from_uri",
]

# Env carrying the store URI. Default is in-memory: the durable backend (redis)
# is opted into explicitly (the chart sets one for k8s).
_STATE_STORE_ENV = "MSHIP_STATE_STORE"
_DEFAULT_URI = "memory://"

# Kept out of the forwarded URI: each process reads it from its own node's env.
REDIS_PASSWORD_ENV = "MSHIP_REDIS_PASSWORD"
_REDIS_SCHEMES = ("redis", "rediss")

# The two forms os.path.expandvars substitutes.
_ENV_REF = re.compile(r"\$(\w+|\{[^}]*\})")


class _InstrumentedStateStore(StateStore):
    """Wraps any backend to record per-op latency + ok/error counts by backend, so
    a slow/failing durable store (which silently breaks self-heal) is visible."""

    def __init__(self, inner: StateStore, backend: str) -> None:
        self._inner = inner
        self._backend = backend

    @property
    def inner(self) -> StateStore:
        """The wrapped backend (the concrete store the URI selected)."""
        return self._inner

    def __getattr__(self, name: str):
        # Fires only on a miss (get/set/delete/inner are defined). Delegate any
        # backend-specific attr to the wrapped store; guard _inner so a lookup
        # before __init__ (e.g. unpickling) raises instead of recursing.
        if name == "_inner":
            raise AttributeError(name)
        return getattr(self._inner, name)

    def _record(self, op: str, start: float, result: str) -> None:
        # Best-effort: a metrics-agent hiccup must never mask the real op error.
        try:
            STATE_STORE_OPERATION_DURATION_SECONDS.observe(
                time.perf_counter() - start, tags={"backend": self._backend, "op": op}
            )
            STATE_STORE_OPERATIONS_TOTAL.inc(tags={"backend": self._backend, "op": op, "result": result})
        except Exception:
            pass

    def _run(self, op: str, fn):
        start = time.perf_counter()
        result = "ok"
        try:
            return fn()
        except Exception:
            result = "error"
            raise
        finally:
            self._record(op, start, result)

    async def _arun(self, op: str, coro):
        start = time.perf_counter()
        result = "ok"
        try:
            return await coro
        except Exception:
            result = "error"
            raise
        finally:
            self._record(op, start, result)

    def get(self, key: str) -> JsonValue | None:
        return self._run("get", lambda: self._inner.get(key))

    def set(self, key: str, value: JsonValue, *, ttl_seconds: float | None = None) -> None:
        self._run("set", lambda: self._inner.set(key, value, ttl_seconds=ttl_seconds))

    def delete(self, key: str) -> None:
        self._run("delete", lambda: self._inner.delete(key))

    def list(self, prefix: str) -> list[str]:
        return self._run("list", lambda: self._inner.list(prefix))

    async def get_async(self, key: str) -> JsonValue | None:
        return await self._arun("get", self._inner.get_async(key))

    async def set_async(self, key: str, value: JsonValue, *, ttl_seconds: float | None = None) -> None:
        await self._arun("set", self._inner.set_async(key, value, ttl_seconds=ttl_seconds))

    async def delete_async(self, key: str) -> None:
        await self._arun("delete", self._inner.delete_async(key))

    async def list_async(self, prefix: str) -> list[str]:
        return await self._arun("list", self._inner.list_async(prefix))

    async def append_async(
        self, key: str, position: int, value: JsonValue, *, ttl_seconds: float | None = None
    ) -> bool:
        return await self._arun("append", self._inner.append_async(key, position, value, ttl_seconds=ttl_seconds))

    async def append_many_async(self, key: str, entries: list[LogEntry], *, ttl_seconds: float | None = None) -> int:
        return await self._arun("append_many", self._inner.append_many_async(key, entries, ttl_seconds=ttl_seconds))

    async def append_and_set_async(
        self,
        log_key: str,
        position: int,
        entry: JsonValue,
        key: str,
        value: JsonValue,
        *,
        ttl_seconds: float | None = None,
        if_exists: bool = False,
    ) -> bool:
        return await self._arun(
            "append_and_set",
            self._inner.append_and_set_async(
                log_key, position, entry, key, value, ttl_seconds=ttl_seconds, if_exists=if_exists
            ),
        )

    async def read_range_async(self, key: str, *, start: int = 1, end: int | None = None) -> list[JsonValue]:
        return await self._arun("read_range", self._inner.read_range_async(key, start=start, end=end))

    async def expire_async(self, key: str, ttl_seconds: float) -> None:
        await self._arun("expire", self._inner.expire_async(key, ttl_seconds))


def _build_memory(parsed: ParseResult) -> StateStore:
    # No connection body: memory:// always names the one cluster-wide actor. Any
    # host or path (memory://foo, memory:///foo) is rejected rather than silently
    # ignored. Gate on parsed.scheme too: the bare "memory" form (no "://") is
    # parsed as an empty scheme with the word itself sitting in .path, and that
    # form must still be accepted.
    if parsed.scheme and (parsed.netloc or parsed.path):
        raise ValueError(
            f"memory:// URI takes no host/path: {parsed.geturl()!r} parses host {parsed.netloc!r} path {parsed.path!r}."
        )
    return MemoryStateStore()


def _build_redis(parsed: ParseResult) -> StateStore:
    # Hand the URL minus `namespace` back to redis-py (it parses host/port/db/user/password/TLS).
    from redis.connection import parse_url

    from modelship.state.redis import RedisStateStore

    query = parse_qs(parsed.query, keep_blank_values=True)
    namespaces = query.pop("namespace", [])
    if len(namespaces) > 1:
        raise ValueError(f"state-store URI sets namespace more than once: {namespaces}")
    url = parsed._replace(query=urlencode(query, doseq=True)).geturl()
    try:
        # The clients parse it only on their first operation.
        parse_url(url)
    except ValueError as e:
        raise ValueError(f"{_STATE_STORE_ENV} is not a valid Redis URL: {e}") from None
    return RedisStateStore(url, namespace=namespaces[0] if namespaces else None)


# scheme -> builder. Add a backend here (lazy-importing its client) — no CLI change.
_BUILDERS = {
    "memory": _build_memory,
    "redis": _build_redis,
    "rediss": _build_redis,  # TLS
}


def state_store_from_uri(uri: str) -> StateStore:
    """Construct the StateStore named by *uri* (``scheme://…``)."""
    parsed = urlparse(uri)
    # A bare value like "memory" or "file" (no "://") parses with an empty scheme
    # and the word in .path — treat it as the scheme.
    scheme = parsed.scheme or parsed.path
    builder = _BUILDERS.get(scheme)
    if builder is None:
        raise ValueError(f"{_STATE_STORE_ENV} has an unknown scheme {scheme!r}; use one of: {', '.join(_BUILDERS)}")
    return _InstrumentedStateStore(builder(parsed), backend=scheme)


def _with_password(uri: str, password: str) -> str:
    """*uri* with *password* percent-encoded into its netloc; unchanged for non-redis or when
    one is present. Encoding keeps `/`, `#`, `?`, `%` from being re-read as URI syntax."""
    parts = urlsplit(uri)
    if parts.scheme not in _REDIS_SCHEMES or parts.password:
        return uri
    host = parts.netloc.rpartition("@")[2]
    user = parts.username or ""
    return urlunsplit(parts._replace(netloc=f"{user}:{quote(password, safe='')}@{host}"))


def reject_inline_password(uri: str) -> None:
    """Refuse a password written into the URI — netloc or ``?password=`` (redis-py reads
    both), directly or via an env var the URI expands to."""
    parts = urlsplit(os.path.expandvars(uri))
    if parts.password or any(parse_qs(parts.query).get("password", ())):
        raise ValueError(
            f"{_STATE_STORE_ENV} must not contain a password — runtime_env carries this URI to every "
            f"replica as plain-text cluster metadata. Drop it from the URI and set {REDIS_PASSWORD_ENV} "
            "on every node instead."
        )


def state_store_env_var() -> dict[str, str]:
    """``{MSHIP_STATE_STORE: uri}`` to forward, the default included. It carries no password:
    each node applies its own MSHIP_REDIS_PASSWORD."""
    return {_STATE_STORE_ENV: os.environ.get(_STATE_STORE_ENV) or _DEFAULT_URI}


def resolve_state_store_uri() -> str:
    """The URI this process connects with: env vars in it expanded from this node's own
    env, then MSHIP_REDIS_PASSWORD applied if the URI carries none."""
    uri = os.environ.get(_STATE_STORE_ENV) or _DEFAULT_URI
    missing = sorted({m.group(1).strip("{}") for m in _ENV_REF.finditer(uri)} - set(os.environ))
    if missing:
        raise ValueError(f"{_STATE_STORE_ENV}={uri!r} references env vars not set on this node: {', '.join(missing)}")
    expanded = os.path.expandvars(uri)
    password = os.environ.get(REDIS_PASSWORD_ENV)
    return _with_password(expanded, password) if password else expanded


def check_state_store_uri() -> None:
    """Raise ValueError for a MSHIP_STATE_STORE this node can't use. Builds the store, connects to nothing."""
    reject_inline_password(os.environ.get(_STATE_STORE_ENV, ""))
    get_state_store()


def get_state_store() -> StateStore:
    """The configured default StateStore, from ``MSHIP_STATE_STORE`` (default
    ``memory://``)."""
    return state_store_from_uri(resolve_state_store_uri())
