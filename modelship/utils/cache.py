"""Single source of truth for the cache root directories. Ray/torch-free."""

from __future__ import annotations

import os
import uuid

_CACHE_ID_FILE = ".mship-cache-id"


class HomeError(RuntimeError):
    pass


def mship_home() -> str:
    """`$MSHIP_HOME`, which the mship bootstrapper and the images set; the engine has no default of its own."""
    if home := os.environ.get("MSHIP_HOME"):
        return home
    raise HomeError(
        "MSHIP_HOME is not set. The mship bootstrapper sets it; set it yourself to run the engine from source."
    )


def resolve_cache_root() -> str:
    """MSHIP_CACHE_DIR if set -> else `$MSHIP_HOME/cache`. May be shared storage."""
    if env_dir := os.environ.get("MSHIP_CACHE_DIR"):
        return env_dir
    return os.path.join(mship_home(), "cache")


def resolve_node_cache_root() -> str:
    """MSHIP_NODE_CACHE_DIR if set -> else `$MSHIP_HOME/node-cache`. Must stay node-local."""
    if env_dir := os.environ.get("MSHIP_NODE_CACHE_DIR"):
        return env_dir
    return os.path.join(mship_home(), "node-cache")


def reject_unset_cache_roots() -> None:
    """runtime_env cache paths expand from these; Ray turns an unset one into "", putting them under /."""
    missing = [var for var in ("MSHIP_CACHE_DIR", "MSHIP_NODE_CACHE_DIR") if not os.environ.get(var)]
    if missing:
        raise RuntimeError(
            f"{' and '.join(missing)} not set on this node; export it in the environment that starts the node's Ray."
        )


def shared_cache_id() -> str:
    """Names the MSHIP_CACHE_DIR mount: every node sharing it reads the same id."""
    root = resolve_cache_root()
    os.makedirs(root, exist_ok=True)
    path = os.path.join(root, _CACHE_ID_FILE)
    if not os.path.exists(path):
        tmp = f"{path}.{uuid.uuid4().hex}.tmp"
        with open(tmp, "w") as f:
            f.write(uuid.uuid4().hex)
        try:
            # unlike a rename, a link never replaces: of racing creators, the first wins
            os.link(tmp, path)
        except FileExistsError:
            pass
        finally:
            os.remove(tmp)
    with open(path) as f:
        return f.read()
