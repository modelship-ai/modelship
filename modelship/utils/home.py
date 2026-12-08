"""The node's modelship home directory. Ray/torch-free."""

from __future__ import annotations

import os


def mship_home() -> str:
    """`$MSHIP_HOME`, or `~/.modelship`, as an absolute path."""
    return os.path.abspath(os.path.expanduser(os.environ.get("MSHIP_HOME") or "~/.modelship"))
