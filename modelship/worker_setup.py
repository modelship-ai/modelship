"""Setup every Ray worker process of a modelship job runs on its main thread before any task.

`ray.init` in `start_head` and `attach_cluster` names `setup_worker` as the job's
`worker_process_setup_hook`; Serve replicas and every other actor the job creates inherit it.
"""

from __future__ import annotations

import ssl

# Ray accepts the hook only at job level: an actor's own runtime_env drops it.
WORKER_RUNTIME_ENV = {"worker_process_setup_hook": "modelship.worker_setup.setup_worker"}


def setup_worker() -> None:
    """Runs once in each worker process, on its main thread."""
    _init_openssl()


def _init_openssl() -> None:
    # With uv's CPython (OpenSSL 3.0) under Fedora's crypto-policies config, making the process's
    # first SSLContext off the main thread fails with `unknown error (_ssl.c:3036)`, and so does
    # every later one. Serve runs replica code on its own thread, so one is made here first.
    ssl.create_default_context()
