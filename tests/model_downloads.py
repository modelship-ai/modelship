"""Downloads an integration test's models before mship runs, so the test's time limits measure only modelship."""

import json
import os
import subprocess
import sys
from pathlib import Path
from string import Template

import pytest

from modelship.deploy.actor_options import build_cache_env_vars
from modelship.deploy.config import resolve_input_models, resolve_input_pipelines
from modelship.utils.cache import resolve_cache_root, resolve_node_cache_root
from modelship.utils.cli import parse_args

_REPO = Path(__file__).parent.parent

# The keys of a models.yaml entry that never change which files it loads.
_NOT_SOURCES = {"name", "num_cpus", "num_gpus", "num_replicas", "autoscaling_config", "mcp_servers"}

# The entries this run has downloaded, by `_source_key`.
_downloaded: set[str] = set()


def _source_key(entry: dict) -> str:
    return json.dumps({k: v for k, v in entry.items() if k not in _NOT_SOURCES}, sort_keys=True)


def _download_env() -> dict[str, str]:
    """The environment a replica downloads in, whose cache paths win over the caller's. huggingface_hub reads them once,
    at import, so they are set before the download process starts."""
    roots = {"MSHIP_CACHE_DIR": resolve_cache_root(), "MSHIP_NODE_CACHE_DIR": resolve_node_cache_root()}
    replica = {name: Template(value).substitute(roots) for name, value in build_cache_env_vars().items()}
    return {**os.environ, **replica}


def ensure_models(command: str, *args: str) -> None:
    """Downloads what `mship <command> <args>` would load and the cache lacks, with no time limit. Fails the test when
    a download fails."""
    parsed = parse_args(command, list(args))
    requested = {"models": resolve_input_models(parsed), "pipelines": resolve_input_pipelines(parsed)}
    missing = {
        kind: [entry for entry in entries or [] if _source_key(entry) not in _downloaded]
        for kind, entries in requested.items()
    }
    entries = [*missing["models"], *missing["pipelines"]]
    if not entries:
        return
    result = subprocess.run(
        [sys.executable, "-m", "tests.download_models"],
        cwd=_REPO,
        env=_download_env(),
        input=json.dumps(missing),
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        names = ", ".join(entry.get("model") or entry["name"] for entry in entries)
        pytest.fail(f"couldn't download the models of this test ({names}):\n{result.stderr[-4000:]}")
    _downloaded.update(_source_key(entry) for entry in entries)
