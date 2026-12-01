"""End-to-end: the deploy coordinator stops a committed model whose replicas keep dying while loading, the model
answers 503 while it is stopped, and a bare `mship deploy` brings it back."""

import threading
import time

import httpx
import pytest

from modelship.deploy.replica_deaths import DEATHS_PER_REPLICA
from tests.conftest import OPENAI_API_BASE, serve_apps

_SOURCE = "lmstudio-community/Qwen2.5-0.5B-Instruct-GGUF:*Q4_K_M.gguf"
_PING = [{"role": "user", "content": "hi"}]
# the deploy coordinator reads Serve every 10 s and judges a silent death a read later
_STOP_DEADLINE_S = 300


def _flags(name: str) -> list[str]:
    return [
        "--model",
        _SOURCE,
        "--model.name",
        name,
        "--model.usecase",
        "generate",
        "--model.loader",
        "llama_server",
        "--model.num-cpus",
        "1",
    ]


def _app(model: str) -> str | None:
    return next((name for name in serve_apps() if name.startswith(f"modelship.{model}-")), None)


def _replicas(app: str) -> list[dict]:
    deployments = serve_apps().get(app, {}).get("deployments", {})
    return [replica for deployment in deployments.values() for replica in deployment.get("replicas", [])]


def _status(model: str) -> int:
    return httpx.post(
        f"{OPENAI_API_BASE}/chat/completions", json={"model": model, "messages": _PING, "max_tokens": 1}, timeout=30
    ).status_code


def _poll(predicate, deadline_s: float, interval_s: float = 1.0) -> bool:
    end = time.time() + deadline_s
    while time.time() < end:
        if predicate():
            return True
        time.sleep(interval_s)
    return False


def _kill_replica(replica: dict) -> int:
    """SIGKILLs the replica's own process: it dies without telling the deploy coordinator anything."""
    import psutil

    psutil.Process(replica["pid"]).kill()
    return 1


def _kill_backend(replica: dict) -> int:
    """SIGKILLs the replica's `llama serve` child: a running replica reports a backend death, a loading one a
    load failure."""
    import psutil

    killed = 0
    for child in psutil.Process(replica["pid"]).children(recursive=True):
        if child.cmdline()[1:2] == ["serve"]:
            child.kill()
            killed += 1
    return killed


def _keep_killing(app: str, kill, stop: threading.Event, kills: list[int]) -> None:
    """Kills every replica of *app* that runs or loads, as *kill* does, until *stop* is set or the app is gone."""
    import psutil

    while not stop.is_set() and app in serve_apps():
        for replica in _replicas(app):
            if replica.get("state") not in ("RUNNING", "STARTING") or not replica.get("pid"):
                continue
            try:
                kills.append(kill(replica))
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                pass
        time.sleep(0.3)


@pytest.mark.integration
@pytest.mark.llama_server
class TestStoppedAfterLoadDeaths:
    @pytest.mark.parametrize(("model", "kill"), [("dying-replica", _kill_replica), ("dying-backend", _kill_backend)])
    def test_a_model_whose_replicas_keep_dying_while_loading_is_stopped_until_a_bare_deploy(
        self, model_deployer, model, kill
    ):
        model_deployer.run(*_flags(model), log_name=model)
        app = _app(model)
        assert app is not None
        assert _status(model) == 200

        stop = threading.Event()
        kills: list[int] = []
        killer = threading.Thread(target=_keep_killing, args=(app, kill, stop, kills), daemon=True)
        killer.start()
        try:
            stopped = _poll(lambda: app not in serve_apps(), deadline_s=_STOP_DEADLINE_S)
        finally:
            stop.set()
            killer.join(timeout=30)
        assert stopped, f"{app} was not stopped after {sum(kills)} kills"
        # the running replica's death plus at least the limit's load deaths
        assert sum(kills) > DEATHS_PER_REPLICA

        assert _poll(lambda: _status(model) == 503, deadline_s=30), "a stopped model does not answer 503"

        model_deployer.run(log_name=f"{model}-bare")
        assert _app(model) == app
        assert _poll(lambda: _status(model) == 200, deadline_s=120), "the model did not come back"
