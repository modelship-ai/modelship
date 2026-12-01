import ssl
import threading
from unittest.mock import patch

from modelship.deploy import serve_utils
from modelship.worker_setup import WORKER_RUNTIME_ENV, setup_worker


def test_the_hook_names_setup_worker():
    module, _, name = WORKER_RUNTIME_ENV["worker_process_setup_hook"].rpartition(".")
    assert getattr(__import__(module, fromlist=[name]), name) is setup_worker


def test_setup_worker_makes_an_ssl_context():
    with patch.object(ssl, "create_default_context") as create:
        setup_worker()
    create.assert_called_once_with()


def test_attach_cluster_names_the_worker_setup_hook():
    with patch.object(serve_utils.ray, "init") as init:
        serve_utils.attach_cluster(20)
    assert init.call_args.kwargs["runtime_env"] == WORKER_RUNTIME_ENV


class TestRayRunsTheSetupHook:
    """Fails loudly if a Ray bump drops the hook field or how a worker loads it."""

    def test_runtime_env_accepts_the_hook(self):
        from ray.runtime_env import RuntimeEnv

        assert RuntimeEnv(**WORKER_RUNTIME_ENV)["worker_process_setup_hook"] == "modelship.worker_setup.setup_worker"

    def test_ray_loads_and_runs_the_hook_by_its_path(self):
        from ray._private.runtime_env.setup_hook import load_and_execute_setup_hook_module

        ran_on = []
        with patch(
            "modelship.worker_setup.setup_worker", side_effect=lambda: ran_on.append(threading.current_thread())
        ):
            assert load_and_execute_setup_hook_module("modelship.worker_setup.setup_worker") is None
        assert ran_on == [threading.current_thread()]
