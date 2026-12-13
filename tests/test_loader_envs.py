import os
from unittest.mock import patch

from modelship.utils.loader_envs import BASE_ENV, current_env, installed_loaders, launcher_name
from modelship.utils.runtime_env import shared_actor_runtime_env


def test_installed_loaders_are_the_ones_with_a_launcher_on_path(tmp_path):
    for env in (BASE_ENV, "vllm"):
        launcher = tmp_path / launcher_name(env)
        launcher.write_text("#!/bin/sh\n")
        launcher.chmod(0o755)
    with patch.dict(os.environ, {"PATH": str(tmp_path)}):
        assert installed_loaders() == ("vllm",)


def test_current_env_is_base_without_a_launcher():
    with patch.dict(os.environ, {}, clear=True):
        assert current_env() == BASE_ENV


class TestSharedActorRuntimeEnv:
    def test_from_the_base_env_leaves_py_executable_to_ray(self):
        with patch.dict(os.environ, {"MSHIP_ENV": BASE_ENV}):
            assert shared_actor_runtime_env({"A": "1"}) == {"env_vars": {"A": "1"}}
            assert shared_actor_runtime_env() == {}

    def test_from_a_loader_env_names_the_base_launcher(self):
        with patch.dict(os.environ, {"MSHIP_ENV": "vllm"}):
            assert shared_actor_runtime_env() == {"py_executable": "mship-python-base"}
