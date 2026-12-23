"""Tests for the start/join/deploy/stop CLI parsing and driver helpers."""

import json
import logging
import os
import re
import signal
import socket
import subprocess
import sys
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import MagicMock, call, patch

import pytest
from ray.exceptions import AuthenticationError, RayActorError

from modelship.deploy.actor_options import (
    build_cache_env_vars,
    build_deployment_options,
    total_gpu_reservation,
)
from modelship.deploy.gateway_sizing import GATEWAY_SIZING_ENV_VARS, gateway_sizing
from modelship.infer.infer_config import ModelLoader, ModelshipModelConfig, ModelUsecase, VllmEngineConfig
from modelship.utils import rand_suffix
from modelship.utils.cli import apply_args_to_env, parse_args
from modelship.utils.runtime_env import CLUSTER_ENV_DEFAULTS, NODE_ENV_DEFAULTS


class TestParseArgs:
    @pytest.mark.parametrize("command", ["start", "deploy"])
    def test_defaults(self, command):
        args = parse_args(command, [])
        assert args.config is None
        assert args.gateway_name is None

    def test_deploy_is_additive_by_default(self):
        assert parse_args("deploy", []).reconcile is False

    def test_reconcile_flag(self):
        args = parse_args("deploy", ["--reconcile"])
        assert args.reconcile is True
        assert args.replace_strategy is None

    def test_reconcile_with_stop_start_strategy(self):
        args = parse_args("deploy", ["--reconcile", "--replace-strategy", "stop_start"])
        assert args.reconcile is True
        assert args.replace_strategy == "stop_start"

    @pytest.mark.parametrize(
        ("command", "argv", "attr", "expected"),
        [
            ("start", ["--config", "/some/path/models.yaml"], "config", "/some/path/models.yaml"),
            ("start", ["--gateway-min-replicas", "2"], "gateway_min_replicas", 2),
            ("start", ["--gateway-max-replicas", "8"], "gateway_max_replicas", 8),
            ("start", ["--gateway-target-ongoing-requests", "32"], "gateway_target_ongoing_requests", 32.0),
            ("start", ["--gateway-max-ongoing-requests", "256"], "gateway_max_ongoing_requests", 256),
            ("deploy", ["--gateway-name", "my-gateway"], "gateway_name", "my-gateway"),
            ("start", ["--enable-ray-auth"], "enable_ray_auth", True),
            ("start", ["--gcs-port", "6380"], "gcs_port", 6380),
            ("start", ["--ray-dashboard-port", "8266"], "ray_dashboard_port", 8266),
            ("start", ["--ray-dashboard-host", "0.0.0.0"], "ray_dashboard_host", "0.0.0.0"),
            ("start", ["--metrics-port", "9090"], "metrics_port", 9090),
            ("join", ["--gcs-address", "h:1", "--metrics-port", "9090"], "metrics_port", 9090),
            ("join", ["--gcs-address", "mship-head:6380"], "gcs_address", "mship-head:6380"),
            ("start", ["--node-num-cpus", "4"], "node_num_cpus", 4),
            ("join", ["--gcs-address", "h:1", "--node-num-gpus", "2"], "node_num_gpus", 2),
            ("deploy", ["--responses-ttl-s", "60"], "responses_ttl_s", 60.0),
            ("start", ["--state-sweep-interval-s", "30"], "state_sweep_interval_s", 30.0),
            ("start", ["--log-format", "json"], "log_format", "json"),
            ("start", ["--otel-endpoint", "http://c:4317"], "otel_endpoint", "http://c:4317"),
            ("join", ["--gcs-address", "h:1", "--log-level", "debug"], "log_level", "DEBUG"),
            ("join", ["--gcs-address", "h:1", "--log-target", "syslog://h:514"], "log_target", "syslog://h:514"),
            ("deploy", ["--cancel", "abc123"], "cancel", "abc123"),
        ],
    )
    def test_flag_parses(self, command, argv, attr, expected):
        assert getattr(parse_args(command, argv), attr) == expected

    @pytest.mark.parametrize(
        ("command", "argv"),
        [
            ("deploy", ["--gcs-port", "6380"]),
            ("deploy", ["--gateway-max-replicas", "8"]),
            ("join", ["--gcs-address", "h:1", "--gateway-min-replicas", "2"]),
            ("deploy", ["--node-num-cpus", "4"]),
            ("deploy", ["--prune-ray-sessions", "false"]),
            ("deploy", ["--gcs-address", "h:1"]),
            ("start", ["--gcs-address", "h:1"]),
            ("start", ["--token", "secret"]),
            ("start", ["--replace-strategy", "stop_start"]),
            ("start", ["--reconcile"]),
            ("join", ["--gcs-address", "h:1", "--config", "models.yaml"]),
            ("join", ["--gcs-address", "h:1", "--model", "org/repo"]),
            ("join", ["--gcs-address", "h:1", "--gcs-port", "6380"]),
            ("join", ["--gcs-address", "h:1", "--ray-dashboard-host", "0.0.0.0"]),
            ("deploy", ["--metrics-port", "9090"]),
            ("join", ["--gcs-address", "h:1", "--state-store", "redis://h:6379/0"]),
            ("deploy", ["--state-store", "redis://h:6379/0"]),
            ("deploy", ["--state-sweep-interval-s", "30"]),
            ("deploy", ["--no-metrics"]),
            ("deploy", ["--log-format", "json"]),
            ("join", ["--gcs-address", "h:1", "--log-format", "json"]),
            ("deploy", ["--log-level", "DEBUG"]),
            ("deploy", ["--deploy-id", "a"]),
            ("start", ["--cancel", "a"]),
            ("deploy", ["--enable-ray-auth"]),
            ("join", ["--gcs-address", "h:1", "--enable-ray-auth"]),
        ],
    )
    def test_flag_owned_by_another_command_is_rejected(self, command, argv):
        with pytest.raises(SystemExit):
            parse_args(command, argv)

    @pytest.mark.parametrize("command", ["start", "join", "deploy"])
    @pytest.mark.parametrize(
        "flag",
        [
            "--use-existing-ray-cluster",
            "--address=h:1",
            "--deploy-timeout=5",
            "--gateway-replicas=2",
            "--api-keys=k1",
            "--cluster=h:1",
            "--ray-port=6380",
            "--ray-auth=token",
            "--token=secret",
        ],
    )
    def test_removed_flags_are_rejected(self, command, flag):
        with pytest.raises(SystemExit):
            parse_args(command, [flag])

    @pytest.mark.parametrize("command", ["start", "deploy"])
    def test_no_preflight_is_an_unknown_argument(self, command, capsys):
        with pytest.raises(SystemExit):
            parse_args(command, ["--no-preflight"])
        assert "unrecognized arguments: --no-preflight" in capsys.readouterr().err

    @pytest.mark.parametrize(
        "argv",
        [
            ["--config", "models.yaml"],
            ["--model", "org/repo"],
            ["--reconcile"],
            ["--replace-strategy", "stop_start"],
        ],
    )
    def test_cancel_takes_no_model_options(self, argv, capsys):
        with pytest.raises(SystemExit):
            parse_args("deploy", ["--cancel", "r1", *argv])
        assert f"--cancel takes no model options: {argv[0]}." in capsys.readouterr().err

    def test_ray_dashboard_url_takes_a_url(self, capsys):
        assert parse_args("deploy", ["--ray-dashboard-url", "https://ray.internal"]).ray_dashboard_url == (
            "https://ray.internal"
        )
        with pytest.raises(SystemExit):
            parse_args("deploy", ["--ray-dashboard-url", "head:8265"])
        assert "--ray-dashboard-url takes a URL, e.g. http://head:8265" in capsys.readouterr().err

    def test_ray_dashboard_url_env_takes_a_url(self, capsys):
        with patch.dict(os.environ, {"MSHIP_RAY_DASHBOARD_URL": "head:8265"}), pytest.raises(SystemExit):
            parse_args("deploy", [])
        assert "--ray-dashboard-url takes a URL, e.g. http://head:8265" in capsys.readouterr().err

    def test_flags_are_never_abbreviated(self):
        with pytest.raises(SystemExit):
            parse_args("deploy", ["--conf", "models.yaml"])

    @pytest.mark.parametrize("argv", [["--config", "m.yaml"], ["--model", "org/repo"]])
    def test_config_from_job_takes_no_other_config(self, argv):
        with pytest.raises(SystemExit):
            parse_args("deploy", ["--config-from-job", *argv])

    def test_join_requires_a_gcs_address(self, monkeypatch):
        monkeypatch.delenv("MSHIP_GCS_ADDRESS", raising=False)
        with pytest.raises(SystemExit):
            parse_args("join", [])

    def test_join_takes_the_gcs_address_from_env(self, monkeypatch):
        monkeypatch.setenv("MSHIP_GCS_ADDRESS", "mship-head:6380")
        assert parse_args("join", []).gcs_address is None


class TestApplyArgsToEnv:
    @pytest.mark.parametrize(
        ("command", "argv", "env_var", "expected"),
        [
            ("start", ["--state-store", "redis://cache:6379/0"], "MSHIP_STATE_STORE", "redis://cache:6379/0"),
            ("start", ["--gateway-min-replicas", "2"], "MSHIP_GATEWAY_MIN_REPLICAS", "2"),
            ("start", ["--gateway-max-replicas", "8"], "MSHIP_GATEWAY_MAX_REPLICAS", "8"),
            ("start", ["--gateway-target-ongoing-requests", "32"], "MSHIP_GATEWAY_TARGET_ONGOING_REQUESTS", "32.0"),
            ("start", ["--gateway-max-ongoing-requests", "256"], "MSHIP_GATEWAY_MAX_ONGOING_REQUESTS", "256"),
            ("start", ["--enable-ray-auth"], "MSHIP_RAY_AUTH", "true"),
            ("start", ["--gcs-port", "6380"], "MSHIP_GCS_PORT", "6380"),
            ("start", ["--ray-dashboard-port", "8266"], "MSHIP_RAY_DASHBOARD_PORT", "8266"),
            ("start", ["--ray-dashboard-host", "0.0.0.0"], "MSHIP_RAY_DASHBOARD_HOST", "0.0.0.0"),
            ("join", ["--gcs-address", "h:1", "--metrics-port", "9090"], "MSHIP_METRICS_PORT", "9090"),
            ("join", ["--gcs-address", "mship-head:6380"], "MSHIP_GCS_ADDRESS", "mship-head:6380"),
            ("join", ["--gcs-address", "h:1", "--node-num-cpus", "4"], "MSHIP_NODE_NUM_CPUS", "4"),
            ("start", ["--node-num-gpus", "2"], "MSHIP_NODE_NUM_GPUS", "2"),
            ("join", ["--gcs-address", "h:1", "--node-labels", "gpu=fast"], "MSHIP_NODE_LABELS", "gpu=fast"),
            ("join", ["--gcs-address", "h:1", "--prune-ray-sessions", "false"], "MSHIP_PRUNE_RAY_SESSIONS", "false"),
            ("start", ["--no-metrics"], "MSHIP_METRICS", "false"),
            ("join", ["--gcs-address", "h:1", "--log-level", "TRACE"], "MSHIP_LOG_LEVEL", "TRACE"),
            ("deploy", ["--responses-ttl-s", "60"], "MSHIP_RESPONSES_TTL_S", "60.0"),
            ("start", ["--state-sweep-interval-s", "30"], "MSHIP_STATE_SWEEP_INTERVAL_S", "30.0"),
        ],
    )
    def test_flag_sets_env(self, command, argv, env_var, expected):
        # patch.dict reverts the write; monkeypatch.delenv on an absent var registers no cleanup.
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(env_var, None)
            apply_args_to_env(parse_args(command, argv))
            assert os.environ[env_var] == expected

    def test_the_log_level_flag_sets_the_library_levels(self):
        from modelship.logging import propagate_lib_log_env

        with patch.dict(os.environ, {}, clear=False):
            for name in ("MSHIP_LOG_LEVEL", "VLLM_LOGGING_LEVEL", "TRANSFORMERS_VERBOSITY"):
                os.environ.pop(name, None)
            apply_args_to_env(parse_args("join", ["--gcs-address", "h:1", "--log-level", "debug"]))
            propagate_lib_log_env()
            assert (os.environ["VLLM_LOGGING_LEVEL"], os.environ["TRANSFORMERS_VERBOSITY"]) == ("DEBUG", "debug")

    def test_flag_overrides_preset_env(self, monkeypatch):
        monkeypatch.setenv("MSHIP_STATE_STORE", "redis://from-env:6379/0")
        apply_args_to_env(parse_args("start", ["--state-store", "redis://from-flag:6379/0"]))
        assert os.environ["MSHIP_STATE_STORE"] == "redis://from-flag:6379/0"

    @pytest.mark.parametrize("command", ["start", "deploy"])
    def test_absent_flags_leave_env_untouched(self, command):
        names = ["MSHIP_STATE_STORE", "MSHIP_RAY_AUTH", "MSHIP_METRICS"]
        with patch.dict(os.environ, {}, clear=False):
            for name in names:
                os.environ.pop(name, None)
            apply_args_to_env(parse_args(command, []))
            assert not any(name in os.environ for name in names)


class TestDriverCacheEnv:
    @staticmethod
    def _env_before_ray(env: dict[str, str], argv: list[str]) -> dict[str, str]:
        class _StopError(Exception):
            pass

        seen: dict[str, str] = {}

        def _capture_env():
            seen.update(os.environ)
            raise _StopError

        from modelship.driver import run

        with (
            patch.dict(os.environ, {"MSHIP_HOME": "/opt/mship", **env}, clear=True),
            patch("modelship.driver.resolve_cache_root", return_value="/tmp/mship-test-cache"),
            patch("modelship.driver.resolve_ray_auth_env", side_effect=_capture_env),
            pytest.raises(_StopError),
        ):
            run("start", argv)
        return seen

    def test_cache_dir_flags_reach_the_import_latched_vars(self):
        seen = self._env_before_ray({}, ["--cache-dir", "/custom/shared", "--node-cache-dir", "/custom/node"])
        assert seen["HF_HOME"] == "/custom/shared/huggingface"
        assert seen["VLLM_CACHE_ROOT"] == "/custom/node/vllm"
        assert seen["FLASHINFER_WORKSPACE_BASE"] == "/custom/node/flashinfer"

    @pytest.mark.parametrize(
        ("env", "argv", "expected"),
        [
            ({"MSHIP_HOME": "/opt/mship"}, [], "/opt/mship/node-cache"),
            ({"MSHIP_NODE_CACHE_DIR": "/from/env"}, [], "/from/env"),
            ({"MSHIP_NODE_CACHE_DIR": "/from/env"}, ["--node-cache-dir", "/from/flag"], "/from/flag"),
        ],
    )
    def test_roots_are_exported_before_ray_starts(self, env, argv, expected):
        seen = self._env_before_ray(env, argv)
        assert seen["MSHIP_CACHE_DIR"] == "/tmp/mship-test-cache"
        assert seen["MSHIP_NODE_CACHE_DIR"] == expected


class TestDriverGrpcThreads:
    @pytest.mark.parametrize(("given", "expected"), [({}, "2"), ({"RAY_num_grpc_internal_threads": "8"}, "8")])
    def test_the_count_is_set_before_ray_is_imported(self, given, expected):
        seen = TestDriverCacheEnv._env_before_ray(given, [])
        assert seen["RAY_num_grpc_internal_threads"] == expected


class TestDriverObjectStoreCap:
    @pytest.mark.parametrize(
        ("given", "expected"),
        [({}, str(256 * 1024**2)), ({"RAY_DEFAULT_OBJECT_STORE_MAX_MEMORY_BYTES": "1024"}, "1024")],
    )
    def test_the_cap_is_set_before_ray_is_imported(self, given, expected):
        seen = TestDriverCacheEnv._env_before_ray(given, [])
        assert seen["RAY_DEFAULT_OBJECT_STORE_MAX_MEMORY_BYTES"] == expected


_HEAD_SETTINGS = {
    "env": {**CLUSTER_ENV_DEFAULTS, "MSHIP_METRICS": "false", "MSHIP_STATE_STORE": "redis://head:6379/0"},
    "serve_logging_config": "head-logging",
    "gateway_sizing": "head-sizing",
}


class TestDriverVerbs:
    @pytest.fixture(autouse=True)
    def _isolate(self):
        with (
            patch.dict(os.environ, {}, clear=False),
            patch("modelship.driver.signal.signal"),
            patch("modelship.remote.HEAD_WAIT_S", 0),
        ):
            for key in ("MSHIP_GATEWAY_NAME", "MSHIP_STATE_STORE", *CLUSTER_ENV_DEFAULTS, *GATEWAY_SIZING_ENV_VARS):
                os.environ.pop(key, None)
            yield

    def test_start_refuses_when_a_cluster_runs_here(self):
        from modelship import driver
        from modelship.deploy import serve_utils

        with (
            patch.object(serve_utils, "local_ray_clusters", return_value={"10.0.0.1:6380"}),
            patch.object(serve_utils, "start_head") as mock_start_head,
            pytest.raises(SystemExit, match="already running on this machine"),
        ):
            driver._start(parse_args("start", []))
        mock_start_head.assert_not_called()

    def _start(self):
        from modelship import driver
        from modelship.deploy import serve_utils

        with (
            patch.object(serve_utils, "local_ray_clusters", return_value=set()),
            patch.object(serve_utils, "start_head"),
            patch.object(serve_utils, "start_serve"),
            patch.object(serve_utils, "start_gateway") as gateway,
            patch.object(driver, "_log_cluster"),
            patch.object(driver, "_log_join_hint"),
            patch.object(driver, "_log_gpus"),
            patch.object(driver, "_prepare_state_store") as prepare_state_store,
            patch(
                "modelship.deploy.deploy_coordinator.get_or_create_coordinator", return_value="deploy-coordinator"
            ) as deploy_coordinator,
            patch("modelship.deploy.gateway_coordinator.get_or_create_gateway_coordinator") as gateway_coordinator,
            patch.object(driver, "_send") as send,
            patch.object(driver.signal, "pause"),
        ):
            calls = MagicMock()
            for name, mock in [
                ("gateway_coordinator", gateway_coordinator),
                ("deploy_coordinator", deploy_coordinator),
                ("gateway", gateway),
                ("send", send),
            ]:
                calls.attach_mock(mock, name)
            driver._start(parse_args("start", []))
        return SimpleNamespace(
            gateway=gateway,
            prepare_state_store=prepare_state_store,
            deploy_coordinator=deploy_coordinator,
            gateway_coordinator=gateway_coordinator,
            send=send,
            calls=calls,
        )

    def test_start_exports_its_engine_for_job_shells(self):
        self._start()
        assert os.environ["MSHIP_ENGINE_PYTHON"] == sys.executable

    @pytest.mark.parametrize(
        ("env", "warns"),
        [
            ({"MSHIP_RAY_DASHBOARD_HOST": "0.0.0.0"}, True),
            ({"MSHIP_RAY_DASHBOARD_HOST": "10.0.0.5"}, True),
            ({"MSHIP_RAY_DASHBOARD_HOST": "0.0.0.0", "MSHIP_RAY_AUTH": "true"}, False),
            ({"MSHIP_RAY_DASHBOARD_HOST": "127.0.0.1"}, False),
            ({"MSHIP_RAY_DASHBOARD_HOST": "localhost"}, False),
            ({}, False),
        ],
    )
    def test_start_warns_about_a_dashboard_beyond_loopback_without_auth(self, env, warns, caplog):
        os.environ.pop("MSHIP_RAY_DASHBOARD_HOST", None)
        os.environ.pop("MSHIP_RAY_AUTH", None)
        os.environ.update(env)
        self._start()
        assert any("without token auth" in m for m in caplog.messages) is warns

    def test_start_creates_both_coordinators_and_sends_to_the_deploy_coordinator(self):
        started = self._start()
        started.deploy_coordinator.assert_called_once_with()
        started.gateway_coordinator.assert_called_once_with()
        assert started.send.call_args.args[2] == "deploy-coordinator"

    def test_start_sends_its_models_as_a_reconcile(self):
        assert self._start().send.call_args.kwargs == {"reconcile": True}

    def test_start_creates_the_gateway_after_both_coordinators_and_before_its_deploy(self):
        calls = self._start().calls.mock_calls
        assert [c[0] for c in calls] == ["gateway_coordinator", "deploy_coordinator", "gateway", "send"]

    def test_start_prepares_its_state_store_and_gives_the_gateway_its_settings(self):
        os.environ["MSHIP_STATE_STORE"] = "redis://head:6379/0"
        os.environ["MSHIP_METRICS"] = "false"
        started = self._start()
        started.prepare_state_store.assert_called_once_with()
        assert started.gateway.call_args.args[3] == {
            **CLUSTER_ENV_DEFAULTS,
            "MSHIP_METRICS": "false",
            "MSHIP_STATE_STORE": "redis://head:6379/0",
        }

    def test_start_gives_the_gateway_the_defaults_explicitly(self):
        assert self._start().gateway.call_args.args[3] == {**CLUSTER_ENV_DEFAULTS, "MSHIP_STATE_STORE": "memory://"}

    def test_start_sizes_the_gateway_from_its_env(self):
        os.environ["MSHIP_GATEWAY_MAX_REPLICAS"] = "8"
        assert self._start().gateway.call_args.args[4]["autoscaling_config"]["max_replicas"] == 8

    def test_start_refuses_invalid_gateway_sizing_before_starting_its_head(self):
        from modelship import driver
        from modelship.deploy import serve_utils

        os.environ["MSHIP_GATEWAY_MIN_REPLICAS"] = "0"
        with (
            patch.object(serve_utils, "start_head") as mock_start_head,
            pytest.raises(SystemExit, match=r"^error: MSHIP_GATEWAY_MIN_REPLICAS"),
        ):
            driver._start(parse_args("start", []))
        mock_start_head.assert_not_called()

    @pytest.mark.parametrize(
        "uri, match",
        [
            ("bogus://x", "unknown scheme 'bogus'"),
            ("redis://:pw@cache:6379/0", "must not contain a password"),
            ("redis://cache:not-a-port/0", "not a valid Redis URL: Port could not be cast"),
            ("redis://${MSHIP_TEST_UNSET_HOST}:6379/0", "MSHIP_TEST_UNSET_HOST"),
        ],
    )
    def test_start_refuses_a_bad_state_store_before_starting_its_head(self, uri, match):
        from modelship import driver
        from modelship.deploy import serve_utils

        os.environ["MSHIP_STATE_STORE"] = uri
        with (
            patch.object(serve_utils, "start_head") as mock_start_head,
            pytest.raises(SystemExit, match=f"^error: .*{match}"),
        ):
            driver._start(parse_args("start", []))
        mock_start_head.assert_not_called()

    def test_deploy_refuses_without_a_local_cluster(self):
        from modelship import driver
        from modelship.deploy import serve_utils

        with (
            patch.object(serve_utils, "local_ray_clusters", return_value=set()),
            patch.object(serve_utils, "attach_cluster") as mock_attach,
            pytest.raises(SystemExit, match="mship start"),
        ):
            driver._deploy(parse_args("deploy", []))
        mock_attach.assert_not_called()

    def _deploy(self, argv, existing_apps, outcome=None, waiting=None, found=True):
        from modelship import driver
        from modelship.deploy import serve_utils

        outcome = outcome or {
            "id": "r1",
            "state": "succeeded",
            "reason": "",
            "models": {"a": "up"},
            "diff": ["4. add a", "7. switch the gateway and commit"],
            "version": 1,
        }
        receipt = {"id": "r1", "behind": None, "outcome": "outcome-ref"}
        coordinator = MagicMock()
        coordinator.cluster_settings.remote.return_value = "settings-ref"

        def get(ref):
            return _HEAD_SETTINGS if ref == "settings-ref" else (waiting or (lambda _ref: outcome))(ref)

        with (
            patch.object(serve_utils, "local_ray_clusters", return_value={"10.0.0.1:6380"}),
            patch.object(serve_utils, "attach_cluster"),
            patch.object(serve_utils, "start_serve") as mock_serve,
            patch.object(serve_utils, "get_existing_apps", return_value=existing_apps),
            patch.object(serve_utils, "start_gateway") as mock_gateway,
            patch("modelship.deploy.deploy_coordinator.find_coordinator", return_value=coordinator if found else None),
            patch.object(driver, "_log_cluster"),
            patch.object(driver, "_send", return_value=receipt) as mock_send,
            patch("ray.get", side_effect=get) as mock_get,
        ):
            args = parse_args("deploy", argv)
            apply_args_to_env(args)
            driver._deploy(args)
        return SimpleNamespace(
            gateway=mock_gateway, send=mock_send, get=mock_get, serve=mock_serve, coordinator=coordinator
        )

    def test_deploy_refuses_a_missing_default_gateway(self):
        with pytest.raises(SystemExit, match="no gateway 'modelship'"):
            self._deploy([], existing_apps=set())

    def test_deploy_without_a_deploy_coordinator_exits_4(self, capsys):
        with pytest.raises(SystemExit) as exc:
            self._deploy([], existing_apps={"modelship"}, found=False)
        assert exc.value.code == 4
        assert "no deploy coordinator on this cluster after 0 min; `mship start` creates it" in capsys.readouterr().err

    def test_waits_for_a_local_node_then_the_deploy_coordinator(self, caplog):
        from modelship import driver, remote
        from modelship.deploy import serve_utils

        caplog.set_level(logging.INFO, logger="modelship")
        coordinator = MagicMock()
        with (
            patch.object(remote, "HEAD_WAIT_S", 60),
            patch.object(driver.time, "sleep") as sleep,
            patch.object(serve_utils, "local_ray_clusters", side_effect=[set(), set(), {"10.0.0.1:6380"}]),
            patch.object(serve_utils, "attach_cluster") as attach,
            patch("modelship.deploy.deploy_coordinator.find_coordinator", side_effect=[None, coordinator]),
            patch.object(driver, "_serve_logging", return_value=(logging.INFO, None)),
        ):
            assert driver._attach_when_ready() is coordinator
        attach.assert_called_once()
        assert sleep.call_count == 3
        assert caplog.messages == [
            "Waiting for a Ray node on this machine.",
            "Waiting for `mship start` to create the deploy coordinator.",
        ]

    def test_a_signal_stops_the_wait(self, caplog):
        from modelship import driver
        from modelship.deploy import serve_utils

        caplog.set_level(logging.INFO, logger="modelship")

        def interrupted():
            driver.signal.signal.call_args_list[0].args[1](signal.SIGINT, None)

        with (
            patch.object(serve_utils, "local_ray_clusters", side_effect=interrupted),
            pytest.raises(SystemExit) as exc,
        ):
            driver._attach_when_ready()
        assert exc.value.code == 130
        assert f"Stopped waiting (signal {signal.SIGINT})." in caplog.messages

    def test_deploy_sends_to_the_deploy_coordinator_it_found(self):
        deployed = self._deploy([], existing_apps={"modelship"})
        assert deployed.send.call_args.args[2] is deployed.coordinator

    @pytest.mark.parametrize(("argv", "reconcile"), [([], False), (["--reconcile"], True)])
    def test_deploy_reconciles_only_when_asked(self, argv, reconcile):
        deployed = self._deploy(argv, existing_apps={"modelship"})
        assert deployed.send.call_args.kwargs == {"reconcile": reconcile}

    def test_deploy_creates_a_named_gateway_that_is_missing(self):
        deployed = self._deploy(["--gateway-name", "edge"], existing_apps={"modelship"})
        assert deployed.gateway.call_args.args[0] == "edge"
        assert deployed.send.call_args.args[1] == "edge"

    def test_a_gateway_deploy_creates_gets_the_head_settings(self):
        os.environ["MSHIP_STATE_STORE"] = "redis://deploy-host:6379/0"
        os.environ["MSHIP_METRICS"] = "true"
        deployed = self._deploy(["--gateway-name", "edge"], existing_apps={"modelship"})
        assert deployed.gateway.call_args.args[1] == "head-logging"
        assert deployed.gateway.call_args.args[3] == _HEAD_SETTINGS["env"]
        assert deployed.gateway.call_args.args[4] == "head-sizing"

    def test_deploy_starts_serve_with_the_head_logging(self):
        self._deploy([], existing_apps={"modelship"}).serve.assert_called_once_with("head-logging")

    def test_deploy_reuses_an_existing_gateway(self):
        deployed = self._deploy([], existing_apps={"modelship"})
        deployed.gateway.assert_not_called()
        deployed.send.assert_called_once()

    def test_deploy_exits_once_sent(self, caplog):
        caplog.set_level(logging.INFO, logger="modelship")
        deployed = self._deploy([], existing_apps={"modelship"})
        deployed.send.assert_called_once()
        assert [c.args[0] for c in deployed.get.call_args_list] == ["settings-ref"]
        assert "Follow it in the head's log; cancel it with `mship deploy --cancel r1`." in caplog.messages

    def test_deploy_with_wait_waits_for_the_outcome(self, caplog):
        caplog.set_level(logging.INFO, logger="modelship")
        deployed = self._deploy(["--wait"], existing_apps={"modelship"})
        assert [c.args[0] for c in deployed.get.call_args_list] == ["settings-ref", "outcome-ref"]
        assert caplog.messages[-5:] == [
            "Deploy r1's diff:",
            "  4. add a",
            "  7. switch the gateway and commit",
            "  a: up",
            "Deploy r1 succeeded; the gateway is on version 1.",
        ]

    @pytest.mark.parametrize(
        ("state", "message"), [("failed", "Deploy r1 failed: boom"), ("cancelled", "Deploy r1 cancelled.")]
    )
    def test_deploy_exits_nonzero_when_the_request_does_not_succeed(self, state, message, caplog):
        caplog.set_level(logging.INFO, logger="modelship")
        outcome = {"id": "r1", "state": state, "reason": "boom", "models": {}, "diff": [], "version": None}
        with pytest.raises(SystemExit) as exc:
            self._deploy(["--wait"], existing_apps={"modelship"}, outcome=outcome)
        assert exc.value.code == 1
        assert message in caplog.messages

    def test_a_lost_deploy_coordinator_exits_nonzero(self, caplog):
        def lost(ref):
            raise RayActorError()

        with pytest.raises(SystemExit) as exc:
            self._deploy(["--wait"], existing_apps={"modelship"}, waiting=lost)
        assert exc.value.code == 1
        assert "Deploy r1 was lost: the deploy coordinator restarted. Run the deploy again." in caplog.messages

    def test_a_signal_while_waiting_only_stops_waiting(self, caplog):
        from modelship import driver

        caplog.set_level(logging.INFO, logger="modelship")

        def interrupted(ref):
            handler = driver.signal.signal.call_args.args[1]
            handler(signal.SIGINT, None)

        with patch("modelship.deploy.deploy_coordinator.DeployCoordinator") as ledger, pytest.raises(SystemExit) as exc:
            self._deploy(["--wait"], existing_apps={"modelship"}, waiting=interrupted)
        assert exc.value.code == 130
        ledger.assert_not_called()
        assert any("deploy r1 keeps running" in message for message in caplog.messages)


class TestSend:
    @pytest.fixture
    def send(self, monkeypatch, tmp_path):
        from modelship import driver

        monkeypatch.delenv("MSHIP_GATEWAY_NAME", raising=False)
        monkeypatch.chdir(tmp_path)
        coordinator = MagicMock()
        coordinator.submit.remote.side_effect = lambda request: {"id": "r1", "behind": "r0", "outcome": "ref"}
        submitted = []

        def run(argv, command="deploy"):
            args = parse_args(command, argv)
            with patch("ray.get", side_effect=lambda value: value):
                receipt = driver._send(args, "gw", coordinator, reconcile=command == "start" or args.reconcile)
            submitted.append(coordinator.submit.remote.call_args.args[0])
            return receipt

        return SimpleNamespace(run=run, submitted=submitted)

    def test_a_config_from_the_job_is_sent_even_with_reconcile(self, send):
        from modelship import remote

        config = {"metadata": {remote.MODELS_YAML_KEY: "models:\n  - name: a\n"}}
        with patch.dict(os.environ, {remote.RAY_JOB_CONFIG_ENV_VAR: json.dumps(config)}):
            send.run(["--config-from-job", "--reconcile"])
        (request,) = send.submitted
        assert (request.mode, request.models) == ("reconcile", [{"name": "a"}])

    def test_models_given_are_sent_additively(self, send):
        receipt = send.run(
            ["--model", "org/qwen-gguf:qwen.gguf", "--model.loader", "llama_server", "--model.usecase", "generate"]
        )
        (request,) = send.submitted
        assert (request.gateway, request.mode, request.strategy) == ("gw", "additive", "blue_green")
        assert request.models[0]["model"] == "org/qwen-gguf:qwen.gguf"
        assert receipt["id"] == "r1"

    def test_reconcile_and_the_replace_strategy_are_carried(self, send, tmp_path):
        config = tmp_path / "models.yaml"
        config.write_text("models: []\n")
        send.run(["--config", str(config), "--reconcile", "--replace-strategy", "stop_start"])
        (request,) = send.submitted
        assert (request.mode, request.strategy, request.models) == ("reconcile", "stop_start", [])

    def test_models_given_to_start_are_sent_as_a_reconcile(self, send, tmp_path):
        config = tmp_path / "models.yaml"
        config.write_text("models: []\n")
        send.run(["--config", str(config)], command="start")
        (request,) = send.submitted
        assert (request.mode, request.strategy, request.models) == ("reconcile", "blue_green", [])

    def test_pipelines_alone_are_sent_with_no_models(self, send):
        send.run(["--pipeline", "assistant", "--pipeline.realtime-config.llm", "qwen"])
        (request,) = send.submitted
        assert (request.mode, request.models) == ("additive", [])
        assert request.pipelines == [{"name": "assistant", "realtime_config": {"llm": "qwen"}}]

    def test_pipelines_alone_given_to_start_are_a_reconcile_not_a_bare_request(self, send):
        send.run(["--pipeline", "assistant", "--pipeline.realtime-config.llm", "qwen"], command="start")
        (request,) = send.submitted
        assert (request.mode, request.models, request.pipelines) == (
            "reconcile",
            [],
            [{"name": "assistant", "realtime_config": {"llm": "qwen"}}],
        )

    def test_a_configs_pipelines_ride_the_request(self, send, tmp_path):
        config = tmp_path / "models.yaml"
        config.write_text("models: []\npipelines:\n  - {name: assistant, llm: qwen}\n")
        send.run(["--config", str(config)])
        assert send.submitted[0].pipelines == [{"name": "assistant", "llm": "qwen"}]

    @pytest.mark.parametrize(("command", "argv"), [("deploy", ["--reconcile"]), ("deploy", []), ("start", [])])
    def test_no_models_sends_a_bare_request(self, send, command, argv):
        send.run(argv, command=command)
        assert send.submitted[0].mode == "bare"
        assert send.submitted[0].models is None

    def test_the_per_deploy_settings_ride_the_request(self, send, monkeypatch):
        monkeypatch.setenv("MSHIP_GATEWAY_NAME", "edge")
        send.run(["--reconcile"])
        assert send.submitted[0].env["MSHIP_GATEWAY_NAME"] == "edge"

    def test_the_state_store_is_neither_opened_nor_sent(self, send, monkeypatch):
        monkeypatch.setenv("MSHIP_STATE_STORE", "redis://deploy-host:6379/0")
        with patch("modelship.state.get_state_store") as opened:
            send.run(["--reconcile"])
        opened.assert_not_called()
        assert "MSHIP_STATE_STORE" not in send.submitted[0].env

    def test_logging_and_metrics_are_not_sent(self, send, monkeypatch):
        for name in CLUSTER_ENV_DEFAULTS | NODE_ENV_DEFAULTS:
            monkeypatch.setenv(name, "from-deploy")
        send.run(["--reconcile"])
        assert set(CLUSTER_ENV_DEFAULTS | NODE_ENV_DEFAULTS).isdisjoint(send.submitted[0].env)


class TestPrepareStateStore:
    @pytest.mark.parametrize(("uri", "warns"), [("memory://", True), ("redis://head:6379/0", False)])
    def test_seeds_the_compaction_key_and_warns_only_for_memory(self, monkeypatch, caplog, uri, warns):
        from modelship import driver

        caplog.set_level(logging.WARNING, logger="modelship")
        monkeypatch.setenv("MSHIP_STATE_STORE", uri)
        with patch("modelship.openai.compaction_crypto.ensure_key_seeded") as seeded:
            driver._prepare_state_store()
        seeded.assert_called_once()
        assert any("non-durable" in message for message in caplog.messages) is warns


class TestRemoteDeploy:
    def _run(self, argv):
        from modelship import driver

        with (
            patch.dict(os.environ),
            patch("modelship.remote.run") as run_remote,
            patch.object(driver, "_deploy") as deploy,
        ):
            os.environ.pop("MSHIP_RAY_DASHBOARD_URL", None)
            driver.run("deploy", argv)
        deploy.assert_not_called()
        return run_remote.call_args.args

    def test_goes_to_the_dashboard_with_the_config(self):
        argv = ["--ray-dashboard-url", "http://head:8265", "--config", "m.yaml", "--wait"]
        assert self._run(argv) == ("http://head:8265", argv, "m.yaml")

    @pytest.mark.parametrize("extra", [[], ["--cancel", "r1"], ["--model", "org/repo"]])
    def test_ships_no_config_without_one(self, extra):
        assert self._run(["--ray-dashboard-url", "http://head:8265", *extra])[2] is None


class TestCancelCommand:
    def _cancel(self, result, *, clusters=frozenset({"10.0.0.1:6380"}), actor=True, argv=(), waiting=None):
        from modelship import driver
        from modelship.deploy import serve_utils

        coordinator = MagicMock()
        coordinator.cancel.remote.return_value = result
        rolled_back = {"id": "r1", "state": "cancelled", "reason": "", "models": {"a": "rolled back"}, "diff": []}
        with (
            patch.object(serve_utils, "local_ray_clusters", return_value=set(clusters)),
            patch.object(serve_utils, "attach_cluster"),
            patch("modelship.deploy.deploy_coordinator.find_coordinator", return_value=coordinator if actor else None),
            patch("ray.get", side_effect=waiting or (lambda value: rolled_back if value == "outcome-ref" else value)),
            patch.object(driver.signal, "signal"),
            patch("modelship.remote.HEAD_WAIT_S", 0),
        ):
            driver._cancel(parse_args("deploy", ["--cancel", "r1", *argv]))
        return coordinator

    def test_deploy_with_cancel_runs_the_cancel(self):
        from modelship import driver

        with (
            patch.dict(os.environ),
            patch.object(driver, "configure_logging"),
            patch.object(driver, "_cancel") as cancel,
            patch.object(driver, "_deploy") as deploy,
        ):
            driver.run("deploy", ["--cancel", "r1"])
        assert cancel.call_args.args[0].cancel == "r1"
        deploy.assert_not_called()

    def test_cancels_the_deploy(self, caplog):
        caplog.set_level(logging.INFO, logger="modelship")
        coordinator = self._cancel({"cancelled": True, "message": "deploy r1 cancelled"})
        coordinator.cancel.remote.assert_called_once_with("r1")
        assert "Deploy r1 cancelled." in caplog.messages

    def test_wait_waits_for_the_rollback(self, caplog):
        caplog.set_level(logging.INFO, logger="modelship")
        result = {
            "cancelled": True,
            "message": "deploy r1 is being cancelled and rolled back",
            "outcome": "outcome-ref",
        }
        self._cancel(result, argv=["--wait"])
        assert caplog.messages[-2:] == ["  a: rolled back", "Deploy r1 cancelled."]

    def test_wait_exits_nonzero_when_the_deploy_ends_otherwise(self, caplog):
        result = {
            "cancelled": True,
            "message": "deploy r1 is being cancelled and rolled back",
            "outcome": "outcome-ref",
        }
        failed = {"id": "r1", "state": "failed", "reason": "boom", "models": {}, "diff": []}

        with pytest.raises(SystemExit) as exc:
            self._cancel(result, argv=["--wait"], waiting=lambda value: failed if value == "outcome-ref" else value)
        assert exc.value.code == 1
        assert "Deploy r1 failed: boom" in caplog.messages

    def test_wait_exits_nonzero_when_the_deploy_coordinator_is_lost(self, caplog):
        result = {
            "cancelled": True,
            "message": "deploy r1 is being cancelled and rolled back",
            "outcome": "outcome-ref",
        }

        def lost(value):
            if value == "outcome-ref":
                raise RayActorError()
            return value

        with pytest.raises(SystemExit) as exc:
            self._cancel(result, argv=["--wait"], waiting=lost)
        assert exc.value.code == 1
        assert (
            "Deploy r1 was lost: the deploy coordinator restarted, which rolls back what wasn't committed."
            in caplog.messages
        )

    def test_a_signal_while_waiting_only_stops_waiting(self, caplog):
        from modelship import driver

        caplog.set_level(logging.INFO, logger="modelship")
        result = {
            "cancelled": True,
            "message": "deploy r1 is being cancelled and rolled back",
            "outcome": "outcome-ref",
        }

        def interrupted(value):
            if value != "outcome-ref":
                return value
            handler = driver.signal.signal.call_args.args[1]
            handler(signal.SIGINT, None)

        with pytest.raises(SystemExit) as exc:
            self._cancel(result, argv=["--wait"], waiting=interrupted)
        assert exc.value.code == 130
        assert f"Stopped waiting (signal {signal.SIGINT}); deploy r1 keeps rolling back." in caplog.messages

    def test_exits_nonzero_when_nothing_was_cancelled(self):
        with pytest.raises(SystemExit, match="no queued or running deploy r1"):
            self._cancel({"cancelled": False, "message": "no queued or running deploy r1"})

    def test_refuses_without_a_local_cluster(self):
        with pytest.raises(SystemExit, match="no Ray cluster"):
            self._cancel({}, clusters=frozenset())

    def test_a_cluster_without_a_deploy_coordinator_exits_4(self):
        with pytest.raises(SystemExit) as exc:
            self._cancel({}, actor=False)
        assert exc.value.code == 4


class TestStopHead:
    def _stop(self, env, pop=(), ray_up=True):
        from modelship import driver
        from modelship.deploy import removal, serve_utils

        with (
            patch.dict(os.environ, env, clear=False),
            patch("ray.is_initialized", return_value=ray_up),
            patch.object(removal, "delete_apps") as mock_delete,
            patch.object(serve_utils, "shutdown_ray") as mock_shutdown,
        ):
            for key in pop:
                os.environ.pop(key, None)
            driver._stop_head()
        return mock_delete, mock_shutdown

    def test_deletes_the_model_apps_then_every_app_then_stops_ray(self):
        mock_delete, mock_shutdown = self._stop({}, pop=("RAY_REDIS_ADDRESS",))
        assert mock_delete.call_args_list == [call(30.0, models_only=True), call(30.0)]
        mock_shutdown.assert_called_once_with()

    def test_redis_backed_gcs_keeps_the_apps(self):
        mock_delete, mock_shutdown = self._stop({"RAY_REDIS_ADDRESS": "redis:6379"})
        mock_delete.assert_not_called()
        mock_shutdown.assert_called_once_with()

    def test_a_head_that_never_came_up_touches_nothing(self):
        mock_delete, mock_shutdown = self._stop({}, pop=("RAY_REDIS_ADDRESS",), ray_up=False)
        mock_delete.assert_not_called()
        mock_shutdown.assert_not_called()


class TestShutdownRay:
    def test_stops_ray_without_shutting_serve_down(self):
        from modelship.deploy import serve_utils

        with (
            patch.object(serve_utils.serve, "shutdown") as mock_serve,
            patch.object(serve_utils.ray, "shutdown") as mock_ray,
        ):
            serve_utils.shutdown_ray()
        mock_serve.assert_not_called()
        mock_ray.assert_called_once()


class TestLogGpus:
    def test_logs_only_the_gpus_the_node_advertises(self, caplog):
        from modelship import driver
        from modelship.hardware import GPUInfo

        gpus = [GPUInfo(index=i, available_bytes=2**30, name=f"gpu{i}") for i in range(2)]
        with patch("modelship.hardware.detect_gpus", return_value=gpus), caplog.at_level(logging.INFO):
            driver._log_gpus(1)
        assert "This node advertises GPU 0: gpu0" in caplog.text
        assert "gpu1" not in caplog.text

    def test_a_node_that_advertises_none_detects_nothing(self):
        from modelship import driver

        with patch("modelship.hardware.detect_gpus") as detect:
            driver._log_gpus(0)
        detect.assert_not_called()


class TestSignalHandlersOutliveRay:
    """ray.init and Node() each install a SIGTERM handler of their own; ours must win."""

    @pytest.fixture(autouse=True)
    def _restore(self):
        saved = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
        with patch.dict(os.environ, {"MSHIP_GCS_ADDRESS": "head:6380"}, clear=False):
            os.environ.pop("MSHIP_GATEWAY_NAME", None)
            os.environ.pop("MSHIP_STATE_STORE", None)
            yield
        for sig, handler in saved.items():
            signal.signal(sig, handler)

    @staticmethod
    def _ray_takes_sigterm(*_args):
        signal.signal(signal.SIGTERM, lambda *_: None)

    def test_start(self):
        from modelship import driver
        from modelship.deploy import serve_utils

        with (
            patch.object(serve_utils, "local_ray_clusters", return_value=set()),
            patch.object(serve_utils, "start_head", side_effect=self._ray_takes_sigterm),
            patch.object(serve_utils, "start_serve"),
            patch.object(serve_utils, "start_gateway"),
            patch.object(driver, "_log_cluster"),
            patch.object(driver, "_log_join_hint"),
            patch.object(driver, "_log_gpus"),
            patch.object(driver, "_prepare_state_store"),
            patch("modelship.deploy.deploy_coordinator.get_or_create_coordinator"),
            patch("modelship.deploy.gateway_coordinator.get_or_create_gateway_coordinator"),
            patch.object(driver, "_send"),
            patch.object(driver.signal, "pause"),
        ):
            driver._start(parse_args("start", []))
        assert signal.getsignal(signal.SIGTERM).__name__ == "_cleanup"

    def test_join(self):
        from modelship import driver
        from modelship.deploy import serve_utils

        with (
            patch.object(serve_utils, "join_cluster", side_effect=self._ray_takes_sigterm),
            patch.object(serve_utils, "supervise_join_node"),
            patch.object(driver, "_log_gpus"),
        ):
            driver._join()
        assert signal.getsignal(signal.SIGTERM).__name__ == "_leave"


class TestRepeatSignals:
    @pytest.fixture(autouse=True)
    def _restore(self):
        saved = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
        yield
        for sig, handler in saved.items():
            signal.signal(sig, handler)

    def test_a_signal_during_the_handler_is_dropped(self):
        from modelship import driver

        calls = []

        def _stop(sig, _frame):
            calls.append(sig)
            if len(calls) == 1:
                os.kill(os.getpid(), signal.SIGINT)

        driver._on_signals(_stop)
        os.kill(os.getpid(), signal.SIGTERM)
        assert calls == [signal.SIGTERM]


class TestRandSuffix:
    def test_default_length(self):
        suffix = rand_suffix()
        assert len(suffix) == 5

    def test_custom_length(self):
        suffix = rand_suffix(10)
        assert len(suffix) == 10

    def test_chars_are_alphanumeric_lowercase(self):
        for _ in range(50):
            suffix = rand_suffix()
            assert all(c.islower() or c.isdigit() for c in suffix)


class TestBuildDeploymentOptions:
    def test_basic_options(self):
        config = ModelshipModelConfig(
            name="test-model",
            model="some-model",
            usecase=ModelUsecase.generate,
            loader=ModelLoader.vllm,
            num_gpus=1,
            num_cpus=2,
        )
        opts = build_deployment_options(config)
        actor = opts["ray_actor_options"]
        assert actor["num_gpus"] == 1
        assert actor["num_cpus"] == 2
        assert "env_vars" in actor["runtime_env"]
        assert "pip" not in actor["runtime_env"]
        assert "placement_group_bundles" not in opts

    def test_llama_server_honors_num_gpus(self):
        config = ModelshipModelConfig(
            name="test-model",
            model="some-model",
            usecase=ModelUsecase.generate,
            loader=ModelLoader.llama_server,
            num_gpus=2,
        )
        opts = build_deployment_options(config)
        assert opts["ray_actor_options"]["num_gpus"] == 2
        assert "placement_group_bundles" not in opts

    def test_llama_server_num_gpus_zero_stays_cpu(self):
        config = ModelshipModelConfig(
            name="test-model",
            model="some-model",
            usecase=ModelUsecase.generate,
            loader=ModelLoader.llama_server,
            num_gpus=0,
        )
        opts = build_deployment_options(config)
        assert opts["ray_actor_options"]["num_gpus"] == 0

    def test_llama_server_honors_fractional_num_gpus(self):
        config = ModelshipModelConfig(
            name="test-model",
            model="some-model",
            usecase=ModelUsecase.generate,
            loader=ModelLoader.llama_server,
            num_gpus=0.5,
        )
        opts = build_deployment_options(config)
        assert opts["ray_actor_options"]["num_gpus"] == 0.5

    def test_sherpa_onnx_num_gpus_forced_to_zero(self):
        # sherpa_onnx never touches CUDA or CoreML (CPU only); a nonzero num_gpus
        # here would just reserve GPU capacity the loader never uses.
        config = ModelshipModelConfig(
            name="test-model",
            model="kokoro-en-v0_19",
            usecase=ModelUsecase.tts,
            loader=ModelLoader.sherpa_onnx,
            num_gpus=1,
        )
        opts = build_deployment_options(config)
        assert opts["ray_actor_options"]["num_gpus"] == 0
        assert opts["ray_actor_options"]["label_selector"]["modelship/variant"] == "in(cuda,cpu,vulkan,metal)"

    def test_stable_diffusion_cpp_keeps_its_gpu_and_asks_for_a_gpu_node(self):
        config = ModelshipModelConfig(
            name="test-model",
            model="some-model",
            usecase=ModelUsecase.image,
            loader=ModelLoader.stable_diffusion_cpp,
            num_gpus=1,
        )
        opts = build_deployment_options(config)
        assert opts["ray_actor_options"]["num_gpus"] == 1
        assert opts["ray_actor_options"]["label_selector"] == {"modelship/variant": "in(cuda,vulkan,metal)"}

    def test_passthrough_env_vars_forwarded_to_replicas(self, monkeypatch):
        monkeypatch.setenv("MSHIP_METRICS", "false")
        monkeypatch.setenv("MSHIP_GATEWAY_NAME", "edge")
        monkeypatch.setenv("MSHIP_PREFLIGHT", "false")
        monkeypatch.setenv("MSHIP_RESPONSES_TTL_S", "60")
        monkeypatch.setenv("MSHIP_STATE_SWEEP_INTERVAL_S", "30")
        config = ModelshipModelConfig(
            name="test-model",
            model="some-model",
            usecase=ModelUsecase.generate,
            loader=ModelLoader.vllm,
            num_gpus=1,
        )
        env_vars = build_deployment_options(config)["ray_actor_options"]["runtime_env"]["env_vars"]
        assert env_vars["MSHIP_METRICS"] == "false"
        assert env_vars["MSHIP_GATEWAY_NAME"] == "edge"
        # Preflight is the model's `preflight` field; the old env switch isn't forwarded.
        assert "MSHIP_PREFLIGHT" not in env_vars
        # Gateway / memory-store settings: nothing in a model replica reads them.
        assert "MSHIP_RESPONSES_TTL_S" not in env_vars
        assert "MSHIP_STATE_SWEEP_INTERVAL_S" not in env_vars

    def test_the_state_store_is_this_processes_whatever_the_request_carries(self, monkeypatch):
        monkeypatch.setenv("MSHIP_STATE_STORE", "redis://head:6379/0")
        config = ModelshipModelConfig(
            name="test-model",
            model="some-model",
            usecase=ModelUsecase.generate,
            loader=ModelLoader.vllm,
            num_gpus=1,
        )
        env = {"MSHIP_GATEWAY_NAME": "edge", "MSHIP_STATE_STORE": "redis://deploy-host:6379/0"}
        env_vars = build_deployment_options(config, env)["ray_actor_options"]["runtime_env"]["env_vars"]
        assert env_vars["MSHIP_STATE_STORE"] == "redis://head:6379/0"
        assert env_vars["MSHIP_GATEWAY_NAME"] == "edge"

    def test_the_default_state_store_is_forwarded_explicitly(self, monkeypatch):
        monkeypatch.delenv("MSHIP_STATE_STORE", raising=False)
        config = ModelshipModelConfig(
            name="test-model",
            model="some-model",
            usecase=ModelUsecase.generate,
            loader=ModelLoader.vllm,
            num_gpus=1,
        )
        env_vars = build_deployment_options(config, {})["ray_actor_options"]["runtime_env"]["env_vars"]
        assert env_vars["MSHIP_STATE_STORE"] == "memory://"

    def test_unset_settings_leave_out_per_deploy_ones_and_default_cluster_ones(self, monkeypatch):
        monkeypatch.delenv("MSHIP_METRICS", raising=False)
        monkeypatch.delenv("MSHIP_GATEWAY_NAME", raising=False)
        config = ModelshipModelConfig(
            name="test-model",
            model="some-model",
            usecase=ModelUsecase.generate,
            loader=ModelLoader.vllm,
            num_gpus=1,
        )
        env_vars = build_deployment_options(config)["ray_actor_options"]["runtime_env"]["env_vars"]
        assert env_vars["MSHIP_METRICS"] == "true"
        assert "MSHIP_GATEWAY_NAME" not in env_vars

    def test_cluster_settings_are_this_processes_and_node_settings_are_not_forwarded(self):
        config = ModelshipModelConfig(
            name="test-model",
            model="some-model",
            usecase=ModelUsecase.generate,
            loader=ModelLoader.vllm,
            num_gpus=1,
        )
        env = {"MSHIP_LOG_FORMAT": "text", "MSHIP_METRICS": "true"}
        head = {"MSHIP_LOG_FORMAT": "json", "MSHIP_METRICS": "false", "MSHIP_LOG_LEVEL": "TRACE"}
        with patch.dict(os.environ, head, clear=True):
            env_vars = build_deployment_options(config, env)["ray_actor_options"]["runtime_env"]["env_vars"]
        assert (env_vars["MSHIP_LOG_FORMAT"], env_vars["MSHIP_METRICS"]) == ("json", "false")
        assert set(NODE_ENV_DEFAULTS).isdisjoint(env_vars)
        for key in build_cache_env_vars():
            assert key in env_vars

    def test_pipeline_parallel_uses_placement_group(self):
        # num_gpus=2 + pp=2 satisfies world_size==num_gpus; the outer actor sits in
        # bundle 0 with no GPU, and vLLM workers claim the rest via the inherited placement group.
        config = ModelshipModelConfig(
            name="test-model",
            model="some-model",
            usecase=ModelUsecase.generate,
            loader=ModelLoader.vllm,
            num_gpus=2,
            vllm_engine_kwargs=VllmEngineConfig(pipeline_parallel_size=2),
        )
        opts = build_deployment_options(config)
        assert opts["ray_actor_options"]["num_gpus"] == 0
        assert opts["placement_group_strategy"] == "STRICT_PACK"
        bundles = opts["placement_group_bundles"]
        assert len(bundles) == 2
        assert all(b["GPU"] == 1.0 for b in bundles)

    def test_tp_times_pp_builds_pg(self):
        config = ModelshipModelConfig(
            name="test-model",
            model="some-model",
            usecase=ModelUsecase.generate,
            loader=ModelLoader.vllm,
            num_gpus=4,
            vllm_engine_kwargs=VllmEngineConfig(
                tensor_parallel_size=2,
                pipeline_parallel_size=2,
            ),
        )
        opts = build_deployment_options(config)
        assert opts["ray_actor_options"]["num_gpus"] == 0
        assert len(opts["placement_group_bundles"]) == 4
        assert all(b["GPU"] == 1.0 for b in opts["placement_group_bundles"])

    def test_single_slot_skips_placement_group(self):
        config = ModelshipModelConfig(
            name="test-model",
            model="some-model",
            usecase=ModelUsecase.generate,
            loader=ModelLoader.vllm,
            num_gpus=0.3,
        )
        opts = build_deployment_options(config)
        assert opts["ray_actor_options"]["num_gpus"] == 0.3
        assert "placement_group_bundles" not in opts

    def test_max_ongoing_requests_omitted_by_default(self):
        config = ModelshipModelConfig(
            name="test-model",
            model="some-model",
            usecase=ModelUsecase.generate,
            loader=ModelLoader.vllm,
            num_gpus=1,
        )
        opts = build_deployment_options(config)
        assert "max_ongoing_requests" not in opts

    def test_max_ongoing_requests_forwarded_when_set(self):
        config = ModelshipModelConfig(
            name="test-model",
            model="some-model",
            usecase=ModelUsecase.generate,
            loader=ModelLoader.vllm,
            num_gpus=1,
            max_ongoing_requests=256,
        )
        opts = build_deployment_options(config)
        assert opts["max_ongoing_requests"] == 256

    def test_max_ongoing_requests_forwarded_for_multi_slot(self):
        # Multi-slot (PG) deploys carry the cap alongside placement_group_bundles.
        config = ModelshipModelConfig(
            name="test-model",
            model="some-model",
            usecase=ModelUsecase.generate,
            loader=ModelLoader.vllm,
            num_gpus=2,
            vllm_engine_kwargs=VllmEngineConfig(tensor_parallel_size=2),
            max_ongoing_requests=64,
        )
        opts = build_deployment_options(config)
        assert opts["max_ongoing_requests"] == 64
        assert len(opts["placement_group_bundles"]) == 2


class TestBuildDeploymentOptionsLabelSelector:
    def test_single_slot_selects_the_nodes_that_run_it(self):
        config = ModelshipModelConfig(
            name="m", model="x", usecase=ModelUsecase.generate, loader=ModelLoader.vllm, num_gpus=0
        )
        opts = build_deployment_options(config)
        assert opts["ray_actor_options"]["label_selector"] == {
            "modelship/variant": "in(cpu,vulkan)",
            "modelship/os": "linux",
            "modelship/loader-vllm": "true",
        }
        assert opts["ray_actor_options"]["runtime_env"]["py_executable"] == "mship-python-vllm"
        assert "resources" not in opts["ray_actor_options"]

    def test_multi_slot_selects_on_every_bundle_not_actor(self):
        config = ModelshipModelConfig(
            name="m",
            model="x",
            usecase=ModelUsecase.generate,
            loader=ModelLoader.vllm,
            num_gpus=2,
            vllm_engine_kwargs=VllmEngineConfig(tensor_parallel_size=2),
            node_selector={"gpu": "fast"},
        )
        opts = build_deployment_options(config)
        assert "label_selector" not in opts["ray_actor_options"]
        assert opts["placement_group_bundles"] == [{"GPU": 1, "CPU": 0.1}] * 2
        selector = {
            "modelship/variant": "in(cuda)",
            "modelship/os": "linux",
            "modelship/loader-vllm": "true",
            "gpu": "fast",
        }
        assert opts["placement_group_bundle_label_selector"] == [selector] * 2
        # vLLM's workers inherit it from the outer actor.
        assert opts["ray_actor_options"]["runtime_env"]["py_executable"] == "mship-python-vllm"

    @pytest.mark.parametrize(("num_gpus", "variants"), [(0, "in(cuda,cpu,vulkan,metal)"), (1, "in(cuda,vulkan,metal)")])
    def test_llama_server_selects_the_variants_for_its_device(self, num_gpus, variants):
        config = ModelshipModelConfig(
            name="m", model="x", usecase=ModelUsecase.generate, loader=ModelLoader.llama_server, num_gpus=num_gpus
        )
        opts = build_deployment_options(config)
        assert opts["ray_actor_options"]["label_selector"] == {"modelship/variant": variants}

    def test_node_selector_picks_the_variant(self):
        config = ModelshipModelConfig(
            name="m",
            model="x",
            usecase=ModelUsecase.generate,
            loader=ModelLoader.llama_server,
            num_gpus=1,
            node_selector={"modelship/variant": "vulkan"},
        )
        opts = build_deployment_options(config)
        assert opts["ray_actor_options"]["label_selector"] == {"modelship/variant": "vulkan"}

    def test_node_selector_is_in_the_fingerprint(self):
        base = {"name": "m", "model": "x", "usecase": ModelUsecase.generate, "loader": ModelLoader.llama_server}
        assert (
            ModelshipModelConfig(**base).fingerprint()
            != ModelshipModelConfig(**base, node_selector={"gpu": "fast"}).fingerprint()
        )

    def test_node_selector_key_order_leaves_the_fingerprint_alone(self):
        base = {"name": "m", "model": "x", "usecase": ModelUsecase.generate, "loader": ModelLoader.llama_server}
        one = ModelshipModelConfig(**base, node_selector={"gpu": "fast", "rack": "r1"})
        other = ModelshipModelConfig(**base, node_selector={"rack": "r1", "gpu": "fast"})
        assert one.fingerprint() == other.fingerprint()
        assert list(other.node_selector) == ["gpu", "rack"]


class TestReservationTotals:
    def test_single_slot_uses_actor_options(self):
        config = ModelshipModelConfig(
            name="test-model",
            model="some-model",
            usecase=ModelUsecase.generate,
            loader=ModelLoader.vllm,
            num_gpus=0.5,
            num_cpus=2,
        )
        opts = build_deployment_options(config)
        assert total_gpu_reservation(opts) == 0.5

    def test_multi_slot_sums_pg_bundles(self):
        config = ModelshipModelConfig(
            name="test-model",
            model="some-model",
            usecase=ModelUsecase.generate,
            loader=ModelLoader.vllm,
            num_gpus=4,
            num_cpus=2,
        )
        opts = build_deployment_options(config)
        assert total_gpu_reservation(opts) == 4


class TestDeleteApps:
    @pytest.fixture
    def serve(self, monkeypatch):
        from modelship.deploy import removal

        apps = {"gw": None, "gw.a-1234567890": None, "gw.b-1234567890": None}
        deleted: list[str] = []
        monkeypatch.setattr(removal.serve, "status", lambda: SimpleNamespace(applications=dict(apps)))
        monkeypatch.setattr(removal.serve, "delete", lambda name, _blocking=True: deleted.append(name))
        monkeypatch.setattr(removal.time, "sleep", lambda seconds: [apps.pop(name, None) for name in deleted])
        return SimpleNamespace(apps=apps, deleted=deleted)

    def test_models_only_leaves_the_gateway(self, serve):
        from modelship.deploy import removal

        removal.delete_apps(30.0, models_only=True)
        assert serve.deleted == ["gw.a-1234567890", "gw.b-1234567890"]
        assert set(serve.apps) == {"gw"}

    def test_deletes_every_app(self, serve):
        from modelship.deploy import removal

        removal.delete_apps(30.0)
        assert serve.deleted == ["gw", "gw.a-1234567890", "gw.b-1234567890"]
        assert not serve.apps

    def test_gives_up_waiting_after_the_timeout(self, serve, monkeypatch, caplog):
        from modelship.deploy import removal

        monkeypatch.setattr(removal.time, "sleep", lambda seconds: None)
        removal.delete_apps(0.0, models_only=True)
        assert "2 deployment(s) still being removed after 0 s" in caplog.text


_SIZING = {
    "autoscaling_config": {"min_replicas": 1, "max_replicas": 4, "target_ongoing_requests": 64.0},
    "max_ongoing_requests": 1024,
}


class TestStartGateway:
    def _run(self, env=None, cluster_env=None, name="gw"):
        from modelship.deploy import serve_utils

        options = MagicMock()
        with (
            patch.dict(os.environ, env or {}, clear=env is not None),
            patch.object(serve_utils.ModelshipAPI, "options", options),
            patch.object(serve_utils.serve, "run") as mock_run,
        ):
            serve_utils.start_gateway(name, MagicMock(), f"/{name}", cluster_env or {}, _SIZING)
        return options.call_args.kwargs, mock_run.call_args.kwargs

    def test_route_prefix_forwarded_to_serve_run(self):
        _, run_kwargs = self._run()
        assert run_kwargs["route_prefix"] == "/gw"

    def test_the_gateway_autoscales_with_the_given_sizing(self):
        options, _ = self._run()
        assert "num_replicas" not in options
        assert options["autoscaling_config"] == _SIZING["autoscaling_config"]
        assert options["max_ongoing_requests"] == 1024

    def test_a_replica_scaled_down_has_time_to_finish_its_streams(self):
        options, _ = self._run()
        assert options["graceful_shutdown_timeout_s"] == 600

    def test_gateway_name_pinned_from_arg(self):
        options, _ = self._run(env={}, name="edge")
        assert options["ray_actor_options"]["runtime_env"]["env_vars"]["MSHIP_GATEWAY_NAME"] == "edge"

    def test_the_cluster_settings_are_the_ones_given_not_this_processes(self):
        options, _ = self._run(
            {"MSHIP_STATE_STORE": "redis://deploy-host:6379/0", "MSHIP_LOG_FORMAT": "text"},
            cluster_env={"MSHIP_STATE_STORE": "redis://head:6379/0", "MSHIP_LOG_FORMAT": "json"},
        )
        env_vars = options["ray_actor_options"]["runtime_env"]["env_vars"]
        assert (env_vars["MSHIP_STATE_STORE"], env_vars["MSHIP_LOG_FORMAT"]) == ("redis://head:6379/0", "json")


class TestGatewaySizing:
    def test_defaults(self):
        with patch.dict(os.environ, {}, clear=True):
            assert gateway_sizing() == _SIZING

    def test_env_overrides(self):
        env = {
            "MSHIP_GATEWAY_MIN_REPLICAS": "2",
            "MSHIP_GATEWAY_MAX_REPLICAS": "8",
            "MSHIP_GATEWAY_TARGET_ONGOING_REQUESTS": "32.5",
            "MSHIP_GATEWAY_MAX_ONGOING_REQUESTS": "256",
        }
        with patch.dict(os.environ, env, clear=True):
            assert gateway_sizing() == {
                "autoscaling_config": {"min_replicas": 2, "max_replicas": 8, "target_ongoing_requests": 32.5},
                "max_ongoing_requests": 256,
            }

    def test_min_and_max_can_be_equal(self):
        with patch.dict(os.environ, {"MSHIP_GATEWAY_MIN_REPLICAS": "3", "MSHIP_GATEWAY_MAX_REPLICAS": "3"}, clear=True):
            assert gateway_sizing()["autoscaling_config"]["min_replicas"] == 3

    @pytest.mark.parametrize(
        "name, value",
        [
            ("MSHIP_GATEWAY_MIN_REPLICAS", "0"),
            ("MSHIP_GATEWAY_MIN_REPLICAS", "1.5"),
            ("MSHIP_GATEWAY_MAX_REPLICAS", "-2"),
            ("MSHIP_GATEWAY_TARGET_ONGOING_REQUESTS", "0"),
            ("MSHIP_GATEWAY_TARGET_ONGOING_REQUESTS", "many"),
            ("MSHIP_GATEWAY_MAX_ONGOING_REQUESTS", "notanint"),
        ],
    )
    def test_rejects_invalid_env(self, name, value):
        with patch.dict(os.environ, {name: value}, clear=True), pytest.raises(ValueError, match=name):
            gateway_sizing()

    def test_rejects_a_max_below_the_min(self):
        env = {"MSHIP_GATEWAY_MIN_REPLICAS": "3", "MSHIP_GATEWAY_MAX_REPLICAS": "2"}
        with (
            patch.dict(os.environ, env, clear=True),
            pytest.raises(
                ValueError, match=r"MSHIP_GATEWAY_MAX_REPLICAS \(2\) must be >= MSHIP_GATEWAY_MIN_REPLICAS \(3\)"
            ),
        ):
            gateway_sizing()


class TestGatewayRoutePrefix:
    def test_slugifies_name(self):
        from modelship.deploy import serve_utils

        assert serve_utils.gateway_route_prefix("modelship api") == "/modelship-api"
        assert serve_utils.gateway_route_prefix("llm-api") == "/llm-api"
        assert serve_utils.gateway_route_prefix("Edge_2") == "/edge_2"

    def test_no_url_safe_chars_raises(self):
        from modelship.deploy import serve_utils

        with pytest.raises(ValueError):
            serve_utils.gateway_route_prefix("!!!")


class TestGatewayFromEnv:
    @pytest.mark.parametrize("name", ["edge.eu", "edge#eu"])
    def test_a_name_with_a_dot_or_hash_is_rejected(self, monkeypatch, name):
        from modelship import driver

        monkeypatch.setenv("MSHIP_GATEWAY_NAME", name)
        with pytest.raises(SystemExit, match=r"must not contain '\.' or '#'"):
            driver._gateway_from_env()


class TestResolveNodeNumGpus:
    """MSHIP_NODE_NUM_GPUS, else count_gpus()'s count; a count above what the node has never reaches Ray."""

    def _resolve(self, variant, reserved, found=None):
        from modelship.deploy import serve_utils
        from modelship.hardware import GpuCount

        env = {"MSHIP_VARIANT": variant, **({"MSHIP_NODE_NUM_GPUS": reserved} if reserved is not None else {})}
        with (
            patch.dict(os.environ, env, clear=False),
            patch.object(serve_utils, "count_gpus", return_value=found or GpuCount(0, "none here")) as count,
        ):
            if reserved is None:
                os.environ.pop("MSHIP_NODE_NUM_GPUS", None)
            return serve_utils._resolve_node_num_gpus(), count

    @pytest.mark.parametrize(("variant", "count"), [("cuda", 2), ("vulkan", 1), ("metal", 1)])
    def test_a_gpu_node_advertises_the_gpus_it_finds(self, variant, count):
        from modelship.hardware import GpuCount

        assert self._resolve(variant, None, GpuCount(count))[0] == count

    @pytest.mark.parametrize("variant", ["cuda", "vulkan", "metal"])
    def test_a_gpu_node_that_finds_none_refuses_to_start(self, variant):
        from modelship.hardware import GpuCount

        with pytest.raises(
            SystemExit, match=rf"this {variant} node has no usable GPU: Metal lists no GPU\..*MSHIP_NODE_NUM_GPUS=0"
        ):
            self._resolve(variant, None, GpuCount(0, "Metal lists no GPU"))

    @pytest.mark.parametrize("reserved", ["1", "2"])
    def test_a_count_up_to_what_the_node_has_is_advertised(self, reserved):
        from modelship.hardware import GpuCount

        assert self._resolve("cuda", reserved, GpuCount(2))[0] == int(reserved)

    def test_a_count_above_what_the_node_has_refuses_to_start(self):
        from modelship.hardware import GpuCount

        with pytest.raises(SystemExit, match=r"--node-num-gpus=2 \(MSHIP_NODE_NUM_GPUS\) is more than the 1 GPU"):
            self._resolve("metal", "2", GpuCount(1))

    def test_a_count_on_a_node_that_finds_none_names_why(self):
        from modelship.hardware import GpuCount

        with pytest.raises(SystemExit, match=r"more than the 0 GPU\(s\) this cuda node has: NVML lists no GPU\."):
            self._resolve("cuda", "1", GpuCount(0, "NVML lists no GPU"))

    @pytest.mark.parametrize("variant", ["cuda", "vulkan", "metal", "cpu"])
    def test_zero_skips_the_count(self, variant):
        gpus, count = self._resolve(variant, "0")
        assert gpus == 0
        count.assert_not_called()

    @pytest.mark.parametrize("variant", ["cpu", "thin"])
    def test_a_node_without_gpu_support_advertises_none_without_counting(self, variant):
        gpus, count = self._resolve(variant, None)
        assert gpus == 0
        count.assert_not_called()

    def test_a_count_on_a_node_without_gpu_support_refuses_to_start(self):
        from modelship.hardware import GpuCount

        with pytest.raises(SystemExit, match=r"more than the 0 GPU\(s\) this cpu node has: a cpu node uses no GPU"):
            self._resolve("cpu", "1", GpuCount(0, "a cpu node uses no GPU"))

    def test_start_head_refuses_before_ray_starts(self):
        from modelship.deploy import serve_utils
        from modelship.hardware import GpuCount

        with (
            patch.dict(os.environ, {"MSHIP_VARIANT": "cuda", "MSHIP_NODE_NUM_GPUS": "2"}, clear=False),
            patch.object(serve_utils, "count_gpus", return_value=GpuCount(1)),
            patch.object(serve_utils.ray, "init") as mock_init,
            pytest.raises(SystemExit, match="more than the 1 GPU"),
        ):
            serve_utils.start_head(20)
        mock_init.assert_not_called()

    def test_attach_counts_nothing(self):
        # Attaching starts no node, so there is no count to check.
        from modelship.deploy import serve_utils

        with (
            patch.dict(os.environ, {"MSHIP_NODE_NUM_GPUS": "99"}, clear=False),
            patch.object(serve_utils, "count_gpus") as count,
            patch.object(serve_utils.ray, "init"),
        ):
            serve_utils.attach_cluster(20)
        count.assert_not_called()


def _nvml_probe(count: int, error: str | None = None):
    from modelship.hardware.nvml import NvmlGpu, NvmlProbe

    gpus = [NvmlGpu(index=i, name=f"gpu{i}", uuid=f"GPU-{i}") for i in range(count)]
    return NvmlProbe(gpus=gpus, cuda_version=13020, error=error)


class TestStartHead:
    @pytest.fixture(autouse=True)
    def _cpu_variant(self, monkeypatch):
        monkeypatch.setenv("MSHIP_VARIANT", "cpu")

    @pytest.fixture(autouse=True)
    def ports_check(self):
        from modelship.deploy import serve_utils

        with patch.object(serve_utils, "_check_ports_free") as mock_check:
            yield mock_check

    def test_checks_the_ports_it_pins_before_ray_starts(self, ports_check):
        from modelship.deploy import serve_utils

        ports_check.side_effect = SystemExit
        env = {
            "MSHIP_GCS_PORT": "6390",
            "MSHIP_OPENAI_API_PORT": "8001",
            "MSHIP_METRICS": "true",
            "MSHIP_METRICS_PORT": "8179",
            "MSHIP_RAY_DASHBOARD_PORT": "8266",
        }
        with (
            patch.dict(os.environ, env, clear=False),
            patch.object(serve_utils.ray, "init") as mock_init,
            patch.object(serve_utils, "prune_ray_sessions"),
            pytest.raises(SystemExit),
        ):
            os.environ.pop("RAY_GCS_SERVER_PORT", None)
            serve_utils.start_head(20)
        ports_check.assert_called_once_with(
            {"--gcs-port": 6390, "--openai-api-port": 8001, "--metrics-port": 8179, "--ray-dashboard-port": 8266}
        )
        mock_init.assert_not_called()

    def test_refuses_two_flags_on_one_port_before_checking_them(self, ports_check):
        from modelship.deploy import serve_utils

        with (
            patch.dict(os.environ, {"MSHIP_GCS_PORT": "8000", "MSHIP_OPENAI_API_PORT": "8000"}, clear=False),
            patch.object(serve_utils.ray, "init") as mock_init,
            patch.object(serve_utils, "prune_ray_sessions"),
            pytest.raises(SystemExit, match="--gcs-port and --openai-api-port share port 8000"),
        ):
            os.environ.pop("RAY_GCS_SERVER_PORT", None)
            serve_utils.start_head(20)
        ports_check.assert_not_called()
        mock_init.assert_not_called()

    def _init_call(self, env, pop=()):
        """Returns the kwargs start_head passed to ray.init(). `pop` clears
        env vars before the call."""
        from modelship.deploy import serve_utils

        with patch.dict(os.environ, env, clear=False):
            for key in pop:
                os.environ.pop(key, None)
            with (
                patch.object(serve_utils.ray, "init") as mock_init,
                # Don't sweep the real /tmp/ray during tests.
                patch.object(serve_utils, "prune_ray_sessions"),
            ):
                serve_utils.start_head(20)
        _, kwargs = mock_init.call_args
        return kwargs

    def test_starts_a_new_local_instance(self):
        assert self._init_call({"RAY_ADDRESS": "10.0.0.9:6380"})["address"] == "local"

    def test_starts_head_with_metrics_port(self):
        kwargs = self._init_call({"MSHIP_METRICS": "true", "MSHIP_NODE_NUM_CPUS": "4"}, pop=("MSHIP_METRICS_PORT",))
        assert kwargs["num_cpus"] == 4
        assert kwargs["_metrics_export_port"] == 8079

    def test_metrics_port_overridable(self):
        kwargs = self._init_call({"MSHIP_METRICS": "true", "MSHIP_METRICS_PORT": "9090"})
        assert kwargs["_metrics_export_port"] == 9090

    def test_a_cuda_node_advertises_the_gpus_nvml_lists(self):
        with patch("modelship.hardware.gpus.nvml_probe", return_value=_nvml_probe(2)):
            kwargs = self._init_call({"MSHIP_VARIANT": "cuda"}, pop=("MSHIP_NODE_NUM_GPUS", "CUDA_VISIBLE_DEVICES"))
        assert kwargs["num_gpus"] == 2

    def test_returns_the_gpu_count_it_gave_ray(self):
        from modelship.deploy import serve_utils
        from modelship.hardware import GpuCount

        with (
            patch.dict(os.environ, {"MSHIP_VARIANT": "cuda", "MSHIP_NODE_NUM_GPUS": "1"}),
            patch.object(serve_utils, "count_gpus", return_value=GpuCount(2)),
            patch.object(serve_utils.ray, "init") as mock_init,
            patch.object(serve_utils, "prune_ray_sessions"),
        ):
            assert serve_utils.start_head(20) == 1
        assert mock_init.call_args.kwargs["num_gpus"] == 1

    @pytest.mark.parametrize(
        ("count", "error", "mask", "reason"),
        [
            (0, "NVML unavailable: Driver Not Loaded", None, "NVML unavailable: Driver Not Loaded"),
            (0, None, None, "NVML lists no GPU"),
            (2, None, "-1", "CUDA_VISIBLE_DEVICES='-1' matches none of the 2 GPU(s) NVML lists"),
        ],
    )
    def test_a_cuda_node_without_a_usable_gpu_refuses_to_start(self, count, error, mask, reason):
        from modelship.deploy import serve_utils

        env = {"MSHIP_VARIANT": "cuda", **({"CUDA_VISIBLE_DEVICES": mask} if mask else {})}
        pop = ("MSHIP_NODE_NUM_GPUS",) if mask else ("MSHIP_NODE_NUM_GPUS", "CUDA_VISIBLE_DEVICES")
        with (
            patch("modelship.hardware.gpus.nvml_probe", return_value=_nvml_probe(count, error)),
            patch.object(serve_utils.ray, "init") as init,
            pytest.raises(
                SystemExit, match=rf"cuda node has no usable GPU: {re.escape(reason)}\..*MSHIP_NODE_NUM_GPUS=0"
            ),
        ):
            self._init_call(env, pop=pop)
        init.assert_not_called()

    def test_an_explicit_gpu_count_skips_the_nvml_probe(self):
        with patch("modelship.hardware.gpus.nvml_probe") as probe:
            kwargs = self._init_call({"MSHIP_VARIANT": "cuda", "MSHIP_NODE_NUM_GPUS": "0"})
        assert kwargs["num_gpus"] == 0
        probe.assert_not_called()

    @pytest.mark.parametrize("variant", ["cpu", "thin"])
    def test_a_node_without_gpus_advertises_none(self, variant):
        kwargs = self._init_call({"MSHIP_VARIANT": variant}, pop=("MSHIP_NODE_NUM_GPUS",))
        assert kwargs["num_gpus"] == 0

    def test_a_metal_node_advertises_the_metal_device(self):
        with patch("modelship.hardware.metal._metal_ask", return_value=4294968623):
            kwargs = self._init_call({"MSHIP_VARIANT": "metal"}, pop=("MSHIP_NODE_NUM_GPUS",))
        assert kwargs["num_gpus"] == 1

    def test_a_metal_node_without_a_metal_device_refuses_to_start(self):
        with (
            patch("modelship.hardware.metal._metal_ask", return_value=None),
            pytest.raises(
                SystemExit, match=r"metal node has no usable GPU: Metal lists no GPU\..*MSHIP_NODE_NUM_GPUS=0"
            ),
        ):
            self._init_call({"MSHIP_VARIANT": "metal"}, pop=("MSHIP_NODE_NUM_GPUS",))

    def test_explicit_gpu_count_wins_over_the_variant(self):
        with patch("modelship.hardware.metal._metal_ask") as ask:
            kwargs = self._init_call({"MSHIP_VARIANT": "metal", "MSHIP_NODE_NUM_GPUS": "0"})
        assert kwargs["num_gpus"] == 0
        ask.assert_not_called()

    def _vulkan_probe(self, count):
        from modelship.utils import vulkan_probe

        devices = [
            vulkan_probe.VulkanDevice(
                index=i, name=f"gpu{i}", type="discrete", vendor_id=0x1002, uuid=f"u{i}", render=None
            )
            for i in range(count)
        ]
        return vulkan_probe.VulkanProbe(devices=devices, all_devices=devices)

    @pytest.mark.parametrize("count", [1, 2])
    def test_a_vulkan_node_advertises_the_probes_gpus(self, count):
        from modelship.utils import vulkan_probe

        with patch.object(vulkan_probe, "probe", return_value=self._vulkan_probe(count)):
            kwargs = self._init_call({"MSHIP_VARIANT": "vulkan"}, pop=("MSHIP_NODE_NUM_GPUS",))
        assert kwargs["num_gpus"] == count

    def test_a_vulkan_node_without_a_usable_gpu_refuses_to_start(self):
        from modelship.utils import vulkan_probe

        failed = vulkan_probe.VulkanProbe(error=vulkan_probe.ProbeError("no_device", "Vulkan lists no GPU"))
        with (
            patch.object(vulkan_probe, "probe", return_value=failed),
            pytest.raises(SystemExit, match=r"Vulkan lists no GPU.*MSHIP_NODE_NUM_GPUS=0"),
        ):
            self._init_call({"MSHIP_VARIANT": "vulkan"}, pop=("MSHIP_NODE_NUM_GPUS",))

    def test_an_explicit_gpu_count_skips_the_vulkan_probe(self):
        from modelship.utils import vulkan_probe

        with patch.object(vulkan_probe, "probe") as probe:
            kwargs = self._init_call({"MSHIP_VARIANT": "vulkan", "MSHIP_NODE_NUM_GPUS": "0"})
        assert kwargs["num_gpus"] == 0
        probe.assert_not_called()

    _VENDOR_VARS: ClassVar[dict[str, str]] = {
        "CUDA_VISIBLE_DEVICES": "0",
        "HIP_VISIBLE_DEVICES": "1",
        "ROCR_VISIBLE_DEVICES": "1",
        "ZE_AFFINITY_MASK": "0",
        "ONEAPI_DEVICE_SELECTOR": "level_zero:0",
    }

    def _vendor_vars_ray_sees(self, variant):
        from modelship.deploy import serve_utils
        from modelship.utils import vulkan_probe

        seen = {}

        def init(**_kwargs):
            seen.update({name: os.environ.get(name) for name in self._VENDOR_VARS})

        with (
            patch.dict(os.environ, {"MSHIP_VARIANT": variant, **self._VENDOR_VARS}, clear=False),
            patch.object(vulkan_probe, "probe", return_value=self._vulkan_probe(1)),
            patch.object(serve_utils.ray, "init", side_effect=init),
            patch.object(serve_utils, "prune_ray_sessions"),
        ):
            os.environ.pop("MSHIP_NODE_NUM_GPUS", None)
            serve_utils.start_head(20)
        return seen

    def test_a_vulkan_head_clears_the_vendor_visible_devices_before_ray_starts(self, caplog):
        assert self._vendor_vars_ray_sees("vulkan") == dict.fromkeys(self._VENDOR_VARS)
        for name in self._VENDOR_VARS:
            assert f"Ignoring {name}=" in caplog.text

    def test_other_variants_keep_the_vendor_visible_devices(self):
        assert self._vendor_vars_ray_sees("cpu") == self._VENDOR_VARS

    def test_labels_forwarded_from_the_node(self):
        from modelship.deploy import serve_utils

        with patch.object(serve_utils, "node_labels", return_value={"modelship/variant": "cuda"}):
            kwargs = self._init_call({})
        assert kwargs["labels"] == {"modelship/variant": "cuda"}
        assert "resources" not in kwargs

    def test_dashboard_always_on_bound_localhost(self):
        kwargs = self._init_call({}, pop=("MSHIP_RAY_DASHBOARD_HOST",))
        assert kwargs["include_dashboard"] is True
        assert kwargs["dashboard_host"] == "127.0.0.1"

    def test_dashboard_host_overridable(self):
        kwargs = self._init_call({"MSHIP_RAY_DASHBOARD_HOST": "0.0.0.0"})
        assert kwargs["include_dashboard"] is True
        assert kwargs["dashboard_host"] == "0.0.0.0"

    def test_dashboard_port_absent_when_unset(self):
        kwargs = self._init_call({}, pop=("MSHIP_RAY_DASHBOARD_PORT",))
        assert "dashboard_port" not in kwargs

    def test_dashboard_port_overridable(self):
        # Lets multiple modelship heads share one host under --network=host, where
        # Ray's own dashboard port (8265) would otherwise collide between them.
        kwargs = self._init_call({"MSHIP_RAY_DASHBOARD_PORT": "8266"})
        assert kwargs["dashboard_port"] == 8266

    @pytest.mark.parametrize("value", ["false", ""])
    def test_omits_metrics_port_when_disabled(self, value):
        kwargs = self._init_call({"MSHIP_METRICS": value})
        assert "_metrics_export_port" not in kwargs

    def test_redis_credentials_passed_with_a_redis_backed_gcs(self):
        kwargs = self._init_call({"RAY_REDIS_ADDRESS": "redis:6379", "REDIS_PASSWORD": "pw", "REDIS_USERNAME": "u"})
        assert kwargs["_redis_password"] == "pw"
        assert kwargs["_redis_username"] == "u"

    def test_redis_credentials_ignored_without_a_redis_backed_gcs(self):
        kwargs = self._init_call({"REDIS_PASSWORD": "pw", "REDIS_USERNAME": "u"}, pop=("RAY_REDIS_ADDRESS",))
        assert "_redis_password" not in kwargs
        assert "_redis_username" not in kwargs

    def test_ray_init_still_takes_the_private_kwargs(self):
        import inspect

        import ray

        source = inspect.getsource(ray.init)
        for kwarg in ("_memory", "_metrics_export_port", "_redis_password", "_redis_username"):
            assert f'"{kwarg}"' in source

    def test_gcs_port_sets_gcs_server_port(self):
        from modelship.deploy import serve_utils

        with (
            patch.dict(os.environ, {"MSHIP_GCS_PORT": "6390"}, clear=False),
            patch.object(serve_utils.ray, "init"),
            patch.object(serve_utils, "prune_ray_sessions"),
        ):
            os.environ.pop("RAY_GCS_SERVER_PORT", None)
            serve_utils.start_head(20)
            assert os.environ.get("RAY_GCS_SERVER_PORT") == "6390"

    def test_gcs_port_absent_defaults_gcs_server_port_to_6380(self):
        from modelship.deploy import serve_utils

        with (
            patch.dict(os.environ, {}, clear=False),
            patch.object(serve_utils.ray, "init"),
            patch.object(serve_utils, "prune_ray_sessions"),
        ):
            os.environ.pop("MSHIP_GCS_PORT", None)
            os.environ.pop("RAY_GCS_SERVER_PORT", None)
            serve_utils.start_head(20)
            # Not Ray's own 6379 default — that collides with the recommended
            # same-host Redis state store under --network=host.
            assert os.environ.get("RAY_GCS_SERVER_PORT") == "6380"

    def test_gcs_port_respects_explicit_gcs_server_port(self):
        from modelship.deploy import serve_utils

        with (
            patch.dict(
                os.environ,
                {
                    "MSHIP_GCS_PORT": "6380",
                    "RAY_GCS_SERVER_PORT": "6381",
                },
                clear=False,
            ),
            patch.object(serve_utils.ray, "init"),
            patch.object(serve_utils, "prune_ray_sessions"),
        ):
            serve_utils.start_head(20)
            # setdefault: an operator's explicit RAY_GCS_SERVER_PORT always wins.
            assert os.environ["RAY_GCS_SERVER_PORT"] == "6381"

    def test_prunes_stale_sessions(self):
        from modelship.deploy import serve_utils

        with (
            patch.dict(os.environ, {}, clear=False),
            patch.object(serve_utils.ray, "init"),
            patch.object(serve_utils, "prune_ray_sessions") as mock_prune,
        ):
            serve_utils.start_head(20)
        mock_prune.assert_called_once()

    @pytest.mark.parametrize(("given", "expected"), [({}, "1"), ({"RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO": "0"}, "0")])
    def test_hides_gpus_from_workers_that_reserve_none(self, given, expected):
        from modelship.deploy import serve_utils

        with (
            patch.dict(os.environ),
            patch.object(serve_utils.ray, "init"),
            patch.object(serve_utils, "prune_ray_sessions"),
        ):
            os.environ.pop("RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO", None)
            os.environ.update(given)
            serve_utils.start_head(20)
            assert os.environ["RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO"] == expected

    @pytest.mark.parametrize(("given", "expected"), [({}, "ERROR"), ({"GRPC_VERBOSITY": "INFO"}, "INFO")])
    def test_quiets_grpc(self, given, expected):
        from modelship.deploy import serve_utils

        with (
            patch.dict(os.environ),
            patch.object(serve_utils.ray, "init"),
            patch.object(serve_utils, "prune_ray_sessions"),
        ):
            os.environ.pop("GRPC_VERBOSITY", None)
            os.environ.update(given)
            serve_utils.start_head(20)
            assert os.environ["GRPC_VERBOSITY"] == expected

    @pytest.mark.parametrize(("given", "expected"), [({}, "0"), ({"RAY_prestart_worker_first_driver": "1"}, "1")])
    def test_prestarts_no_workers(self, given, expected):
        from modelship.deploy import serve_utils

        with (
            patch.dict(os.environ),
            patch.object(serve_utils.ray, "init"),
            patch.object(serve_utils, "prune_ray_sessions"),
        ):
            os.environ.pop("RAY_prestart_worker_first_driver", None)
            os.environ.update(given)
            serve_utils.start_head(20)
            assert os.environ["RAY_prestart_worker_first_driver"] == expected  # noqa: SIM112 — Ray's spelling.

    @pytest.mark.parametrize("name", ["RAY_kill_child_processes_on_worker_exit", "RAY_process_group_cleanup_enabled"])
    @pytest.mark.parametrize(("given", "expected"), [(None, "1"), ("0", "0")])
    def test_ray_cleans_up_worker_processes(self, name, given, expected):
        from modelship.deploy import serve_utils

        with (
            patch.dict(os.environ),
            patch.object(serve_utils.ray, "init"),
            patch.object(serve_utils, "prune_ray_sessions"),
        ):
            os.environ.pop(name, None)
            if given is not None:
                os.environ[name] = given
            serve_utils.start_head(20)
            assert os.environ[name] == expected

    @pytest.mark.parametrize(("given", "expected"), [(None, "0"), ("250", "250")])
    def test_turns_rays_memory_monitor_off(self, given, expected):
        from modelship.deploy import serve_utils

        with (
            patch.dict(os.environ),
            patch.object(serve_utils.ray, "init"),
            patch.object(serve_utils, "prune_ray_sessions"),
        ):
            os.environ.pop("RAY_memory_monitor_refresh_ms", None)
            if given is not None:
                os.environ["RAY_memory_monitor_refresh_ms"] = given  # noqa: SIM112 — Ray's spelling.
            serve_utils.start_head(20)
            assert os.environ["RAY_memory_monitor_refresh_ms"] == expected  # noqa: SIM112 — Ray's spelling.

    @pytest.mark.parametrize("name", ["RAY_max_direct_call_object_size", "RAY_task_rpc_inlined_bytes_limit"])
    @pytest.mark.parametrize(("given", "expected"), [(None, str(64 * 1024**2)), ("1024", "1024")])
    def test_ray_sends_calls_up_to_64_mib_inline(self, name, given, expected):
        from modelship.deploy import serve_utils

        with (
            patch.dict(os.environ),
            patch.object(serve_utils.ray, "init"),
            patch.object(serve_utils, "prune_ray_sessions"),
        ):
            os.environ.pop(name, None)
            if given is not None:
                os.environ[name] = given
            serve_utils.start_head(20)
            assert os.environ[name] == expected

    def test_names_its_own_proxy_callback(self):
        from modelship.deploy import serve_utils

        with (
            patch.dict(os.environ, {"RAY_SERVE_HTTP_PROXY_CALLBACK_IMPORT_PATH": "operator.module:callback"}),
            patch.object(serve_utils.ray, "init"),
            patch.object(serve_utils, "prune_ray_sessions"),
        ):
            serve_utils.start_head(20)
            assert os.environ["RAY_SERVE_HTTP_PROXY_CALLBACK_IMPORT_PATH"].startswith("modelship.")


class TestCheckPortsFree:
    def test_exits_naming_a_port_another_socket_listens_on(self):
        from modelship.deploy import serve_utils

        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            port = listener.getsockname()[1]
            with pytest.raises(SystemExit, match=rf"port {port} .*--metrics-port"):
                serve_utils._check_ports_free({"--metrics-port": port})

    def test_passes_a_port_left_with_only_closed_connections(self):
        from modelship.deploy import serve_utils

        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            port = listener.getsockname()[1]
            with socket.create_connection(("127.0.0.1", port)):
                server_side, _ = listener.accept()
                server_side.close()
        serve_utils._check_ports_free({"--metrics-port": port})


class TestRayReadsTheCleanupSwitches:
    @pytest.mark.parametrize(
        ("binary", "name"),
        [("raylet", b"process_group_cleanup_enabled"), ("_raylet", b"kill_child_processes_on_worker_exit")],
    )
    def test_ray_knows_the_switch(self, binary, name):
        with open(TestRayReadsTheThreadSwitches._binaries()[binary], "rb") as f:
            assert name in f.read()


class TestRayReadsTheMemoryMonitorSwitch:
    @pytest.mark.parametrize(
        "text",
        [b"memory_monitor_refresh_ms", b"set the environment variable `RAY_memory_monitor_refresh_ms` to zero"],
    )
    def test_the_raylet_knows_zero_turns_the_monitor_off(self, text):
        with open(TestRayReadsTheThreadSwitches._binaries()["raylet"], "rb") as f:
            assert text in f.read()


class TestRayReadsTheThreadSwitches:
    @staticmethod
    def _binaries() -> dict[str, str]:
        import ray
        from ray._private import services

        return {
            "raylet": services.RAYLET_EXECUTABLE,
            "gcs_server": services.GCS_SERVER_EXECUTABLE,
            "_raylet": ray._raylet.__file__,
        }

    def test_the_raylet_knows_the_prestart_switch(self):
        with open(self._binaries()["raylet"], "rb") as f:
            assert b"prestart_worker_first_driver" in f.read()

    @pytest.mark.parametrize("binary", ["raylet", "gcs_server", "_raylet"])
    def test_ray_grpc_reads_the_thread_count(self, binary):
        with open(self._binaries()[binary], "rb") as f:
            assert b"RAY_num_grpc_internal_threads" in f.read()


class TestRayReadsTheInlineLimits:
    @pytest.mark.parametrize("name", [b"RAY_max_direct_call_object_size", b"RAY_task_rpc_inlined_bytes_limit"])
    def test_ray_knows_the_limit(self, name):
        with open(TestRayReadsTheThreadSwitches._binaries()["_raylet"], "rb") as f:
            assert name in f.read()


class TestRayCapsTheObjectStore:
    def test_ray_reads_the_cap_at_import(self):
        code = "from ray._private.utils import resolve_object_store_memory as r; print(r(64 * 1024**3))"
        env = {**os.environ, "RAY_DEFAULT_OBJECT_STORE_MAX_MEMORY_BYTES": str(256 * 1024**2)}
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        assert int(out.stdout) == 256 * 1024**2


class TestRayHidesGpusFromWorkersThatReserveNone:
    def test_the_override_empties_the_visible_devices(self):
        from ray._private import accelerators, utils

        context = MagicMock()
        context.get_accelerator_ids.return_value = {"GPU": []}
        with (
            patch.dict(os.environ, {"RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO": "1", "CUDA_VISIBLE_DEVICES": "0,1"}),
            patch.object(utils.ray, "get_runtime_context", return_value=context),
            patch.object(
                accelerators,
                "get_accelerator_manager_for_resource",
                return_value=accelerators.NvidiaGPUAcceleratorManager,
            ),
        ):
            utils.set_visible_accelerator_ids()
            assert os.environ["CUDA_VISIBLE_DEVICES"] == ""


class TestRayReadsOnlyTheVisibleDevicesAVulkanNodeClears:
    def _gpu_managers(self):
        from ray._private.accelerators import get_all_accelerator_managers

        return [m for m in get_all_accelerator_managers() if m.get_resource_name() == "GPU"]

    def test_every_gpu_managers_variable_is_cleared(self, monkeypatch):
        from modelship.deploy.serve_utils import _VENDOR_VISIBLE_DEVICES

        monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
        names = {m.get_visible_accelerator_ids_env_var() for m in self._gpu_managers()} - {None}
        assert names <= set(_VENDOR_VISIBLE_DEVICES)

    def test_with_them_cleared_no_gpu_manager_sees_a_preset_list(self, monkeypatch):
        from modelship.deploy.serve_utils import _VENDOR_VISIBLE_DEVICES

        for name in _VENDOR_VISIBLE_DEVICES:
            monkeypatch.delenv(name, raising=False)
        assert [m.get_current_process_visible_accelerator_ids() for m in self._gpu_managers()] == [None] * len(
            self._gpu_managers()
        )

    @pytest.mark.parametrize("name", ["ZE_AFFINITY_MASK", "ONEAPI_DEVICE_SELECTOR"])
    def test_intel_reads_both_of_its_variables(self, monkeypatch, name):
        from ray._private.accelerators import IntelGPUAcceleratorManager

        for other in ("ZE_AFFINITY_MASK", "ONEAPI_DEVICE_SELECTOR"):
            monkeypatch.delenv(other, raising=False)
        monkeypatch.setenv(name, "0")
        assert IntelGPUAcceleratorManager.get_current_process_visible_accelerator_ids() == ["0"]


class TestRaySchedulesByLabels:
    def test_a_node_takes_its_labels(self):
        import inspect

        import ray
        from ray._private.label_utils import validate_node_labels
        from ray._private.parameter import RayParams

        from modelship.deploy.capabilities import node_labels

        with patch.dict(os.environ, {"MSHIP_VARIANT": "cuda", "MSHIP_NODE_LABELS": "gpu=fast"}):
            labels = node_labels()
        validate_node_labels(labels)
        assert "labels" in inspect.signature(ray.init).parameters
        assert RayParams(labels=labels).labels == labels

    @pytest.mark.parametrize("loader", list(ModelLoader))
    @pytest.mark.parametrize("num_gpus", [0, 1])
    def test_every_computed_selector_is_valid(self, loader, num_gpus):
        from ray._private.label_utils import validate_label_selector

        from modelship.deploy.capabilities import deployment_label_selector

        assert validate_label_selector(deployment_label_selector(loader.value, num_gpus, {})) is None

    def test_serve_keeps_the_selectors(self):
        from modelship.infer.model_deployment import ModelDeployment

        single = ModelshipModelConfig(name="m", model="x", usecase=ModelUsecase.generate, loader=ModelLoader.vllm)
        multi = single.model_copy(
            update={"num_gpus": 2, "vllm_engine_kwargs": VllmEngineConfig(tensor_parallel_size=2)}
        )
        single_opts, multi_opts = build_deployment_options(single), build_deployment_options(multi)
        replica = ModelDeployment.options(**single_opts)._replica_config
        assert replica.ray_actor_options["label_selector"] == single_opts["ray_actor_options"]["label_selector"]
        replica = ModelDeployment.options(**multi_opts)._replica_config
        assert replica.placement_group_bundle_label_selector == multi_opts["placement_group_bundle_label_selector"]


class TestRayTakesTheDeclaredGpuCount:
    @pytest.fixture(autouse=True)
    def _no_gpu_detected(self, monkeypatch):
        from ray._private import accelerators

        from modelship.deploy.serve_utils import _VENDOR_VISIBLE_DEVICES

        for name in _VENDOR_VISIBLE_DEVICES:
            monkeypatch.delenv(name, raising=False)
        choose = accelerators.get_accelerator_manager_for_resource
        monkeypatch.delattr(choose, "_resource_name_to_accelerator_manager", raising=False)
        for manager in (
            accelerators.AMDGPUAcceleratorManager,
            accelerators.IntelGPUAcceleratorManager,
            accelerators.AppleGPUAcceleratorManager,
            accelerators.NvidiaGPUAcceleratorManager,
        ):
            monkeypatch.setattr(manager, "get_current_node_num_accelerators", staticmethod(lambda: 0))
        yield
        if hasattr(choose, "_resource_name_to_accelerator_manager"):
            del choose._resource_name_to_accelerator_manager

    def _resolved_gpus(self, num_gpus):
        from ray._private.resource_and_label_spec import ResourceAndLabelSpec

        return ResourceAndLabelSpec(num_gpus=num_gpus).resolve(is_head=True, node_ip_address="127.0.0.1").num_gpus

    def test_a_declared_count_stands_without_a_detectable_gpu(self):
        assert self._resolved_gpus(2) == 2

    def test_a_preset_list_shorter_than_the_count_refuses_the_node(self, monkeypatch):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
        with pytest.raises(ValueError, match="Attempting to start raylet with 2 GPU"):
            self._resolved_gpus(2)

    def _slot_ids(self, preset):
        from ray._private.worker import Worker

        worker = MagicMock(original_visible_accelerator_ids={"GPU": preset})
        worker.core_worker.resource_ids.return_value = {"GPU": [(1, 1.0)]}
        ids = Worker.get_accelerator_ids_for_accelerator_resource(worker, "GPU", "^GPU_group_[0-9A-Za-z]+$")
        return [str(i) for i in ids]

    def test_a_replica_gets_its_slot_id_as_is(self):
        assert self._slot_ids(None) == ["1"]

    def test_a_preset_list_renumbers_the_slot(self):
        assert self._slot_ids(["3", "5"]) == ["5"]


class TestAttachCluster:
    @pytest.mark.parametrize(
        "error",
        [ConnectionError("wrong token"), AuthenticationError("no authentication token was found")],
        ids=["wrong_token", "missing_token"],
    )
    def test_a_refused_connection_names_the_token(self, error):
        from modelship.deploy import serve_utils

        with (
            patch.object(serve_utils.ray, "init", side_effect=error),
            pytest.raises(SystemExit, match="set MSHIP_RAY_AUTH_TOKEN to its token"),
        ):
            serve_utils.attach_cluster(logging.INFO)

    def test_connects_via_auto_without_starting_a_node(self):
        from modelship.deploy import serve_utils

        with (
            patch.dict(os.environ, {"MSHIP_GCS_PORT": "6380", "MSHIP_RAY_DASHBOARD_PORT": "8266"}, clear=False),
            patch.object(serve_utils.ray, "init") as mock_init,
            patch.object(serve_utils, "prune_ray_sessions") as mock_prune,
        ):
            os.environ.pop("RAY_GCS_SERVER_PORT", None)
            serve_utils.attach_cluster(20)
            assert "RAY_GCS_SERVER_PORT" not in os.environ
        _, kwargs = mock_init.call_args
        assert kwargs["address"] == "auto"
        for key in ("_metrics_export_port", "num_cpus", "resources", "include_dashboard", "dashboard_port"):
            assert key not in kwargs
        mock_prune.assert_not_called()


class TestLocalRayClusters:
    def test_reads_a_fresh_raylet_scan_each_call(self):
        from modelship.deploy import serve_utils

        with patch("ray._private.services._find_address_from_flag", side_effect=[{"10.0.0.1:6380"}, set()]):
            assert serve_utils.local_ray_clusters() == {"10.0.0.1:6380"}
            assert serve_utils.local_ray_clusters() == set()

    def test_private_ray_scan_still_exists(self):
        # Canary: fails on a Ray bump that moves or reshapes this private helper.
        from ray._private.services import find_gcs_addresses

        find_gcs_addresses.cache_clear()
        assert isinstance(find_gcs_addresses(), frozenset)


@pytest.fixture
def _reset_join_node():
    """_join_ray_cluster sets the module-level _join_node global as soon as Node()
    succeeds; tests that go through it must reset it or isolation depends on test order."""
    from modelship.deploy import serve_utils

    serve_utils._join_node = None
    yield
    serve_utils._join_node = None


class TestJoinRayCluster:
    """_join_ray_cluster starts this container's node in-process via
    ray._private.node.Node(head=False) instead of shelling out; these tests mock
    that Ray-internal surface. TestClusterJoin exercises it for real."""

    @pytest.fixture(autouse=True)
    def _reset(self, _reset_join_node):
        yield

    @pytest.fixture(autouse=True)
    def _cpu_variant(self, monkeypatch):
        monkeypatch.setenv("MSHIP_VARIANT", "cpu")

    def _join(self, env, pop=(), bootstrap="10.0.0.1:6380"):
        from modelship.deploy import serve_utils

        mock_node = MagicMock()
        mock_node.get_temp_dir_path.return_value = "/tmp/ray"
        with patch.dict(os.environ, env, clear=False):
            for key in pop:
                os.environ.pop(key, None)
            with (
                patch("ray._private.services.canonicalize_bootstrap_address", return_value=bootstrap) as mock_canon,
                patch("ray._private.services.get_node_ip_address", return_value="10.0.0.2"),
                patch("ray._private.parameter.RayParams") as mock_params,
                patch("ray._private.node.Node", return_value=mock_node) as mock_node_cls,
                patch(
                    "ray._private.authentication.authentication_token_setup.ensure_token_if_auth_enabled"
                ) as mock_ensure,
                patch("ray._private.utils.write_ray_address") as mock_write,
            ):
                result = serve_utils._join_ray_cluster("head:6380")
        return {
            "node": mock_node,
            "node_cls": mock_node_cls,
            "params_kwargs": mock_params.call_args.kwargs,
            "canon": mock_canon,
            "ensure": mock_ensure,
            "write": mock_write,
            "result": result,
        }

    def test_builds_rayparams_with_cpus_and_gpus(self):
        from modelship.hardware import GpuCount

        env = {"MSHIP_VARIANT": "cuda", "MSHIP_NODE_NUM_CPUS": "4", "MSHIP_NODE_NUM_GPUS": "2"}
        with patch("modelship.deploy.serve_utils.count_gpus", return_value=GpuCount(2)):
            kw = self._join(env)["params_kwargs"]
        assert kw["num_cpus"] == 4
        assert kw["num_gpus"] == 2

    def test_omits_num_cpus_when_unset(self):
        kw = self._join({}, pop=("MSHIP_NODE_NUM_CPUS", "MSHIP_NODE_NUM_GPUS"))["params_kwargs"]
        assert kw["num_cpus"] is None

    @pytest.mark.parametrize(("variant", "expected"), [("cuda", 1), ("cpu", 0), ("thin", 0)])
    def test_the_variant_decides_the_gpu_count(self, variant, expected):
        with patch("modelship.hardware.gpus.nvml_probe", return_value=_nvml_probe(1)):
            kw = self._join(
                {"MSHIP_VARIANT": variant}, pop=("MSHIP_NODE_NUM_CPUS", "MSHIP_NODE_NUM_GPUS", "CUDA_VISIBLE_DEVICES")
            )
        assert kw["params_kwargs"]["num_gpus"] == expected

    def test_a_cuda_node_without_a_usable_gpu_refuses_to_join(self):
        with (
            patch("modelship.hardware.gpus.nvml_probe", return_value=_nvml_probe(0)),
            pytest.raises(SystemExit, match=r"cuda node has no usable GPU: NVML lists no GPU"),
        ):
            self._join({"MSHIP_VARIANT": "cuda"}, pop=("MSHIP_NODE_NUM_GPUS", "CUDA_VISIBLE_DEVICES"))

    def test_a_metal_node_advertises_the_metal_device(self):
        with patch("modelship.hardware.metal._metal_ask", return_value=4294968623):
            kw = self._join({"MSHIP_VARIANT": "metal"}, pop=("MSHIP_NODE_NUM_GPUS",))["params_kwargs"]
        assert kw["num_gpus"] == 1

    def test_explicit_zero_gpus_honored(self):
        kw = self._join({"MSHIP_VARIANT": "cuda", "MSHIP_NODE_NUM_GPUS": "0"})["params_kwargs"]
        assert kw["num_gpus"] == 0

    def test_labels_forwarded_from_the_node(self):
        from modelship.deploy import serve_utils

        with patch.object(serve_utils, "node_labels", return_value={"modelship/variant": "cuda"}):
            kw = self._join({})["params_kwargs"]
        assert kw["labels"] == {"modelship/variant": "cuda"}
        assert "resources" not in kw

    def test_metrics_port_random_when_unset(self):
        kw = self._join({}, pop=("MSHIP_METRICS_PORT",))["params_kwargs"]
        assert kw["metrics_export_port"] is None

    def test_metrics_port_pinned_when_set(self):
        kw = self._join({"MSHIP_METRICS_PORT": "8079"})["params_kwargs"]
        assert kw["metrics_export_port"] == 8079

    def test_passes_bootstrap_gcs_address(self):
        kw = self._join({}, bootstrap="10.9.9.9:6380")["params_kwargs"]
        assert kw["gcs_address"] == "10.9.9.9:6380"

    def test_creates_worker_node_supervised(self):
        out = self._join({})
        _, kwargs = out["node_cls"].call_args
        assert kwargs["head"] is False
        assert kwargs["shutdown_at_exit"] is True
        assert kwargs["spawn_reaper"] is True
        out["node"].check_version_info.assert_called_once()

    def test_writes_discovery_marker_with_bootstrap_address(self):
        out = self._join({}, bootstrap="10.9.9.9:6380")
        out["write"].assert_called_once_with("10.9.9.9:6380", "/tmp/ray")

    def test_sets_module_global_and_returns_the_gpu_count(self):
        from modelship.deploy import serve_utils

        out = self._join({})
        assert serve_utils._join_node is out["node"]
        assert out["result"] == out["params_kwargs"]["num_gpus"]

    def test_calls_ensure_token_preflight(self):
        self._join({})["ensure"].assert_called_once()

    def test_unresolvable_address_raises(self):
        from modelship.deploy import serve_utils

        with (
            patch("ray._private.services.canonicalize_bootstrap_address", return_value=None),
            pytest.raises(RuntimeError, match="Could not resolve the Ray head address"),
        ):
            serve_utils._join_ray_cluster("bogus:1")


class TestJoinCluster:
    """join_cluster brings up this machine's node via _join_ray_cluster (mocked here —
    TestJoinRayCluster covers its internals) and connects no driver."""

    @pytest.fixture(autouse=True)
    def _reset(self, _reset_join_node, monkeypatch):
        monkeypatch.setenv("MSHIP_VARIANT", "cpu")
        yield

    def test_a_vulkan_node_clears_the_vendor_visible_devices_before_joining(self, monkeypatch, caplog):
        from modelship.deploy import serve_utils

        monkeypatch.setenv("MSHIP_VARIANT", "vulkan")
        monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
        seen = {}
        with (
            patch.object(serve_utils, "_join_ray_cluster", side_effect=lambda _: seen.update(os.environ)),
            patch.object(serve_utils, "prune_ray_sessions"),
        ):
            serve_utils.join_cluster("head:6380")
        assert "HIP_VISIBLE_DEVICES" not in seen
        assert "Ignoring HIP_VISIBLE_DEVICES='1'" in caplog.text

    def test_names_the_proxy_callback_before_joining(self, monkeypatch):
        from modelship.deploy import serve_utils

        monkeypatch.setenv("RAY_SERVE_HTTP_PROXY_CALLBACK_IMPORT_PATH", "operator.module:callback")
        seen = {}
        with (
            patch.object(serve_utils, "_join_ray_cluster", side_effect=lambda _: seen.update(os.environ)),
            patch.object(serve_utils, "prune_ray_sessions"),
        ):
            serve_utils.join_cluster("head:6380")
        assert seen["RAY_SERVE_HTTP_PROXY_CALLBACK_IMPORT_PATH"].startswith("modelship.")

    def test_starts_the_node_without_a_driver(self):
        from modelship.deploy import serve_utils

        with (
            patch.object(serve_utils, "_join_ray_cluster") as mock_join,
            patch.object(serve_utils, "prune_ray_sessions") as mock_prune,
            patch.object(serve_utils.ray, "init") as mock_init,
        ):
            assert serve_utils.join_cluster("head:6380") is mock_join.return_value
        mock_join.assert_called_once_with("head:6380")
        mock_prune.assert_called_once()
        mock_init.assert_not_called()

    def test_checks_a_set_metrics_port_before_joining(self):
        from modelship.deploy import serve_utils

        with (
            patch.dict(os.environ, {"MSHIP_METRICS_PORT": "8179"}, clear=False),
            patch.object(serve_utils, "_check_ports_free", side_effect=SystemExit) as mock_check,
            patch.object(serve_utils, "_join_ray_cluster") as mock_join,
            patch.object(serve_utils, "prune_ray_sessions"),
            pytest.raises(SystemExit),
        ):
            serve_utils.join_cluster("head:6380")
        mock_check.assert_called_once_with({"--metrics-port": 8179})
        mock_join.assert_not_called()

    @pytest.mark.parametrize(
        ("address", "expected"),
        [
            ("head", "head:6380"),
            ("head:6390", "head:6390"),
            ("10.0.0.5", "10.0.0.5:6380"),
            ("[fd00::5]", "[fd00::5]:6380"),
            ("[fd00::5]:6390", "[fd00::5]:6390"),
        ],
    )
    def test_the_gcs_port_defaults_to_6380(self, address, expected):
        from modelship.deploy import serve_utils

        with (
            patch.object(serve_utils, "_join_ray_cluster") as mock_join,
            patch.object(serve_utils, "prune_ray_sessions"),
        ):
            serve_utils.join_cluster(address)
        mock_join.assert_called_once_with(expected)

    @pytest.mark.parametrize(("given", "expected"), [({}, "1"), ({"RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO": "0"}, "0")])
    def test_hides_gpus_from_workers_that_reserve_none(self, given, expected):
        from modelship.deploy import serve_utils

        with (
            patch.dict(os.environ),
            patch.object(serve_utils, "_join_ray_cluster"),
            patch.object(serve_utils, "prune_ray_sessions"),
        ):
            os.environ.pop("RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO", None)
            os.environ.update(given)
            serve_utils.join_cluster("head:6380")
            assert os.environ["RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO"] == expected

    @pytest.mark.parametrize(("given", "expected"), [({}, "ERROR"), ({"GRPC_VERBOSITY": "INFO"}, "INFO")])
    def test_quiets_grpc(self, given, expected):
        from modelship.deploy import serve_utils

        with (
            patch.dict(os.environ),
            patch.object(serve_utils, "_join_ray_cluster"),
            patch.object(serve_utils, "prune_ray_sessions"),
        ):
            os.environ.pop("GRPC_VERBOSITY", None)
            os.environ.update(given)
            serve_utils.join_cluster("head:6380")
            assert os.environ["GRPC_VERBOSITY"] == expected

    @pytest.mark.parametrize(("given", "expected"), [({}, "0"), ({"RAY_prestart_worker_first_driver": "1"}, "1")])
    def test_prestarts_no_workers(self, given, expected):
        from modelship.deploy import serve_utils

        with (
            patch.dict(os.environ),
            patch.object(serve_utils, "_join_ray_cluster"),
            patch.object(serve_utils, "prune_ray_sessions"),
        ):
            os.environ.pop("RAY_prestart_worker_first_driver", None)
            os.environ.update(given)
            serve_utils.join_cluster("head:6380")
            assert os.environ["RAY_prestart_worker_first_driver"] == expected  # noqa: SIM112 — Ray's spelling.

    @pytest.mark.parametrize("name", ["RAY_kill_child_processes_on_worker_exit", "RAY_process_group_cleanup_enabled"])
    @pytest.mark.parametrize(("given", "expected"), [(None, "1"), ("0", "0")])
    def test_ray_cleans_up_worker_processes(self, name, given, expected):
        from modelship.deploy import serve_utils

        with (
            patch.dict(os.environ),
            patch.object(serve_utils, "_join_ray_cluster"),
            patch.object(serve_utils, "prune_ray_sessions"),
        ):
            os.environ.pop(name, None)
            if given is not None:
                os.environ[name] = given
            serve_utils.join_cluster("head:6380")
            assert os.environ[name] == expected

    @pytest.mark.parametrize(("given", "expected"), [(None, "0"), ("250", "250")])
    def test_turns_rays_memory_monitor_off(self, given, expected):
        from modelship.deploy import serve_utils

        with (
            patch.dict(os.environ),
            patch.object(serve_utils, "_join_ray_cluster"),
            patch.object(serve_utils, "prune_ray_sessions"),
        ):
            os.environ.pop("RAY_memory_monitor_refresh_ms", None)
            if given is not None:
                os.environ["RAY_memory_monitor_refresh_ms"] = given  # noqa: SIM112 — Ray's spelling.
            serve_utils.join_cluster("head:6380")
            assert os.environ["RAY_memory_monitor_refresh_ms"] == expected  # noqa: SIM112 — Ray's spelling.

    @pytest.mark.parametrize("name", ["RAY_max_direct_call_object_size", "RAY_task_rpc_inlined_bytes_limit"])
    @pytest.mark.parametrize(("given", "expected"), [(None, str(64 * 1024**2)), ("1024", "1024")])
    def test_ray_sends_calls_up_to_64_mib_inline(self, name, given, expected):
        from modelship.deploy import serve_utils

        with (
            patch.dict(os.environ),
            patch.object(serve_utils, "_join_ray_cluster"),
            patch.object(serve_utils, "prune_ray_sessions"),
        ):
            os.environ.pop(name, None)
            if given is not None:
                os.environ[name] = given
            serve_utils.join_cluster("head:6380")
            assert os.environ[name] == expected


class TestLeaveRayCluster:
    @pytest.fixture(autouse=True)
    def _reset(self, _reset_join_node):
        yield

    def test_leave_tears_down_only_the_join_node(self):
        from modelship.deploy import serve_utils

        mock_node = MagicMock()
        serve_utils._join_node = mock_node
        with patch.object(serve_utils.ray, "shutdown") as mock_shutdown:
            serve_utils.leave_ray_cluster()
        mock_shutdown.assert_called_once()
        # allow_graceful lets the raylet drain hosted actors; check_alive=False
        # because a partially-started node may not have every process up.
        mock_node.kill_all_processes.assert_called_once_with(check_alive=False, allow_graceful=True)

    def test_leave_noop_when_not_joined(self):
        from modelship.deploy import serve_utils

        assert serve_utils._join_node is None
        with patch.object(serve_utils.ray, "shutdown") as mock_shutdown:
            serve_utils.leave_ray_cluster()  # must not raise with no node to stop
        mock_shutdown.assert_called_once()


class TestSuperviseJoinNode:
    @pytest.fixture(autouse=True)
    def _reset(self, _reset_join_node):
        yield

    def test_exits_nonzero_and_kills_when_core_process_dies(self):
        from modelship.deploy import serve_utils

        node = MagicMock()
        dead = MagicMock()
        dead.returncode = 1  # not a graceful SIGTERM/0 exit
        node.dead_processes.return_value = [("raylet", dead)]
        serve_utils._join_node = node
        with (
            patch.object(serve_utils.time, "sleep"),
            pytest.raises(SystemExit) as exc,
        ):
            serve_utils.supervise_join_node()
        assert exc.value.code == 1
        node.kill_all_processes.assert_called_once_with(check_alive=False, allow_graceful=False)

    def test_ignores_graceful_exits_and_keeps_supervising(self):
        from modelship.deploy import serve_utils

        node = MagicMock()
        graceful = MagicMock()
        graceful.returncode = 0  # in _GRACEFUL_EXIT_CODES — expected, not a failure
        node.dead_processes.return_value = [("agent", graceful)]
        serve_utils._join_node = node
        # First sleep returns, second breaks the otherwise-infinite loop so the
        # test can assert the graceful exit was NOT treated as a failure.
        with (
            patch.object(serve_utils.time, "sleep", side_effect=[None, RuntimeError("stop")]),
            pytest.raises(RuntimeError, match="stop"),
        ):
            serve_utils.supervise_join_node()
        node.kill_all_processes.assert_not_called()

    def test_kills_the_process_groups_of_every_worker_it_saw(self):
        from modelship.deploy import serve_utils

        node = MagicMock()
        node.dead_processes.side_effect = [[], [], [("raylet", MagicMock(returncode=1))]]
        serve_utils._join_node = node
        with (
            patch.object(serve_utils.time, "sleep"),
            patch.object(serve_utils.psutil, "Process") as process,
            patch.object(serve_utils, "worker_groups", side_effect=[{41, 42}, {41}]),
            patch.object(serve_utils, "kill_groups") as kill_groups,
            pytest.raises(SystemExit),
        ):
            process.return_value.children.return_value = [MagicMock(**{"name.return_value": "raylet"})]
            serve_utils.supervise_join_node()
        kill_groups.assert_called_once_with({41, 42}, process.return_value.create_time.return_value)


class TestStartAuthEnv:
    @pytest.mark.parametrize(
        ("env", "stray"),
        [
            ({"MSHIP_RAY_AUTH_TOKEN": "t"}, ["MSHIP_RAY_AUTH_TOKEN"]),
            ({"RAY_AUTH_TOKEN": "t"}, ["RAY_AUTH_TOKEN"]),
            ({"RAY_AUTH_MODE": "token"}, ["RAY_AUTH_MODE=token"]),
            ({"RAY_AUTH_MODE": "disabled"}, []),
            ({"MSHIP_RAY_AUTH_TOKEN": "t", "MSHIP_RAY_AUTH": "true"}, []),
            ({}, []),
        ],
    )
    def test_token_env_without_auth(self, env, stray):
        from modelship.utils import ray_auth

        with patch.dict(os.environ, env):
            for key in ("MSHIP_RAY_AUTH", "MSHIP_RAY_AUTH_TOKEN", "RAY_AUTH_TOKEN", "RAY_AUTH_MODE"):
                if key not in env:
                    os.environ.pop(key, None)
            assert ray_auth.token_env_without_auth() == stray

    def test_start_refuses_a_token_without_auth(self):
        from modelship import driver

        with patch.dict(os.environ, {"MSHIP_RAY_AUTH_TOKEN": "t"}), patch.object(driver, "_start") as start:
            os.environ.pop("MSHIP_RAY_AUTH", None)
            with pytest.raises(SystemExit, match="MSHIP_RAY_AUTH_TOKEN is set but Ray auth is off"):
                driver.run("start", [])
        start.assert_not_called()

    @pytest.mark.parametrize(
        ("host", "loopback"),
        [("127.0.0.1", True), ("127.0.0.2", True), ("::1", True), ("localhost", True), ("0.0.0.0", False)],
    )
    def test_is_loopback(self, host, loopback):
        from modelship.utils import ray_auth

        assert ray_auth.is_loopback(host) is loopback


class TestJoinHint:
    @pytest.mark.parametrize(
        ("env", "hint"),
        [
            ({}, "(see docs"),
            ({"RAY_AUTH_MODE": "token", "MSHIP_RAY_AUTH_TOKEN": "t"}, "(the one this head was started with)"),
            ({"RAY_AUTH_MODE": "token", "RAY_AUTH_TOKEN": "t"}, "(RAY_AUTH_TOKEN in this head's environment)"),
            ({"RAY_AUTH_MODE": "token"}, "(~/.ray/auth_token on this machine)"),
        ],
    )
    def test_names_where_the_token_is(self, env, hint, caplog):
        from modelship import driver

        caplog.set_level(logging.INFO, logger="modelship")
        with patch.dict(os.environ, env), patch("ray.get_runtime_context") as context:
            for key in ("RAY_AUTH_MODE", "MSHIP_RAY_AUTH_TOKEN", "RAY_AUTH_TOKEN", "RAY_GCS_SERVER_PORT"):
                if key not in env:
                    os.environ.pop(key, None)
            context.return_value.gcs_address = "10.0.0.1:6380"
            driver._log_join_hint()
        (message,) = [m for m in caplog.messages if m.startswith("To add a machine")]
        assert "mship join --gcs-address=10.0.0.1:6380" in message
        assert hint in message
        assert ("MSHIP_RAY_AUTH_TOKEN set" in message) is bool(env)


class TestResolveRayAuthEnv:
    """resolve_ray_auth_env front-runs Ray's import-time RAY_AUTH_MODE latch,
    translating MSHIP_RAY_AUTH/MSHIP_RAY_AUTH_TOKEN into RAY_AUTH_MODE/RAY_AUTH_TOKEN
    before the driver imports ray."""

    def _resolve(self, env):
        from modelship.utils import ray_auth

        with patch.dict(os.environ, env, clear=False):
            for key in ["MSHIP_RAY_AUTH", "MSHIP_RAY_AUTH_TOKEN", "RAY_AUTH_MODE", "RAY_AUTH_TOKEN"]:
                if key not in env:
                    os.environ.pop(key, None)
            ray_auth.resolve_ray_auth_env()
            return os.environ.get("RAY_AUTH_MODE"), os.environ.get("RAY_AUTH_TOKEN")

    def test_enabled_auth_sets_mode(self):
        mode, token = self._resolve({"MSHIP_RAY_AUTH": "true"})
        assert mode == "token"
        assert token is None

    def test_a_token_sets_mode_and_token(self):
        mode, token = self._resolve({"MSHIP_RAY_AUTH_TOKEN": "secret"})
        assert mode == "token"
        assert token == "secret"

    def test_neither_disables_auth(self):
        assert self._resolve({}) == ("disabled", None)

    def test_disabled_auth_disables_auth(self):
        assert self._resolve({"MSHIP_RAY_AUTH": "false"}) == ("disabled", None)

    def test_explicit_ray_auth_mode_wins(self):
        mode, _ = self._resolve({"MSHIP_RAY_AUTH": "true", "RAY_AUTH_MODE": "disabled"})
        # setdefault: an operator's explicit RAY_AUTH_MODE always wins.
        assert mode == "disabled"


class TestPruneRaySessions:
    """`prune_ray_sessions` resolves the temp root via Ray's own `get_default_ray_temp_dir()`
    (`<RAY_TMPDIR>/ray`), so pointing RAY_TMPDIR at a tmp dir isolates these tests."""

    @pytest.fixture(autouse=True)
    def socket_root(self, tmp_path):
        from modelship.deploy import serve_utils

        root = tmp_path / "mship"
        with patch.object(serve_utils, "socket_root", return_value=str(root)):
            yield root

    def _temp_root(self, tmp_path):
        root = tmp_path / "ray"
        root.mkdir()
        return root

    def _make_session(self, root, pid, name=None):
        session = root / (name or f"session_2026-06-19_10-00-00_000000_{pid}")
        (session / "logs").mkdir(parents=True)
        (session / "logs" / "raylet.out").write_text("log")
        return session

    def test_removes_dead_pid_session(self, tmp_path):
        from modelship.deploy import serve_utils

        root = self._temp_root(tmp_path)
        dead = self._make_session(root, 111)
        with (
            patch.dict(
                os.environ,
                {"RAY_TMPDIR": str(tmp_path), "MSHIP_PRUNE_RAY_SESSIONS": "true"},
                clear=False,
            ),
            patch.object(serve_utils, "_pid_alive", return_value=False),
        ):
            serve_utils.prune_ray_sessions()
        assert not dead.exists()

    def test_keeps_live_pid_session(self, tmp_path):
        from modelship.deploy import serve_utils

        root = self._temp_root(tmp_path)
        live = self._make_session(root, 222)
        with (
            patch.dict(
                os.environ,
                {"RAY_TMPDIR": str(tmp_path), "MSHIP_PRUNE_RAY_SESSIONS": "true"},
                clear=False,
            ),
            patch.object(serve_utils, "_pid_alive", return_value=True),
        ):
            serve_utils.prune_ray_sessions()
        assert live.exists()

    def test_skips_symlink_and_non_session_entries(self, tmp_path):
        from modelship.deploy import serve_utils

        root = self._temp_root(tmp_path)
        dead = self._make_session(root, 333)
        latest = root / "session_latest"
        latest.symlink_to(dead)
        marker = root / "ray_current_cluster"
        marker.write_text("127.0.0.1:6379")
        unrelated = root / "not_a_session"
        unrelated.mkdir()
        with (
            patch.dict(
                os.environ,
                {"RAY_TMPDIR": str(tmp_path), "MSHIP_PRUNE_RAY_SESSIONS": "true"},
                clear=False,
            ),
            patch.object(serve_utils, "_pid_alive", return_value=False),
        ):
            serve_utils.prune_ray_sessions()
        assert dead.exists()
        assert latest.is_symlink()
        assert marker.exists()
        assert unrelated.exists()

    def test_removes_dead_sessions_session_latest_does_not_point_to(self, tmp_path):
        from modelship.deploy import serve_utils

        root = self._temp_root(tmp_path)
        older = self._make_session(root, 555)
        newer = self._make_session(root, 666)
        (root / "session_latest").symlink_to(newer)
        with (
            patch.dict(
                os.environ,
                {"RAY_TMPDIR": str(tmp_path), "MSHIP_PRUNE_RAY_SESSIONS": "true"},
                clear=False,
            ),
            patch.object(serve_utils, "_pid_alive", return_value=False),
        ):
            serve_utils.prune_ray_sessions()
        assert not older.exists()
        assert newer.exists()

    def test_removes_dead_socket_folders_session_latest_does_not_point_to(self, tmp_path, socket_root):
        from modelship.deploy import serve_utils

        root = self._temp_root(tmp_path)
        (root / "session_latest").symlink_to(self._make_session(root, 666))
        socket_root.mkdir(mode=0o700)
        older = self._make_session(socket_root, 555)
        newer = self._make_session(socket_root, 666)
        with (
            patch.dict(
                os.environ,
                {"RAY_TMPDIR": str(tmp_path), "MSHIP_PRUNE_RAY_SESSIONS": "true"},
                clear=False,
            ),
            patch.object(serve_utils, "_pid_alive", return_value=False),
        ):
            serve_utils.prune_ray_sessions()
        assert not older.exists()
        assert newer.exists()

    def test_leaves_a_socket_root_others_can_write(self, tmp_path, socket_root):
        from modelship.deploy import serve_utils

        socket_root.mkdir()
        socket_root.chmod(0o777)
        dead = self._make_session(socket_root, 777)
        with (
            patch.dict(
                os.environ,
                {"RAY_TMPDIR": str(tmp_path), "MSHIP_PRUNE_RAY_SESSIONS": "true"},
                clear=False,
            ),
            patch.object(serve_utils, "_pid_alive", return_value=False),
        ):
            serve_utils.prune_ray_sessions()
        assert dead.exists()

    def test_disabled_via_env_keeps_everything(self, tmp_path):
        from modelship.deploy import serve_utils

        root = self._temp_root(tmp_path)
        dead = self._make_session(root, 444)
        with (
            patch.dict(
                os.environ,
                {"RAY_TMPDIR": str(tmp_path), "MSHIP_PRUNE_RAY_SESSIONS": "false"},
                clear=False,
            ),
            patch.object(serve_utils, "_pid_alive", return_value=False),
        ):
            serve_utils.prune_ray_sessions()
        assert dead.exists()

    def test_missing_temp_root_is_noop(self, tmp_path):
        from modelship.deploy import serve_utils

        # No <tmp>/ray dir exists — must not raise.
        with patch.dict(
            os.environ,
            {"RAY_TMPDIR": str(tmp_path), "MSHIP_PRUNE_RAY_SESSIONS": "true"},
            clear=False,
        ):
            serve_utils.prune_ray_sessions()

    def test_pid_alive_true_for_current_process(self):
        from modelship.deploy import serve_utils

        assert serve_utils._pid_alive(os.getpid()) is True

    def test_pid_alive_false_for_reaped_pid(self):
        import subprocess

        from modelship.deploy import serve_utils

        proc = subprocess.Popen(["true"])
        proc.wait()
        assert serve_utils._pid_alive(proc.pid) is False
