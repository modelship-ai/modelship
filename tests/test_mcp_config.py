"""The `mcp:` block: its schema, its app's name, its flags and its actor options."""

import argparse

import pytest
from pydantic import ValidationError

from modelship import launcher
from modelship.deploy.actor_options import RESPONSES_GRACEFUL_SHUTDOWN_S, build_responses_deployment_options
from modelship.deploy.config import parse_raw_mcp, resolve_input_mcp, validate_models
from modelship.deploy.gateway_sizing import GATEWAY_SIZING_ENV_VARS, gateway_sizing
from modelship.deploy.strategy import serve_scaling
from modelship.utils.cli import parse_args
from modelship.utils.config_schema import (
    AppKind,
    AutoscalingConfig,
    McpConfig,
    ModelshipConfig,
    app_kind,
    parse_deployment_name,
    parse_gateway_app_name,
    parse_pipeline,
    parse_pipeline_app_name,
    parse_responses_app_name,
    responses_app_name,
)
from modelship.utils.model_flags import flag_locations

_GEN = {"name": "qwen", "model": "org/qwen", "usecase": "generate", "loader": "llama_server"}
_EMBED = {"name": "bge", "model": "org/bge", "usecase": "embed", "loader": "llama_server"}


def _config(models=(), mcp=None) -> ModelshipConfig:
    return ModelshipConfig.model_validate({"models": list(models), "mcp": mcp})


class TestDefaults:
    @pytest.mark.parametrize("mcp", [None, {}])
    def test_no_block_or_an_empty_one_is_the_defaults(self, mcp):
        assert _config([_EMBED], mcp).mcp == McpConfig()

    def test_the_default_is_the_gateways_sizing(self, monkeypatch):
        for name in GATEWAY_SIZING_ENV_VARS:
            monkeypatch.delenv(name, raising=False)
        mcp, gateway = McpConfig(), gateway_sizing()
        assert mcp.autoscaling_config == AutoscalingConfig(min_replicas=1, max_replicas=4, target_ongoing_requests=64)
        assert mcp.autoscaling_config.to_serve_dict() == gateway["autoscaling_config"]
        assert mcp.max_ongoing_requests == gateway["max_ongoing_requests"]

    def test_num_replicas_alone_pins_the_count(self):
        assert serve_scaling(McpConfig(num_replicas=2)) == {"num_replicas": 2}

    def test_the_defaults_survive_a_dump(self):
        assert McpConfig.model_validate(McpConfig().model_dump()) == McpConfig()


class TestSchema:
    @pytest.mark.parametrize(
        "block",
        [
            {"num_cpus": 1},
            {"num_replicas": 0},
            {"num_replicas": 2, "autoscaling_config": {"max_replicas": 2}},
            {"max_ongoing_requests": 0},
            {"x": 1},
        ],
    )
    def test_a_bad_block_is_refused(self, block):
        with pytest.raises(ValidationError):
            McpConfig.model_validate(block)

    def test_user_config_carries_the_settings_that_need_no_restart(self):
        assert McpConfig().user_config() == {"allowed_hosts": [], "servers": []}
        assert McpConfig(allowed_hosts=["B.lan", "a.lan"], max_ongoing_requests=5).user_config() == {
            "allowed_hosts": ["a.lan", "b.lan"],
            "servers": [],
        }

    def test_node_selector_order_leaves_the_block_alone(self):
        one = McpConfig(node_selector={"rack": "r1", "gpu": "fast"})
        other = McpConfig(node_selector={"gpu": "fast", "rack": "r1"})
        assert one == other


class TestAppName:
    def test_it_reads_back_as_the_responses_app_and_nothing_else(self):
        name = McpConfig().deployment_name("modelship")
        assert name == responses_app_name("modelship") == "modelship.responses"
        assert McpConfig(node_selector={"rack": "r1"}).deployment_name("modelship") == name
        assert parse_responses_app_name(name) == "modelship"
        assert parse_deployment_name(name) is None
        assert parse_pipeline_app_name(name) is None
        assert parse_gateway_app_name(name) == ("modelship", "responses")
        assert app_kind(name) is AppKind.responses

    def test_a_model_named_responses_is_a_model(self):
        raw = {**_EMBED, "name": "responses"}
        name = _config([raw]).models[0].deployment_name("modelship")
        assert parse_responses_app_name(name) is None
        assert app_kind(name) is AppKind.model

    def test_a_pipeline_named_mcp_is_a_pipeline(self):
        name = parse_pipeline({"name": "mcp", "type": "realtime", "realtime_config": {"llm": "a"}}).deployment_name("g")
        assert parse_responses_app_name(name) is None
        assert app_kind(name) is AppKind.pipeline

    def test_labels(self):
        assert (AppKind.model.label("a"), AppKind.pipeline.label("v"), AppKind.responses.label("mcp")) == (
            "a",
            "pipeline v",
            "responses app",
        )


def _args(*argv):
    return parse_args("deploy", list(argv))


def _error(capsys, *argv) -> str:
    with pytest.raises(SystemExit) as exc:
        _args(*argv)
    assert exc.value.code == 2
    return capsys.readouterr().err


class TestFlags:
    def test_no_flag_no_block(self):
        assert _args("--model", "org/qwen").mcp is None

    def test_keys_set_the_block_anywhere_in_argv(self):
        args = _args("--mcp.max-ongoing-requests", "50", "--model", "org/qwen", "--mcp.node-selector", "{rack: r1}")
        assert args.mcp == {"max_ongoing_requests": 50, "node_selector": {"rack": "r1"}}
        assert [m["model"] for m in args.models] == ["org/qwen"]

    def test_the_whole_block_then_its_keys(self):
        args = _args("--mcp", "{node_selector: {rack: r1}}", "--mcp.num-replicas=2")
        assert args.mcp == {"node_selector": {"rack": "r1"}, "num_replicas": 2}

    def test_allowed_hosts(self):
        assert _args("--mcp.allowed-hosts", "[ha.lan, b.lan]").mcp == {"allowed_hosts": ["ha.lan", "b.lan"]}

    def test_an_autoscaling_key(self):
        args = _args("--mcp.autoscaling-config.max-replicas", "3")
        assert args.mcp == {"autoscaling_config": {"max_replicas": 3}}

    def test_an_empty_block(self):
        assert _args("--mcp", "{}").mcp == {}

    def test_the_block_alone_is_a_request(self):
        args = _args("--mcp.num-replicas", "2")
        assert (args.models, args.pipelines) == (None, None)

    @pytest.mark.parametrize(
        ("argv", "message"),
        [
            (("--mcp.nope", "1"), "unrecognized mcp block flag --mcp.nope"),
            (("--mcp", "{}", "--mcp", "{}"), "--mcp is given twice"),
            (("--mcp.num-cpus", "1"), "unrecognized mcp block flag --mcp.num-cpus"),
            (("--mcp.num-replicas", "1", "--mcp.num-replicas", "2"), "--mcp.num-replicas is given twice"),
            (("--mcp", "[1]"), "--mcp takes a YAML mapping"),
        ],
    )
    def test_bad_flags_are_refused(self, capsys, argv, message):
        assert message in _error(capsys, *argv)

    def test_config_excludes_it(self, capsys, tmp_path):
        config = tmp_path / "models.yaml"
        config.write_text("models: []\n")
        assert "--mcp and --config are mutually exclusive" in _error(capsys, "--config", str(config), "--mcp", "{}")

    def test_cancel_takes_none(self, capsys):
        assert "--cancel takes no model options: --mcp" in _error(capsys, "--cancel", "abc", "--mcp.num-replicas", "1")

    def test_an_error_location_names_its_flag(self):
        assert flag_locations("mcp.max_ongoing_requests\n  x", {"models": 1}).startswith("--mcp.max-ongoing-requests\n")

    def test_the_launcher_validates_the_block_before_ray(self):
        args = argparse.Namespace(
            config=None, models=None, pipelines=None, mcp={"num_replicas": 0}, config_from_job=False
        )
        with pytest.raises(SystemExit):
            launcher._validate_config(args)


class TestYaml:
    def test_the_block_is_read(self):
        assert parse_raw_mcp("models: []\nmcp:\n  num_replicas: 1\n") == {"num_replicas": 1}

    @pytest.mark.parametrize("text", ["models: []\n", "models: []\nmcp:\n"])
    def test_absent_or_null_is_no_block(self, text):
        assert parse_raw_mcp(text) is None

    def test_a_list_is_refused(self):
        with pytest.raises(ValueError, match="'mcp' must be a mapping"):
            parse_raw_mcp("models: []\nmcp: [1]\n")

    def test_the_config_file_supplies_it(self, tmp_path):
        config = tmp_path / "models.yaml"
        config.write_text("models: []\nmcp: {num_replicas: 2}\n")
        assert resolve_input_mcp(_args("--config", str(config))) == {"num_replicas": 2}

    def test_validated_with_the_models(self):
        assert validate_models([_EMBED], None, {"num_replicas": 2}).mcp == McpConfig(num_replicas=2)

    def test_none_validates_to_the_defaults(self):
        assert validate_models([_EMBED], None, None).mcp == McpConfig()


class TestActorOptions:
    def test_no_cpu_or_gpu_and_any_variant(self):
        opts = build_responses_deployment_options(McpConfig(max_ongoing_requests=50), {})
        actor = opts["ray_actor_options"]
        assert (actor["num_gpus"], actor["num_cpus"]) == (0, 0)
        assert "label_selector" not in actor
        assert opts["max_ongoing_requests"] == 50

    def test_its_node_selector_alone_narrows_it(self):
        opts = build_responses_deployment_options(McpConfig(node_selector={"modelship/hostname": "head"}), {})
        assert opts["ray_actor_options"]["label_selector"] == {"modelship/hostname": "head"}

    def test_its_settings_go_in_user_config_and_a_response_outlives_a_stop(self):
        opts = build_responses_deployment_options(McpConfig(allowed_hosts=["ha.lan"]), {})
        assert opts["user_config"] == {"allowed_hosts": ["ha.lan"], "servers": []}
        assert opts["graceful_shutdown_timeout_s"] == RESPONSES_GRACEFUL_SHUTDOWN_S == 600
