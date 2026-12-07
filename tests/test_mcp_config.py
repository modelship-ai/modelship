"""The `mcp:` block: its schema, its app's name, its flags and its actor options."""

import argparse

import pytest
from pydantic import ValidationError

from modelship import launcher
from modelship.deploy.actor_options import build_mcp_deployment_options
from modelship.deploy.config import parse_raw_mcp, resolve_input_mcp, validate_models
from modelship.utils.cli import parse_args
from modelship.utils.config_schema import (
    AppKind,
    McpConfig,
    ModelshipConfig,
    app_kind,
    parse_deployment_name,
    parse_gateway_app_name,
    parse_mcp_app_name,
    parse_pipeline,
    parse_pipeline_app_name,
)
from modelship.utils.model_flags import flag_locations

_GEN = {"name": "qwen", "model": "org/qwen", "usecase": "generate", "loader": "llama_server"}
_EMBED = {"name": "bge", "model": "org/bge", "usecase": "embed", "loader": "llama_server"}


def _config(models=(), mcp=None) -> ModelshipConfig:
    return ModelshipConfig.model_validate({"models": list(models), "mcp": mcp})


class TestWhenTheGatewayHasAnApp:
    def test_a_generate_model_brings_the_default_app(self):
        assert _config([_GEN]).mcp_app() == McpConfig()

    def test_embed_models_alone_bring_none(self):
        assert _config([_EMBED]).mcp_app() is None

    def test_a_block_brings_its_app_without_a_generate_model(self):
        assert _config([], {"num_cpus": 1}).mcp_app() == McpConfig(num_cpus=1)

    def test_an_empty_block_brings_the_default_app(self):
        assert _config([], {}).mcp_app() == McpConfig()


class TestSchema:
    @pytest.mark.parametrize("block", [{"num_cpus": -1}, {"num_replicas": 0}, {"autoscaling_config": {}}, {"x": 1}])
    def test_a_bad_block_is_refused(self, block):
        with pytest.raises(ValidationError):
            McpConfig.model_validate(block)

    def test_the_replica_count_keeps_the_name(self):
        assert McpConfig(num_replicas=3).deployment_name("g") == McpConfig().deployment_name("g")

    @pytest.mark.parametrize("changed", [{"num_cpus": 1}, {"node_selector": {"modelship/hostname": "head"}}])
    def test_any_other_field_changes_the_name(self, changed):
        assert McpConfig.model_validate(changed).deployment_name("g") != McpConfig().deployment_name("g")

    def test_node_selector_order_leaves_the_name_alone(self):
        one = McpConfig(node_selector={"rack": "r1", "gpu": "fast"})
        other = McpConfig(node_selector={"gpu": "fast", "rack": "r1"})
        assert one.deployment_name("g") == other.deployment_name("g")


class TestAppName:
    def test_it_reads_back_as_the_mcp_app_and_nothing_else(self):
        name = McpConfig().deployment_name("modelship")
        assert name.startswith("modelship.mcp-m")
        assert parse_mcp_app_name(name) == "modelship"
        assert parse_deployment_name(name) is None
        assert parse_pipeline_app_name(name) is None
        assert parse_gateway_app_name(name) == ("modelship", "mcp")
        assert app_kind(name) is AppKind.mcp

    def test_a_model_named_mcp_is_a_model(self):
        raw = {**_EMBED, "name": "mcp"}
        name = _config([raw]).models[0].deployment_name("modelship")
        assert parse_mcp_app_name(name) is None
        assert app_kind(name) is AppKind.model

    def test_a_pipeline_named_mcp_is_a_pipeline(self):
        name = parse_pipeline({"name": "mcp", "type": "assistant", "assistant_config": {"llm": "a"}}).deployment_name(
            "g"
        )
        assert parse_mcp_app_name(name) is None
        assert app_kind(name) is AppKind.pipeline

    def test_labels(self):
        assert (AppKind.model.label("a"), AppKind.pipeline.label("v"), AppKind.mcp.label("mcp")) == (
            "a",
            "pipeline v",
            "mcp app",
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
        args = _args("--mcp.num-cpus", "1", "--model", "org/qwen", "--mcp.node-selector", "{rack: r1}")
        assert args.mcp == {"num_cpus": 1, "node_selector": {"rack": "r1"}}
        assert [m["model"] for m in args.models] == ["org/qwen"]

    def test_the_whole_block_then_its_keys(self):
        assert _args("--mcp", "{num_cpus: 1}", "--mcp.num-replicas=2").mcp == {"num_cpus": 1, "num_replicas": 2}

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
            (("--mcp.num-cpus", "1", "--mcp.num-cpus", "2"), "--mcp.num-cpus is given twice"),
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
        assert "--cancel takes no model options: --mcp" in _error(capsys, "--cancel", "abc", "--mcp.num-cpus", "1")

    def test_an_error_location_names_its_flag(self):
        assert flag_locations("mcp.num_cpus\n  x", {"models": 1}).startswith("--mcp.num-cpus\n")

    def test_the_launcher_validates_the_block_before_ray(self):
        args = argparse.Namespace(config=None, models=None, pipelines=None, mcp={"num_cpus": -1}, config_from_job=False)
        with pytest.raises(SystemExit):
            launcher._validate_config(args)


class TestYaml:
    def test_the_block_is_read(self):
        assert parse_raw_mcp("models: []\nmcp:\n  num_cpus: 1\n") == {"num_cpus": 1}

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
        assert validate_models([_EMBED], None, {"num_cpus": 1}).mcp == McpConfig(num_cpus=1)


class TestActorOptions:
    def test_no_gpu_its_cpus_and_any_variant(self):
        opts = build_mcp_deployment_options(McpConfig(num_cpus=0.5), {})
        actor = opts["ray_actor_options"]
        assert (actor["num_gpus"], actor["num_cpus"]) == (0, 0.5)
        assert "label_selector" not in actor

    def test_its_node_selector_alone_narrows_it(self):
        opts = build_mcp_deployment_options(McpConfig(node_selector={"modelship/hostname": "head"}), {})
        assert opts["ray_actor_options"]["label_selector"] == {"modelship/hostname": "head"}
