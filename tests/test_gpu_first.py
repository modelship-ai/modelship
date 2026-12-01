"""`GpuFirst`: which loading GPU-model replicas hold a CPU model's load back on a node, and how a model is told to be
a GPU model."""

import pytest

from modelship.deploy import gpu_first, strategy
from modelship.deploy.gpu_first import GpuFirst, is_gpu_model
from modelship.deploy.replica_listing import ListedDeployment, ListedReplica, ServeSnapshot
from modelship.deploy.strategy import LiveApp
from modelship.infer.infer_config import ModelshipModelConfig
from modelship.utils.config_schema import parse_pipeline

_GPU_APP = "g.qwen-0123456789"
_CPU_APP = "g.kokoro-0123456789"
_PIPELINE_APP = "g.voice-p0123456789"


def _snapshot(*replicas: tuple[str, str, str, str | None]) -> ServeSnapshot:
    """Lists each (app, replica, state, node_id)."""
    apps: dict[str, list[ListedReplica]] = {}
    for app, replica, state, node in replicas:
        apps.setdefault(app, []).append(ListedReplica(replica, state, node))
    return ServeSnapshot(
        [ListedDeployment(app, "ModelDeployment", "DEPLOYING", "UPDATING", 1, rs, []) for app, rs in apps.items()]
    )


class _Classifier:
    """A dict-backed classifier counting its lookups."""

    def __init__(self, gpu: dict[str, bool | None]):
        self.gpu = gpu
        self.lookups: list[str] = []

    async def __call__(self, app: str) -> bool | None:
        self.lookups.append(app)
        return self.gpu.get(app)


def _gpu_first(gpu: dict[str, bool | None], initialised: frozenset[str] = frozenset()) -> tuple[GpuFirst, _Classifier]:
    classify = _Classifier(gpu)
    return GpuFirst(initialised.__contains__, classify), classify


@pytest.mark.asyncio
class TestBlocker:
    async def test_a_gpu_model_loading_on_the_node_blocks(self):
        rule, _ = _gpu_first({_GPU_APP: True})
        assert await rule.blocker("n1", _snapshot((_GPU_APP, "r1", "STARTING", "n1"))) == "GPU model qwen loads first"

    @pytest.mark.parametrize(
        ("state", "node"),
        [("RUNNING", "n1"), ("STOPPING", "n1"), ("PENDING_MIGRATION", "n1"), ("STARTING", "n2"), ("STARTING", None)],
    )
    async def test_filtered_by_state_and_node(self, state, node):
        rule, _ = _gpu_first({_GPU_APP: True})
        assert await rule.blocker("n1", _snapshot((_GPU_APP, "r1", state, node))) is None

    async def test_a_replica_that_reported_it_loaded_does_not_block(self):
        rule, _ = _gpu_first({_GPU_APP: True}, frozenset({"r1"}))
        assert await rule.blocker("n1", _snapshot((_GPU_APP, "r1", "STARTING", "n1"))) is None

    async def test_a_cpu_model_or_an_unknown_one_does_not_block(self):
        rule, _ = _gpu_first({_CPU_APP: False})
        snapshot = _snapshot((_CPU_APP, "r1", "STARTING", "n1"), ("g.other-0123456789", "r2", "STARTING", "n1"))
        assert await rule.blocker("n1", snapshot) is None

    @pytest.mark.parametrize("app", [_PIPELINE_APP, "g"])
    async def test_a_pipeline_or_gateway_app_never_blocks(self, app):
        rule, classify = _gpu_first({app: True})
        assert await rule.blocker("n1", _snapshot((app, "r1", "STARTING", "n1"))) is None
        assert classify.lookups == []

    async def test_every_blocking_model_is_named_once_and_sorted(self):
        other = "g.llama-0123456789"
        rule, _ = _gpu_first({_GPU_APP: True, other: True})
        snapshot = _snapshot(
            (_GPU_APP, "r1", "STARTING", "n1"), (other, "r2", "STARTING", "n1"), (other, "r3", "UPDATING", "n1")
        )
        assert await rule.blocker("n1", snapshot) == "GPU models llama, qwen load first"


@pytest.mark.asyncio
class TestClassification:
    async def test_a_cpu_model_is_held_back_and_a_gpu_model_or_unknown_app_is_not(self):
        rule, _ = _gpu_first({_CPU_APP: False, _GPU_APP: True})
        assert await rule.held_back(_CPU_APP)
        assert not await rule.held_back(_GPU_APP)
        assert not await rule.held_back("g.unknown-0123456789")

    async def test_an_answer_is_looked_up_once(self):
        rule, classify = _gpu_first({_CPU_APP: False})
        await rule.held_back(_CPU_APP)
        await rule.held_back(_CPU_APP)
        assert classify.lookups == [_CPU_APP]

    async def test_an_unknown_app_is_looked_up_again(self):
        rule, classify = _gpu_first({})
        await rule.held_back(_CPU_APP)
        classify.gpu[_CPU_APP] = False
        assert await rule.held_back(_CPU_APP)
        assert classify.lookups == [_CPU_APP, _CPU_APP]

    async def test_apps_no_longer_listed_are_forgotten(self):
        rule, classify = _gpu_first({_CPU_APP: False, _GPU_APP: True})
        await rule.held_back(_CPU_APP)
        await rule.held_back(_GPU_APP)
        rule.observe(_snapshot((_GPU_APP, "r1", "RUNNING", "n1")))
        await rule.held_back(_CPU_APP)
        await rule.held_back(_GPU_APP)
        assert classify.lookups == [_CPU_APP, _GPU_APP, _CPU_APP]


def _model(**fields) -> ModelshipModelConfig:
    return ModelshipModelConfig.model_validate({"name": "m", "model": "org/m", "usecase": "generate", **fields})


@pytest.mark.asyncio
class TestIsGpuModel:
    """The default classifier, on the config Serve holds for the app."""

    @pytest.fixture
    def bound(self, monkeypatch) -> dict:
        configs: dict = {}

        def live_app(app):
            if app not in configs:
                return None
            if isinstance(configs[app], Exception):
                raise configs[app]
            return LiveApp(configs[app], {}, "v1")

        monkeypatch.setattr(strategy, "live_app", live_app)
        return configs

    @pytest.mark.parametrize(
        ("fields", "gpu"),
        [
            ({"loader": "sherpa_onnx", "model": "kokoro-en-v0_19", "usecase": "tts", "num_gpus": 1}, False),
            ({"loader": "vllm", "num_gpus": 2}, True),
            ({"loader": "llama_server", "num_gpus": 0.5}, True),
            ({"loader": "llama_server", "num_gpus": 0}, False),
        ],
    )
    async def test_a_model_reserving_a_gpu_on_a_loader_with_a_gpu_backend(self, bound, fields, gpu):
        bound["app"] = _model(**fields)
        assert await is_gpu_model("app") is gpu

    async def test_a_tensor_parallel_deploy_is_a_gpu_model(self, bound):
        bound["app"] = _model(loader="vllm", num_gpus=2)
        assert bound["app"].vllm_engine_kwargs.tensor_parallel_size == 2
        assert await is_gpu_model("app") is True

    async def test_a_pipeline_is_not(self, bound):
        bound["app"] = parse_pipeline({"name": "voice", "type": "assistant", "assistant_config": {"stt": "a"}})
        assert await is_gpu_model("app") is False

    async def test_unknown_when_serve_has_no_app_or_cant_be_read(self, bound, monkeypatch):
        assert await is_gpu_model("missing") is None
        bound["broken"] = RuntimeError("controller restarting")
        assert await is_gpu_model("broken") is None

    async def test_it_is_the_default(self):
        rule = GpuFirst(lambda replica: False)
        assert rule._classify is gpu_first.is_gpu_model
