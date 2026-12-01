"""Tests for the memory budget (`modelship/hardware/budget.py`) and the engine settings derived from it
(`modelship/hardware/limits.py`)."""

from __future__ import annotations

import pytest

from modelship.hardware import GPUInfo, HardwareProfile
from modelship.hardware.budget import GPU_MARGIN_BYTES, memory_budget
from modelship.hardware.limits import (
    LLAMA_FIT_MARGIN_MIB,
    llama_fit_margin_mib,
    resolve_gpu_memory_utilization,
    sd_max_vram_gib,
    torch_memory_fraction,
    vllm_gpu_memory_utilization,
)
from modelship.infer.infer_config import (
    LlamaServerConfig,
    ModelLoader,
    ModelshipModelConfig,
    ModelUsecase,
    StableDiffusionCppConfig,
)
from modelship.preflight import recommend_and_merge

_GIB = 1024**3
_MIB = 1024**2


@pytest.fixture(autouse=True)
def _ray_defaults(monkeypatch):
    monkeypatch.delenv("RAY_memory_usage_threshold", raising=False)
    monkeypatch.delenv("RAY_memory_monitor_refresh_ms", raising=False)
    monkeypatch.setenv("MSHIP_VARIANT", "cuda")


_IMAGE_LOADERS = {ModelLoader.stable_diffusion_cpp, ModelLoader.diffusers}


def _config(num_gpus: float = 1, loader: ModelLoader = ModelLoader.vllm, **kwargs) -> ModelshipModelConfig:
    usecase = ModelUsecase.image if loader in _IMAGE_LOADERS else ModelUsecase.generate
    return ModelshipModelConfig(name="m", model="org/m", usecase=usecase, loader=loader, num_gpus=num_gpus, **kwargs)


def _gpu(free_gib: float, total_gib: float = 16, index: int = 0, **kwargs) -> GPUInfo:
    return GPUInfo(index, int(free_gib * _GIB), "gpu", total_bytes=int(total_gib * _GIB), **kwargs)


def _hw(*gpus: GPUInfo) -> HardwareProfile:
    return HardwareProfile(gpus=list(gpus))


class TestMemoryBudget:
    def test_a_share_below_free_memory_is_the_share(self):
        budget = memory_budget(_config(0.5), _hw(_gpu(12)))
        assert [b.bytes for b in budget.gpus] == [8 * _GIB]
        assert budget.fractional

    def test_free_memory_below_the_share_is_the_free_memory(self, caplog):
        budget = memory_budget(_config(0.5), _hw(_gpu(5)))
        assert [b.bytes for b in budget.gpus] == [5 * _GIB]
        assert "less than its 8.00 GiB share" in caplog.text

    def test_a_whole_gpu_is_its_free_memory_less_the_margin(self):
        budget = memory_budget(_config(2), _hw(_gpu(12), _gpu(10, index=1)))
        assert [b.bytes for b in budget.gpus] == [12 * _GIB - GPU_MARGIN_BYTES, 10 * _GIB - GPU_MARGIN_BYTES]
        assert budget.tightest is not None and budget.tightest.gpu.index == 1
        assert not budget.fractional

    def test_a_cpu_deploy_is_free_ram_less_the_reserve(self):
        hw = HardwareProfile(ram_bytes=100 * _GIB, available_ram_bytes=40 * _GIB)
        budget = memory_budget(_config(0), hw)
        assert budget.ram_bytes == 40 * _GIB - (int(100 * _GIB * 0.10) + _GIB)
        assert budget.ram_total_bytes == 100 * _GIB
        assert budget.gpus == ()

    def test_free_ram_below_the_reserve_leaves_nothing(self):
        hw = HardwareProfile(ram_bytes=100 * _GIB, available_ram_bytes=5 * _GIB)
        assert memory_budget(_config(0), hw).ram_bytes == 0

    def test_a_shared_memory_gpu_starts_from_its_free_figure(self):
        # The probe already took the RAM reserve off a shared-memory GPU's free figure.
        gpu = _gpu(60, total_gib=128, engine_free_bytes=70 * _GIB, shared_memory=True)
        budget = memory_budget(_config(1), _hw(gpu))
        assert [b.bytes for b in budget.gpus] == [60 * _GIB - GPU_MARGIN_BYTES]

    @pytest.mark.parametrize("num_gpus", [0.5, 1])
    def test_no_gpu_figures_is_an_empty_budget(self, num_gpus, caplog):
        budget = memory_budget(_config(num_gpus), HardwareProfile())
        assert budget.gpus == () and budget.ram_bytes is None
        assert "no GPU figures" in caplog.text

    def test_unreadable_ram_is_an_empty_budget(self, caplog):
        budget = memory_budget(_config(0), HardwareProfile())
        assert budget.ram_bytes is None
        assert "free RAM unreadable" in caplog.text


class TestLlamaFitMargin:
    def test_a_whole_gpu_leaves_the_margin_outside_its_budget(self):
        assert llama_fit_margin_mib(memory_budget(_config(1), _hw(_gpu(12)))) == 1024

    def test_a_share_keeps_the_margin_inside_it(self):
        # 16 GiB free, 8 GiB share: 8 GiB outside the budget plus 1 GiB inside it.
        assert llama_fit_margin_mib(memory_budget(_config(0.5), _hw(_gpu(16)))) == 8 * 1024 + 1024

    def test_a_vulkan_igpu_widens_by_what_ggml_reads_as_free_beyond_the_budget(self):
        gpu = _gpu(30, total_gib=64, engine_free_bytes=40 * _GIB, shared_memory=True)
        assert llama_fit_margin_mib(memory_budget(_config(1), _hw(gpu))) == 10 * 1024 + 1024

    def test_several_gpus_are_sized_from_the_tightest(self):
        hw = _hw(_gpu(12, engine_free_bytes=12 * _GIB), _gpu(6, index=1, engine_free_bytes=9 * _GIB))
        assert llama_fit_margin_mib(memory_budget(_config(2), hw)) == 3 * 1024 + 1024

    def test_a_cpu_deploy_is_the_physical_ram_outside_the_budget(self, monkeypatch):
        monkeypatch.setattr("modelship.hardware.ram.physical_ram_mib", lambda: 64 * 1024)
        hw = HardwareProfile(ram_bytes=64 * _GIB, available_ram_bytes=40 * _GIB)
        budget = memory_budget(_config(0), hw)
        assert budget.ram_bytes is not None
        assert llama_fit_margin_mib(budget) == 64 * 1024 - budget.ram_bytes // _MIB

    def test_the_margin_is_never_below_llamas_default(self, monkeypatch):
        monkeypatch.setattr("modelship.hardware.ram.physical_ram_mib", lambda: 0)
        hw = HardwareProfile(ram_bytes=64 * _GIB, available_ram_bytes=40 * _GIB)
        assert llama_fit_margin_mib(memory_budget(_config(0), hw)) == LLAMA_FIT_MARGIN_MIB

    @pytest.mark.parametrize("num_gpus", [0, 1])
    def test_an_empty_budget_passes_no_margin(self, num_gpus):
        assert llama_fit_margin_mib(memory_budget(_config(num_gpus), HardwareProfile())) is None


class TestVllmGpuMemoryUtilization:
    def test_a_share_below_free_memory_is_the_share(self):
        assert vllm_gpu_memory_utilization(_config(0.5), memory_budget(_config(0.5), _hw(_gpu(12)))) == 0.5

    def test_free_memory_below_the_share_shrinks_it(self):
        assert vllm_gpu_memory_utilization(_config(0.5), memory_budget(_config(0.5), _hw(_gpu(4)))) == 0.25

    def test_a_whole_gpu_with_room_takes_vllms_default(self):
        assert vllm_gpu_memory_utilization(_config(), memory_budget(_config(), _hw(_gpu(16)))) == 0.9

    def test_a_whole_gpu_next_to_other_memory_users_takes_what_is_free(self):
        # (9 GiB free - 1 GiB) / 16 GiB.
        assert vllm_gpu_memory_utilization(_config(), memory_budget(_config(), _hw(_gpu(9)))) == 0.5

    def test_a_shared_memory_gpu_takes_its_free_fraction(self):
        gpu = _gpu(86.7, total_gib=100, shared_memory=True)
        assert vllm_gpu_memory_utilization(_config(), memory_budget(_config(), _hw(gpu))) == 0.85

    def test_a_cpu_deploy_takes_its_ram_budget_over_the_total_without_a_ceiling(self):
        cfg = _config(0)
        hw = HardwareProfile(ram_bytes=100 * _GIB, available_ram_bytes=90 * _GIB)
        # (90 - 11) / 100.
        assert vllm_gpu_memory_utilization(cfg, memory_budget(cfg, hw)) == 0.79

    @pytest.mark.parametrize(("tp", "pp"), [(2, 1), (1, 2)])
    def test_a_multi_slot_deploy_keeps_vllms_default(self, tp, pp):
        cfg = _config(2, vllm_engine_kwargs={"tensor_parallel_size": tp, "pipeline_parallel_size": pp})
        assert vllm_gpu_memory_utilization(cfg, memory_budget(cfg, _hw(_gpu(2)))) == 0.9

    @pytest.mark.parametrize(("num_gpus", "expected"), [(0.5, 0.5), (1, 0.9), (0, 0.4)])
    def test_an_empty_budget_keeps_todays_values(self, num_gpus, expected):
        cfg = _config(num_gpus)
        assert vllm_gpu_memory_utilization(cfg, memory_budget(cfg, HardwareProfile())) == expected

    def test_preflight_wins_over_the_budget(self):
        cfg = _config()
        assert resolve_gpu_memory_utilization(cfg, memory_budget(cfg, _hw(_gpu(16))), 0.42) == 0.42


class TestSdMaxVram:
    def _config(self, num_gpus: float) -> ModelshipModelConfig:
        return _config(num_gpus, loader=ModelLoader.stable_diffusion_cpp)

    def test_a_share_is_its_budget_less_what_sd_cpp_does_not_count(self):
        cfg = self._config(0.5)
        assert sd_max_vram_gib(cfg, memory_budget(cfg, _hw(_gpu(12)))) == 7.0

    def test_free_memory_below_the_share_shrinks_it(self):
        cfg = self._config(0.5)
        assert sd_max_vram_gib(cfg, memory_budget(cfg, _hw(_gpu(5)))) == 4.0

    @pytest.mark.parametrize("num_gpus", [0, 1])
    def test_a_whole_gpu_and_a_cpu_deploy_keep_sd_cpps_fit(self, num_gpus):
        cfg = self._config(num_gpus)
        hw = HardwareProfile(gpus=[_gpu(12)], ram_bytes=64 * _GIB, available_ram_bytes=32 * _GIB)
        assert sd_max_vram_gib(cfg, memory_budget(cfg, hw)) is None

    def test_an_empty_budget_passes_none(self):
        cfg = self._config(0.5)
        assert sd_max_vram_gib(cfg, memory_budget(cfg, HardwareProfile())) is None


class TestTorchMemoryFraction:
    def _config(self, num_gpus: float) -> ModelshipModelConfig:
        return _config(num_gpus, loader=ModelLoader.diffusers)

    @pytest.mark.parametrize(("free_gib", "expected"), [(12, 0.5), (4, 0.25)])
    def test_a_share_is_the_smaller_of_it_and_free_memory(self, free_gib, expected):
        cfg = self._config(0.5)
        assert torch_memory_fraction(cfg, memory_budget(cfg, _hw(_gpu(free_gib)))) == expected

    def test_a_whole_gpu_sets_none(self):
        cfg = self._config(1)
        assert torch_memory_fraction(cfg, memory_budget(cfg, _hw(_gpu(12)))) is None

    def test_an_empty_budget_keeps_the_share(self):
        cfg = self._config(0.5)
        assert torch_memory_fraction(cfg, memory_budget(cfg, HardwareProfile())) == 0.5


class TestExplicitConfigWins:
    def test_an_explicit_max_vram_wins_over_the_budgets(self, monkeypatch):
        monkeypatch.setenv("MSHIP_PREFLIGHT", "false")
        cfg = _config(
            0.5,
            loader=ModelLoader.stable_diffusion_cpp,
            stable_diffusion_cpp_config=StableDiffusionCppConfig(max_vram=2.5),
        )
        assert cfg.stable_diffusion_cpp_config is not None
        hw = _hw(_gpu(12))
        budget = memory_budget(cfg, hw)
        derived = {"max_vram": sd_max_vram_gib(cfg, budget)}
        user = cfg.stable_diffusion_cpp_config.model_dump(exclude_unset=True)
        assert recommend_and_merge(cfg, hw, budget, user, derived)["max_vram"] == 2.5

    def test_the_budgets_max_vram_applies_with_preflight_off(self, monkeypatch):
        monkeypatch.setenv("MSHIP_PREFLIGHT", "false")
        cfg = _config(0.5, loader=ModelLoader.stable_diffusion_cpp)
        hw = _hw(_gpu(12))
        budget = memory_budget(cfg, hw)
        derived = {"max_vram": sd_max_vram_gib(cfg, budget)}
        assert recommend_and_merge(cfg, hw, budget, {}, derived) == {"max_vram": 7.0}

    def test_an_explicit_n_ctx_wins_over_preflight(self, monkeypatch):
        cfg = _config(0, loader=ModelLoader.llama_server, llama_server_config=LlamaServerConfig(n_ctx=4096))
        assert cfg.llama_server_config is not None
        monkeypatch.setattr("modelship.preflight.base.run_preflight", lambda config, hw, budget: {"n_ctx": 8192})
        hw = HardwareProfile(ram_bytes=64 * _GIB, available_ram_bytes=32 * _GIB)
        user = cfg.llama_server_config.model_dump(exclude_unset=True)
        assert recommend_and_merge(cfg, hw, memory_budget(cfg, hw), user)["n_ctx"] == 4096
