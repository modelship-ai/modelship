from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from modelship.hardware import GpuCount, GPUInfo
from modelship.hardware import gpus as hw_gpus
from modelship.hardware import metal as hw_metal
from modelship.hardware import nvml as hw_nvml
from modelship.hardware import ram as hw_ram
from modelship.hardware import vulkan as hw_vulkan


def _gpu(index: int, uuid: str) -> GPUInfo:
    return GPUInfo(index=index, available_bytes=100 + index, name="GPU", uuid=uuid, total_bytes=200 + index)


_NODE = [_gpu(0, "GPU-aaa"), _gpu(1, "GPU-bbb")]


class TestNvmlGpus:
    @pytest.fixture(autouse=True)
    def _no_integrated_gpu(self, monkeypatch):

        monkeypatch.delenv("RAY_memory_usage_threshold", raising=False)
        monkeypatch.delenv("RAY_memory_monitor_refresh_ms", raising=False)
        with patch.object(hw_nvml, "_cuda_integrated_ordinals", return_value=set()) as probe:
            yield probe

    def _pynvml(self, **overrides):
        pynvml = MagicMock(**overrides)
        pynvml.nvmlDeviceGetCount.return_value = 2
        pynvml.nvmlDeviceGetHandleByIndex.side_effect = lambda i: i
        pynvml.nvmlDeviceGetMemoryInfo.side_effect = lambda i, version: SimpleNamespace(
            total=16311 + i, reserved=461, free=15848 + i
        )
        pynvml.nvmlDeviceGetName.side_effect = lambda i: f"GPU {i}"
        pynvml.nvmlDeviceGetUUID.side_effect = lambda i: f"GPU-{i}"
        return pynvml

    def _gb10(self):
        """A GB10: NVML can't read its memory."""
        pynvml = self._pynvml()
        pynvml.nvmlDeviceGetCount.return_value = 1
        pynvml.nvmlDeviceGetMemoryInfo.side_effect = RuntimeError("Not Supported")
        return pynvml

    def test_an_integrated_gpu_reads_its_memory_from_meminfo(self, _no_integrated_gpu):

        _no_integrated_gpu.return_value = {0}
        gib = 1024**3
        meminfo = SimpleNamespace(total=128 * gib, available=100 * gib)
        pynvml = self._gb10()
        with patch.dict(sys.modules, {"pynvml": pynvml}), patch("psutil.virtual_memory", return_value=meminfo):
            gpus = hw_nvml.nvml_gpus()
        reserve = int(128 * gib * 0.10) + gib
        assert gpus == [
            GPUInfo(
                index=0,
                available_bytes=100 * gib - reserve,
                name="GPU 0",
                uuid="GPU-0",
                total_bytes=128 * gib,
                engine_free_bytes=100 * gib,
                shared_memory=True,
            )
        ]
        pynvml.nvmlDeviceGetMemoryInfo.assert_not_called()
        _no_integrated_gpu.assert_called_once_with(1)

    def test_a_container_memory_cap_does_not_bound_an_integrated_gpu(self, _no_integrated_gpu):
        """GPU allocations don't count against a container's memory limit, so the limit mustn't cap the GPU."""

        _no_integrated_gpu.return_value = {0}
        gib = 1024**3
        meminfo = SimpleNamespace(total=128 * gib, available=100 * gib)
        with (
            patch.dict(sys.modules, {"pynvml": self._gb10()}),
            patch("psutil.virtual_memory", return_value=meminfo),
            patch.object(hw_ram, "_cgroup_memory_limit_bytes", return_value=4 * gib),
            patch.object(hw_ram, "_cgroup_memory_available_bytes", return_value=2 * gib),
        ):
            (gpu,) = hw_nvml.nvml_gpus()
        assert gpu.total_bytes == 128 * gib
        assert gpu.engine_free_bytes == 100 * gib

    def test_unreadable_memory_on_a_discrete_gpu_reads_no_gpus(self):

        with patch.dict(sys.modules, {"pynvml": self._gb10()}):
            assert hw_nvml.nvml_gpus() == []

    def test_no_visible_gpu_runs_no_probe(self, _no_integrated_gpu, monkeypatch):

        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "9")
        with patch.dict(sys.modules, {"pynvml": self._pynvml()}):
            assert hw_nvml.nvml_gpus() == []
        _no_integrated_gpu.assert_not_called()

    def test_total_leaves_out_the_driver_reservation(self):

        pynvml = self._pynvml()
        with patch.dict(sys.modules, {"pynvml": pynvml}):
            gpus = hw_nvml.nvml_gpus()
        assert gpus == [
            GPUInfo(index=0, available_bytes=15848, name="GPU 0", uuid="GPU-0", total_bytes=15850),
            GPUInfo(index=1, available_bytes=15849, name="GPU 1", uuid="GPU-1", total_bytes=15851),
        ]
        assert pynvml.nvmlDeviceGetMemoryInfo.call_args.kwargs == {"version": pynvml.nvmlMemory_v2}
        assert pynvml.nvmlInit.call_count == pynvml.nvmlShutdown.call_count == 2

    def test_numbers_the_visible_gpus_as_cuda_does(self, monkeypatch):

        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
        with patch.dict(sys.modules, {"pynvml": self._pynvml()}):
            gpus = hw_nvml.nvml_gpus()
        assert [(g.index, g.uuid) for g in gpus] == [(0, "GPU-1")]

    def test_a_failed_memory_read_reads_no_gpus(self):

        pynvml = self._pynvml()
        pynvml.nvmlDeviceGetMemoryInfo.side_effect = RuntimeError("Unknown Error")
        with patch.dict(sys.modules, {"pynvml": pynvml}):
            assert hw_nvml.nvml_gpus() == []

    def test_the_probe_reads_no_memory(self):
        from modelship.hardware.nvml import NvmlGpu

        pynvml = self._pynvml()
        with patch.dict(sys.modules, {"pynvml": pynvml}):
            result = hw_nvml.nvml_probe()
        assert result.gpus == [NvmlGpu(0, "GPU 0", "GPU-0"), NvmlGpu(1, "GPU 1", "GPU-1")]
        pynvml.nvmlDeviceGetMemoryInfo.assert_not_called()

    def test_no_nvml_reads_no_gpus(self):

        pynvml = self._pynvml()
        pynvml.nvmlInit.side_effect = RuntimeError("no driver")
        with patch.dict(sys.modules, {"pynvml": pynvml}):
            assert hw_nvml.nvml_gpus() == []

    def test_reads_the_drivers_cuda_version(self):

        pynvml = self._pynvml()
        pynvml.nvmlSystemGetCudaDriverVersion_v2.return_value = 13020
        with patch.dict(sys.modules, {"pynvml": pynvml}):
            assert hw_nvml.nvml_probe().cuda_version == 13020

    def test_an_unreadable_cuda_version_keeps_the_gpus(self):

        pynvml = self._pynvml()
        pynvml.nvmlSystemGetCudaDriverVersion_v2.side_effect = RuntimeError("Not Supported")
        with patch.dict(sys.modules, {"pynvml": pynvml}):
            result = hw_nvml.nvml_probe()
        assert result.cuda_version is None
        assert len(result.gpus) == 2

    def test_no_nvml_names_the_reason(self):

        pynvml = self._pynvml()
        pynvml.nvmlInit.side_effect = RuntimeError("Driver Not Loaded")
        with patch.dict(sys.modules, {"pynvml": pynvml}):
            result = hw_nvml.nvml_probe()
        assert result.gpus == []
        assert result.error == "NVML unavailable: Driver Not Loaded"


class TestRamReserve:
    _GIB = 1024**3

    @pytest.fixture(autouse=True)
    def _ray_defaults(self, monkeypatch):
        monkeypatch.delenv("RAY_memory_usage_threshold", raising=False)
        monkeypatch.delenv("RAY_memory_monitor_refresh_ms", raising=False)

    def test_covers_the_os_and_the_oom_headroom(self):
        from modelship.hardware.ram import ram_reserve_bytes

        assert ram_reserve_bytes(100 * self._GIB) == int(100 * self._GIB * 0.10) + self._GIB

    def test_follows_rays_threshold(self, monkeypatch):
        from modelship.hardware.ram import ram_reserve_bytes

        monkeypatch.setenv("RAY_memory_monitor_refresh_ms", "250")
        monkeypatch.setenv("RAY_memory_usage_threshold", "0.8")
        assert ram_reserve_bytes(100 * self._GIB) == pytest.approx(100 * self._GIB * 0.25 + self._GIB, abs=1)

    @pytest.mark.parametrize("refresh_ms", [None, "0"])
    def test_a_disabled_monitor_keeps_five_percent(self, monkeypatch, refresh_ms):
        from modelship.hardware.ram import oom_headroom

        if refresh_ms is not None:
            monkeypatch.setenv("RAY_memory_monitor_refresh_ms", refresh_ms)
        monkeypatch.setenv("RAY_memory_usage_threshold", "0.8")
        assert oom_headroom() == 0.05

    @pytest.mark.parametrize("value", ["high", "nan", "inf", "-inf", "0", "-0.5", "1.5"])
    def test_an_invalid_threshold_takes_rays_default(self, monkeypatch, value):
        from modelship.hardware.ram import oom_headroom, ram_reserve_bytes

        monkeypatch.setenv("RAY_memory_monitor_refresh_ms", "250")
        monkeypatch.setenv("RAY_memory_usage_threshold", value)
        assert oom_headroom() == pytest.approx(0.05)
        assert ram_reserve_bytes(100 * self._GIB) == pytest.approx(100 * self._GIB * 0.10 + self._GIB, abs=1)

    def test_a_threshold_of_one_keeps_no_headroom(self, monkeypatch):
        from modelship.hardware.ram import oom_headroom

        monkeypatch.setenv("RAY_memory_monitor_refresh_ms", "250")
        monkeypatch.setenv("RAY_memory_usage_threshold", "1")
        assert oom_headroom() == 0.0


class TestCudaIntegratedOrdinals:
    def _run(self, **result):

        completed = SimpleNamespace(**{"returncode": 0, "stdout": "", "stderr": "", **result})
        with patch.object(hw_nvml.subprocess, "run", return_value=completed) as run:
            return hw_nvml._cuda_integrated_ordinals(2), run

    def test_reads_the_ordinals_the_child_prints(self):
        ordinals, run = self._run(stdout="1\n")
        assert ordinals == {1}
        assert run.call_args[0][0][-1] == "2"

    def test_a_failed_child_reads_none(self):
        assert self._run(returncode=1, stderr="OSError: libcuda.so.1")[0] == set()

    def test_a_child_that_cannot_start_reads_none(self):

        with patch.object(hw_nvml.subprocess, "run", side_effect=OSError("no python")):
            assert hw_nvml._cuda_integrated_ordinals(1) == set()

    def test_the_child_asks_cuda_for_its_integrated_flag(self):

        assert "cuDeviceGetAttribute(ctypes.byref(value), 18, dev)" in hw_nvml._CUDA_INTEGRATED_SCRIPT
        compile(hw_nvml._CUDA_INTEGRATED_SCRIPT, "<cuda-integrated>", "exec")


class TestVisibleGpus:
    @pytest.mark.parametrize(
        ("devices", "uuids"),
        [
            (None, ["GPU-aaa", "GPU-bbb"]),
            ("1", ["GPU-bbb"]),
            ("1,0", ["GPU-bbb", "GPU-aaa"]),
            ("GPU-bb", ["GPU-bbb"]),
            ("0,7,1", ["GPU-aaa"]),
            ("", ["GPU-aaa", "GPU-bbb"]),
            ("-1", []),
        ],
    )
    def test_follows_cuda_visible_devices(self, devices, uuids):
        from modelship.hardware.nvml import NvmlGpu

        node = [NvmlGpu(0, "GPU", "GPU-aaa"), NvmlGpu(1, "GPU", "GPU-bbb")]
        assert [g.uuid for g in hw_nvml._visible_gpus(node, devices)] == uuids


class TestDetectGpus:
    def test_cuda_reads_nvml(self, monkeypatch):

        monkeypatch.setenv("MSHIP_VARIANT", "cuda")
        with patch.object(hw_gpus, "nvml_gpus", return_value=_NODE):
            assert hw_gpus.detect_gpus() == _NODE

    def test_metal_reads_the_metal_device(self, monkeypatch):

        monkeypatch.setenv("MSHIP_VARIANT", "metal")
        with patch.object(hw_gpus, "metal_gpus", return_value=[_NODE[0]]):
            assert hw_gpus.detect_gpus() == [_NODE[0]]

    def test_vulkan_reads_the_probes_devices(self, monkeypatch):

        monkeypatch.setenv("MSHIP_VARIANT", "vulkan")
        monkeypatch.delenv("GGML_VK_VISIBLE_DEVICES", raising=False)
        with patch.object(hw_gpus, "vulkan_gpus", return_value=[_NODE[0]]) as vulkan:
            assert hw_gpus.detect_gpus() == [_NODE[0]]
        vulkan.assert_called_once_with(None)

    @pytest.mark.parametrize("variant", ["cpu", "thin"])
    def test_other_variants_read_no_gpu(self, monkeypatch, variant):

        monkeypatch.setenv("MSHIP_VARIANT", variant)
        with patch.object(hw_gpus, "nvml_gpus") as nvml:
            assert hw_gpus.detect_gpus() == []
        nvml.assert_not_called()


def _vulkan_device(index, render=(226, 128)):
    from modelship.utils import vulkan_probe

    heaps = (vulkan_probe.Heap(size=16 * 1024**3, device_local=True, budget=16 * 1024**3, usage=0),)
    return vulkan_probe.VulkanDevice(
        index=index,
        name=f"gpu{index}",
        type="discrete",
        vendor_id=0x10DE,
        uuid=f"u{index}",
        render=render,
        heaps=heaps,
    )


class TestCountGpus:
    def _pynvml(self, count):
        pynvml = MagicMock()
        pynvml.nvmlDeviceGetCount.return_value = count
        pynvml.nvmlDeviceGetHandleByIndex.side_effect = lambda i: i
        pynvml.nvmlDeviceGetName.side_effect = lambda i: f"GPU {i}"
        pynvml.nvmlDeviceGetUUID.side_effect = lambda i: f"GPU-{i}"
        return pynvml

    @pytest.mark.parametrize(
        ("count", "mask", "found"),
        [
            (2, None, GpuCount(2)),
            (2, "1", GpuCount(1)),
            (2, "-1", GpuCount(0, "CUDA_VISIBLE_DEVICES='-1' matches none of the 2 GPU(s) NVML lists")),
            (2, "", GpuCount(0, "CUDA_VISIBLE_DEVICES='' matches none of the 2 GPU(s) NVML lists")),
            (0, None, GpuCount(0, "NVML lists no GPU")),
        ],
    )
    def test_cuda_counts_the_gpus_cuda_visible_devices_leaves(self, monkeypatch, count, mask, found):

        monkeypatch.setenv("MSHIP_VARIANT", "cuda")
        if mask is None:
            monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        else:
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
        pynvml = self._pynvml(count)
        with patch.dict(sys.modules, {"pynvml": pynvml}):
            assert hw_gpus.count_gpus() == found
        pynvml.nvmlDeviceGetMemoryInfo.assert_not_called()

    def test_cuda_without_nvml_names_the_reason(self, monkeypatch):

        monkeypatch.setenv("MSHIP_VARIANT", "cuda")
        pynvml = self._pynvml(1)
        pynvml.nvmlInit.side_effect = RuntimeError("Driver Not Loaded")
        with patch.dict(sys.modules, {"pynvml": pynvml}):
            assert hw_gpus.count_gpus() == GpuCount(0, "NVML unavailable: Driver Not Loaded")

    def test_vulkan_counts_the_probes_devices(self, monkeypatch):
        from modelship.utils import vulkan_probe

        monkeypatch.setenv("MSHIP_VARIANT", "vulkan")
        devices = [_vulkan_device(0), _vulkan_device(1)]
        with (
            patch.object(vulkan_probe, "probe", return_value=vulkan_probe.VulkanProbe(devices, devices)),
            patch.object(vulkan_probe, "device_memory") as memory,
        ):
            assert hw_gpus.count_gpus() == GpuCount(2)
        memory.assert_not_called()

    def test_vulkan_names_the_probes_error(self, monkeypatch):
        from modelship.utils import vulkan_probe

        monkeypatch.setenv("MSHIP_VARIANT", "vulkan")
        failed = vulkan_probe.VulkanProbe(error=vulkan_probe.ProbeError("loader", "libvulkan.so.1 did not load"))
        with patch.object(vulkan_probe, "probe", return_value=failed):
            assert hw_gpus.count_gpus() == GpuCount(0, "libvulkan.so.1 did not load")

    @pytest.mark.parametrize(
        ("answer", "found"),
        [(4294968623, GpuCount(1)), (None, GpuCount(0, "Metal lists no GPU"))],
    )
    def test_metal_counts_the_default_device(self, monkeypatch, answer, found):

        monkeypatch.setenv("MSHIP_VARIANT", "metal")
        with patch.object(hw_metal, "_metal_ask", return_value=answer) as ask:
            assert hw_gpus.count_gpus() == found
        ask.assert_called_once_with(b"registryID")

    def test_metal_without_the_framework_names_the_reason(self, monkeypatch):

        monkeypatch.setenv("MSHIP_VARIANT", "metal")
        with patch.object(hw_metal, "_metal_ask", side_effect=OSError("no Metal.framework")):
            assert hw_gpus.count_gpus() == GpuCount(0, "Metal unavailable: no Metal.framework")

    @pytest.mark.parametrize("variant", ["cpu", "thin"])
    def test_other_variants_count_none(self, monkeypatch, variant):

        monkeypatch.setenv("MSHIP_VARIANT", variant)
        assert hw_gpus.count_gpus().count == 0


class TestVulkanGpus:
    def _probe(self, *devices, selected=None):
        from modelship.utils import vulkan_probe

        chosen = [d for d in devices if selected is None or d.index in selected]
        return vulkan_probe.VulkanProbe(devices=chosen, all_devices=list(devices))

    def test_follows_ggml_vk_visible_devices_by_raw_index(self):
        from modelship.utils import vulkan_probe

        result = self._probe(_vulkan_device(0), _vulkan_device(1), _vulkan_device(2))
        with (
            patch.object(vulkan_probe, "probe", return_value=result) as probe,
            patch.object(hw_vulkan, "shared_gpu_free_bytes", return_value=0),
        ):
            gpus = hw_vulkan.vulkan_gpus("2,0")
        probe.assert_called_once_with(fresh=True)
        assert [(g.index, g.uuid) for g in gpus] == [(0, "u2"), (1, "u0")]
        assert gpus[0].total_bytes == gpus[0].available_bytes == gpus[0].engine_free_bytes == 16 * 1024**3
        assert not gpus[0].shared_memory

    def test_unset_is_the_node_selection(self):
        from modelship.utils import vulkan_probe

        result = self._probe(_vulkan_device(0), _vulkan_device(1), selected={1})
        with (
            patch.object(vulkan_probe, "probe", return_value=result),
            patch.object(hw_vulkan, "shared_gpu_free_bytes", return_value=0),
        ):
            assert [g.uuid for g in hw_vulkan.vulkan_gpus(None)] == ["u1"]

    def test_a_device_without_memory_figures_is_left_out_with_its_position_kept(self, caplog):
        from modelship.utils import vulkan_probe

        result = self._probe(_vulkan_device(0), _vulkan_device(1))

        def memory(device, _available):
            if device.index == 0:
                raise vulkan_probe.MemoryUnreadableError("can't read mem_info_gtt_used")
            return vulkan_probe.DeviceMemory(8, 4, 6)

        with (
            patch.object(vulkan_probe, "probe", return_value=result),
            patch.object(vulkan_probe, "device_memory", side_effect=memory),
            patch.object(hw_vulkan, "shared_gpu_free_bytes", return_value=0),
        ):
            gpus = hw_vulkan.vulkan_gpus("0,1")
        assert [(g.index, g.total_bytes, g.available_bytes, g.engine_free_bytes) for g in gpus] == [(1, 8, 4, 6)]
        assert "sizing Vulkan0 without GPU figures" in caplog.text

    def test_an_integrated_gpu_is_capped_by_meminfo_less_the_reserve_not_the_cgroup(self, monkeypatch):
        from modelship.utils import vulkan_probe

        monkeypatch.delenv("RAY_memory_usage_threshold", raising=False)
        monkeypatch.delenv("RAY_memory_monitor_refresh_ms", raising=False)
        gib = 1024**3
        igpu = vulkan_probe.VulkanDevice(
            index=0, name="Radeon 8060S", type="integrated", vendor_id=0x1002, uuid="u0", render=(226, 128), heaps=()
        )
        with (
            patch.object(vulkan_probe, "probe", return_value=self._probe(igpu)),
            patch.object(vulkan_probe, "_amdgpu_mem_info", return_value=(512 * 2**20, 512 * 2**20, 56 * gib, 0)),
            patch("psutil.virtual_memory", return_value=SimpleNamespace(total=61 * gib, available=39 * gib)),
            patch.object(hw_ram, "detect_available_ram_bytes", return_value=14 * gib),
        ):
            gpus = hw_vulkan.vulkan_gpus(None)
        assert gpus[0].available_bytes == 39 * gib - (int(61 * gib * 0.10) + gib)
        assert gpus[0].shared_memory

    def test_a_failed_probe_reads_no_gpu(self, caplog):
        from modelship.utils import vulkan_probe

        failed = vulkan_probe.VulkanProbe(error=vulkan_probe.ProbeError("loader", "libvulkan.so.1 did not load"))
        with patch.object(vulkan_probe, "probe", return_value=failed):
            assert hw_vulkan.vulkan_gpus(None) == []
        assert "libvulkan.so.1 did not load" in caplog.text


class TestEngineFree:
    def test_defaults_to_the_available_figure(self):
        assert GPUInfo(0, 5, "g").engine_free == 5
        assert GPUInfo(0, 5, "g", engine_free_bytes=9).engine_free == 9


class TestMetalGpus:
    @pytest.mark.parametrize(("in_use", "free_ram", "available"), [(2, 100, 8), (2, 5, 5), (12, 100, 0)])
    def test_free_is_the_limit_less_what_is_in_use_capped_by_free_ram(self, in_use, free_ram, available):

        with (
            patch.object(hw_metal, "_metal_working_set_limit", return_value=10),
            patch.object(hw_metal, "_metal_bytes_in_use", return_value=in_use),
            patch.object(hw_metal, "detect_available_ram_bytes", return_value=free_ram),
            patch.object(hw_metal, "_sysctl_str", return_value="Apple M2 Pro"),
        ):
            gpus = hw_metal.metal_gpus()
        assert gpus == [GPUInfo(index=0, available_bytes=available, name="Apple M2 Pro", uuid=None, total_bytes=10)]

    def test_a_failed_probe_reads_no_gpu(self):

        with patch.object(hw_metal, "_metal_working_set_limit", side_effect=OSError("no Metal")):
            assert hw_metal.metal_gpus() == []

    def test_no_metal_device_reads_no_gpu(self):

        with patch.object(hw_metal, "_metal_ask", return_value=None):
            assert hw_metal.metal_gpus() == []

    def test_reads_the_in_use_figure_from_ioreg(self):

        out = '"PerformanceStatistics" = {"Alloc system memory"=999,"In use system memory"=236978176,"Tiler"=1}'
        with patch.object(hw_metal.subprocess, "run", return_value=SimpleNamespace(stdout=out)):
            assert hw_metal._metal_bytes_in_use() == 236978176

    def test_a_failed_ioreg_counts_nothing_in_use(self):

        with patch.object(hw_metal.subprocess, "run", side_effect=FileNotFoundError("ioreg")):
            assert hw_metal._metal_bytes_in_use() == 0
