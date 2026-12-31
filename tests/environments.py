"""Which unit tests each environment of a node runs: `make unit-test` runs them once per venv. The base's venv runs
every file but the two loaders' own."""

import importlib.util

# Tests of the vLLM loader, which import vLLM.
VLLM_TESTS = frozenset(
    {
        "test_cuda_abi_drift.py",
        "test_vllm_capabilities.py",
        "test_vllm_chat_parsers.py",
        "test_vllm_chat_template_missing.py",
        "test_vllm_deployment_summary.py",
        "test_vllm_engine_ops.py",
        "test_vllm_parsing.py",
        "test_vllm_reasoning_probe.py",
        "test_vllm_responses.py",
        "test_vllm_stt_capabilities.py",
        "test_vllm_tool_probe.py",
        "test_vllm_vision.py",
    }
)

DIFFUSERS_TESTS = frozenset({"test_cuda_abi_drift.py", "test_diffusers_image.py"})

# Tests of code a vLLM replica shares with the base's processes, which vLLM's environment runs at its own versions too,
# and test_smart_turn.py, whose features are checked against transformers.
SHARED_WITH_VLLM_TESTS = frozenset(
    {
        "test_backend_death.py",
        "test_base_infer_prepare.py",
        "test_base_infer_run_blocking.py",
        "test_base_infer_tool_choice.py",
        "test_cache.py",
        "test_caller_death.py",
        "test_caller_guard.py",
        "test_caller_watch.py",
        "test_chat_utils.py",
        "test_config.py",
        "test_download_leases.py",
        "test_downloads.py",
        "test_ensure_downloaded.py",
        "test_hardware.py",
        "test_hardware_budget.py",
        "test_hardware_cgroup_ram.py",
        "test_loader_envs.py",
        "test_logging.py",
        "test_metrics.py",
        "test_model_deployment_init.py",
        "test_model_deployment_metrics.py",
        "test_model_sources.py",
        "test_openai_chat_utils.py",
        "test_openai_errors.py",
        "test_preflight.py",
        "test_protocol.py",
        "test_replica_errors.py",
        "test_replica_reports.py",
        "test_responses_adapter.py",
        "test_responses_streaming.py",
        "test_responses_utils.py",
        "test_smart_turn.py",
        "test_socket_dir.py",
        "test_structured_outputs.py",
    }
)


def ignored_here(files: set[str]) -> set[str]:
    """The test files among *files* that this process's environment doesn't run."""
    if importlib.util.find_spec("vllm"):
        return files - VLLM_TESTS - SHARED_WITH_VLLM_TESTS
    if importlib.util.find_spec("diffusers"):
        return files - DIFFUSERS_TESTS
    return files & (VLLM_TESTS | DIFFUSERS_TESTS)
