"""Ray Serve actor options for model deployments, pipelines' apps and the Responses app: GPU allocation and
runtime_env."""

from __future__ import annotations

from modelship.deploy.capabilities import deployment_label_selector, runs_on_gpu
from modelship.infer.infer_config import ModelLoader, ModelshipModelConfig
from modelship.logging import get_logger
from modelship.state import state_store_env_var
from modelship.utils.config_schema import McpConfig, PipelineConfig
from modelship.utils.loader_envs import OPTIONAL_LOADERS, launcher_name
from modelship.utils.runtime_env import MODEL_ENV_VARS, build_env_vars, cluster_env_vars

logger = get_logger("startup")


def build_cache_env_vars() -> dict[str, str]:
    """Cache paths as ${root}/subdir placeholders that Ray expands on each replica's node.

    HF_TOKEN/HF_HUB_OFFLINE come from the node's own env, not runtime_env (plain-text cluster metadata)."""
    return {
        "HF_HOME": "${MSHIP_CACHE_DIR}/huggingface",
        # huggingface_hub reads it before HF_HOME
        "HF_HUB_CACHE": "${MSHIP_CACHE_DIR}/huggingface/hub",
        # hf_xet stalls on out-of-order chunks (xet-core#789)
        "HF_HUB_DISABLE_XET": "1",
        "VLLM_CACHE_ROOT": "${MSHIP_NODE_CACHE_DIR}/vllm",
        # flashinfer appends .cache/flashinfer/<version>/<arch>
        "FLASHINFER_WORKSPACE_BASE": "${MSHIP_NODE_CACHE_DIR}/flashinfer",
        # Triton JITs kernels at import for some archs
        "TRITON_CACHE_DIR": "${MSHIP_NODE_CACHE_DIR}/triton",
        # vLLM writes usage_stats.json here
        "VLLM_CONFIG_ROOT": "${MSHIP_NODE_CACHE_DIR}/vllm-config",
    }


def _world_size(config: ModelshipModelConfig) -> int:
    if config.loader != ModelLoader.vllm:
        return 1
    tp = config.vllm_engine_kwargs.tensor_parallel_size
    pp = config.vllm_engine_kwargs.pipeline_parallel_size
    return tp * pp


def total_gpu_reservation(deploy_opts: dict) -> float:
    """GPUs this deployment consumes: its PG bundles, else the actor's num_gpus."""
    return _total_reservation(deploy_opts, "GPU", "num_gpus")


def _total_reservation(deploy_opts: dict, bundle_key: str, actor_key: str) -> float:
    if "placement_group_bundles" in deploy_opts:
        return float(sum(b.get(bundle_key, 0) for b in deploy_opts["placement_group_bundles"]))
    return float(deploy_opts.get("ray_actor_options", {}).get(actor_key, 0) or 0)


def deploy_env_vars() -> dict[str, str]:
    """This process's per-deploy settings that replicas read from their runtime_env."""
    return build_env_vars(MODEL_ENV_VARS)


def build_deployment_options(config: ModelshipModelConfig, env: dict[str, str] | None = None) -> dict:
    """kwargs for `Deployment.options(**...)`. *env* replaces this process's per-deploy settings; the cache
    paths, cluster-wide settings and state store are always this process's, the deploy worker on the head."""
    env_vars = build_cache_env_vars()
    env_vars.update(deploy_env_vars() if env is None else env)
    env_vars.update(cluster_env_vars() | state_store_env_var())

    runtime_env: dict = {"env_vars": env_vars}
    if config.loader.value in OPTIONAL_LOADERS:
        runtime_env["py_executable"] = launcher_name(config.loader.value)

    label_selector = deployment_label_selector(config.loader.value, config.num_gpus, config.node_selector)

    if not runs_on_gpu(config.loader.value):
        if config.num_gpus > 0:
            logger.warning(
                "num_gpus=%s is ignored for model '%s': %s loader has no GPU backend.",
                config.num_gpus,
                config.name,
                config.loader.value,
            )
        opts: dict = {
            "ray_actor_options": {
                "num_gpus": 0,
                "num_cpus": config.num_cpus,
                "runtime_env": runtime_env,
                "label_selector": label_selector,
            }
        }
    else:
        world_size = _world_size(config)
        if world_size == 1:
            # Scalar num_gpus; a fraction lets Ray pack other actors onto the same GPU.
            opts = {
                "ray_actor_options": {
                    "num_gpus": config.num_gpus,
                    "num_cpus": config.num_cpus,
                    "runtime_env": runtime_env,
                    "label_selector": label_selector,
                }
            }
        else:
            # One whole-GPU bundle per slot, STRICT_PACK onto one node; vLLM's ray executor reuses the PG via
            # get_current_placement_group(). The outer actor sits in bundle 0 with no GPU, so the label
            # selector goes on the bundles, which pick the node.
            bundles = [{"GPU": 1, "CPU": config.num_cpus} for _ in range(world_size)]
            opts = {
                "ray_actor_options": {"num_gpus": 0, "num_cpus": config.num_cpus, "runtime_env": runtime_env},
                "placement_group_bundles": bundles,
                "placement_group_strategy": "STRICT_PACK",
                "placement_group_bundle_label_selector": [label_selector] * world_size,
            }

    # Serve's per-replica concurrency cap; llama_server defaults it to its parallel slots.
    max_ongoing = config.max_ongoing_requests
    if max_ongoing is None and config.loader == ModelLoader.llama_server:
        parallel = config.llama_server_config.parallel if config.llama_server_config else 1
        max_ongoing = parallel

    if max_ongoing is not None:
        opts["max_ongoing_requests"] = max_ongoing
    return opts


# The loader whose library a pipeline's app runs: Silero VAD comes with sherpa-onnx.
PIPELINE_AUDIO_LOADER = ModelLoader.sherpa_onnx.value
# Serve's per-replica concurrency cap for a pipeline's app: an open session holds one call, and one more while the
# gateway hands it the client's frames.
PIPELINE_MAX_ONGOING_REQUESTS = 1000


# A replica Serve stops (a `node_selector` change, a scale-down) finishes the MCP responses and background runs it
# holds first; Serve's default is 20 s.
RESPONSES_GRACEFUL_SHUTDOWN_S = 600


def build_pipeline_deployment_options(pipeline: PipelineConfig, env: dict[str, str] | None = None) -> dict:
    """kwargs for a pipeline app's `Deployment.options(**...)`: no CPU or GPU, on a node whose variant runs
    sherpa-onnx, narrowed by its `node_selector`; *env* as for `build_deployment_options`."""
    env_vars = build_cache_env_vars() | _service_env_vars(env)
    label_selector = deployment_label_selector(PIPELINE_AUDIO_LOADER, 0, pipeline.node_selector)
    return _service_options(env_vars, label_selector, PIPELINE_MAX_ONGOING_REQUESTS)


def build_responses_deployment_options(mcp: McpConfig, env: dict[str, str] | None = None) -> dict:
    """kwargs for the Responses app's `Deployment.options(**...)`: no CPU or GPU, so a replica always fits, on any
    variant, `thin` included, narrowed only by its `node_selector`; its settings in `user_config`; *env* as for
    `build_deployment_options`."""
    options = _service_options(_service_env_vars(env), mcp.node_selector, mcp.max_ongoing_requests)
    return options | {"user_config": mcp.user_config(), "graceful_shutdown_timeout_s": RESPONSES_GRACEFUL_SHUTDOWN_S}


def _service_env_vars(env: dict[str, str] | None) -> dict[str, str]:
    """The env of an app that serves no model: the deploy's settings, the cluster's and the state store."""
    return (deploy_env_vars() if env is None else env) | cluster_env_vars() | state_store_env_var()


def _service_options(env_vars: dict[str, str], label_selector: dict[str, str], max_ongoing_requests: int) -> dict:
    """The options of an app that serves no model, which reserves no CPU or GPU."""
    actor_options: dict = {"num_gpus": 0, "num_cpus": 0, "runtime_env": {"env_vars": env_vars}}
    if label_selector:
        actor_options["label_selector"] = label_selector
    return {"ray_actor_options": actor_options, "max_ongoing_requests": max_ongoing_requests}
