import argparse
import os
from typing import TYPE_CHECKING

import yaml
from pydantic_yaml import parse_yaml_raw_as

from modelship.logging import get_logger
from modelship.utils import is_pathy
from modelship.utils.config_schema import ModelLoader, ModelshipConfig, ModelUsecase

if TYPE_CHECKING:
    from modelship.utils.sources import PinnedSource

logger = get_logger("startup")

_COMPANION_GLOB_EXAMPLES = {"mmproj": "mmproj-*.gguf", "draft_model": "mtp-*.gguf"}


def load_yaml_config(path: str) -> ModelshipConfig:
    with open(path) as f:
        return parse_yaml_raw_as(ModelshipConfig, f)


def load_raw_models(path: str) -> list[dict]:
    """Read the --config models.yaml as raw, pre-validation dicts.

    The effective-config store keeps raw dicts (not validated configs, which don't
    round-trip through num_gpus/tp normalization), so the deploy path merges at the
    raw-dict level; ``merge()`` validates this input before folding it in, and the
    merged result is validated again before deploy."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"--config {path} not found.")
    with open(path) as f:
        return parse_raw_models(f.read())


_LIST_KEYS = ("models", "pipelines")
_TOP_LEVEL_KEYS = (*_LIST_KEYS, "mcp")


def _parse_document(text: str) -> dict:
    data = yaml.safe_load(text) or {}
    if not isinstance(data, dict):
        raise ValueError("models.yaml: top-level document must be a mapping with a 'models' key.")
    if unknown := [key for key in data if key not in _TOP_LEVEL_KEYS]:
        raise ValueError(f"models.yaml: unknown top-level key {unknown[0]!r}; expected {', '.join(_TOP_LEVEL_KEYS)}.")
    for key in _LIST_KEYS:
        if not isinstance(data.get(key, []), list):
            raise ValueError(f"models.yaml: {key!r} must be a list.")
    if not isinstance(data.get("mcp", {}), dict | None):
        raise ValueError("models.yaml: 'mcp' must be a mapping.")
    return data


def parse_raw_models(text: str) -> list[dict]:
    """models.yaml text's models as raw, pre-validation dicts."""
    return _parse_document(text).get("models", [])


def parse_raw_pipelines(text: str) -> list[dict]:
    """models.yaml text's pipelines as raw, pre-validation dicts."""
    return _parse_document(text).get("pipelines", [])


def load_raw_pipelines(path: str) -> list[dict]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"--config {path} not found.")
    with open(path) as f:
        return parse_raw_pipelines(f.read())


def parse_raw_mcp(text: str) -> dict | None:
    """models.yaml text's `mcp:` block as a raw, pre-validation dict; None without one."""
    return _parse_document(text).get("mcp")


def load_raw_mcp(path: str) -> dict | None:
    if not os.path.exists(path):
        raise FileNotFoundError(f"--config {path} not found.")
    with open(path) as f:
        return parse_raw_mcp(f.read())


WHISPERCPP_REPO = "ggerganov/whisper.cpp"


def _whispercpp_source_ref(model: str) -> str:
    """A bare name (`base.en`) is shorthand for its ggml file in the whisper.cpp HF repo."""
    if is_pathy(model) or "/" in model or ":" in model or os.path.exists(model):
        return model
    return f"{WHISPERCPP_REPO}:ggml-{model}.bin"


def _pin_label(pinned: "PinnedSource") -> str:
    from modelship.utils.sources import ArchiveSource, HfSource

    match pinned:
        case HfSource():
            return f"revision={pinned.revision}"
        case ArchiveSource():
            return f"sha256={pinned.sha256[:12]}"
        case _:
            return "local"


def resolve_all_model_sources(yml_conf: ModelshipConfig) -> None:
    """Pre-flight: check every built-in-loader model's source, without
    downloading any weight bytes.

    Populates `_pinned_source` (and, for llama_server, the mmproj and draft_model pins) on each
    config in place; actual download happens per-replica in
    `BaseInfer.ensure_downloaded`. Raises on the first failure (auth,
    missing repo, missing file, glob-no-match) so the operator sees it before
    any Ray actor spins up.

    Note: `main (modelship.driver)` sets HF_HOME before this runs; huggingface_hub
    latches it at import.
    """
    # Deferred: pulls huggingface_hub.
    from modelship.infer.sherpa_onnx.bundle import bundle_source
    from modelship.infer.sherpa_onnx.registry import is_streaming
    from modelship.utils.sources import check_model_source
    from modelship.utils.vad import silero_vad_source

    for cfg in yml_conf.models:
        assert cfg.model is not None  # validator guarantees this for built-in loaders
        if cfg.loader == ModelLoader.sherpa_onnx:
            logger.info("Checking sherpa_onnx bundle for '%s': %s", cfg.name, cfg.model)
            cfg._pinned_source = bundle_source(cfg.model)
            logger.info("Checked '%s' (%s)", cfg.name, _pin_label(cfg._pinned_source))
            if cfg.usecase != ModelUsecase.tts and not is_streaming(cfg.model):
                cfg._pinned_vad = silero_vad_source()
            continue
        trust_remote_code = bool(cfg.vllm_engine_kwargs and cfg.vllm_engine_kwargs.trust_remote_code)
        # cfg.model stays as written: it feeds the fingerprint.
        ref = _whispercpp_source_ref(cfg.model) if cfg.loader == ModelLoader.whispercpp else cfg.model
        logger.info("Checking model source for '%s': %s", cfg.name, ref)
        try:
            pinned = check_model_source(ref, trust_remote_code=trust_remote_code)
        except FileNotFoundError as e:
            if ref == cfg.model:
                raise
            raise FileNotFoundError(
                f"Model '{cfg.name}': {cfg.model!r} is not a whisper.cpp model name in {WHISPERCPP_REPO!r} "
                f"(looked for {ref.split(':', 1)[1]!r})"
            ) from e
        cfg._pinned_source = pinned
        logger.info("Checked '%s' (%s)", cfg.name, _pin_label(pinned))

        if cfg.loader == ModelLoader.llama_server and cfg.llama_server_config:
            server = cfg.llama_server_config
            if server.mmproj:
                server._pinned_mmproj = _check_companion_gguf(cfg.name, "mmproj", server.mmproj, trust_remote_code)
            if server.spec and server.spec.draft_model:
                server.spec._pinned_draft_model = _check_companion_gguf(
                    cfg.name, "draft_model", server.spec.draft_model, trust_remote_code
                )

        # GGUF is not supported on the vllm loader (vLLM 0.24 dropped in-tree
        # GGUF). Reject early using the listed filename, before any download.
        if cfg.loader == ModelLoader.vllm and pinned.resolves_to_gguf:
            raise ValueError(
                f"Model '{cfg.name}' resolves to a GGUF file, which the vllm loader does not support "
                f"(vLLM 0.24 dropped in-tree GGUF). Use `loader: llama_server` for GGUF models, or point "
                f"the vllm loader at a non-GGUF checkpoint (safetensors, or an AWQ/GPTQ/FP8 quant)."
            )
        if cfg.loader == ModelLoader.llama_server and not pinned.resolves_to_gguf:
            raise ValueError(
                f"Model '{cfg.name}': {cfg.model!r} does not resolve to a GGUF file, which the llama_server loader "
                f"needs. Pick one with the `:filename` syntax (glob supported), e.g. `repo:*Q4_K_M.gguf`."
            )


def _check_companion_gguf(model_name: str, label: str, ref: str, trust_remote_code: bool) -> "PinnedSource":
    """Checks a llama_server model's second GGUF, whose config key is *label*."""
    # Deferred: pulls huggingface_hub.
    from modelship.utils.sources import check_model_source

    logger.info("Checking %s source for '%s': %s", label, model_name, ref)
    pinned = check_model_source(ref, trust_remote_code=trust_remote_code)
    if not pinned.resolves_to_gguf:
        raise ValueError(
            f"Model '{model_name}': {label} {ref!r} does not resolve to a GGUF file. Pick one with the "
            f"`:filename` syntax (glob supported), e.g. `repo:{_COMPANION_GLOB_EXAMPLES[label]}`."
        )
    return pinned


def validate_models(
    raw_models: list[dict], raw_pipelines: list[dict] | None = None, raw_mcp: dict | None = None
) -> ModelshipConfig:
    """Validate raw model and pipeline dicts and the raw `mcp:` block into a ModelshipConfig. Both models.yaml
    and the ``--model``/``--pipeline``/``--mcp`` flags land here."""
    return ModelshipConfig.model_validate({"models": raw_models, "pipelines": raw_pipelines or [], "mcp": raw_mcp})


def resolve_input_models(args: argparse.Namespace) -> list[dict] | None:
    """The raw model dicts this invocation asks for, or None when it asks for
    none. Each ``--model`` describes one entry; otherwise the ``--config`` file supplies them.

    Ray-free, so the launcher can validate the result before importing ray.
    """
    cli_models = getattr(args, "models", None)
    # parse_args rejects this first; kept for callers that build a Namespace directly.
    if cli_models is not None and args.config is not None:
        raise ValueError(
            "--model and --config are mutually exclusive: --model deploys the models it opens, "
            "--config deploys the set in a models.yaml. Add the models to the file instead."
        )
    if cli_models is not None:
        return cli_models
    if getattr(args, "config_from_job", False):
        from modelship.remote import job_models_yaml

        return parse_raw_models(job_models_yaml())
    if args.config is None:
        return None
    return load_raw_models(args.config)


def resolve_input_pipelines(args: argparse.Namespace) -> list[dict] | None:
    """The raw pipeline dicts this invocation asks for, or None when it asks for
    none: the ``--pipeline`` groups, else the ``--config`` file's ``pipelines:``."""
    cli_pipelines = getattr(args, "pipelines", None)
    if cli_pipelines is not None:
        return cli_pipelines
    if getattr(args, "config_from_job", False):
        from modelship.remote import job_models_yaml

        return parse_raw_pipelines(job_models_yaml()) or None
    if args.config is None:
        return None
    return load_raw_pipelines(args.config) or None


def resolve_input_mcp(args: argparse.Namespace) -> dict | None:
    """The raw `mcp:` block this invocation asks for, or None when it names none: the ``--mcp`` flags, else the
    ``--config`` file's ``mcp:``."""
    cli_mcp = getattr(args, "mcp", None)
    if cli_mcp is not None:
        return cli_mcp
    if getattr(args, "config_from_job", False):
        from modelship.remote import job_models_yaml

        return parse_raw_mcp(job_models_yaml())
    if args.config is None:
        return None
    return load_raw_mcp(args.config)
