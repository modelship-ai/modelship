from __future__ import annotations

import os
from typing import Any, Protocol

from modelship.hardware.budget import MemoryBudget
from modelship.hardware.profile import HardwareProfile
from modelship.infer.infer_config import ModelLoader, ModelshipModelConfig
from modelship.logging import get_logger

logger = get_logger("preflight")


class ModelNotSizedError(Exception):
    """Preflight could not fit the model into the memory its node has left for it. Fails the load."""


class BasePreflight(Protocol):
    def recommend(self, config: ModelshipModelConfig, hw: HardwareProfile, budget: MemoryBudget) -> dict[str, Any]:
        """Return a dict keyed on the loader config's field names, sized within `budget`. Empty dict
        means no recommendation (estimator can't reason about this config)."""
        ...


_REGISTRY: dict[ModelLoader, BasePreflight] = {}


def register(loader: ModelLoader, impl: BasePreflight) -> None:
    _REGISTRY[loader] = impl


def get_preflight(loader: ModelLoader) -> BasePreflight | None:
    return _REGISTRY.get(loader)


def run_preflight(config: ModelshipModelConfig, hw: HardwareProfile, budget: MemoryBudget) -> dict[str, Any]:
    """Look up the loader's estimator and run it. Returns `{}` if no estimator
    is registered, the estimator declines (no resolved path, missing config,
    etc.) or it fails. Raises only `ModelNotSizedError`."""
    if os.environ.get("MSHIP_PREFLIGHT", "true").lower() == "false":
        logger.info(
            "preflight disabled via MSHIP_PREFLIGHT=false for '%s'; using the memory budget + user config",
            config.name,
        )
        return {}

    # Register on first call so importing this module doesn't pull in vllm etc.
    _ensure_registered()

    impl = get_preflight(config.loader)
    if impl is None:
        return {}
    try:
        return impl.recommend(config, hw, budget)
    except ModelNotSizedError:
        raise
    except Exception:
        logger.exception("preflight estimator raised for '%s'; ignoring recommendation", config.name)
        return {}


def recommend_and_merge(
    config: ModelshipModelConfig,
    hw: HardwareProfile,
    budget: MemoryBudget,
    user_overrides: dict[str, Any],
    derived: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """A loader's config keys: what it `derived` from the budget, then preflight's recommendation, then the
    user's config, each over the one before."""
    recommendation = run_preflight(config, hw, budget)
    logger.info("preflight recommendation for '%s': %s", config.name, recommendation or "none")
    return merge_with_user_overrides({**(derived or {}), **recommendation}, user_overrides, model_name=config.name)


def merge_with_user_overrides(
    recommendation: dict[str, Any],
    user_overrides: dict[str, Any],
    *,
    model_name: str,
) -> dict[str, Any]:
    """`final = {**recommendation, **user_overrides}` with a warning logged
    for every key the user overrode to a different value."""
    for key, rec_value in recommendation.items():
        if key in user_overrides and user_overrides[key] != rec_value:
            logger.warning(
                "preflight: '%s' suggested %s=%r based on hardware budget, "
                "user config specifies %r — proceeding with user value",
                model_name,
                key,
                rec_value,
                user_overrides[key],
            )
    return {**recommendation, **user_overrides}


def _ensure_registered() -> None:
    if ModelLoader.llama_server not in _REGISTRY:
        try:
            from modelship.preflight.llama_cpp import LlamaServerPreflight

            register(ModelLoader.llama_server, LlamaServerPreflight())
        except Exception:
            logger.debug("preflight: LlamaServerPreflight registration skipped", exc_info=True)
    if ModelLoader.stable_diffusion_cpp not in _REGISTRY:
        try:
            from modelship.preflight.stable_diffusion_cpp import StableDiffusionCppPreflight

            register(ModelLoader.stable_diffusion_cpp, StableDiffusionCppPreflight())
        except Exception:
            logger.debug("preflight: StableDiffusionCppPreflight registration skipped", exc_info=True)
    if ModelLoader.vllm in _REGISTRY:
        return
    try:
        from modelship.preflight.vllm import VllmPreflight

        register(ModelLoader.vllm, VllmPreflight())
    except Exception:
        logger.debug("preflight: VllmPreflight registration skipped", exc_info=True)
