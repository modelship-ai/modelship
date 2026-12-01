"""Hardware-aware preflight estimator framework.

Each loader registers a `BasePreflight` implementation that produces a
recommendation dict (loader-config field names → values) sized for the
actor's assigned hardware. The caller merges the recommendation with the
user-supplied config so user values always win:

    final = {**recommendation, **user_overrides}

When user overrides conflict with the recommendation, a warning is logged
naming both values, and the user value is used. The runtime catch in
`ModelDeployment.__init__` remains the safety net for cases the estimator
can't model (multimodal, LoRA, speculative decoding, etc.).

The hardware probes it sizes from live in `modelship.hardware`.
"""

from modelship.preflight.base import (
    BasePreflight,
    ModelNotSizedError,
    merge_with_user_overrides,
    recommend_and_merge,
    run_preflight,
)

__all__ = [
    "BasePreflight",
    "ModelNotSizedError",
    "merge_with_user_overrides",
    "recommend_and_merge",
    "run_preflight",
]
