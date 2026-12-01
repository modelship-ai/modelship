"""The rule that a node loads its GPU models before its CPU models.

A GPU deploy has a fixed size (its GPU share and a fixed host-RAM part) while a CPU deploy sizes itself to the RAM
left when it loads, and on a shared-memory GPU the GPU's memory is that RAM. So a CPU model's replica isn't granted
its node's deploy lease while a GPU model's replica on that node is still loading. `NodeLeases` (`node_leases.py`)
asks `GpuFirst` before each grant.

A model is a GPU model when its bound config reserves a GPU on a loader with a GPU backend (`uses_gpu`), read from
Serve's own deployment info (`strategy.live_app`), never its actor options: a tensor-parallel deploy's GPUs sit in
its placement group.
"""

import asyncio
from collections.abc import Awaitable, Callable

from modelship.deploy.capabilities import uses_gpu
from modelship.deploy.replica_listing import ServeSnapshot
from modelship.logging import get_logger
from modelship.utils.config_schema import parse_deployment_name

logger = get_logger("gpu_first")

# A replica that hasn't finished loading may still take memory, so its node's free memory isn't final yet.
_LOADING_STATES = frozenset({"STARTING", "UPDATING", "RECOVERING"})


async def is_gpu_model(app: str) -> bool | None:
    """Whether *app* serves a GPU model, from the config Serve holds for it; None when Serve can't say."""
    from modelship.deploy.strategy import live_app
    from modelship.infer.infer_config import ModelshipModelConfig

    try:
        live = await asyncio.to_thread(live_app, app)
    except Exception as e:
        logger.debug("Could not read %s's deployment from Serve: %s", app, e)
        return None
    if live is None:
        return None
    config = live.config
    return isinstance(config, ModelshipModelConfig) and uses_gpu(config.loader.value, config.num_gpus)


class GpuFirst:
    """Which loading GPU-model replicas hold a CPU-model replica's load back on its node. Used by `NodeLeases`."""

    def __init__(
        self,
        initialised: Callable[[str], bool],
        classify: Callable[[str], Awaitable[bool | None]] = is_gpu_model,
    ):
        # whether a replica reported it finished loading (`ReplicaDeaths.initialised`)
        self._initialised = initialised
        self._classify = classify
        # app -> whether it serves a GPU model; an app's name fixes its loader and num_gpus, so a hit holds for life
        self._gpu: dict[str, bool] = {}

    async def held_back(self, app: str) -> bool:
        """Whether *app* serves a CPU model, whose loads wait for GPU models; False when it can't be told."""
        return await self._is_gpu(app) is False

    async def blocker(self, node_id: str, snapshot: ServeSnapshot) -> str | None:
        """None when a CPU model may load on *node_id* now, else the GPU models it waits for."""
        loading = {
            listed.app
            for listed in snapshot.deployments
            for replica in listed.replicas
            if replica.node_id == node_id
            and replica.state in _LOADING_STATES
            and not self._initialised(replica.replica)
        }
        models = set()
        for app in loading:
            parsed = parse_deployment_name(app)
            if parsed is not None and await self._is_gpu(app):
                models.add(parsed[1])
        if not models:
            return None
        if len(models) == 1:
            return f"GPU model {models.pop()} loads first"
        return f"GPU models {', '.join(sorted(models))} load first"

    def observe(self, snapshot: ServeSnapshot) -> None:
        """Drops what it knows of the apps *snapshot* doesn't list."""
        listed = {listed.app for listed in snapshot.deployments}
        self._gpu = {app: gpu for app, gpu in self._gpu.items() if app in listed}

    async def _is_gpu(self, app: str) -> bool | None:
        if app in self._gpu:
            return self._gpu[app]
        gpu = await self._classify(app)
        # An unknown app is asked again at the next grant.
        if gpu is not None:
            self._gpu[app] = gpu
        return gpu
