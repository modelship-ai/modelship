"""What the caller watch (`modelship/infer/caller_watch.py`) relies on Ray for, on real Serve replicas: a replica's handle
from `this_replica()` answers `__ray_ready__` while the replica's event loop is blocked, a killed replica's handle
raises `ActorDiedError`, and a model call stops once the replica that made it is killed. A Ray bump that changes any of
these fails here."""

import asyncio
import os
import sys
import time

import pytest
import ray
from ray import cloudpickle, serve
from ray.exceptions import ActorDiedError

from modelship.deploy.serve_utils import local_ray_clusters
from modelship.infer.caller_guard import CallerDiedError, CallerGuard
from modelship.infer.caller_watch import _ping_actor
from modelship.infer.callers import Caller, callers_from_here, this_replica

pytestmark = [pytest.mark.integration, pytest.mark.own_head]

_MODEL_APP = "model"
_DEATH_SEEN_S = 10.0


@serve.deployment(num_replicas=1, ray_actor_options={"num_cpus": 0})
class _Model:
    def __init__(self):
        self.holding = 0
        self.stopped = 0

    async def hold(self, callers: tuple[Caller, ...]) -> None:
        self.holding += 1
        with CallerGuard(callers) as guard:
            try:
                await guard.run(asyncio.sleep(600))
            except CallerDiedError:
                self.stopped += 1

    async def counts(self) -> tuple[int, int]:
        return self.holding, self.stopped


@serve.deployment(num_replicas=1, ray_actor_options={"num_cpus": 0})
class _Gateway:
    def __init__(self):
        self._model = serve.get_app_handle(_MODEL_APP)
        self._held: list = []

    async def me(self) -> Caller | None:
        return this_replica()

    async def block(self, seconds: float) -> None:
        time.sleep(seconds)  # holds the replica's event loop

    async def start_hold(self) -> None:
        self._held.append(self._model.hold.remote(callers_from_here()))


@pytest.fixture(scope="module")
def apps():
    if running := local_ray_clusters():
        pytest.skip(f"a Ray node already runs on this machine (GCS at {', '.join(sorted(running))}); run this alone")
    cloudpickle.register_pickle_by_value(sys.modules[__name__])
    auth_mode = os.environ.get("RAY_AUTH_MODE")
    ray.init(address="local", num_cpus=2, num_gpus=0, include_dashboard=False)
    try:
        serve.start(proxy_location="Disabled")
        model = serve.run(_Model.bind(), name=_MODEL_APP, route_prefix=None)
        gateway = serve.run(_Gateway.bind(), name="gateway", route_prefix=None)
        yield gateway, model
    finally:
        serve.shutdown()
        ray.shutdown()
        # ray.init sets RAY_AUTH_MODE=token in this process when it is unset.
        if auth_mode is None:
            os.environ.pop("RAY_AUTH_MODE", None)
        else:
            os.environ["RAY_AUTH_MODE"] = auth_mode
        cloudpickle.unregister_pickle_by_value(sys.modules[__name__])


def _gateway_replica(gateway) -> Caller:
    caller = gateway.me.remote().result(timeout_s=60)
    assert caller is not None
    return caller


def _poll(check, within_s: float) -> bool:
    deadline = time.monotonic() + within_s
    while time.monotonic() < deadline:
        if check():
            return True
        time.sleep(0.1)
    return False


def test_a_replica_whose_event_loop_is_blocked_answers_its_ping(apps):
    gateway, _ = apps
    caller = _gateway_replica(gateway)
    blocked = gateway.block.remote(3.0)
    time.sleep(0.5)

    start = time.monotonic()
    asyncio.run(_ping_actor(caller.handle))

    assert time.monotonic() - start < 1.0
    blocked.result(timeout_s=60)


def test_a_killed_replica_stops_the_model_call_it_made_and_its_ping_raises_actor_died(apps):
    gateway, model = apps
    caller = _gateway_replica(gateway)
    holding_before, stopped_before = model.counts.remote().result(timeout_s=60)
    gateway.start_hold.remote().result(timeout_s=60)
    assert _poll(lambda: model.counts.remote().result(timeout_s=60)[0] > holding_before, 30)

    ray.kill(caller.handle, no_restart=True)

    assert _poll(lambda: model.counts.remote().result(timeout_s=60)[1] > stopped_before, _DEATH_SEEN_S)
    with pytest.raises(ActorDiedError):
        asyncio.run(_ping_actor(caller.handle))
