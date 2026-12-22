"""A replica's view of its gateway's routing: the model -> app table the gateway coordinator computes, the models the
gateway expects, its pipelines and its Responses app. Gateway replicas and pipeline replicas each hold one, which
follows the coordinator's changes and reports, on every poll, the routing version its table was built from, so a
deploy's switch waits for every replica that routes."""

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any, Literal, cast

from ray.serve.handle import DeploymentHandle

from modelship.deploy.app_handles import AppHandles
from modelship.deploy.responses_route import ResponsesRoute
from modelship.logging import get_logger

logger = get_logger("routing")

# serving: something serves the model; starting: its gateway has it, but nothing serves it yet; unknown: its gateway
# doesn't have it
ModelState = Literal["serving", "starting", "unknown"]

# after a failed poll
_RETRY_S = 5.0
# how long a caller waits for the first table
_FIRST_TABLE_S = 10.0


class RoutingObserver(ABC):
    """Told what the follower did; the gateway counts it in its metrics."""

    @abstractmethod
    def applied(self) -> None: ...

    @abstractmethod
    def poll_failed(self) -> None: ...


class _Unobserved(RoutingObserver):
    def applied(self) -> None:
        pass

    def poll_failed(self) -> None:
        pass


class GatewayRoutes:
    """The gateway's routing table as this replica last took it."""

    def __init__(self, gateway: str, replica_id: str, observer: RoutingObserver | None = None):
        self._gateway = gateway
        self._replica_id = replica_id
        self._observer = observer if observer is not None else _Unobserved()
        self._handles = AppHandles()
        # model -> its app, for the apps whose handle this replica holds
        self._models: dict[str, str] = {}
        self._expected: list[str] = []
        # pipeline name -> {"config": raw pipeline, "app": its app, "ready": whether it can serve}
        self._pipelines: dict[str, dict] = {}
        self.responses = ResponsesRoute(self._handles)
        self._generation = 0
        self._routing: int | None = None
        self._coordinator: Any = None
        self._ready = asyncio.Event()
        self._task: asyncio.Task | None = None

    def start(self) -> None:
        self._task = asyncio.get_running_loop().create_task(self._follow())

    async def close(self) -> None:
        if self._task is not None:
            self._task.cancel()

    async def ready(self) -> bool:
        """Whether the replica holds a table, waiting a while for the first one."""
        try:
            await asyncio.wait_for(self._ready.wait(), _FIRST_TABLE_S)
        except TimeoutError:
            return False
        return True

    def handle(self, model: str) -> DeploymentHandle | None:
        app = self._models.get(model)
        return self._handles.get(app) if app is not None else None

    def state(self, model: str) -> ModelState:
        if model in self._models:
            return "serving"
        return "starting" if model in self._expected else "unknown"

    def models(self) -> list[str]:
        """The models something serves, by name."""
        return sorted(self._models)

    @property
    def expected(self) -> list[str]:
        return list(self._expected)

    @property
    def pipelines(self) -> Mapping[str, dict]:
        return self._pipelines

    def pipeline_handle(self, name: str) -> DeploymentHandle | None:
        """The handle of *name*'s app while it can serve; None too while its handle can't be had yet."""
        route = self._pipelines.get(name)
        if route is None or not route["ready"]:
            return None
        try:
            return self._handles.get(route["app"])
        except Exception:
            logger.warning("Pipeline %s: app %s isn't reachable yet", name, route["app"], exc_info=True)
            return None

    async def _follow(self) -> None:
        from modelship.deploy import gateway_coordinator

        while True:
            try:
                if self._coordinator is None:
                    self._coordinator = await asyncio.to_thread(gateway_coordinator.get_or_create_gateway_coordinator)
                coordinator = self._coordinator
                generation = await coordinator.wait_for_change.remote(
                    self._gateway, self._generation, replica_id=self._replica_id, routing=self._routing
                )
                if generation != self._generation or not self._ready.is_set():
                    self.apply(cast(dict, await coordinator.get_routing.remote(self._gateway)))
            except asyncio.CancelledError:
                return
            except Exception:
                self._coordinator = None
                self._observer.poll_failed()
                logger.debug("routing: poll failed; retrying", exc_info=True)
                await asyncio.sleep(_RETRY_S)

    def apply(self, snapshot: dict) -> None:
        """Takes *snapshot*'s table. An app that can't be reached yet stays out and the call raises, with the
        generation where it was, so the next poll asks for the table again. Await-free, so a request never sees half
        a table."""
        self.responses.update(snapshot.get("responses"))
        self._expected = list(snapshot.get("expected", []))
        self._pipelines = dict(snapshot.get("pipelines", {}))
        models: dict[str, str] = {}
        failed: list[str] = []
        for app, model in snapshot.get("models", {}).items():
            try:
                self._handles.get(app)
            except Exception:
                logger.warning("routing: app %s isn't reachable yet; asking for the table again", app, exc_info=True)
                failed.append(app)
                continue
            models[model] = app
        self._log_changes(models)
        self._models = models
        live = set(models.values()) | {route["app"] for route in self._pipelines.values()}
        if (responses_app := self.responses.app()) is not None:
            live.add(responses_app)
        self._handles.keep(live)
        if failed:
            raise RuntimeError(f"apps not reachable yet: {failed}")
        self._generation = snapshot.get("generation", self._generation)
        self._routing = snapshot.get("routing")
        self._ready.set()
        self._observer.applied()

    def _log_changes(self, models: dict[str, str]) -> None:
        for model, app in models.items():
            if self._models.get(model) != app:
                logger.info("Routing %s to %s", model, app)
        for model in self._models.keys() - models.keys():
            logger.info("No longer routing %s", model)


__all__ = ["GatewayRoutes", "ModelState", "RoutingObserver"]
