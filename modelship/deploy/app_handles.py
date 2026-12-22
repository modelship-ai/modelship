"""Serve handles by app name, for a replica that calls the apps its gateway's routing table names: the models, the
pipelines and the Responses app. `GatewayRoutes` (`modelship/deploy/routes.py`) holds one and keeps it to the apps the
table names."""

from ray import serve
from ray.serve.handle import DeploymentHandle


class AppHandles:
    """Each app's handle, looked up once and kept while the table names the app."""

    def __init__(self) -> None:
        self._held: dict[str, DeploymentHandle] = {}

    def get(self, app: str) -> DeploymentHandle:
        """*app*'s handle; raises while Serve can't give one yet."""
        handle = self._held.get(app)
        if handle is None:
            handle = serve.get_app_handle(app)
            self._held[app] = handle
        return handle

    def held(self, app: str) -> bool:
        return app in self._held

    def keep(self, apps: set[str]) -> None:
        """Drops the handles of apps outside *apps*."""
        self._held = {app: handle for app, handle in self._held.items() if app in apps}


__all__ = ["AppHandles"]
