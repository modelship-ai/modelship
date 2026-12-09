"""How a replica reaches its gateway's MCP app: the routing snapshot's ``mcp`` entry
(``{"app", "ready", "servers"}``, from the gateway coordinator) and the app's Serve
handle, looked up once per app name. Gateway replicas send ``/v1/responses`` requests
with MCP to it; pipeline replicas list and call through it for realtime sessions.
"""

from __future__ import annotations

from ray import serve
from ray.serve.handle import DeploymentHandle

from modelship.logging import get_logger

logger = get_logger("mcp")


class McpRoute:
    """The gateway's MCP app as the latest routing snapshot names it."""

    def __init__(self) -> None:
        # None before the first snapshot
        self._entry: dict | None = None
        self._handle: tuple[str, DeploymentHandle] | None = None

    def update(self, entry: dict | None) -> None:
        """Takes a routing snapshot's ``mcp`` entry."""
        self._entry = entry

    def servers(self, model: str | None) -> list[str]:
        """The configured servers *model* selects."""
        return list(((self._entry or {}).get("servers") or {}).get(model or "", []))

    def handle(self) -> DeploymentHandle | None:
        """The app's handle; None while the snapshot names no app, the app isn't ready, or its handle can't be had
        yet. Ready at zero replicas too: a call then waits for one to start."""
        entry = self._entry
        if entry is None or not entry.get("ready"):
            return None
        app = entry["app"]
        if self._handle is None or self._handle[0] != app:
            try:
                self._handle = (app, serve.get_app_handle(app))
            except Exception:
                logger.warning("MCP app %s isn't reachable yet", app, exc_info=True)
                return None
        return self._handle[1]


__all__ = ["McpRoute"]
