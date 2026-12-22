"""How a replica reaches its gateway's Responses app: the routing snapshot's ``responses`` entry
(``{"app", "ready", "servers"}``, from the gateway coordinator) and the app's Serve
handle. Gateway replicas send ``/v1/responses`` requests with MCP to it; pipeline
replicas list and call through it for realtime sessions.
"""

from __future__ import annotations

from ray.serve.handle import DeploymentHandle

from modelship.deploy.app_handles import AppHandles
from modelship.logging import get_logger

logger = get_logger("mcp")


class ResponsesRoute:
    """The gateway's Responses app as the latest routing snapshot names it."""

    def __init__(self, handles: AppHandles | None = None) -> None:
        # None before the first snapshot
        self._entry: dict | None = None
        self._handles = handles if handles is not None else AppHandles()

    def update(self, entry: dict | None) -> None:
        """Takes a routing snapshot's ``responses`` entry."""
        self._entry = entry

    def app(self) -> str | None:
        """The app the snapshot names, ready or not."""
        return (self._entry or {}).get("app")

    def servers(self, model: str | None) -> list[str]:
        """The configured servers *model* selects."""
        return list(((self._entry or {}).get("servers") or {}).get(model or "", []))

    def handle(self) -> DeploymentHandle | None:
        """The app's handle; None while the snapshot names no app, the app isn't ready, or its handle can't be had
        yet. Ready at zero replicas too: a call then waits for one to start."""
        entry = self._entry
        if entry is None or not entry.get("ready"):
            return None
        try:
            return self._handles.get(entry["app"])
        except Exception:
            logger.warning("Responses app %s isn't reachable yet", entry["app"], exc_info=True)
            return None


__all__ = ["ResponsesRoute"]
