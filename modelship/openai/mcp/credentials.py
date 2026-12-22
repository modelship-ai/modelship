"""The bearer tokens of configured MCP servers, which a replica of the Responses app
fetches from the deploy coordinator by secret name (``fetch``) and keeps: once
per name, again only when a server refuses the token it has (``refresh``). A
fetch that fails keeps the value held, so a coordinator that is away stops no
server whose token still works. Never logs a value."""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from modelship.logging import get_logger

logger = get_logger("openai.mcp.credentials")

Fetch = Callable[[str], Awaitable[str | None]]


class Credentials:
    def __init__(self, fetch: Fetch) -> None:
        self._fetch = fetch
        self._values: dict[str, str | None] = {}

    async def get(self, name: str) -> str | None:
        """The value held for *name*, fetched the first time."""
        if name not in self._values:
            await self.refresh(name)
        return self._values.get(name)

    async def refresh(self, name: str) -> str | None:
        """The value the secrets file holds for *name* now; the one held when it can't be fetched."""
        try:
            value = await self._fetch(name)
        except Exception as exc:
            logger.warning("Could not fetch secret %r (%s); keeping the value held", name, type(exc).__name__)
            return self._values.get(name)
        if value is None:
            logger.warning("The secrets file has no secret %r", name)
        self._values[name] = value
        return value


__all__ = ["Credentials", "Fetch"]
