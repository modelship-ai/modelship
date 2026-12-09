"""Reading a streamed call through a Serve handle: `RemoteStream`, for a reader that may leave before its end, and
`validation_error_of`, for the validation error a replica raised. Used by the gateway, its background runner, the MCP
relay and loop, and a realtime session's model calls."""

from collections.abc import AsyncGenerator, Awaitable, Callable
from types import TracebackType
from typing import Any

from ray.exceptions import RayTaskError
from ray.serve.handle import DeploymentResponseGenerator

from modelship.openai.protocol import ErrorResponse, validation_error_from_cause


def validation_error_of(exc: BaseException) -> ErrorResponse | None:
    """The validation error *exc* carries across Ray: a ``RayTaskError`` a replica's ``ValueError`` caused. None
    for any other failure."""
    cause = exc.cause if isinstance(exc, RayTaskError) else None
    return validation_error_from_cause(cause) if isinstance(cause, ValueError) else None


class RemoteStream:
    """*stream*'s items, read as ``async with RemoteStream(stream) as items: async for item in items``.

    Leaving the block before the stream's last item, by an error or by closing early, cancels the call behind it,
    since cancelling the task that reads a stream doesn't reach the replica, then awaits *on_abandon* for a caller
    that also tells the replica through the disconnect registry. A reader that has all it needs before the last item
    (its terminal event) leaves the call to run out when *ended* says so."""

    def __init__(
        self,
        stream: "DeploymentResponseGenerator[Any]",
        *,
        on_abandon: Callable[[], Awaitable[None]] | None = None,
        ended: Callable[[], bool] | None = None,
    ) -> None:
        self._stream = stream
        self._items = aiter(stream)
        self._on_abandon = on_abandon
        self._ended = ended
        self._over = False

    async def __aenter__(self) -> "RemoteStream":
        return self

    def __aiter__(self) -> "RemoteStream":
        return self

    async def __anext__(self) -> Any:
        try:
            return await anext(self._items)
        except StopAsyncIteration:
            self._over = True
            raise

    def cancel(self) -> None:
        """Cancels the call now, for a reader that hands over an error it may never come back from."""
        if not self._over:
            self._over = True
            self._stream.cancel()

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        if self._over or (self._ended is not None and self._ended()):
            return
        self.cancel()
        if self._on_abandon is not None:
            await self._on_abandon()


async def remote_items(stream: "DeploymentResponseGenerator[Any]") -> AsyncGenerator[Any, None]:
    """*stream*'s items as an async generator: closing it before the end cancels the call."""
    async with RemoteStream(stream) as items:
        async for item in items:
            yield item


__all__ = ["RemoteStream", "remote_items", "validation_error_of"]
