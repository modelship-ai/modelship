"""One call or session in this replica, bound to the replicas it came through.

A call stops for one of two reasons: its caller cancels it, which Serve delivers as a cancel of the task running it,
or its caller dies, which nothing delivers. `Scope` covers the second: it watches the call's callers through the
process's `Monitor` and stops the work once any of them dies. `ModelDeployment._serve` opens one per model call,
`McpDeployment.respond` per MCP response and a realtime session per session.
"""

import asyncio
import contextlib
from collections.abc import AsyncGenerator, Awaitable, Iterable
from types import TracebackType
from typing import TypeVar

from modelship.infer.callers import Caller
from modelship.infer.monitor import Monitor, process_monitor

T = TypeVar("T")


class CallerDiedError(Exception):
    """A call's work was stopped because a replica it came through died."""

    def __init__(self, replica: str):
        super().__init__(f"its caller replica {replica} died")
        self.replica = replica


class Scope:
    """The work of one call while *callers* live: `stopped` is set once one dies, naming it in `died`, and `run` and
    `stream` stop their work then, raising CallerDiedError. A scope with no callers never stops."""

    def __init__(self, callers: Iterable[Caller], monitor: Monitor | None = None):
        self._callers = tuple(callers)
        self._monitor = monitor
        self._watches = contextlib.ExitStack()
        self._first: asyncio.Task | None = None
        self.stopped = asyncio.Event()
        self.died: str | None = None

    async def __aenter__(self) -> "Scope":
        monitor = self._monitor or process_monitor()
        deaths = {caller.replica: self._watches.enter_context(monitor.watch(caller)) for caller in self._callers}
        if deaths:
            self._first = asyncio.ensure_future(self._first_death(deaths))
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        if self._first is not None:
            self._first.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._first
        self._watches.close()

    async def _first_death(self, deaths: dict[str, asyncio.Event]) -> None:
        waits = {asyncio.ensure_future(died.wait()): replica for replica, died in deaths.items()}
        try:
            done, _ = await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
            self.died = waits[next(iter(done))]
            self.stopped.set()
        finally:
            for wait in waits:
                wait.cancel()

    async def run(self, work: Awaitable[T]) -> T:
        """*work*'s result, or CallerDiedError once a caller dies first, with *work* cancelled."""
        task = asyncio.ensure_future(work)
        stopping = asyncio.ensure_future(self.stopped.wait())
        try:
            done, _ = await asyncio.wait({task, stopping}, return_when=asyncio.FIRST_COMPLETED)
            if task in done:
                return task.result()
            raise CallerDiedError(self.died or "")
        finally:
            # also when this coroutine is itself cancelled while waiting, which would leave *work* running unobserved
            stopping.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await stopping
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

    async def stream(self, work: AsyncGenerator[T, None]) -> AsyncGenerator[T, None]:
        """*work*'s items until a caller dies, then CallerDiedError; *work* is closed on every way out.

        Each item is raced against the death: cancelling the pending `__anext__` delivers CancelledError into *work*'s
        suspended frame and whatever it awaits. That call must settle before `aclose`, which otherwise raises
        "asynchronous generator is already running"."""
        stopping = asyncio.ensure_future(self.stopped.wait())
        next_item: asyncio.Future[T] | None = None
        try:
            while True:
                next_item = asyncio.ensure_future(work.__anext__())
                done, _ = await asyncio.wait({next_item, stopping}, return_when=asyncio.FIRST_COMPLETED)
                if next_item not in done:
                    raise CallerDiedError(self.died or "")
                try:
                    item = next_item.result()
                except StopAsyncIteration:
                    return
                yield item
        finally:
            stopping.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await stopping
            if next_item is not None and not next_item.done():
                next_item.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await next_item
            await work.aclose()
