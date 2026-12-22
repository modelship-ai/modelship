"""`CallerGuard`: stops a call's work when a replica the call came through dies.

A call stops for one of two reasons: its caller cancels it, which Serve delivers as a cancel of the task running it,
or its caller dies, which nothing delivers. A guard covers the second. It watches the call's callers through the
process's `CallerWatch` (`caller_watch.py`) and stops the work once any of them dies. `ModelDeployment._serve` opens
one per model call, `ResponsesDeployment` one per MCP response, listing and tool call, and `RealtimePipeline.realtime`
one per session.
"""

import asyncio
import contextlib
from collections.abc import AsyncGenerator, Awaitable, Iterable
from types import TracebackType

from modelship.infer.caller_watch import CallerWatch, shared_caller_watch
from modelship.infer.callers import Caller


class CallerDiedError(Exception):
    """A call's work was stopped because a replica it came through died."""

    def __init__(self, replica_id: str):
        super().__init__(f"its caller replica {replica_id} died")
        self.replica_id = replica_id


class CallerGuard:
    """Runs one call's work while every replica in *callers* lives. Once one dies, `caller_died` is set,
    `dead_caller` holds its replica id, and `run` and `stream` cancel their work and raise CallerDiedError. A guard
    with no callers never stops its work."""

    def __init__(self, callers: Iterable[Caller], caller_watch: CallerWatch | None = None):
        self._callers = tuple(callers)
        self._caller_watch = caller_watch
        self._open_watches = contextlib.ExitStack()
        self.caller_died = asyncio.Event()
        self.dead_caller: str | None = None

    def __enter__(self) -> "CallerGuard":
        caller_watch = self._caller_watch or shared_caller_watch()
        for caller in self._callers:
            self._open_watches.enter_context(caller_watch.watch(caller, self._on_death))
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self._open_watches.close()

    def _on_death(self, replica_id: str) -> None:
        # the first death is the one reported; the work is already stopping when another caller dies
        if self.dead_caller is None:
            self.dead_caller = replica_id
        self.caller_died.set()

    async def run[T](self, work: Awaitable[T]) -> T:
        """*work*'s result; CallerDiedError, with *work* cancelled, if a caller dies first."""
        work_task = asyncio.ensure_future(work)
        death_wait = asyncio.ensure_future(self.caller_died.wait())
        try:
            done, _ = await asyncio.wait({work_task, death_wait}, return_when=asyncio.FIRST_COMPLETED)
            if work_task in done:
                return work_task.result()
            raise CallerDiedError(self.dead_caller or "")
        finally:
            # also when this coroutine is itself cancelled while waiting, which would leave *work* running unobserved
            await _cancel_and_wait(death_wait)
            await _cancel_and_wait(work_task)

    async def stream[T](self, items: AsyncGenerator[T, None]) -> AsyncGenerator[T, None]:
        """*items* until a caller dies, then CallerDiedError; *items* is closed on every way out.

        Each item is raced against the death: cancelling the pending `__anext__` delivers CancelledError into
        *items*' suspended frame and whatever it awaits. That call must settle before `aclose`, which otherwise raises
        "asynchronous generator is already running"."""
        death_wait = asyncio.ensure_future(self.caller_died.wait())
        next_item: asyncio.Future[T] | None = None
        try:
            while True:
                next_item = asyncio.ensure_future(items.__anext__())
                done, _ = await asyncio.wait({next_item, death_wait}, return_when=asyncio.FIRST_COMPLETED)
                if next_item not in done:
                    raise CallerDiedError(self.dead_caller or "")
                try:
                    item = next_item.result()
                except StopAsyncIteration:
                    return
                yield item
        finally:
            await _cancel_and_wait(death_wait)
            if next_item is not None:
                await _cancel_and_wait(next_item)
            await items.aclose()


async def _cancel_and_wait(task: asyncio.Future) -> None:
    """Cancels *task* unless it's done, and waits for it to settle."""
    if task.done():
        return
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
