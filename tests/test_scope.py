"""`Scope`: a call's work runs until it ends or a replica it came through dies, and is cancelled and closed on every
way out."""

import asyncio

import pytest
from ray.exceptions import ActorDiedError

from modelship.infer.callers import Caller
from modelship.infer.monitor import Monitor
from modelship.infer.scope import CallerDiedError, Scope

TICK = 0.01


class _Pings:
    def __init__(self):
        self.dead: set[str] = set()

    async def __call__(self, handle) -> None:
        if handle in self.dead:
            raise ActorDiedError()


@pytest.fixture
def pings() -> _Pings:
    return _Pings()


@pytest.fixture
def monitor(pings) -> Monitor:
    return Monitor(ping=pings, interval_s=TICK)


def _callers(*replicas: str) -> list[Caller]:
    return [Caller(replica, replica) for replica in replicas]  # type: ignore[arg-type]


async def _slow(cancelled: asyncio.Event) -> str:
    try:
        await asyncio.sleep(10)
    except asyncio.CancelledError:
        cancelled.set()
        raise
    return "unreachable"  # pragma: no cover


class TestRun:
    @pytest.mark.asyncio
    async def test_returns_the_work_s_result(self, monitor):
        async def fast() -> str:
            return "done"

        async with Scope(_callers("g1"), monitor) as scope:
            assert await scope.run(fast()) == "done"

    @pytest.mark.asyncio
    async def test_a_dead_caller_cancels_the_work(self, monitor, pings):
        cancelled = asyncio.Event()
        pings.dead.add("a1")
        async with Scope(_callers("g1", "a1"), monitor) as scope:
            with pytest.raises(CallerDiedError) as died:
                await scope.run(_slow(cancelled))
        assert cancelled.is_set()
        assert (died.value.replica, scope.died) == ("a1", "a1")

    @pytest.mark.asyncio
    async def test_the_work_s_error_propagates(self, monitor):
        async def failing() -> None:
            raise ValueError("boom")

        async with Scope(_callers("g1"), monitor) as scope:
            with pytest.raises(ValueError, match="boom"):
                await scope.run(failing())

    @pytest.mark.asyncio
    async def test_cancelled_from_outside_it_cancels_the_work(self, monitor):
        cancelled = asyncio.Event()
        async with Scope(_callers("g1"), monitor) as scope:
            outer = asyncio.ensure_future(scope.run(_slow(cancelled)))
            await asyncio.sleep(TICK)
            outer.cancel()
            with pytest.raises(asyncio.CancelledError):
                await outer
        assert cancelled.is_set()

    @pytest.mark.asyncio
    async def test_without_callers_it_never_stops(self, monitor):
        async def work() -> str:
            await asyncio.sleep(TICK * 5)
            return "done"

        async with Scope((), monitor) as scope:
            assert await scope.run(work()) == "done"
        assert not scope.stopped.is_set()


class TestStream:
    @pytest.mark.asyncio
    async def test_yields_the_work_s_items(self, monitor):
        async def gen():
            for i in range(3):
                yield i

        async with Scope(_callers("g1"), monitor) as scope:
            assert [item async for item in scope.stream(gen())] == [0, 1, 2]

    @pytest.mark.asyncio
    async def test_a_dead_caller_cancels_and_closes_the_work(self, monitor, pings):
        cancelled, closed = asyncio.Event(), asyncio.Event()

        async def gen():
            try:
                yield "first"
                await _slow(cancelled)
                yield "unreachable"  # pragma: no cover
            finally:
                closed.set()

        received = []
        async with Scope(_callers("g1"), monitor) as scope:
            with pytest.raises(CallerDiedError):
                async for item in scope.stream(gen()):
                    received.append(item)
                    pings.dead.add("g1")
        assert received == ["first"]
        assert cancelled.is_set() and closed.is_set()

    @pytest.mark.asyncio
    async def test_the_work_s_error_propagates(self, monitor):
        async def gen():
            yield "first"
            raise ValueError("boom")

        async with Scope(_callers("g1"), monitor) as scope:
            with pytest.raises(ValueError, match="boom"):
                async for _item in scope.stream(gen()):
                    pass

    @pytest.mark.asyncio
    async def test_a_reader_that_leaves_early_closes_the_work(self, monitor):
        closed = asyncio.Event()

        async def gen():
            try:
                for i in range(5):
                    yield i
                    await asyncio.sleep(10)
            finally:
                closed.set()

        async with Scope(_callers("g1"), monitor) as scope:
            items = scope.stream(gen())
            assert await items.__anext__() == 0
            await items.aclose()
        assert closed.is_set()

    @pytest.mark.asyncio
    async def test_cancelled_while_waiting_for_an_item_it_closes_the_work(self, monitor):
        """Cancelled while it waits for an item, not at its yield: the pending item owns the work's frame, and
        closing the work before it settles raises "already running"."""
        closed = asyncio.Event()

        async def gen():
            try:
                yield "first"
                await asyncio.sleep(10)
                yield "unreachable"  # pragma: no cover
            finally:
                closed.set()

        async with Scope(_callers("g1"), monitor) as scope:
            items = scope.stream(gen())
            assert await items.__anext__() == "first"
            waiting = asyncio.ensure_future(items.__anext__())
            await asyncio.sleep(TICK)
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting
        assert closed.is_set()


class TestTheScope:
    @pytest.mark.asyncio
    async def test_stops_for_a_caller_known_dead_before_the_call(self, monitor, pings):
        pings.dead.add("g1")
        async with Scope(_callers("g1"), monitor):
            await asyncio.sleep(TICK * 5)
        async with Scope(_callers("g1"), monitor) as late:
            await asyncio.wait_for(late.stopped.wait(), TICK * 5)
        assert late.died == "g1"

    @pytest.mark.asyncio
    async def test_leaving_it_stops_watching_its_callers(self, monitor):
        async with Scope(_callers("g1", "a1"), monitor):
            assert set(monitor._watched) == {"g1", "a1"}
        assert monitor._watched == {}
