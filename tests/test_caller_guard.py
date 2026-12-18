"""`CallerGuard`: a call's work runs until it ends or a replica it came through dies, and is cancelled and closed on
every way out."""

import asyncio

import pytest
from ray.exceptions import ActorDiedError

from modelship.infer.caller_guard import CallerDiedError, CallerGuard
from modelship.infer.caller_watch import CallerWatch
from modelship.infer.callers import Caller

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
def watch(pings) -> CallerWatch:
    return CallerWatch(ping=pings, interval_s=TICK)


def _callers(*replica_ids: str) -> list[Caller]:
    return [Caller(replica_id, replica_id) for replica_id in replica_ids]  # type: ignore[arg-type]


async def _slow(cancelled: asyncio.Event) -> str:
    try:
        await asyncio.sleep(10)
    except asyncio.CancelledError:
        cancelled.set()
        raise
    return "unreachable"  # pragma: no cover


class TestRun:
    @pytest.mark.asyncio
    async def test_returns_the_work_s_result(self, watch):
        async def fast() -> str:
            return "done"

        with CallerGuard(_callers("g1"), watch) as guard:
            assert await guard.run(fast()) == "done"

    @pytest.mark.asyncio
    async def test_a_dead_caller_cancels_the_work(self, watch, pings):
        cancelled = asyncio.Event()
        pings.dead.add("a1")
        with CallerGuard(_callers("g1", "a1"), watch) as guard, pytest.raises(CallerDiedError) as died:
            await guard.run(_slow(cancelled))
        assert cancelled.is_set()
        assert (died.value.replica_id, guard.dead_caller) == ("a1", "a1")

    @pytest.mark.asyncio
    async def test_the_work_s_error_propagates(self, watch):
        async def failing() -> None:
            raise ValueError("boom")

        with CallerGuard(_callers("g1"), watch) as guard, pytest.raises(ValueError, match="boom"):
            await guard.run(failing())

    @pytest.mark.asyncio
    async def test_cancelled_from_outside_it_cancels_the_work(self, watch):
        cancelled = asyncio.Event()
        with CallerGuard(_callers("g1"), watch) as guard:
            outer = asyncio.ensure_future(guard.run(_slow(cancelled)))
            await asyncio.sleep(TICK)
            outer.cancel()
            with pytest.raises(asyncio.CancelledError):
                await outer
        assert cancelled.is_set()

    @pytest.mark.asyncio
    async def test_without_callers_it_never_stops(self, watch):
        async def work() -> str:
            await asyncio.sleep(TICK * 5)
            return "done"

        with CallerGuard((), watch) as guard:
            assert await guard.run(work()) == "done"
        assert not guard.caller_died.is_set()


class TestStream:
    @pytest.mark.asyncio
    async def test_yields_the_work_s_items(self, watch):
        async def gen():
            for i in range(3):
                yield i

        with CallerGuard(_callers("g1"), watch) as guard:
            assert [item async for item in guard.stream(gen())] == [0, 1, 2]

    @pytest.mark.asyncio
    async def test_a_dead_caller_cancels_and_closes_the_work(self, watch, pings):
        cancelled, closed = asyncio.Event(), asyncio.Event()

        async def gen():
            try:
                yield "first"
                await _slow(cancelled)
                yield "unreachable"  # pragma: no cover
            finally:
                closed.set()

        received = []
        with CallerGuard(_callers("g1"), watch) as guard, pytest.raises(CallerDiedError):
            async for item in guard.stream(gen()):
                received.append(item)
                pings.dead.add("g1")
        assert received == ["first"]
        assert cancelled.is_set() and closed.is_set()

    @pytest.mark.asyncio
    async def test_the_work_s_error_propagates(self, watch):
        async def gen():
            yield "first"
            raise ValueError("boom")

        with CallerGuard(_callers("g1"), watch) as guard, pytest.raises(ValueError, match="boom"):
            async for _item in guard.stream(gen()):
                pass

    @pytest.mark.asyncio
    async def test_a_reader_that_leaves_early_closes_the_work(self, watch):
        closed = asyncio.Event()

        async def gen():
            try:
                for i in range(5):
                    yield i
                    await asyncio.sleep(10)
            finally:
                closed.set()

        with CallerGuard(_callers("g1"), watch) as guard:
            items = guard.stream(gen())
            assert await items.__anext__() == 0
            await items.aclose()
        assert closed.is_set()

    @pytest.mark.asyncio
    async def test_cancelled_while_waiting_for_an_item_it_closes_the_work(self, watch):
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

        with CallerGuard(_callers("g1"), watch) as guard:
            items = guard.stream(gen())
            assert await items.__anext__() == "first"
            waiting = asyncio.ensure_future(items.__anext__())
            await asyncio.sleep(TICK)
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting
        assert closed.is_set()


class TestTheGuard:
    @pytest.mark.asyncio
    async def test_stops_for_a_caller_known_dead_before_the_call(self, watch, pings):
        pings.dead.add("g1")
        with CallerGuard(_callers("g1"), watch):
            await asyncio.sleep(TICK * 5)
        with CallerGuard(_callers("g1"), watch) as late:
            assert late.caller_died.is_set()
        assert late.dead_caller == "g1"

    @pytest.mark.asyncio
    async def test_leaving_it_stops_watching_its_callers(self, watch):
        with CallerGuard(_callers("g1", "a1"), watch):
            assert set(watch._watched_by_replica_id) == {"g1", "a1"}
        assert watch._watched_by_replica_id == {}
