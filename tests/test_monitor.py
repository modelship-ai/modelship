"""`Monitor`: a caller's death sets the event every call from it watches, and only Ray's `ActorDiedError` counts as
one."""

import asyncio

import pytest
from ray.exceptions import ActorDiedError, ActorUnavailableError

from modelship.infer import monitor as monitor_module
from modelship.infer.callers import Caller
from modelship.infer.monitor import Monitor

TICK = 0.01


class _Pings:
    """Answers each ping by the replica's state: alive, dead (ActorDiedError) or anything else it raises."""

    def __init__(self):
        self.answers: dict[str, BaseException | None] = {}
        self.sent: list[str] = []

    async def __call__(self, handle) -> None:
        self.sent.append(handle)
        answer = self.answers.get(handle)
        if answer is not None:
            raise answer


def _caller(replica: str) -> Caller:
    # the fake ping reads the handle as the replica's name
    return Caller(replica, replica)  # type: ignore[arg-type]


@pytest.fixture
def pings() -> _Pings:
    return _Pings()


@pytest.fixture
def monitor(pings) -> Monitor:
    return Monitor(ping=pings, interval_s=TICK)


async def _ticks(n: int = 5) -> None:
    await asyncio.sleep(TICK * n)


class TestADeath:
    @pytest.mark.asyncio
    async def test_sets_the_event_of_every_call_from_the_caller(self, monitor, pings):
        with monitor.watch(_caller("g1")) as first, monitor.watch(_caller("g1")) as second:
            await _ticks()
            assert not first.is_set()
            pings.answers["g1"] = ActorDiedError()
            await _ticks()
            assert first.is_set() and second.is_set()

    @pytest.mark.asyncio
    async def test_leaves_other_callers_alone(self, monitor, pings):
        pings.answers["g1"] = ActorDiedError()
        with monitor.watch(_caller("g1")) as dead, monitor.watch(_caller("g2")) as alive:
            await _ticks()
            assert dead.is_set()
            assert not alive.is_set()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "answer",
        [ActorUnavailableError("unreachable", None), TimeoutError(), RuntimeError("boom")],
        ids=["unavailable", "timeout", "other"],
    )
    async def test_is_only_what_ray_reports_as_one(self, monitor, pings, answer):
        pings.answers["g1"] = answer
        with monitor.watch(_caller("g1")) as died:
            await _ticks()
            assert not died.is_set()
            assert pings.sent.count("g1") > 1, "an unknown answer stopped the pings"

    @pytest.mark.asyncio
    async def test_is_remembered_for_a_call_that_comes_after_it(self, monitor, pings):
        pings.answers["g1"] = ActorDiedError()
        with monitor.watch(_caller("g1")) as died:
            await _ticks()
            assert died.is_set()
        pings.sent.clear()
        with monitor.watch(_caller("g1")) as late:
            assert late.is_set()
        assert pings.sent == []

    @pytest.mark.asyncio
    async def test_remembers_a_bounded_number_of_dead_callers(self, monitor, pings, monkeypatch):
        monkeypatch.setattr(monitor_module, "_DEAD_KEPT", 2)
        for replica in ("g1", "g2", "g3"):
            pings.answers[replica] = ActorDiedError()
            with monitor.watch(_caller(replica)):
                await _ticks()
        assert list(monitor._dead) == ["g2", "g3"]


class TestPings:
    @pytest.mark.asyncio
    async def test_one_per_caller_per_tick_however_many_calls_watch_it(self, monitor, pings):
        with monitor.watch(_caller("g1")), monitor.watch(_caller("g1")), monitor.watch(_caller("g1")):
            await asyncio.sleep(TICK * 3.5)
        assert 2 <= pings.sent.count("g1") <= 4

    @pytest.mark.asyncio
    async def test_none_go_out_once_the_last_call_ends(self, monitor, pings):
        with monitor.watch(_caller("g1")):
            await _ticks()
        sent = len(pings.sent)
        await _ticks()
        assert len(pings.sent) == sent
        assert monitor._watched == {}

    @pytest.mark.asyncio
    async def test_none_go_out_for_a_call_shorter_than_a_tick(self, pings):
        monitor = Monitor(ping=pings, interval_s=10)
        with monitor.watch(_caller("g1")):
            await asyncio.sleep(0)
        assert pings.sent == []

    @pytest.mark.asyncio
    async def test_a_slow_caller_gets_one_ping_at_a_time(self, monitor, pings):
        answered = asyncio.Event()

        async def slow(handle) -> None:
            pings.sent.append(handle)
            await answered.wait()

        monitor._ping = slow
        with monitor.watch(_caller("g1")):
            await _ticks(10)
            assert pings.sent == ["g1"]
            answered.set()
            await _ticks()
            assert len(pings.sent) > 1

    @pytest.mark.asyncio
    async def test_resume_for_a_watch_after_the_ticker_stopped(self, monitor, pings):
        with monitor.watch(_caller("g1")):
            await _ticks()
        await _ticks()
        pings.answers["g2"] = ActorDiedError()
        with monitor.watch(_caller("g2")) as died:
            await _ticks()
            assert died.is_set()
