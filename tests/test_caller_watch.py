"""`CallerWatch`: a caller's death calls back every call watching it, and only Ray's `ActorDiedError` counts as one."""

import asyncio
import contextlib

import pytest
from ray.exceptions import ActorDiedError, ActorUnavailableError

from modelship.infer import caller_watch as caller_watch_module
from modelship.infer.caller_watch import CallerWatch
from modelship.infer.callers import Caller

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


class _Deaths:
    """A call's death callback: the replica ids it was told."""

    def __init__(self):
        self.told: list[str] = []

    def __call__(self, replica_id: str) -> None:
        self.told.append(replica_id)


def _caller(replica_id: str) -> Caller:
    # the fake ping reads the handle as the replica's id
    return Caller(replica_id, replica_id)  # type: ignore[arg-type]


@pytest.fixture
def pings() -> _Pings:
    return _Pings()


@pytest.fixture
def watch(pings) -> CallerWatch:
    return CallerWatch(ping=pings, interval_s=TICK)


async def _ticks(n: int = 5) -> None:
    await asyncio.sleep(TICK * n)


class TestADeath:
    @pytest.mark.asyncio
    async def test_calls_back_every_call_watching_the_caller_once(self, watch, pings):
        first, second = _Deaths(), _Deaths()
        with watch.watch(_caller("g1"), first), watch.watch(_caller("g1"), second):
            await _ticks()
            assert first.told == []
            pings.answers["g1"] = ActorDiedError()
            await _ticks()
            assert first.told == second.told == ["g1"]

    @pytest.mark.asyncio
    async def test_leaves_other_callers_alone(self, watch, pings):
        dead, alive = _Deaths(), _Deaths()
        pings.answers["g1"] = ActorDiedError()
        with watch.watch(_caller("g1"), dead), watch.watch(_caller("g2"), alive):
            await _ticks()
            assert dead.told == ["g1"]
            assert alive.told == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "answer",
        [ActorUnavailableError("unreachable", None), TimeoutError(), RuntimeError("boom")],
        ids=["unavailable", "timeout", "other"],
    )
    async def test_is_only_what_ray_reports_as_one(self, watch, pings, answer):
        deaths = _Deaths()
        pings.answers["g1"] = answer
        with watch.watch(_caller("g1"), deaths):
            await _ticks()
            assert deaths.told == []
            assert pings.sent.count("g1") > 1, "an answer that proves nothing stopped the pings"

    @pytest.mark.asyncio
    async def test_is_told_at_once_to_a_call_that_comes_after_it(self, watch, pings):
        pings.answers["g1"] = ActorDiedError()
        with watch.watch(_caller("g1"), _Deaths()):
            await _ticks()
        pings.sent.clear()
        late = _Deaths()
        with watch.watch(_caller("g1"), late):
            assert late.told == ["g1"]
        assert pings.sent == []

    @pytest.mark.asyncio
    async def test_a_bounded_number_of_dead_callers_is_remembered(self, watch, pings, monkeypatch):
        monkeypatch.setattr(caller_watch_module, "_RECENTLY_DEAD_MAX", 2)
        for replica_id in ("g1", "g2", "g3"):
            pings.answers[replica_id] = ActorDiedError()
            with watch.watch(_caller(replica_id), _Deaths()):
                await _ticks()
        assert list(watch._recently_dead) == ["g2", "g3"]


class TestPings:
    @pytest.mark.asyncio
    async def test_one_per_caller_per_interval_however_many_calls_watch_it(self, watch, pings):
        with contextlib.ExitStack() as watches:
            for _ in range(3):
                watches.enter_context(watch.watch(_caller("g1"), _Deaths()))
            await asyncio.sleep(TICK * 3.5)
        assert 2 <= pings.sent.count("g1") <= 4

    @pytest.mark.asyncio
    async def test_none_go_out_once_the_last_call_ends(self, watch, pings):
        with watch.watch(_caller("g1"), _Deaths()):
            await _ticks()
        sent = len(pings.sent)
        await _ticks()
        assert len(pings.sent) == sent
        assert watch._watched_by_replica_id == {}

    @pytest.mark.asyncio
    async def test_none_go_out_for_a_call_shorter_than_an_interval(self, pings):
        watch = CallerWatch(ping=pings, interval_s=10)
        with watch.watch(_caller("g1"), _Deaths()):
            await asyncio.sleep(0)
        assert pings.sent == []

    @pytest.mark.asyncio
    async def test_a_slow_caller_gets_one_ping_at_a_time(self, watch, pings):
        answered = asyncio.Event()

        async def slow(handle) -> None:
            pings.sent.append(handle)
            await answered.wait()

        watch._ping = slow
        with watch.watch(_caller("g1"), _Deaths()):
            await _ticks(10)
            assert pings.sent == ["g1"]
            answered.set()
            await _ticks()
            assert len(pings.sent) > 1

    @pytest.mark.asyncio
    async def test_resume_for_a_watch_after_the_ping_loop_stopped(self, watch, pings):
        with watch.watch(_caller("g1"), _Deaths()):
            await _ticks()
        await _ticks()
        pings.answers["g2"] = ActorDiedError()
        deaths = _Deaths()
        with watch.watch(_caller("g2"), deaths):
            await _ticks()
            assert deaths.told == ["g2"]
