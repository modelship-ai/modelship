"""The replica-death policy (`ReplicaDeaths`), driven by hand-built Serve snapshots and the replicas' reports."""

import pytest

from modelship.deploy.replica_deaths import DEATHS_PER_REPLICA, ReplicaDeaths, Stop
from modelship.deploy.replica_listing import ListedDeployment, ListedReplica, ServeSnapshot
from modelship.utils.config_schema import FINGERPRINT_LEN

APP = f"g.qwen-{'a' * FINGERPRINT_LEN}"
OTHER = f"g.kokoro-{'b' * FINGERPRINT_LEN}"
PIPELINE = f"g.voice-p{'c' * FINGERPRINT_LEN}"
_GENERIC = "exited without reporting an error (crashed, killed, e.g. out of memory, or lost with its node)"


def _deployment(
    app: str = APP, live=(), dead=(), ceiling: int = 1, status: str = "DEPLOYING", health: str = "UPDATING"
) -> ListedDeployment:
    """*live* holds (replica, state) pairs, *dead* replica ids."""
    return ListedDeployment(
        app,
        "ModelDeployment",
        status,
        health,
        ceiling,
        [ListedReplica(replica, state, "n1") for replica, state in live],
        [ListedReplica(replica, "STOPPED", "n1") for replica in dead],
    )


def _snapshot(*deployments: ListedDeployment) -> ServeSnapshot:
    return ServeSnapshot(list(deployments))


def _idle(app: str) -> bool:
    return False


def _busy(app: str) -> bool:
    return True


def _watched(*deployments: ListedDeployment) -> ReplicaDeaths:
    """A policy past its baseline read of *deployments*."""
    deaths = ReplicaDeaths()
    deaths.observe(_snapshot(*deployments), _idle)
    return deaths


def _count(deaths: ReplicaDeaths, app: str = APP) -> int:
    state = deaths._apps.get(app)
    return len(state.counted) if state is not None else 0


def _seen_dead(deaths: ReplicaDeaths, *dead: str, app: str = APP, ceiling: int = 1, in_flight=_idle) -> list[Stop]:
    """Two reads listing *dead*, as a silent death is judged on its second; the stops of the last."""
    deaths.observe(_snapshot(_deployment(app, dead=dead, ceiling=ceiling)), in_flight)
    return deaths.observe(_snapshot(_deployment(app, dead=dead, ceiling=ceiling)), in_flight)


class TestWhatTheReplicaReported:
    def test_a_replica_that_reported_nothing_counts_from_its_second_read(self):
        deaths = _watched(_deployment())
        deaths.observe(_snapshot(_deployment(dead=["r1"])), _idle)
        assert _count(deaths) == 0
        deaths.observe(_snapshot(_deployment(dead=["r1"])), _idle)
        assert _count(deaths) == 1
        assert deaths._apps[APP].reason == _GENERIC

    def test_a_stop_report_that_lands_after_the_first_read_is_not_counted(self):
        deaths = _watched(_deployment())
        deaths.observe(_snapshot(_deployment(dead=["r1"])), _idle)
        deaths.note_stopping("r1")
        deaths.observe(_snapshot(_deployment(dead=["r1"])), _idle)
        assert _count(deaths) == 0

    def test_a_replica_that_finished_loading_does_not_count(self):
        deaths = _watched(_deployment())
        deaths.note_initialised("r1")
        _seen_dead(deaths, "r1")
        assert _count(deaths) == 0

    def test_a_load_failure_counts_at_once_with_its_first_line(self):
        deaths = _watched(_deployment())
        deaths.note_load_failure("r1", "engine init failed\nTraceback ...", refused=False)
        deaths.note_stopping("r1")
        deaths.observe(_snapshot(_deployment(dead=["r1"])), _idle)
        assert _count(deaths) == 1
        assert deaths._apps[APP].reason == "engine init failed"

    def test_a_sizing_refusal_does_not_count(self):
        deaths = _watched(_deployment())
        deaths.note_load_failure("r1", "could not be sized", refused=True)
        _seen_dead(deaths, "r1")
        assert _count(deaths) == 0

    def test_a_replica_serve_stopped_while_loading_does_not_count(self):
        deaths = _watched(_deployment())
        deaths.note_stopping("r1")
        _seen_dead(deaths, "r1")
        assert _count(deaths) == 0

    def test_a_dead_replica_is_judged_once(self):
        deaths = _watched(_deployment())
        for _ in range(4):
            deaths.observe(_snapshot(_deployment(dead=["r1"])), _idle)
        assert _count(deaths) == 1

    def test_the_baseline_read_counts_nothing(self):
        deaths = ReplicaDeaths()
        for _ in range(3):
            deaths.observe(_snapshot(_deployment(dead=["r1", "r2", "r3"])), _idle)
        assert _count(deaths) == 0


class TestExclusions:
    def test_a_death_while_a_request_owns_the_app_is_not_counted_later(self):
        deaths = _watched(_deployment())
        _seen_dead(deaths, "r1", in_flight=_busy)
        deaths.observe(_snapshot(_deployment(dead=["r1"])), _idle)
        assert _count(deaths) == 0

    def test_a_deleting_app_drops_its_state_and_its_dead(self):
        deaths = _watched(_deployment())
        _seen_dead(deaths, "r1")
        deaths.observe(_snapshot(_deployment(dead=["r1", "r2"], status="DELETING")), _idle)
        assert APP not in deaths._apps
        _seen_dead(deaths, "r1", "r2")
        assert _count(deaths) == 0

    def test_the_gateway_app_is_ignored(self):
        deaths = _watched(_deployment("g"))
        _seen_dead(deaths, "r1", "r2", "r3", app="g")
        assert deaths._apps == {}

    def test_a_pipeline_counts_and_is_stopped_as_a_pipeline(self):
        deaths = _watched(_deployment(PIPELINE))
        stops = _seen_dead(deaths, "r1", "r2", "r3", app=PIPELINE)
        assert [(stop.name, stop.kind) for stop in stops] == [("voice", "pipeline")]


class TestReportedDeaths:
    def test_a_reported_death_seen_dead_counts_once(self):
        deaths = _watched(_deployment())
        assert deaths.record_reported_death(APP, "r1", 1, "engine died") == (1, DEATHS_PER_REPLICA)
        _seen_dead(deaths, "r1")
        assert _count(deaths) == 1

    def test_a_reported_death_counts_in_flight_and_a_seen_one_does_not(self):
        deaths = _watched(_deployment())
        deaths.record_reported_death(APP, "r1", 1, "engine died")
        _seen_dead(deaths, "r2", in_flight=_busy)
        assert _count(deaths) == 1


class TestStops:
    @pytest.mark.parametrize("ceiling", [1, 4])
    def test_an_app_is_stopped_at_three_deaths_per_replica(self, ceiling):
        deaths = _watched(_deployment(ceiling=ceiling))
        limit = DEATHS_PER_REPLICA * ceiling
        replicas = [f"r{i}" for i in range(limit)]
        assert _seen_dead(deaths, *replicas[:-1], ceiling=ceiling) == []
        stops = _seen_dead(deaths, *replicas, ceiling=ceiling)
        assert stops == [Stop(APP, "g", "qwen", "model", limit, limit, _GENERIC)]

    def test_an_app_in_flight_is_stopped_at_the_first_read_after_it(self):
        deaths = _watched(_deployment())
        for replica in ("r1", "r2", "r3"):
            deaths.record_reported_death(APP, replica, 1, "engine died")
        assert deaths.observe(_snapshot(_deployment()), _busy) == []
        assert [stop.app for stop in deaths.observe(_snapshot(_deployment()), _idle)] == [APP]

    def test_a_deploy_failed_app_is_not_stopped(self):
        deaths = _watched(_deployment())
        for replica in ("r1", "r2", "r3"):
            deaths.record_reported_death(APP, replica, 1, "engine died")
        assert deaths.observe(_snapshot(_deployment(status="DEPLOY_FAILED")), _idle) == []

    def test_apps_are_counted_separately(self):
        deaths = _watched(_deployment(), _deployment(OTHER))
        for _ in range(2):
            deaths.observe(_snapshot(_deployment(dead=["r1", "r2"]), _deployment(OTHER, dead=["o1"])), _idle)
        assert (_count(deaths), _count(deaths, OTHER)) == (2, 1)


class TestResets:
    def test_a_healthy_deployment_resets(self):
        deaths = _watched(_deployment())
        _seen_dead(deaths, "r1", "r2")
        deaths.observe(_snapshot(_deployment(live=[("r3", "RUNNING")], health="HEALTHY")), _idle)
        assert _count(deaths) == 0

    @pytest.mark.parametrize("health", ["UPDATING", "UPSCALING", "UNHEALTHY"])
    def test_a_deployment_serve_does_not_call_healthy_keeps_the_count(self, health):
        deaths = _watched(_deployment())
        _seen_dead(deaths, "r1")
        deaths.observe(_snapshot(_deployment(live=[("r2", "RUNNING")], health=health)), _idle)
        assert _count(deaths) == 1

    def test_forget_resets(self):
        deaths = _watched(_deployment())
        _seen_dead(deaths, "r1")
        deaths.forget([APP])
        assert _count(deaths) == 0


class TestPruning:
    def test_unlisted_replicas_and_apps_are_dropped(self):
        deaths = _watched(_deployment(), _deployment(OTHER))
        deaths.note_initialised("r1")
        deaths.observe(_snapshot(_deployment(live=[("r1", "RUNNING")], dead=["r0"]), _deployment(OTHER)), _idle)
        deaths.observe(_snapshot(_deployment()), _idle)
        assert (deaths._reported, deaths._judged) == ({}, set())
        assert set(deaths._apps) == {APP}

    def test_initialised_reflects_the_report_until_the_replica_is_unlisted(self):
        deaths = _watched(_deployment(live=[("r1", "STARTING")]))
        assert not deaths.initialised("r1")
        deaths.note_initialised("r1")
        assert deaths.initialised("r1")
        deaths.observe(_snapshot(_deployment()), _idle)
        assert not deaths.initialised("r1")


class TestCrashLooping:
    """The worker's contract, as the backend-death counter had it."""

    def test_deaths_below_the_limit_are_not_crash_looping(self):
        deaths = ReplicaDeaths()
        for replica in range(DEATHS_PER_REPLICA - 1):
            deaths.record_reported_death(APP, f"r{replica}", 1, "engine died")
        assert deaths.crash_looping([APP]) == {}

    def test_the_limiting_death_is_crash_looping_with_its_reason(self):
        deaths = ReplicaDeaths()
        for replica in range(DEATHS_PER_REPLICA):
            deaths.record_reported_death(APP, f"r{replica}", 1, "engine died")
        assert deaths.crash_looping([APP, OTHER]) == {APP: "engine died"}

    def test_the_limit_scales_with_the_replica_ceiling(self):
        deaths = ReplicaDeaths()
        for replica in range(DEATHS_PER_REPLICA * 4 - 1):
            deaths.record_reported_death(APP, f"r{replica}", 4, "engine died")
        assert deaths.crash_looping([APP]) == {}
        deaths.record_reported_death(APP, "last", 4, "engine died")
        assert APP in deaths.crash_looping([APP])

    def test_forgetting_ends_it(self):
        deaths = ReplicaDeaths()
        for replica in range(DEATHS_PER_REPLICA):
            deaths.record_reported_death(APP, f"r{replica}", 1, "engine died")
        deaths.forget([APP])
        assert deaths.crash_looping([APP]) == {}
