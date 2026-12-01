"""The replica-death policy (`ReplicaDeaths`), driven by hand-built Serve snapshots."""

import pytest

from modelship.deploy.replica_deaths import DEATHS_PER_REPLICA, ReplicaDeaths, Stop
from modelship.deploy.replica_listing import ListedDeployment, ListedReplica, ServeSnapshot
from modelship.utils.config_schema import FINGERPRINT_LEN

APP = f"g.qwen-{'a' * FINGERPRINT_LEN}"
OTHER = f"g.kokoro-{'b' * FINGERPRINT_LEN}"
PIPELINE = f"g.voice-p{'c' * FINGERPRINT_LEN}"
_GENERIC = "exited without reporting an error (killed, e.g. out of memory, or crashed)"


def _deployment(
    app: str = APP, live=(), dead=(), target: int = 1, ceiling: int = 1, status: str = "DEPLOYING"
) -> ListedDeployment:
    """*live* holds (replica, state) pairs, *dead* replica ids or (replica, node) pairs."""
    return ListedDeployment(
        app,
        "ModelDeployment",
        status,
        target,
        ceiling,
        [ListedReplica(replica, state, "n1") for replica, state in live],
        [_dead(entry) for entry in dead],
    )


def _dead(entry: str | tuple[str, str]) -> ListedReplica:
    replica, node = entry if isinstance(entry, tuple) else (entry, "n1")
    return ListedReplica(replica, "STOPPED", node)


def _snapshot(*deployments: ListedDeployment, alive=("n1",), draining=(), nodes_error=None) -> ServeSnapshot:
    return ServeSnapshot(list(deployments), frozenset(alive), frozenset(draining), nodes_error)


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


def _die(deaths: ReplicaDeaths, *replicas: str, app: str = APP, ceiling: int = 1, in_flight=_idle, **kwargs):
    """Each of *replicas* seen loading, then seen dead; returns the stops of the last read."""
    stops = []
    for replica in replicas:
        deaths.observe(_snapshot(_deployment(app, live=[(replica, "STARTING")], ceiling=ceiling)), in_flight)
        stops = deaths.observe(_snapshot(_deployment(app, dead=[replica], ceiling=ceiling), **kwargs), in_flight)
    return stops


class TestWhatCounts:
    def test_a_replica_dead_while_starting_counts(self):
        deaths = _watched(_deployment())
        _die(deaths, "r1")
        assert _count(deaths) == 1

    def test_a_replica_born_and_dead_between_reads_counts(self):
        deaths = _watched(_deployment())
        deaths.observe(_snapshot(_deployment(dead=["r1"])), _idle)
        assert _count(deaths) == 1

    @pytest.mark.parametrize("state", ["RUNNING", "UPDATING", "PENDING_MIGRATION"])
    def test_a_replica_that_started_does_not_count_even_after_stopping(self, state):
        deaths = _watched(_deployment())
        deaths.observe(_snapshot(_deployment(live=[("r1", "STARTING")])), _idle)
        deaths.observe(_snapshot(_deployment(live=[("r1", state)])), _idle)
        deaths.observe(_snapshot(_deployment(live=[("r1", "STOPPING")])), _idle)
        deaths.observe(_snapshot(_deployment(dead=["r1"])), _idle)
        assert _count(deaths) == 0

    def test_a_recovered_replica_does_not_count(self):
        deaths = _watched(_deployment())
        deaths.observe(_snapshot(_deployment(live=[("r1", "STARTING")])), _idle)
        deaths.observe(_snapshot(_deployment(live=[("r1", "RECOVERING")])), _idle)
        deaths.observe(_snapshot(_deployment(dead=["r1"])), _idle)
        assert _count(deaths) == 0

    def test_the_baseline_read_counts_nothing(self):
        deaths = ReplicaDeaths()
        deaths.observe(_snapshot(_deployment(dead=["r1", "r2", "r3"])), _idle)
        deaths.observe(_snapshot(_deployment(dead=["r1", "r2", "r3"])), _idle)
        assert _count(deaths) == 0

    def test_a_replica_stopping_at_the_baseline_does_not_count(self):
        deaths = ReplicaDeaths()
        deaths.observe(_snapshot(_deployment(live=[("r1", "STOPPING")])), _idle)
        deaths.observe(_snapshot(_deployment(dead=["r1"])), _idle)
        assert _count(deaths) == 0

    def test_a_dead_replica_is_judged_once(self):
        deaths = _watched(_deployment())
        for _ in range(3):
            deaths.observe(_snapshot(_deployment(dead=["r1"])), _idle)
        assert _count(deaths) == 1


class TestExclusions:
    def test_a_target_drop_excuses_the_loading_and_the_dead_replicas_at_that_read(self):
        deaths = _watched(_deployment(target=3, ceiling=3))
        deaths.observe(_snapshot(_deployment(live=[("r1", "STARTING"), ("r2", "STARTING")], target=3)), _idle)
        deaths.observe(
            _snapshot(_deployment(live=[("r1", "STOPPING"), ("r4", "STOPPING")], dead=["r2", "r3"], target=1)), _idle
        )
        deaths.observe(_snapshot(_deployment(dead=["r1", "r2", "r3", "r4"], target=1)), _idle)
        assert _count(deaths) == 0

    def test_a_death_after_the_target_drop_counts(self):
        deaths = _watched(_deployment(target=2))
        deaths.observe(_snapshot(_deployment(target=1)), _idle)
        deaths.observe(_snapshot(_deployment(dead=["r1"], target=1)), _idle)
        assert _count(deaths) == 1

    def test_a_replica_lost_with_its_node_does_not_count(self):
        deaths = _watched(_deployment())
        deaths.observe(_snapshot(_deployment(dead=[("r1", "gone")])), _idle)
        assert _count(deaths) == 0

    def test_a_replica_stopped_on_a_draining_node_does_not_count(self):
        deaths = _watched(_deployment())
        deaths.observe(_snapshot(_deployment(dead=["r1"]), draining=["n1"]), _idle)
        assert _count(deaths) == 0

    def test_unknown_nodes_leave_the_dead_for_the_next_read(self):
        deaths = _watched(_deployment())
        deaths.observe(_snapshot(_deployment(dead=["r1"]), nodes_error="gcs down"), _idle)
        assert _count(deaths) == 0
        deaths.observe(_snapshot(_deployment(dead=["r1"])), _idle)
        assert _count(deaths) == 1

    def test_a_sizing_refusal_does_not_count_but_a_later_death_does(self):
        deaths = _watched(_deployment())
        deaths.note_load_failure(APP, "r1", "could not be sized", refused=True)
        deaths.observe(_snapshot(_deployment(dead=["r1"])), _idle)
        assert _count(deaths) == 0
        deaths.observe(_snapshot(_deployment(dead=["r1", "r2"])), _idle)
        assert _count(deaths) == 1

    def test_a_deleting_app_drops_its_state(self):
        deaths = _watched(_deployment())
        _die(deaths, "r1")
        deaths.observe(_snapshot(_deployment(dead=["r1", "r2"], status="DELETING")), _idle)
        assert APP not in deaths._apps
        deaths.observe(_snapshot(_deployment(dead=["r1", "r2"])), _idle)
        assert _count(deaths) == 0

    def test_the_gateway_app_is_ignored(self):
        deaths = _watched(_deployment("g"))
        deaths.observe(_snapshot(_deployment("g", dead=["r1", "r2", "r3"])), _idle)
        assert deaths._apps == {}

    def test_a_pipeline_counts_and_is_stopped_as_a_pipeline(self):
        deaths = _watched(_deployment(PIPELINE))
        stops = _die(deaths, "r1", "r2", "r3", app=PIPELINE)
        assert [(stop.name, stop.kind) for stop in stops] == [("voice", "pipeline")]


class TestReportedDeaths:
    def test_a_reported_death_seen_dead_counts_once(self):
        deaths = _watched(_deployment())
        deaths.observe(_snapshot(_deployment(live=[("r1", "STARTING")])), _idle)
        assert deaths.record_reported_death(APP, "r1", 1, "engine died") == (1, DEATHS_PER_REPLICA)
        deaths.observe(_snapshot(_deployment(dead=["r1"])), _idle)
        assert _count(deaths) == 1

    def test_a_reported_death_counts_in_flight_and_a_seen_one_does_not(self):
        deaths = _watched(_deployment())
        deaths.record_reported_death(APP, "r1", 1, "engine died")
        _die(deaths, "r2", in_flight=_busy)
        assert _count(deaths) == 1


class TestStops:
    @pytest.mark.parametrize("ceiling", [1, 4])
    def test_an_app_is_stopped_at_three_deaths_per_replica(self, ceiling):
        deaths = _watched(_deployment(ceiling=ceiling))
        limit = DEATHS_PER_REPLICA * ceiling
        replicas = [f"r{i}" for i in range(limit)]
        assert _die(deaths, *replicas[:-1], ceiling=ceiling) == []
        assert _die(deaths, replicas[-1], ceiling=ceiling) == [Stop(APP, "g", "qwen", "model", limit, limit, _GENERIC)]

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
        deaths.observe(_snapshot(_deployment(dead=["r1", "r2"]), _deployment(OTHER, dead=["o1"])), _idle)
        assert (_count(deaths), _count(deaths, OTHER)) == (2, 1)


class TestResets:
    def test_all_target_replicas_running_resets(self):
        deaths = _watched(_deployment())
        _die(deaths, "r1", "r2")
        deaths.observe(_snapshot(_deployment(live=[("r3", "RUNNING")])), _idle)
        assert _count(deaths) == 0

    def test_a_replica_still_starting_keeps_the_count(self):
        deaths = _watched(_deployment())
        _die(deaths, "r1")
        deaths.observe(_snapshot(_deployment(live=[("r2", "RUNNING"), ("r3", "STARTING")], target=1)), _idle)
        assert _count(deaths) == 1

    def test_a_target_of_zero_resets(self):
        deaths = _watched(_deployment())
        _die(deaths, "r1")
        deaths.observe(_snapshot(_deployment(target=0)), _idle)
        assert _count(deaths) == 0

    def test_forget_resets(self):
        deaths = _watched(_deployment())
        _die(deaths, "r1")
        deaths.forget([APP])
        assert _count(deaths) == 0


class TestReasons:
    def test_a_reported_load_failure_gives_the_next_death_its_first_line_once(self):
        deaths = _watched(_deployment())
        deaths.note_load_failure(APP, "r1", "engine init failed\nTraceback ...", refused=False)
        deaths.observe(_snapshot(_deployment(dead=["r1"])), _idle)
        assert deaths._apps[APP].reason == "engine init failed"
        deaths.observe(_snapshot(_deployment(dead=["r1", "r2"])), _idle)
        assert deaths._apps[APP].reason == _GENERIC


class TestPruning:
    def test_unlisted_replicas_and_apps_are_dropped(self):
        deaths = _watched(_deployment(), _deployment(OTHER))
        deaths.observe(_snapshot(_deployment(live=[("r1", "STARTING")], dead=["r0"]), _deployment(OTHER)), _idle)
        deaths.observe(_snapshot(_deployment()), _idle)
        assert (deaths._lifecycles, deaths._judged) == ({}, set())
        assert set(deaths._apps) == {APP}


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
