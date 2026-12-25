"""The replica-death policy (`ReplicaDeaths`), driven by hand-built Serve snapshots and the replicas' reports."""

import pytest

from modelship.deploy.replica_deaths import DEATHS_PER_REPLICA, ReplicaDeaths, Stop
from modelship.deploy.replica_listing import ListedDeployment, ListedReplica, ServeSnapshot
from modelship.utils.config_schema import FINGERPRINT_LEN

APP = f"g.qwen-{'a' * FINGERPRINT_LEN}"
OTHER = f"g.kokoro-{'b' * FINGERPRINT_LEN}"
PIPELINE = f"g.voice-p{'c' * FINGERPRINT_LEN}"
_DIED = "ActorDiedError()"
_GENERIC = "exited without reporting an error (crashed, killed, e.g. out of memory, or lost with its node)"


def _deployment(
    app: str = APP,
    failed: int = 0,
    live=(),
    ceiling: int = 1,
    status: str = "DEPLOYING",
    health: str = "UPDATING",
    failure: str | None = _DIED,
) -> ListedDeployment:
    """*failed* is Serve's count of failed starts, *live* holds replica ids."""
    replicas = [ListedReplica(replica, "RUNNING") for replica in live]
    return ListedDeployment(
        app, "ModelDeployment", status, health, ceiling, replicas, failed, failure if failed else None
    )


def _idle(app: str) -> bool:
    return False


def _busy(app: str) -> bool:
    return True


def _read(deaths: ReplicaDeaths, *deployments: ListedDeployment, in_flight=_idle) -> list[Stop]:
    return deaths.observe(ServeSnapshot(list(deployments)), in_flight)


def _watched(*deployments: ListedDeployment) -> ReplicaDeaths:
    """A policy past its first read, of *deployments*."""
    deaths = ReplicaDeaths()
    _read(deaths, *(deployments or [_deployment()]))
    return deaths


def _count(deaths: ReplicaDeaths, app: str = APP) -> int:
    state = deaths._apps.get(app)
    return state.count if state is not None else 0


class TestFailedStarts:
    def test_serves_count_is_the_apps(self):
        deaths = _watched()
        _read(deaths, _deployment(failed=1))
        assert _count(deaths) == 1
        _read(deaths, _deployment(failed=2))
        assert _count(deaths) == 2

    def test_a_count_that_stands_still_is_not_counted_again(self):
        deaths = _watched()
        for _ in range(4):
            _read(deaths, _deployment(failed=1))
        assert _count(deaths) == 1

    def test_many_failed_starts_between_two_reads_all_count(self):
        deaths = _watched()
        (stop,) = _read(deaths, _deployment(failed=40))
        assert (stop.app, stop.count) == (APP, 40)

    def test_the_ones_before_the_first_read_do_not_count(self):
        deaths = _watched(_deployment(failed=5))
        assert _count(deaths) == 0
        _read(deaths, _deployment(failed=6))
        assert _count(deaths) == 1

    @pytest.mark.parametrize(
        ("message", "reason"),
        [
            (_DIED, _GENERIC),
            (None, _GENERIC),
            (
                "Exception when allocating r1:\nTraceback (most recent call last):\n  ...\n"
                "ray.exceptions.ActorDiedError: The actor died.\nThe actor never ran.",
                _GENERIC,
            ),
            (
                "Traceback (most recent call last):\n  ...\nRuntimeError: engine init failed\n",
                "RuntimeError: engine init failed",
            ),
        ],
    )
    def test_the_reason_is_the_last_line_of_serves_error(self, message, reason):
        deaths = _watched()
        _read(deaths, _deployment(failed=1, failure=message))
        assert deaths._apps[APP].reason == reason


class TestRefusals:
    def test_a_sizing_refusal_does_not_count(self):
        deaths = _watched()
        for failed in range(1, 6):
            deaths.note_refusal(APP)
            assert _read(deaths, _deployment(failed=failed)) == []
        assert _count(deaths) == 0

    def test_a_crash_among_refusals_counts(self):
        deaths = _watched()
        deaths.note_refusal(APP)
        _read(deaths, _deployment(failed=2))
        assert _count(deaths) == 1

    def test_a_refusal_serve_has_not_counted_yet_excuses_its_own_failed_start(self):
        deaths = _watched()
        deaths.note_refusal(APP)
        _read(deaths, _deployment(failed=0))
        assert _count(deaths) == 0
        _read(deaths, _deployment(failed=1))
        assert _count(deaths) == 0

    def test_refusals_after_serve_restarted_its_count_unseen_do_not_count(self):
        deaths = _watched()
        for _ in range(5):
            deaths.note_refusal(APP)
        _read(deaths, _deployment(failed=5))
        for _ in range(3):
            deaths.note_refusal(APP)
        assert _read(deaths, _deployment(failed=3)) == []
        assert _count(deaths) == 0
        _read(deaths, _deployment(failed=4))
        assert _count(deaths) == 1


class TestExclusions:
    def test_a_failed_start_while_a_request_owns_the_app_is_not_counted_later(self):
        deaths = _watched()
        assert _read(deaths, _deployment(failed=4), in_flight=_busy) == []
        _read(deaths, _deployment(failed=4))
        assert _count(deaths) == 0
        _read(deaths, _deployment(failed=5))
        assert _count(deaths) == 1

    def test_a_deleting_app_drops_its_state(self):
        deaths = _watched()
        _read(deaths, _deployment(failed=1))
        _read(deaths, _deployment(failed=2, status="DELETING"))
        assert APP not in deaths._apps

    def test_the_gateway_app_is_ignored(self):
        deaths = _watched(_deployment("g"))
        assert _read(deaths, _deployment("g", failed=3)) == []
        assert deaths._apps == {}

    def test_a_pipeline_counts_and_is_stopped_as_a_pipeline(self):
        deaths = _watched(_deployment(PIPELINE))
        stops = _read(deaths, _deployment(PIPELINE, failed=3))
        assert [(stop.name, stop.kind) for stop in stops] == [("voice", "pipeline")]


class TestBackendDeaths:
    def test_one_while_loading_is_the_failed_start_serve_counts(self):
        deaths = _watched()
        assert deaths.record_backend_death(APP, "r1", 1, "engine died") == (1, DEATHS_PER_REPLICA)
        _read(deaths, _deployment(failed=1))
        assert _count(deaths) == 1

    def test_one_after_the_load_adds_to_the_failed_starts(self):
        deaths = _watched()
        deaths.note_initialised("r1")
        deaths.record_backend_death(APP, "r1", 1, "engine died")
        _read(deaths, _deployment(failed=1))
        assert _count(deaths) == 2

    def test_a_replica_reports_one_death(self):
        deaths = _watched()
        for _ in range(2):
            assert deaths.record_backend_death(APP, "r1", 1, "engine died") == (1, DEATHS_PER_REPLICA)


def _backend_deaths_at_the_limit(deaths: ReplicaDeaths) -> None:
    for replica in ("r1", "r2", "r3"):
        deaths.note_initialised(replica)
        deaths.record_backend_death(APP, replica, 1, "engine died")


class TestStops:
    @pytest.mark.parametrize("ceiling", [1, 4])
    def test_an_app_is_stopped_at_three_deaths_per_replica(self, ceiling):
        deaths = _watched(_deployment(ceiling=ceiling))
        limit = DEATHS_PER_REPLICA * ceiling
        assert _read(deaths, _deployment(failed=limit - 1, ceiling=ceiling)) == []
        stops = _read(deaths, _deployment(failed=limit, ceiling=ceiling))
        assert stops == [Stop(APP, "g", "qwen", "model", limit, limit, _GENERIC)]

    def test_an_app_in_flight_is_stopped_at_the_first_read_after_it(self):
        deaths = _watched()
        _backend_deaths_at_the_limit(deaths)
        assert _read(deaths, _deployment(), in_flight=_busy) == []
        (stop,) = _read(deaths, _deployment())
        assert (stop.app, stop.reason) == (APP, "engine died")

    def test_a_deploy_failed_app_is_not_stopped(self):
        deaths = _watched()
        assert _read(deaths, _deployment(failed=3, status="DEPLOY_FAILED")) == []

    def test_apps_are_counted_separately(self):
        deaths = _watched(_deployment(), _deployment(OTHER))
        _read(deaths, _deployment(failed=2), _deployment(OTHER, failed=1))
        assert (_count(deaths), _count(deaths, OTHER)) == (2, 1)


class TestResets:
    def test_a_healthy_deployment_resets(self):
        deaths = _watched()
        deaths.note_initialised("r1")
        deaths.record_backend_death(APP, "r1", 1, "engine died")
        _read(deaths, _deployment(failed=1))
        _read(deaths, _deployment(live=["r3"], health="HEALTHY"))
        assert _count(deaths) == 0

    @pytest.mark.parametrize("health", ["UPDATING", "UPSCALING", "UNHEALTHY"])
    def test_a_deployment_serve_does_not_call_healthy_keeps_the_count(self, health):
        deaths = _watched()
        _read(deaths, _deployment(failed=1))
        _read(deaths, _deployment(failed=1, live=["r2"], health=health))
        assert _count(deaths) == 1

    def test_a_count_serve_restarted_between_reads_counts_from_zero(self):
        deaths = _watched(_deployment(failed=5))
        _read(deaths, _deployment(failed=2))
        assert _count(deaths) == 2

    def test_forgetting_leaves_out_the_failed_starts_so_far(self):
        deaths = _watched()
        _read(deaths, _deployment(failed=2))
        deaths.forget([APP])
        _read(deaths, _deployment(failed=2))
        assert _count(deaths) == 0
        _read(deaths, _deployment(failed=3))
        assert _count(deaths) == 1


class TestPruning:
    def test_unlisted_replicas_and_apps_are_dropped(self):
        deaths = _watched(_deployment(), _deployment(OTHER))
        deaths.note_initialised("r1")
        _read(deaths, _deployment(live=["r1"]), _deployment(OTHER))
        assert deaths._loaded == {"r1"}
        _read(deaths, _deployment())
        assert deaths._loaded == set()
        assert set(deaths._apps) == {APP}


class TestCrashLooping:
    """The worker's contract, as the backend-death counter had it."""

    def test_deaths_below_the_limit_are_not_crash_looping(self):
        deaths = ReplicaDeaths()
        for replica in range(DEATHS_PER_REPLICA - 1):
            deaths.record_backend_death(APP, f"r{replica}", 1, "engine died")
        assert deaths.crash_looping([APP]) == {}

    def test_the_limiting_death_is_crash_looping_with_its_reason(self):
        deaths = ReplicaDeaths()
        for replica in range(DEATHS_PER_REPLICA):
            deaths.record_backend_death(APP, f"r{replica}", 1, "engine died")
        assert deaths.crash_looping([APP, OTHER]) == {APP: "engine died"}

    def test_the_limit_scales_with_the_replica_ceiling(self):
        deaths = ReplicaDeaths()
        for replica in range(DEATHS_PER_REPLICA * 4 - 1):
            deaths.record_backend_death(APP, f"r{replica}", 4, "engine died")
        assert deaths.crash_looping([APP]) == {}
        deaths.record_backend_death(APP, "last", 4, "engine died")
        assert APP in deaths.crash_looping([APP])

    def test_forgetting_ends_it(self):
        deaths = ReplicaDeaths()
        for replica in range(DEATHS_PER_REPLICA):
            deaths.record_backend_death(APP, f"r{replica}", 1, "engine died")
        deaths.forget([APP])
        assert deaths.crash_looping([APP]) == {}
