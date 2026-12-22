import pytest
from ray.serve.schema import ApplicationStatus

from modelship.deploy.diff import Rescale, build_diff
from modelship.deploy.ledger import DeployRequest, Served
from modelship.deploy.strategy import ServeApp, serve_scaling
from modelship.infer.infer_config import ModelshipModelConfig
from modelship.utils.config_schema import AppKind, McpAppConfig, PipelineConfig, parse_pipeline, responses_app_name


def _raw(name: str, **overrides) -> dict:
    return {"name": name, "model": f"org/{name}", "usecase": "generate", "loader": "llama_server", **overrides}


def _config(raw: dict) -> ModelshipModelConfig:
    return ModelshipModelConfig.model_validate(raw)


def _app_name(raw: dict, gateway: str = "gw") -> str:
    return _config(raw).deployment_name(gateway)


def _held(*raws: dict, status: ApplicationStatus = ApplicationStatus.RUNNING, gateway: str = "gw") -> dict:
    return {_app_name(raw, gateway): ServeApp(status, serve_scaling(_config(raw))) for raw in raws}


def _held_mcp(config: McpAppConfig | None = None, status=ApplicationStatus.RUNNING) -> dict:
    """The gateway's Responses app as Serve holds it, running *config* (the defaults when None)."""
    config = config or McpAppConfig()
    return {responses_app_name("gw"): ServeApp(status, serve_scaling(config), config)}


def _diff(models, committed=None, apps=None, mode="additive", strategy="blue_green"):
    """A diff on a gateway whose Responses app runs the defaults, unless *apps* says otherwise; `TestResponsesApp`
    covers it."""
    served = Served(committed) if committed is not None else None
    return build_diff(DeployRequest("gw", mode, strategy, models, {}), served, _held_mcp() | (apps or {}))


A, A2, B = _raw("a", num_cpus=1), _raw("a", num_cpus=2), _raw("b")
C = _raw("c", llama_server_config={"n_ctx": 4096})
C2 = {**C, "num_replicas": 2}
C_AUTO = {**C, "autoscaling_config": {"min_replicas": 1, "max_replicas": 2}}
C_CHANGED = {**C, "num_cpus": 2}


class TestActions:
    def test_a_model_the_gateway_does_not_have_is_added(self):
        diff = _diff([A])
        assert diff.actions == {"a": "add"}
        assert diff.deploys == [_config(A)]

    def test_a_fingerprint_change_replaces_the_app(self):
        diff = _diff([A2], [A], _held(A))
        assert diff.actions == {"a": "replace"}
        assert diff.deploys == [_config(A2)]
        assert diff.retired == [_app_name(A)]

    def test_a_live_app_with_the_wanted_replica_fields_is_kept(self):
        diff = _diff([C2], [C2], _held(C2))
        assert diff.actions == {"c": "keep"}
        assert (diff.deploys, diff.scale_downs, diff.scale_ups, diff.retired) == ([], [], [], [])

    @pytest.mark.parametrize("status", [None, ApplicationStatus.DEPLOY_FAILED, ApplicationStatus.DELETING])
    def test_an_app_serve_is_not_running_is_redeployed(self, status):
        apps = _held(C, status=status) if status else {}
        diff = _diff([C2], [C], apps)
        assert diff.actions == {"c": "redeploy"}
        assert diff.deploys == [_config(C2)]
        assert (diff.scale_downs, diff.scale_ups) == ([], [])

    def test_a_fingerprint_change_replaces_whatever_the_replica_count(self):
        changed = {**C_CHANGED, "num_replicas": 2}
        diff = _diff([changed], [C], _held(C))
        assert diff.actions == {"c": "replace"}
        assert (diff.scale_downs, diff.scale_ups) == ([], [])

    def test_reconcile_removes_the_models_the_request_leaves_out(self):
        diff = _diff([A2], [A, B], _held(A, B), mode="reconcile")
        assert diff.actions == {"a": "replace", "b": "remove"}
        assert diff.retired == sorted([_app_name(A), _app_name(B)])

    def test_additive_leaves_the_models_the_request_leaves_out(self):
        diff = _diff([A2], [A, B], _held(A, B))
        assert diff.actions == {"a": "replace"}
        assert diff.retired == [_app_name(A)]
        assert "keep, not in the request: b" in diff.lines()

    def test_a_bare_request_redeploys_and_rescales_towards_the_committed_version(self):
        diff = _diff(None, [A, B, C], _held(A, C2), mode="bare")
        assert diff.actions == {"a": "keep", "b": "redeploy", "c": "rescale"}
        assert diff.retired == []


class TestRescale:
    @pytest.mark.parametrize("wanted", [C2, C_AUTO])
    def test_a_raised_replica_limit_is_a_scale_up(self, wanted):
        diff = _diff([wanted], [C], _held(C))
        assert diff.actions == {"c": "rescale"}
        assert diff.scale_ups == [Rescale("c", _app_name(C), _config(wanted).scaling())]
        assert diff.scale_downs == []

    @pytest.mark.parametrize("wanted", [C, C_AUTO])
    def test_no_raised_replica_limit_is_a_scale_down(self, wanted):
        diff = _diff([wanted], [C2], _held(C2))
        assert diff.scale_downs == [Rescale("c", _app_name(C), _config(wanted).scaling())]
        assert diff.scale_ups == []

    def test_an_autoscaling_tunable_alone_is_a_rescale(self):
        tuned = {**C, "autoscaling_config": {"min_replicas": 1, "max_replicas": 2, "upscale_delay_s": 5}}
        diff = _diff([tuned], [C_AUTO], _held(C_AUTO))
        assert [rescale.app for rescale in diff.scale_downs] == [_app_name(C)]
        assert diff.lines()[0] == "2. rescale c: autoscaling_config.upscale_delay_s: 30.0 -> 5.0"

    def test_the_replica_fields_are_compared_with_serve_not_the_committed_version(self):
        diff = _diff([C], [C], _held(C2))
        assert diff.scale_downs == [Rescale("c", _app_name(C), _config(C).scaling())]
        assert diff.commits is False
        assert diff.lines() == ["2. rescale c: num_replicas: 2 -> 1 (Serve differs from the committed version)"]

    def test_a_live_app_without_a_deployment_in_serve_is_rescaled_last(self):
        apps = {_app_name(C): ServeApp(ApplicationStatus.RUNNING, None)}
        assert [rescale.app for rescale in _diff([C2], [C], apps).scale_ups] == [_app_name(C)]


class TestShrink:
    def test_a_replaced_app_gets_a_lower_replica_count_before_its_replacement(self):
        diff = _diff([C_CHANGED], [C2], _held(C2))
        assert diff.actions == {"c": "replace"}
        assert diff.scale_downs == [Rescale("c", _app_name(C2), _config(C_CHANGED).scaling())]
        assert diff.lines()[0] == "2. rescale c's replaced app: num_replicas: 2 -> 1"

    def test_stop_start_deletes_the_replaced_app_instead(self):
        assert _diff([C_CHANGED], [C2], _held(C2), strategy="stop_start").scale_downs == []

    @pytest.mark.parametrize("wanted", [{**C_CHANGED, "num_replicas": 2}, {**C_CHANGED, "num_replicas": 3}])
    def test_a_replica_count_that_does_not_drop_leaves_the_replaced_app(self, wanted):
        assert _diff([wanted], [C2], _held(C2)).scale_downs == []

    def test_a_failed_replaced_app_is_left(self):
        apps = _held(C2, status=ApplicationStatus.DEPLOY_FAILED)
        assert _diff([C_CHANGED], [C2], apps).scale_downs == []


class TestLeftovers:
    def test_the_gateways_apps_the_committed_version_does_not_name(self):
        apps = _held(A, A2) | _held(B, gateway="edge") | {"gw": ServeApp(ApplicationStatus.RUNNING, None)}
        assert _diff([A], [A], apps).leftovers == [_app_name(A2)]

    def test_every_model_app_without_a_committed_version(self):
        assert _diff(None, None, _held(A, B), mode="bare").leftovers == sorted([_app_name(A), _app_name(B)])

    def test_a_leftover_of_an_added_models_name_is_deleted_and_the_model_added(self):
        diff = _diff([A], None, _held(A))
        assert diff.leftovers == [_app_name(A)]
        assert diff.actions == {"a": "add"}


class TestCommits:
    def test_reconcile_commits_the_request(self):
        diff = _diff([B], [A], mode="reconcile")
        assert (diff.commits, diff.served.models) == (True, [B])

    def test_additive_commits_the_request_merged_into_the_committed_version(self):
        diff = _diff([A2], [A, B])
        assert (diff.commits, diff.served.models) == (True, [B, A2])

    def test_a_first_request_commits_its_models(self):
        diff = _diff([A])
        assert (diff.commits, diff.served.models) == (True, [A])

    def test_a_request_that_changes_no_app_commits_nothing(self):
        diff = _diff([A], [A, B], _held(A, B))
        assert (diff.commits, diff.served.models) == (False, [A, B])

    @pytest.mark.parametrize("wanted", [C2, C_AUTO])
    def test_a_replica_field_change_is_committed(self, wanted):
        diff = _diff([wanted], [C, B], _held(C, B))
        assert (diff.commits, diff.served.models) == (True, [wanted, B])

    def test_a_bare_request_commits_nothing(self):
        diff = _diff(None, [A], mode="bare")
        assert (diff.commits, diff.served.models) == (False, [A])


class TestLines:
    def test_the_actions_in_the_order_they_run(self):
        apps = _held(A, B, C2) | _held(_raw("stray"))
        diff = _diff([A2, C, _raw("d"), _raw("e")], [A, B, C2, _raw("e")], apps | _held(_raw("e")), mode="reconcile")
        assert diff.lines() == [
            f"1. delete leftover apps: {_app_name(_raw('stray'))}",
            "2. rescale c: num_replicas: 2 -> 1",
            "4. replace a: num_cpus: 1.0 -> 2.0",
            "4. add d",
            "7. switch the gateway and commit",
            "8. remove b",
            "keep: e",
        ]

    def test_stop_start_removes_before_the_new_apps(self):
        diff = _diff([A2], [A, B], _held(A, B), mode="reconcile", strategy="stop_start")
        assert diff.lines() == ["3. remove b", "4. replace a: num_cpus: 1.0 -> 2.0", "7. switch the gateway and commit"]

    def test_a_redeploy_says_what_serve_has(self):
        failed = _held(A, status=ApplicationStatus.DEPLOY_FAILED)
        assert _diff(None, [A, B], failed, mode="bare").lines() == [
            "4. redeploy a (DEPLOY_FAILED in Serve)",
            "4. redeploy b (missing from Serve)",
        ]

    def test_a_change_between_a_fixed_count_and_autoscaling(self):
        assert _diff([C_AUTO], [C2], _held(C2)).lines()[0] == "2. rescale c: num_replicas 2 -> autoscaling_config 1..2"


VOICE = {"name": "voice", "type": "realtime", "realtime_config": {"stt": "a"}}
VOICE3 = {**VOICE, "num_replicas": 3}
CHAT = {"name": "chat", "type": "realtime", "realtime_config": {"llm": "a"}}


def _pipeline(raw: dict) -> PipelineConfig:
    return parse_pipeline(raw)


def _pipeline_app(raw: dict, gateway: str = "gw") -> str:
    return _pipeline(raw).deployment_name(gateway)


def _held_pipeline(raw: dict, status: ApplicationStatus = ApplicationStatus.RUNNING) -> dict:
    return {_pipeline_app(raw): ServeApp(status, _pipeline(raw).scaling())}


def _pdiff(models, pipelines, committed=None, committed_pipelines=None, apps=None, mode="additive"):
    request = DeployRequest("gw", mode, "blue_green", models, {}, pipelines=pipelines)
    served = Served(committed, committed_pipelines or []) if committed is not None else None
    return build_diff(request, served, _held_mcp() | (apps or {}))


class TestPipelines:
    def test_a_new_pipeline_gets_its_app_after_the_models(self):
        diff = _pdiff([A], [VOICE])
        assert diff.pipeline_steps.actions == {"voice": "add"}
        assert diff.pipeline_steps.deploys == [_pipeline(VOICE)]
        assert diff.served.pipelines == [VOICE]
        assert diff.lines() == ["4. add a", "6. add pipeline voice", "7. switch the gateway and commit"]

    def test_a_pipeline_without_stt_has_an_app_too(self):
        diff = _pdiff([], [CHAT], [A], apps=_held(A))
        assert diff.pipeline_steps.actions == {"chat": "add"}
        assert diff.pipeline_steps.deploys == [_pipeline(CHAT)]
        assert diff.commits

    def test_a_changed_setting_replaces_the_app(self):
        changed = {**VOICE, "realtime_config": {"stt": "a", "llm": "b"}}
        diff = _pdiff([], [changed], [A], [VOICE], _held(A) | _held_pipeline(VOICE))
        assert diff.pipeline_steps.actions == {"voice": "replace"}
        assert (diff.pipeline_steps.deploys, diff.retired) == ([_pipeline(changed)], [_pipeline_app(VOICE)])
        assert diff.commits
        assert diff.served.pipelines == [changed]
        assert diff.lines()[0] == "6. replace pipeline voice: realtime_config.llm: None -> b"

    def test_an_unchanged_pipeline_is_kept_and_commits_nothing(self):
        diff = _pdiff([], [VOICE], [A], [VOICE], _held(A) | _held_pipeline(VOICE))
        assert diff.pipeline_steps.actions == {"voice": "keep"}
        assert not diff.commits

    def test_num_replicas_rescales_the_app_in_place(self):
        diff = _pdiff([], [VOICE3], [A], [VOICE], _held(A) | _held_pipeline(VOICE))
        assert diff.pipeline_steps.actions == {"voice": "rescale"}
        assert diff.pipeline_steps.rescales == [
            Rescale("voice", _pipeline_app(VOICE), {"num_replicas": 3}, AppKind.pipeline)
        ]

    def test_a_missing_app_is_redeployed(self):
        diff = _pdiff([], [VOICE], [A], [VOICE], _held(A))
        assert diff.pipeline_steps.actions == {"voice": "redeploy"}
        assert diff.pipeline_steps.deploys == [_pipeline(VOICE)]

    def test_dropping_stt_replaces_the_app(self):
        diff = _pdiff([], [CHAT | {"name": "voice"}], [A], [VOICE], _held(A) | _held_pipeline(VOICE))
        assert diff.pipeline_steps.actions == {"voice": "replace"}
        assert diff.retired == [_pipeline_app(VOICE)]

    def test_additive_keeps_the_pipelines_not_in_the_request(self):
        diff = _pdiff([], [CHAT], [A], [VOICE], _held(A) | _held_pipeline(VOICE))
        assert diff.served.pipelines == [VOICE, CHAT]
        assert "voice" not in diff.pipeline_steps.actions

    def test_reconcile_removes_the_pipelines_not_in_the_request(self):
        diff = _pdiff([A], [], [A], [VOICE], _held(A) | _held_pipeline(VOICE), mode="reconcile")
        assert diff.pipeline_steps.actions == {"voice": "remove"}
        assert diff.retired == [_pipeline_app(VOICE)]
        assert diff.served.pipelines == []

    def test_a_bare_request_redeploys_a_missing_committed_app(self):
        request = DeployRequest("gw", "bare", "blue_green", None, {})
        diff = build_diff(request, Served([A], [VOICE]), _held_mcp() | _held(A))
        assert diff.pipeline_steps.actions == {"voice": "redeploy"}
        assert not diff.commits

    def test_a_pipeline_app_the_version_does_not_name_is_a_leftover(self):
        diff = _pdiff([], [], [A], [], _held(A) | _held_pipeline(VOICE))
        assert diff.leftovers == [_pipeline_app(VOICE)]

    def test_a_pipeline_may_not_take_a_committed_model_name(self):
        with pytest.raises(ValueError, match="pipeline 'a' has the name of a model"):
            _pdiff([], [{**CHAT, "name": "a"}], [A], apps=_held(A))

    def test_a_pipeline_naming_a_model_the_gateway_lacks_still_deploys(self):
        diff = _pdiff([], [{**VOICE, "realtime_config": {"stt": "missing"}}], [A], apps=_held(A))
        assert diff.pipeline_steps.actions == {"voice": "add"}


class TestTouchedApps:
    def test_deploys_replaced_and_retired_apps_and_leftovers(self):
        diff = _diff([A2, B], [A], _held(A) | _held(C))
        assert diff.touched_apps() == {_app_name(A2), _app_name(A), _app_name(B), _app_name(C)}

    def test_rescales_and_not_kept_apps(self):
        diff = _diff([C2, B], [C, B], _held(C, B))
        assert diff.actions == {"c": "rescale", "b": "keep"}
        assert diff.touched_apps() == {_app_name(C)}

    def test_pipeline_deploys_and_rescales(self):
        diff = _pdiff([], [VOICE3, CHAT], [A], [VOICE], _held(A) | _held_pipeline(VOICE))
        assert diff.touched_apps() == {_pipeline_app(VOICE), _pipeline_app(CHAT)}


RESPONSES_APP = responses_app_name("gw")
RACK = {"node_selector": {"rack": "r1"}}


def _mdiff(models, mcp=None, committed=None, committed_mcp=None, apps=None, mode="additive", strategy="blue_green"):
    """A diff with *apps* as Serve holds them, the Responses app only if they name it."""
    request = DeployRequest("gw", mode, strategy, models, {}, mcp=mcp)
    served = Served(committed, [], committed_mcp or {}) if committed is not None else None
    return build_diff(request, served, apps or {})


class TestResponsesApp:
    def test_a_gateways_first_request_adds_it_after_the_models(self):
        diff = _mdiff([A])
        assert diff.responses_steps.actions == {"responses": "add"}
        assert diff.responses_steps.deploys == [McpAppConfig()]
        assert diff.lines() == ["4. add a", "6. add responses app", "7. switch the gateway and commit"]

    def test_a_request_with_no_models_adds_it_too(self):
        diff = _mdiff([])
        assert diff.responses_steps.actions == {"responses": "add"}
        assert diff.commits

    def test_serve_missing_it_adds_it_back_even_on_a_bare_request(self):
        diff = _mdiff(None, committed=[A], apps=_held(A), mode="bare")
        assert diff.responses_steps.actions == {"responses": "add"}
        assert not diff.commits

    def test_a_failed_app_is_redeployed(self):
        diff = _mdiff([A], committed=[A], apps=_held(A) | _held_mcp(status=ApplicationStatus.DEPLOY_FAILED))
        assert diff.responses_steps.actions == {"responses": "redeploy"}
        assert diff.responses_steps.deploys == [McpAppConfig()]

    @pytest.mark.parametrize(
        ("block", "change"),
        [
            (RACK, "node_selector.rack: None -> r1"),
            ({"max_ongoing_requests": 50}, "max_ongoing_requests: 1024 -> 50"),
            ({"allowed_hosts": ["ha.lan"]}, "allowed_hosts: [] -> ['ha.lan']"),
            (
                {"num_replicas": 2},
                "autoscaling_config.max_replicas: 4 -> None, autoscaling_config.min_replicas: 1 -> None, "
                "autoscaling_config.target_ongoing_requests: 64.0 -> None, num_replicas: None -> 2",
            ),
        ],
    )
    def test_any_change_updates_it_in_place(self, block, change):
        diff = _mdiff([], block, [A], apps=_held(A) | _held_mcp())
        assert diff.responses_steps.actions == {"responses": "update"}
        assert (diff.responses_steps.deploys, diff.responses_steps.updates) == (
            [],
            [McpAppConfig.model_validate(block)],
        )
        assert diff.retired == []
        assert diff.commits
        assert diff.served.mcp == block
        assert f"6. update responses app: {change}" in diff.lines()

    def test_serves_replica_fields_drifting_from_the_block_update_it(self):
        apps = _held(A) | {RESPONSES_APP: ServeApp(ApplicationStatus.RUNNING, {"num_replicas": 2}, McpAppConfig())}
        diff = _mdiff([A], committed=[A], apps=apps)
        assert diff.responses_steps.updates == [McpAppConfig()]
        assert "6. update responses app: num_replicas 2 -> autoscaling_config 1..4" in diff.lines()

    def test_an_unchanged_app_is_kept_and_commits_nothing(self):
        diff = _mdiff([A], committed=[A], apps=_held(A) | _held_mcp())
        assert diff.responses_steps.actions == {"responses": "keep"}
        assert not diff.commits
        assert RESPONSES_APP not in diff.touched_apps()

    def test_a_block_spelling_out_the_defaults_changes_nothing(self):
        block = {
            "autoscaling_config": {"min_replicas": 1, "max_replicas": 4, "target_ongoing_requests": 64},
            "max_ongoing_requests": 1024,
        }
        diff = _mdiff([A], block, [A], apps=_held(A) | _held_mcp())
        assert diff.responses_steps.actions == {"responses": "keep"}
        assert not diff.commits

    def test_an_additive_request_without_a_block_keeps_the_committed_one(self):
        diff = _mdiff([B], committed=[A], committed_mcp=RACK, apps=_held(A) | _held_mcp(McpAppConfig(**RACK)))
        assert diff.responses_steps.actions == {"responses": "keep"}
        assert diff.served.mcp == RACK

    def test_a_reconcile_without_a_block_goes_back_to_the_defaults(self):
        apps = _held(A) | _held_mcp(McpAppConfig(**RACK))
        diff = _mdiff([A], committed=[A], committed_mcp=RACK, apps=apps, mode="reconcile")
        assert diff.responses_steps.updates == [McpAppConfig()]
        assert diff.served.mcp == {}

    def test_it_is_never_removed_or_a_leftover(self):
        diff = _mdiff([], committed=[A], apps=_held(A) | _held_mcp(), mode="reconcile")
        assert diff.responses_steps.actions == {"responses": "keep"}
        assert RESPONSES_APP not in (*diff.retired, *diff.leftovers)

    def test_a_config_serve_cannot_tell_is_updated(self):
        apps = _held(A) | {RESPONSES_APP: ServeApp(ApplicationStatus.RUNNING, serve_scaling(McpAppConfig()))}
        diff = _mdiff([A], committed=[A], apps=apps)
        assert diff.responses_steps.updates == [McpAppConfig()]
        assert "6. update responses app: block unknown" in diff.lines()


class TestMcpRollback:
    def _rollback(self, committed_mcp: dict, live: McpAppConfig):
        request = DeployRequest("gw", "bare", "blue_green", None, {})
        return build_diff(request, Served([A], [], committed_mcp), _held(A) | _held_mcp(live))

    def test_it_puts_the_committed_block_back(self):
        diff = self._rollback({}, McpAppConfig(**RACK))
        assert diff.responses_steps.updates == [McpAppConfig()]
        assert diff.touched_apps() == {RESPONSES_APP}

    def test_it_puts_the_committed_replica_fields_back(self):
        diff = self._rollback({}, McpAppConfig(num_replicas=3))
        assert diff.responses_steps.updates == [McpAppConfig()]
        assert diff.rescales() == []


HOME = {"name": "home", "url": "http://ha.lan/mcp", "authorization": {"secret": "ha_token"}}
SERVERS = {"servers": [HOME]}
A_HOME = {**A, "mcp_servers": ["home"]}


class _Secrets:
    """A secrets file holding *names*."""

    def __init__(self, *names: str, location: str = "/opt/mship/secrets.yaml"):
        self._names, self._location = set(names), location

    def names(self) -> set[str]:
        return self._names

    def location(self) -> str:
        return self._location


def _sdiff(models, mcp=None, committed=None, committed_mcp=None, secrets=None, apps=None, mode="additive"):
    request = DeployRequest("gw", mode, "blue_green", models, {}, mcp=mcp)
    served = Served(committed, [], committed_mcp or {}) if committed is not None else None
    return build_diff(request, served, apps if apps is not None else _held_mcp(), secrets)  # type: ignore[arg-type]


class TestConfiguredServers:
    def test_a_model_selecting_an_unconfigured_server_is_refused_before_anything_changes(self):
        diff = _sdiff([A_HOME])
        assert diff.refusal == "model 'a' selects mcp server 'home', which mcp.servers doesn't configure"
        assert (diff.steps, diff.deploys, diff.commits) == ([], [], False)

    def test_a_server_the_committed_block_configures_may_be_selected(self):
        diff = _sdiff([A_HOME], committed=[], committed_mcp=SERVERS, secrets=_Secrets("ha_token"))
        assert diff.refusal is None
        assert diff.responses_steps.updates == [McpAppConfig(**SERVERS, selections={"a": ["home"]})]

    def test_an_unknown_secret_is_refused_naming_it_and_the_file(self):
        diff = _sdiff([A_HOME], SERVERS, secrets=_Secrets(location="/opt/mship/secrets.yaml, not found"))
        assert diff.refusal == "unknown secret 'ha_token' (secrets file: /opt/mship/secrets.yaml, not found)"

    def test_no_secrets_file_refuses_every_secret(self):
        diff = _sdiff([A_HOME], SERVERS)
        assert diff.refusal == "unknown secret 'ha_token' (secrets file: no secrets file)"

    def test_a_rollback_is_never_refused(self):
        request = DeployRequest("gw", "bare", "blue_green", None, {})
        diff = build_diff(request, Served([A_HOME], [], SERVERS), _held(A) | _held_mcp())
        assert diff.refusal is None

    def test_a_selection_change_updates_the_responses_app_and_commits_without_touching_the_model(self):
        committed_app = McpAppConfig(**SERVERS)
        apps = _held(A) | _held_mcp(committed_app)
        diff = _sdiff([A_HOME], committed=[A], committed_mcp=SERVERS, secrets=_Secrets("ha_token"), apps=apps)
        assert diff.actions == {"a": "keep"}
        assert diff.responses_steps.updates == [McpAppConfig(**SERVERS, selections={"a": ["home"]})]
        assert diff.commits
        assert "6. update responses app: selections.a: None -> ['home']" in diff.lines()

    def test_the_diff_shows_the_secrets_reference(self):
        diff = _sdiff([A_HOME], SERVERS, secrets=_Secrets("ha_token"))
        (update,) = (line for line in diff.lines() if line.startswith("6. update responses app"))
        assert "'authorization': {'secret': 'ha_token'}" in update
