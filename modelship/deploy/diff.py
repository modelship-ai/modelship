"""What a deploy request changes on its gateway and in what order, from the request, the gateway's committed
version and Serve's apps."""

from dataclasses import dataclass, field
from typing import NamedTuple

from ray.serve.schema import ApplicationStatus

from modelship.deploy.ledger import DeployRequest, Served, merge_request, to_config
from modelship.deploy.secrets import SecretsFile
from modelship.deploy.strategy import ServeApp, gateway_apps, serve_scaling
from modelship.infer.infer_config import ModelshipModelConfig
from modelship.utils.config_schema import AppKind, McpConfig, ModelshipConfig, PipelineConfig, responses_app_name

# Serve has stopped starting replicas for these; submitting again replaces the app.
_NOT_LIVE = (ApplicationStatus.DEPLOY_FAILED, ApplicationStatus.DELETING)

# the order a request's actions run in; _SERVICES is the apps that serve no model: the Responses app, then the pipelines
_LEFTOVERS, _SCALE_DOWN, _STOP, _DEPLOY, _SCALE_UP, _SERVICES, _COMMIT, _RETIRE = range(1, 9)

# the config of an app that serves no model: a pipeline's, or the Responses app's
ServiceConfig = PipelineConfig | McpConfig


class Rescale(NamedTuple):
    # a model's name, a pipeline's, or the Responses app's
    name: str
    app: str
    # the replica-count fields the app gets, as the config's `scaling` gives them
    scaling: dict
    kind: AppKind = AppKind.model


@dataclass
class AppSteps:
    """A request's decisions on one kind of app that serves no model."""

    # add | replace | update | rescale | redeploy | remove | keep, by name
    actions: dict[str, str] = field(default_factory=dict)
    # submitted in the kind's step
    deploys: list[ServiceConfig] = field(default_factory=list)
    # the Responses app's block, re-submitted under the app's live version (`update_responses_app`); a rollback
    # re-submits the committed block the same way
    updates: list[McpConfig] = field(default_factory=list)
    rescales: list[Rescale] = field(default_factory=list)


@dataclass
class Diff:
    gateway: str
    # add | replace | rescale | redeploy | remove | keep, for each model the request decides on
    actions: dict[str, str] = field(default_factory=dict)
    # the gateway's apps the committed version doesn't name
    leftovers: list[str] = field(default_factory=list)
    # rescales that raise no replica limit, a replaced app's among them
    scale_downs: list[Rescale] = field(default_factory=list)
    deploys: list[ModelshipModelConfig] = field(default_factory=list)
    # rescales that raise a replica limit
    scale_ups: list[Rescale] = field(default_factory=list)
    # the apps of the replaced and the removed models and pipelines
    retired: list[str] = field(default_factory=list)
    # the Responses app, which every gateway has, after the models' steps
    responses_steps: AppSteps = field(default_factory=AppSteps)
    # the pipelines' apps, after the Responses app
    pipeline_steps: AppSteps = field(default_factory=AppSteps)
    # what the gateway serves after the request; None without a version
    served: Served | None = None
    # whether the request writes *served* as the gateway's next version
    commits: bool = False
    # (step, text) per action; step 0 for what stays as it is
    steps: list[tuple[int, str]] = field(default_factory=list)
    # why the request can't be applied as it is; such a diff has no steps
    refusal: str | None = None

    def touched_apps(self) -> frozenset[str]:
        """The apps this diff's steps delete, submit or rescale; the deploy coordinator leaves them to the request."""
        submitted = [
            *self.deploys,
            *self.responses_steps.deploys,
            *self.responses_steps.updates,
            *self.pipeline_steps.deploys,
        ]
        return frozenset(
            [
                *self.leftovers,
                *self.retired,
                *(config.deployment_name(self.gateway) for config in submitted),
                *(rescale.app for rescale in self.rescales()),
            ]
        )

    def rescales(self) -> list[Rescale]:
        """Every rescale, of every kind."""
        return [*self.scale_downs, *self.scale_ups, *self.pipeline_steps.rescales]

    def lines(self) -> list[str]:
        """The diff as text, in the order it runs."""
        ordered = sorted(self.steps, key=lambda step: step[0] or _RETIRE + 1)
        return [f"{step}. {text}" if step else text for step, text in ordered]


def build_diff(
    request: DeployRequest, committed: Served | None, apps: dict[str, ServeApp], secrets: SecretsFile | None = None
) -> Diff:
    """The diff of *request* against the gateway's *committed* version and Serve's *apps*. A request whose merged
    config selects an MCP server the `mcp:` block lacks, or names a secret *secrets* lacks, is refused."""
    gateway = request.gateway
    committed_config = (committed or Served([])).config()
    current = {c.name: c for c in committed_config.models}
    current_pipelines = {p.name: p for p in committed_config.pipelines}
    named = {c.deployment_name(gateway) for c in current.values()}
    named |= {p.deployment_name(gateway) for p in current_pipelines.values()}
    named.add(responses_app_name(gateway))
    diff = Diff(gateway, served=committed)
    diff.leftovers = sorted(name for name in gateway_apps(apps, gateway) if name not in named)
    if diff.leftovers:
        diff.steps.append((_LEFTOVERS, f"delete leftover apps: {', '.join(diff.leftovers)}"))

    wanted = list(current.values())
    wanted_pipelines = list(current_pipelines.values())
    wanted_mcp = committed_config.mcp_app()
    if request.mode != "bare" and request.models is not None:
        wanted = list(to_config(request.models).models)
        wanted_pipelines = list(to_config([], request.pipelines or []).pipelines)
        proposed = merge_request(committed, request)
        # a pipeline may not take a model's name, across the merged sets too
        proposed_config = proposed.config()
        if (refusal := _refusal(proposed_config, secrets)) is not None:
            return Diff(gateway, served=committed, refusal=refusal)
        wanted_mcp = proposed_config.mcp_app()
        diff.commits = committed is None or _changes(committed, proposed, gateway)
        if diff.commits:
            diff.served = proposed
            diff.steps.append((_COMMIT, "switch the gateway and commit"))
    for config in wanted:
        _decide(diff, request, config, current.get(config.name), apps)
    _decide_responses(diff, wanted_mcp, apps)
    for pipeline in wanted_pipelines:
        _decide_pipeline(diff, pipeline, current_pipelines.get(pipeline.name), apps)

    retire_step = _STOP if request.strategy == "stop_start" else _RETIRE
    names = {c.name for c in wanted}
    others = sorted(name for name in current if name not in names)
    if request.mode == "reconcile":
        for name in others:
            diff.actions[name] = "remove"
            diff.retired.append(current[name].deployment_name(gateway))
            diff.steps.append((retire_step, f"remove {name}"))
    elif others:
        diff.steps.append((0, f"keep, not in the request: {', '.join(others)}"))
    kept = sorted(model for model, action in diff.actions.items() if action == "keep")
    if kept:
        diff.steps.append((0, f"keep: {', '.join(kept)}"))

    names = {p.name for p in wanted_pipelines}
    others = sorted(name for name in current_pipelines if name not in names)
    if request.mode == "reconcile":
        for name in others:
            diff.pipeline_steps.actions[name] = "remove"
            diff.retired.append(current_pipelines[name].deployment_name(gateway))
            diff.steps.append((retire_step, f"remove {AppKind.pipeline.label(name)}"))
    elif others:
        diff.steps.append((0, f"keep pipelines, not in the request: {', '.join(others)}"))
    kept = sorted(name for name, action in diff.pipeline_steps.actions.items() if action == "keep")
    if kept:
        diff.steps.append((0, f"keep pipelines: {', '.join(kept)}"))
    diff.retired.sort()
    return diff


def _refusal(config: ModelshipConfig, secrets: SecretsFile | None) -> str | None:
    """Why *config*, a request merged with the committed version, can't be deployed: a model selects an MCP server
    the `mcp:` block lacks, or a server's authorization names a secret the secrets file lacks. Names only."""
    if unknown := config.unknown_mcp_servers():
        model, server = unknown[0]
        return f"model {model!r} selects mcp server {server!r}, which mcp.servers doesn't configure"
    known = secrets.names() if secrets is not None else set()
    if missing := sorted(config.mcp.secret_names() - known):
        where = secrets.location() if secrets is not None else "no secrets file"
        return f"unknown secret {missing[0]!r} (secrets file: {where})"
    return None


def _changes(committed: Served, proposed: Served, gateway: str) -> bool:
    """Whether *proposed* serves anything other than *committed*: a model's app or replica counts, a pipeline,
    the `mcp:` block or a model's MCP server selection."""
    return (
        _deployed(proposed.models, gateway) != _deployed(committed.models, gateway)
        or _pipelines(proposed.pipelines) != _pipelines(committed.pipelines)
        or _mcp_app(proposed) != _mcp_app(committed)
    )


def _decide_pipeline(
    diff: Diff, config: PipelineConfig, before: PipelineConfig | None, apps: dict[str, ServeApp]
) -> None:
    """Adds the action on *config*'s app to the diff; *before* is the committed pipeline of its name."""
    steps, label, app = diff.pipeline_steps, AppKind.pipeline.label(config.name), config.deployment_name(diff.gateway)
    if before is None:
        steps.actions[config.name] = "add"
        steps.deploys.append(config)
        diff.steps.append((_SERVICES, f"add {label}"))
        return
    old_app = before.deployment_name(diff.gateway)
    if old_app != app:
        diff.retired.append(old_app)
        steps.actions[config.name] = "replace"
        steps.deploys.append(config)
        diff.steps.append((_SERVICES, f"replace {label}: {', '.join(_config_changes(before, config))}"))
        return
    _decide_held(diff, config, apps.get(app))


def _decide_responses(diff: Diff, config: McpConfig, apps: dict[str, ServeApp]) -> None:
    """Adds the action on the gateway's Responses app to the diff. Its name never changes, so it is compared with the
    block Serve runs and the replica fields Serve holds: any difference updates it in place."""
    steps, label = diff.responses_steps, AppKind.responses.label(config.name)
    held = apps.get(config.deployment_name(diff.gateway))
    if held is None or held.status in _NOT_LIVE:
        # under a fresh version: Serve leaves a failed app failed under an unchanged one
        steps.actions[config.name] = "add" if held is None else "redeploy"
        steps.deploys.append(config)
        why = "" if held is None else f" ({held.status.value} in Serve)"
        diff.steps.append((_SERVICES, f"{steps.actions[config.name]} {label}{why}"))
    elif held.mcp != config or held.scaling != serve_scaling(config):
        steps.actions[config.name] = "update"
        steps.updates.append(config)
        diff.steps.append((_SERVICES, f"update {label}: {_mcp_changes(held, config)}"))
    else:
        steps.actions[config.name] = "keep"


def _mcp_changes(held: ServeApp, config: McpConfig) -> str:
    if held.mcp is None:
        return "block unknown"
    # the block is unchanged when only Serve's replica fields drifted from it
    return ", ".join(_config_changes(held.mcp, config)) or _scaling_changes(held.scaling, serve_scaling(config))


def _decide_held(diff: Diff, config: PipelineConfig, held: ServeApp | None) -> None:
    """The action on a pipeline's app that Serve may hold under its committed name: redeployed when Serve doesn't run
    it, rescaled when its replica count isn't the config's, else kept."""
    steps, kind, want = diff.pipeline_steps, AppKind.pipeline, config.scaling()
    name, label, app = config.name, kind.label(config.name), config.deployment_name(diff.gateway)
    if held is None or held.status in _NOT_LIVE:
        steps.actions[name] = "redeploy"
        steps.deploys.append(config)
        why = "missing from Serve" if held is None else f"{held.status.value} in Serve"
        diff.steps.append((_SERVICES, f"redeploy {label} ({why})"))
    elif held.scaling != want:
        steps.actions[name] = "rescale"
        steps.rescales.append(Rescale(name, app, config.scaling(), kind))
        diff.steps.append((_SERVICES, f"rescale {label}: {_scaling_changes(held.scaling, want)}"))
    else:
        steps.actions[name] = "keep"


def _decide(
    diff: Diff,
    request: DeployRequest,
    config: ModelshipModelConfig,
    before: ModelshipModelConfig | None,
    apps: dict[str, ServeApp],
) -> None:
    """Adds *config*'s action to *diff*; *before* is the committed model of its name."""
    model, app = config.name, config.deployment_name(diff.gateway)
    want = serve_scaling(config)
    if before is None:
        diff.actions[model] = "add"
        diff.deploys.append(config)
        diff.steps.append((_DEPLOY, f"add {model}"))
        return
    old_app = before.deployment_name(diff.gateway)
    if old_app != app:
        diff.actions[model] = "replace"
        diff.deploys.append(config)
        diff.retired.append(old_app)
        diff.steps.append((_DEPLOY, f"replace {model}: {', '.join(_config_changes(before, config))}"))
        old = apps.get(old_app)
        if request.strategy == "blue_green" and old is not None and _shrinks(old, want):
            assert old.scaling is not None
            diff.scale_downs.append(Rescale(model, old_app, config.scaling()))
            diff.steps.append((_SCALE_DOWN, f"rescale {model}'s replaced app: {_scaling_changes(old.scaling, want)}"))
        return
    held = apps.get(app)
    if held is None or held.status in _NOT_LIVE:
        diff.actions[model] = "redeploy"
        diff.deploys.append(config)
        why = "missing from Serve" if held is None else f"{held.status.value} in Serve"
        diff.steps.append((_DEPLOY, f"redeploy {model} ({why})"))
    elif held.scaling != want:
        diff.actions[model] = "rescale"
        rises = held.scaling is None or _rises(held.scaling, want)
        (diff.scale_ups if rises else diff.scale_downs).append(Rescale(model, app, config.scaling()))
        note = " (Serve differs from the committed version)" if before.scaling() == config.scaling() else ""
        text = f"rescale {model}: {_scaling_changes(held.scaling, want)}{note}"
        diff.steps.append((_SCALE_UP if rises else _SCALE_DOWN, text))
    else:
        diff.actions[model] = "keep"


def _deployed(models: list[dict], gateway_name: str) -> dict[str, tuple[str, dict]]:
    """Model name -> its app and replica-count fields."""
    configs = [ModelshipModelConfig.model_validate(raw) for raw in models]
    return {c.name: (c.deployment_name(gateway_name), c.scaling()) for c in configs}


def _pipelines(pipelines: list[dict]) -> dict[str, dict]:
    """Pipeline name -> its validated config."""
    configs = to_config([], pipelines).pipelines
    return {c.name: c.model_dump(mode="json") for c in configs}


def _mcp_app(served: Served) -> dict:
    """The Responses app's validated config, so a block that spells out a default equals one that leaves it out."""
    return served.config().mcp_app().model_dump(mode="json")


def _limits(scaling: dict) -> tuple[int, int]:
    """The fewest and the most replicas *scaling* allows."""
    if "num_replicas" in scaling:
        return scaling["num_replicas"], scaling["num_replicas"]
    return scaling["min_replicas"], scaling["max_replicas"]


def _rises(have: dict, want: dict) -> bool:
    return any(new > old for old, new in zip(_limits(have), _limits(want), strict=True))


def _shrinks(old: ServeApp, want: dict) -> bool:
    """Whether a replaced app is live and *want* lowers a replica limit of it without raising the other."""
    if old.status in _NOT_LIVE or old.scaling is None:
        return False
    return _limits(want) != _limits(old.scaling) and not _rises(old.scaling, want)


def _scaling_changes(have: dict | None, want: dict) -> str:
    if have is None:
        return f"unknown -> {_replicas(want)}"
    if have.keys() != want.keys():
        return f"{_replicas(have)} -> {_replicas(want)}"
    prefix = "" if "num_replicas" in want else "autoscaling_config."
    return ", ".join(f"{prefix}{key}: {have[key]} -> {want[key]}" for key in want if have[key] != want[key])


def _replicas(scaling: dict) -> str:
    low, high = _limits(scaling)
    return f"num_replicas {low}" if "num_replicas" in scaling else f"autoscaling_config {low}..{high}"


def _config_changes(
    before: ModelshipModelConfig | ServiceConfig, after: ModelshipModelConfig | ServiceConfig
) -> list[str]:
    old, new = (_flat(config.model_dump(mode="json", exclude={"name"})) for config in (before, after))
    return [
        f"{path}: {old.get(path)} -> {new.get(path)}"
        for path in sorted(old.keys() | new.keys())
        if old.get(path) != new.get(path)
    ]


def _flat(value, prefix: str = "") -> dict[str, object]:
    """*value*'s leaves by dotted path."""
    if isinstance(value, dict):
        return {path: leaf for key, item in value.items() for path, leaf in _flat(item, f"{prefix}{key}.").items()}
    return {prefix[:-1]: value}
