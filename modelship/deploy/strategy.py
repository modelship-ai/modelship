"""What Serve holds for the model apps, the pipelines' apps and the Responses app, and the submits that change it."""

from typing import NamedTuple

from ray import serve
from ray.serve.config import AutoscalingConfig as ServeAutoscalingConfig
from ray.serve.schema import ApplicationStatus, LoggingConfig

from modelship.deploy.actor_options import (
    build_deployment_options,
    build_pipeline_deployment_options,
    build_responses_deployment_options,
)
from modelship.infer.infer_config import ModelshipModelConfig
from modelship.infer.model_deployment import ModelDeployment
from modelship.infer.pipeline_deployment import PipelineDeployment
from modelship.infer.responses_deployment import ResponsesDeployment
from modelship.logging import get_logger
from modelship.utils.config_schema import (
    AppKind,
    AutoscalingConfig,
    McpAppConfig,
    McpConfig,
    PipelineConfig,
    app_kind,
    parse_gateway_app_name,
)

logger = get_logger("startup")

_AUTOSCALING_FIELDS = tuple(AutoscalingConfig.model_fields)


class ServeApp(NamedTuple):
    status: ApplicationStatus
    # the replica-count fields its deployment is set to, shaped as `serve_scaling`; None without a deployment
    scaling: dict | None
    # the block a Responses app runs, which its name doesn't tell; None for any other app
    mcp: McpAppConfig | None = None


class LiveApp(NamedTuple):
    """What Serve holds for an app's deployment."""

    config: ModelshipModelConfig | PipelineConfig | McpConfig
    runtime_env: dict
    version: str


def gateway_apps(apps, gateway_name: str) -> dict[str, str]:
    """The gateway's apps among *apps*, each mapped to its model or pipeline name, or `RESPONSES_APP_NAME`."""
    return {
        name: parsed[1]
        for name in apps
        if (parsed := parse_gateway_app_name(name)) is not None and parsed[0] == gateway_name
    }


def serve_scaling(config: ModelshipModelConfig | McpConfig) -> dict:
    """The replica-count fields Serve holds for *config*: `num_replicas` alone, or the autoscaling fields
    with Serve's defaults filled in."""
    if config.autoscaling_config is None:
        return {"num_replicas": config.num_replicas}
    autoscaling = ServeAutoscalingConfig(**config.autoscaling_config.to_serve_dict())
    return {name: getattr(autoscaling, name) for name in _AUTOSCALING_FIELDS}


def serve_apps() -> dict[str, ServeApp]:
    """Every Serve app's status and the replica-count fields its deployment is set to, and a Responses app's block."""
    from ray.serve.context import _get_global_client

    client = _get_global_client()
    assert client is not None
    apps = {}
    for name, app in client.get_serve_details().get("applications", {}).items():
        deployment = app["deployments"].get(name)
        status = ApplicationStatus(app["status"])
        apps[name] = ServeApp(status, set_scaling(deployment) if deployment else None, _live_mcp(name))
    return apps


def _live_mcp(app_name: str) -> McpAppConfig | None:
    """The block and selections the Responses app runs, as an `McpAppConfig` whatever class it was bound with, so the
    diff compares their fields."""
    if app_kind(app_name) is not AppKind.responses:
        return None
    live = live_app(app_name)
    if live is None or not isinstance(live.config, McpConfig):
        return None
    return live.config if isinstance(live.config, McpAppConfig) else McpAppConfig(**live.config.model_dump())


def set_scaling(deployment: dict) -> dict:
    """The replica-count fields a deployment in Serve's details is set to, shaped as `serve_scaling`."""
    config = deployment["deployment_config"]
    autoscaling = config.get("autoscaling_config")
    if autoscaling is None:
        return {"num_replicas": config.get("num_replicas")}
    return {name: autoscaling.get(name) for name in _AUTOSCALING_FIELDS}


def submit_app(
    config: ModelshipModelConfig,
    gateway_name: str,
    serve_logging_config: LoggingConfig,
    env: dict[str, str] | None = None,
) -> None:
    """Hand one model to Serve and return; its replicas come up afterwards, and
    pend rather than fail when the cluster has no room for them yet."""
    deployment_name = config.deployment_name(gateway_name)
    logger.info("Deploying model: %s (deployment: %s)", config.name, deployment_name)
    _run(config, deployment_name, build_deployment_options(config, env), serve_logging_config)


def live_app(app_name: str) -> LiveApp | None:
    """The config, runtime_env and version of the app's deployment in Serve; None when Serve has none."""
    from ray.serve.context import _get_global_client

    client = _get_global_client()
    assert client is not None
    try:
        info, _ = client.get_deployment_info(app_name, app_name)
    except KeyError:
        return None
    replica = info.replica_config
    return LiveApp(replica.init_args[0], replica.ray_actor_options["runtime_env"], info.version)


def submit_service_app(
    config: PipelineConfig | McpConfig,
    gateway_name: str,
    serve_logging_config: LoggingConfig,
    env: dict[str, str] | None = None,
) -> None:
    """Hand the app of a pipeline, or the Responses app, to Serve and return."""
    app_name = config.deployment_name(gateway_name)
    logger.info("Deploying %s (deployment: %s)", _describe(config), app_name)
    _run_service(config, app_name, _service_options(config, env), serve_logging_config)


def rescale_app(app_name: str, live: LiveApp, scaling: dict, serve_logging_config: LoggingConfig) -> None:
    """Re-submits the live app with *scaling* as its replica-count fields; its running replicas stay."""
    if isinstance(live.config, PipelineConfig):
        pipeline = live.config.model_copy(update=scaling)
        logger.info("Rescaling %s (deployment: %s)", _describe(pipeline), app_name)
        _run_service(pipeline, app_name, _live_options(pipeline, live), serve_logging_config, live.version)
        return
    assert isinstance(live.config, ModelshipModelConfig)
    config = live.config.model_copy(update=scaling)
    deploy_opts = build_deployment_options(config, {})
    deploy_opts["ray_actor_options"]["runtime_env"] = live.runtime_env
    logger.info("Rescaling model: %s (deployment: %s)", config.name, app_name)
    _run(config, app_name, deploy_opts, serve_logging_config, live.version)


def update_responses_app(app_name: str, live: LiveApp, config: McpConfig, serve_logging_config: LoggingConfig) -> None:
    """Re-submits the live Responses app with *config* under its version: Serve applies the replica fields,
    `max_ongoing_requests` and `user_config` to the running replicas, and restarts them only for a `node_selector`
    change, which is in their actor options."""
    logger.info("Updating the Responses app (deployment: %s)", app_name)
    _run_service(config, app_name, _live_options(config, live), serve_logging_config, live.version)


def _live_options(config: PipelineConfig | McpConfig, live: LiveApp) -> dict:
    """*config*'s options, with the runtime_env the live app was submitted with."""
    deploy_opts = _service_options(config, {})
    deploy_opts["ray_actor_options"]["runtime_env"] = live.runtime_env
    return deploy_opts


def _run(
    config: ModelshipModelConfig,
    deployment_name: str,
    deploy_opts: dict,
    serve_logging_config: LoggingConfig,
    version: str | None = None,
) -> None:
    deployment = ModelDeployment.options(
        name=deployment_name,
        max_constructor_retry_count=1,
        logging_config=serve_logging_config,
        request_router_config=ModelDeployment.func_or_class.routing(config).config(),
        **_scaling_options(config),
        **deploy_opts,
    )
    if version is not None:
        # Serve restarts every replica of an app re-submitted under another version.
        deployment._version = version
    serve.run_many(
        [serve.RunTarget(target=deployment.bind(config), name=deployment_name, route_prefix=None)],
        wait_for_applications_running=False,
    )


def _scaling_options(config: ModelshipModelConfig | McpConfig) -> dict:
    """The one replica setting Serve takes for *config*; config validation keeps them exclusive."""
    if config.autoscaling_config is not None:
        return {"autoscaling_config": config.autoscaling_config.to_serve_dict()}
    return {"num_replicas": config.num_replicas}


def _describe(config: PipelineConfig | McpConfig) -> str:
    return "the Responses app" if isinstance(config, McpConfig) else f"pipeline: {config.name}"


def _service_options(config: PipelineConfig | McpConfig, env: dict[str, str] | None) -> dict:
    if isinstance(config, McpConfig):
        return build_responses_deployment_options(config, env)
    return build_pipeline_deployment_options(config, env)


def _run_service(
    config: PipelineConfig | McpConfig,
    app_name: str,
    deploy_opts: dict,
    serve_logging_config: LoggingConfig,
    version: str | None = None,
) -> None:
    """Submits the app of a pipeline, under its sticky router, or the Responses app, under Serve's default one."""
    if isinstance(config, McpConfig):
        deployment = ResponsesDeployment.options(
            name=app_name,
            max_constructor_retry_count=1,
            logging_config=serve_logging_config,
            **_scaling_options(config),
            **deploy_opts,
        )
    else:
        deployment = PipelineDeployment.options(
            name=app_name,
            max_constructor_retry_count=1,
            logging_config=serve_logging_config,
            request_router_config=PipelineDeployment.func_or_class.routing(config).config(),
            num_replicas=config.num_replicas,
            **deploy_opts,
        )
    if version is not None:
        deployment._version = version
    serve.run_many(
        [serve.RunTarget(target=deployment.bind(config), name=app_name, route_prefix=None)],
        wait_for_applications_running=False,
    )
