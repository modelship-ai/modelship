"""The MCP app: one Serve deployment per gateway, `<gateway>.mcp`, which runs every `/v1/responses` request with `mcp`
tools or to a model with `mcp_servers` (`openai/mcp/loop.py`): it lists and calls the MCP servers and calls the
request's model, and the gateway relays its stream (`openai/mcp/relay.py`). Every gateway has it; it autoscales from
zero by default, so it holds no replica until an MCP request comes.

The configured servers and each model's selection come with `user_config` (`McpAppConfig`), so a change reaches the
running replicas. A server's bearer is never in it: a replica asks the deploy coordinator for the secret by name the
first time it needs it (`openai/mcp/credentials.py`).

Its replicas report to the deploy coordinator as a model's do (`replica_reports.py`), so one that keeps dying while
loading is stopped.
"""

import asyncio
from typing import Any

from ray import serve
from ray.serve.handle import DeploymentHandle

from modelship.deploy.deploy_coordinator import find_coordinator
from modelship.deploy.replica_reports import report_initialised, report_stopping
from modelship.logging import configure_logging, get_logger
from modelship.metrics import stamp_gateway
from modelship.openai.mcp.credentials import Credentials
from modelship.openai.mcp.egress import EgressPolicy
from modelship.openai.mcp.executor import LocalExecutor
from modelship.openai.mcp.loop import McpLoopContext, stream_mcp_response
from modelship.openai.mcp.servers import ClientTarget, Configured, McpServer
from modelship.openai.protocol.responses.schemas import ResponsesRequest
from modelship.utils.config_schema import McpConfig, McpServerConfig, parse_mcp_app_name

logger = get_logger("mcp")


@serve.deployment
class McpDeployment:
    async def __init__(self, config: McpConfig):
        configure_logging()
        self.config = config
        # replaced by `reconfigure`, which Serve calls with the block's `user_config` before the first request
        self._egress = EgressPolicy()
        self._servers: dict[str, McpServer] = {}
        self._selections: dict[str, list[str]] = {}
        self._credentials = Credentials(_fetch_secret)
        # the model apps this replica has called, by app name
        self._models: dict[str, DeploymentHandle] = {}
        stamp_gateway(parse_mcp_app_name(serve.get_replica_context().app_name) or "")
        logger.info("MCP app: ready")
        await report_initialised(config.name)

    def reconfigure(self, user_config: dict) -> None:
        """The block's settings that change without a restart (`McpAppConfig.user_config`)."""
        self._egress = EgressPolicy.from_user_config(user_config)
        configs = [McpServerConfig.model_validate(raw) for raw in user_config.get("servers", [])]
        self._servers = {config.name: _configured_server(config) for config in configs}
        self._selections = {model: list(names) for model, names in user_config.get("selections", {}).items()}
        logger.info(
            "MCP app: allowed hosts %s; configured servers %s",
            sorted(self._egress.allowed_hosts) or "any",
            sorted(self._servers) or "none",
        )

    async def respond(
        self,
        request: ResponsesRequest,
        model_app: str,
        context: McpLoopContext,
        headers: dict[str, str],
        registry: Any,
        req_id: str,
        identity: str,
        response_id: str | None = None,
    ):
        """Runs *request* against the model app *model_app* and streams its events, as `stream_mcp_response` does."""
        async for item in stream_mcp_response(
            self._model(model_app),
            request,
            (headers, registry, req_id),
            identity,
            egress=self._egress,
            context=context,
            response_id=response_id,
            executor=LocalExecutor(self._credentials),
            configured=self._configured_for(request.model or ""),
        ):
            yield item

    def _configured_for(self, model: str) -> list[McpServer]:
        """The configured servers *model* selects, in its order."""
        servers = []
        for name in self._selections.get(model, []):
            if (server := self._servers.get(name)) is not None:
                servers.append(server)
            else:
                logger.warning("model %r selects mcp server %r, which this replica doesn't have", model, name)
        return servers

    def _model(self, app_name: str) -> DeploymentHandle:
        handle = self._models.get(app_name)
        if handle is None:
            handle = self._models[app_name] = serve.get_app_handle(app_name)
        return handle

    async def __del__(self):
        # Serve calls this on every replica it stops, a starting one included.
        if config := getattr(self, "config", None):
            report_stopping(config.name)


def _configured_server(config: McpServerConfig) -> McpServer:
    configured = Configured(
        fingerprint=config.fingerprint(),
        secret=config.authorization.secret if config.authorization is not None else None,
        declined=frozenset(config.declined_tools),
    )
    return McpServer(label=config.name, target=ClientTarget(config.url), policy=config.policy(), configured=configured)


async def _fetch_secret(name: str) -> str | None:
    coordinator = await asyncio.to_thread(find_coordinator)
    if coordinator is None:
        raise RuntimeError("no deploy coordinator")
    return await coordinator.secret.remote(name)
