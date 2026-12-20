"""The MCP app: one Serve deployment per gateway, `<gateway>.mcp`, which runs every `/v1/responses` request with `mcp`
tools or to a model with `mcp_servers` (`openai/mcp/loop.py`): it lists and calls the MCP servers and calls the
request's model, and the gateway relays its stream (`openai/mcp/relay.py`). A realtime session lists and calls
through it one request at a time (`list_tools`, `call_tool`), naming each server by a `ServerRef` and passing the
replicas the session came through, so a listing or a call stops once one dies. Every gateway has
it; it autoscales from zero by default, so it holds no replica until an MCP request comes.

The configured servers and each model's selection come with `user_config` (`McpAppConfig`), so a change reaches the
running replicas. A server's bearer is never in it: a replica asks the deploy coordinator for the secret by name the
first time it needs it (`openai/mcp/credentials.py`).

Its replicas report to the deploy coordinator as a model's do (`replica_reports.py`), so one that keeps dying while
loading is stopped.
"""

import asyncio
from collections.abc import Awaitable

from ray import serve
from ray.serve.handle import DeploymentHandle

from modelship.deploy.deploy_coordinator import find_coordinator
from modelship.deploy.replica_reports import report_initialised, report_stopping
from modelship.infer.caller_guard import CallerDiedError, CallerGuard
from modelship.infer.callers import Caller, this_replica
from modelship.infer.infer_config import CallContext
from modelship.logging import configure_logging, get_logger
from modelship.metrics import stamp_gateway
from modelship.openai.mcp.context import McpLoopContext
from modelship.openai.mcp.credentials import Credentials
from modelship.openai.mcp.egress import EgressPolicy
from modelship.openai.mcp.executor import LocalExecutor, list_offered
from modelship.openai.mcp.loop import stream_mcp_response
from modelship.openai.mcp.outcomes import CallOutcome, Handshake, ListOutcome, McpFailure, ServerListing
from modelship.openai.mcp.policy import ToolPolicy
from modelship.openai.mcp.servers import (
    ClientTarget,
    Configured,
    ConfiguredServerRef,
    McpServer,
    ServerRef,
)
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
        call: CallContext,
        response_id: str | None = None,
    ):
        """Runs *request* against the model app *model_app* for *call* and streams its events, as
        `stream_mcp_response` does. The response stops, its MCP and model calls with it, when a replica it came
        through dies."""
        events = stream_mcp_response(
            self._model(model_app),
            request,
            call.via(this_replica()),
            egress=self._egress,
            context=context,
            response_id=response_id,
            executor=LocalExecutor(self._credentials),
            configured=self._configured_for(request.model or ""),
        )
        with CallerGuard(call.callers) as guard:
            try:
                async for item in guard.stream(events):
                    yield item
            except CallerDiedError as died:
                logger.info("MCP response for request %s stopped: %s", call.request_id, died)

    async def list_tools(self, ref: ServerRef, callers: tuple[Caller, ...] = ()) -> ServerListing:
        """The tools the server *ref* names offers, listed as a Responses request lists them; the listing stops,
        failed, once a replica in *callers* dies."""
        server = self._server(ref)
        if isinstance(server, str):
            return ServerListing(ListOutcome(error=server), ToolPolicy())
        try:
            listing = await _while_callers_live(callers, list_offered(LocalExecutor(self._credentials), server))
        except CallerDiedError as died:
            logger.info("mcp server %r: listing stopped: %s", server.label, died)
            return ServerListing(ListOutcome(error=str(died)), ToolPolicy())
        if listing.outcome.error is not None:
            logger.info("mcp server %r: listing failed: %s", server.label, listing.outcome.error)
        return listing

    async def call_tool(
        self,
        ref: ServerRef,
        name: str,
        arguments: str,
        handshake: Handshake | None = None,
        callers: tuple[Caller, ...] = (),
    ) -> CallOutcome:
        """Calls tool *name* of the server *ref* names with the JSON *arguments*; with the *handshake* its listing
        returned, the call sends only ``tools/call``. The call stops, failed, once a replica in *callers* dies."""
        server = self._server(ref)
        if isinstance(server, str):
            return CallOutcome(error=server, failure=McpFailure("tool_execution_error", server))
        handshakes = {server.label: handshake} if handshake is not None else None
        executor = LocalExecutor(self._credentials, handshakes=handshakes)
        try:
            outcome = await _while_callers_live(callers, executor.call_tool(server, name, arguments))
        except CallerDiedError as died:
            logger.info("mcp server %r: call to %r stopped: %s", server.label, name, died)
            return CallOutcome(error=str(died), failure=McpFailure("tool_execution_error", str(died)))
        if outcome.error is not None:
            logger.info("mcp server %r: %s", server.label, outcome.error)
        return outcome

    def _server(self, ref: ServerRef) -> McpServer | str:
        """The server *ref* names, or why it can't be reached: a client's is checked against the egress policy as a
        Responses request's is."""
        if isinstance(ref, ConfiguredServerRef):
            server = self._configured(ref.name)
            return server if server is not None else f"mcp server {ref.name!r} isn't configured."
        if (reason := self._egress.check(ref.target.url)) is not None:
            return reason
        return McpServer(label=ref.label, target=ref.target, policy=ref.policy)

    def _configured_for(self, model: str) -> list[McpServer]:
        """The configured servers *model* selects, in its order."""
        servers = []
        for name in self._selections.get(model, []):
            if (server := self._configured(name)) is not None:
                servers.append(server)
            else:
                logger.warning("model %r selects mcp server %r, which this replica doesn't have", model, name)
        return servers

    def _configured(self, name: str) -> McpServer | None:
        return self._servers.get(name)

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
    return McpServer(
        label=config.name,
        target=ClientTarget(config.url),
        policy=config.policy(),
        configured=configured,
        description=config.description or None,
    )


async def _while_callers_live[T](callers: tuple[Caller, ...], work: Awaitable[T]) -> T:
    """*work*'s result; CallerDiedError, with *work* cancelled, once a replica in *callers* dies first."""
    with CallerGuard(callers) as guard:
        return await guard.run(work)


async def _fetch_secret(name: str) -> str | None:
    coordinator = await asyncio.to_thread(find_coordinator)
    if coordinator is None:
        raise RuntimeError("no deploy coordinator")
    return await coordinator.secret.remote(name)
