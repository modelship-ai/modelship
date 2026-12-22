"""The Responses app's replica (`modelship/infer/responses_deployment.py`): its settings from `user_config`, its
`respond`, and the single listings and calls it answers by `ServerRef`."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from mcp.server.mcpserver import MCPServer

from modelship.infer import responses_deployment
from modelship.infer.infer_config import CallContext
from modelship.infer.responses_deployment import ResponsesDeployment
from modelship.openai.mcp.context import McpLoopContext
from modelship.openai.mcp.credentials import Credentials
from modelship.openai.mcp.egress import EgressPolicy
from modelship.openai.mcp.outcomes import McpFailure
from modelship.openai.mcp.policy import ToolPolicy
from modelship.openai.mcp.servers import ClientServerRef, ClientTarget, ConfiguredServerRef
from modelship.openai.protocol import ErrorResponse, ResponsesRequest
from modelship.utils.config_schema import McpAppConfig, McpConfig, McpServerConfig
from tests.test_mcp_e2e import _serve

_App = ResponsesDeployment.func_or_class


def _replica(block: McpConfig | None = None):
    """A replica outside Serve, configured as Serve would: `reconfigure` with the block's `user_config`."""
    replica = _App.__new__(_App)
    replica.config = block or McpConfig()
    replica._egress = EgressPolicy()
    replica._models = {}
    replica._credentials = Credentials(AsyncMock(return_value="token"))
    replica.reconfigure(replica.config.user_config())
    return replica


HOME = {"name": "home", "url": "http://ha.lan/mcp", "authorization": {"secret": "ha_token"}}


class TestReconfigure:
    def test_the_egress_policy_follows_user_config(self):
        replica = _replica()
        assert replica._egress == EgressPolicy()
        replica.reconfigure(McpConfig(allowed_hosts=["ha.lan"]).user_config())
        assert replica._egress == EgressPolicy(frozenset({"ha.lan"}))

    def test_each_model_gets_the_configured_servers_it_selects_in_its_order(self):
        docs = {"name": "docs", "url": "http://docs/mcp", "declined_tools": ["drop"]}
        replica = _replica(McpAppConfig(servers=[HOME, docs], selections={"a": ["docs", "home"]}))
        servers = replica._configured_for("a")
        assert [s.label for s in servers] == ["docs", "home"]
        assert servers[0].configured is not None and servers[0].configured.declined == {"drop"}
        assert servers[1].configured is not None and servers[1].configured.secret == "ha_token"
        assert servers[1].target.headers == {}
        assert replica._configured_for("b") == []

    def test_a_reconfigure_replaces_the_servers(self):
        replica = _replica(McpAppConfig(servers=[HOME], selections={"a": ["home"]}))
        replica.reconfigure(McpAppConfig().user_config())
        assert replica._configured_for("a") == []


class TestRespond:
    @pytest.mark.asyncio
    async def test_a_server_outside_allowed_hosts_is_refused_first(self):
        replica = _replica(McpConfig(allowed_hosts=["ha.lan"]))
        request = ResponsesRequest(
            model="m", input="hi", tools=[{"type": "mcp", "server_label": "s", "server_url": "https://evil.lan/mcp"}]
        )
        with patch.object(responses_deployment.serve, "get_app_handle", return_value=MagicMock()):
            items = [i async for i in replica.respond(request, "gw.m-1", McpLoopContext(), CallContext({}, "r", "a"))]
        assert len(items) == 1 and isinstance(items[0], ErrorResponse)
        assert items[0].error.message == "mcp server_url host 'evil.lan' is not in mcp.allowed_hosts."

    def test_a_model_apps_handle_is_looked_up_once(self):
        replica = _replica()
        with patch.object(responses_deployment.serve, "get_app_handle", return_value=MagicMock()) as lookup:
            first = replica._model("gw.m-1")
            assert replica._model("gw.m-1") is first
        lookup.assert_called_once_with("gw.m-1")


def _recording_bearer(app, bearers: list[str | None]):
    """*app*, noting each request's Authorization header in *bearers*."""

    async def wrapped(scope, receive, send):
        if scope["type"] == "http":
            bearers.append(dict(scope["headers"]).get(b"authorization", b"").decode() or None)
        await app(scope, receive, send)

    return wrapped


@pytest.fixture(scope="module")
def tools_server():
    """Tools ``roll`` and ``flip``; yields its URL, the methods it was sent and each request's Authorization."""
    server = MCPServer("tools", instructions="  Roll before you flip.  ")

    @server.tool()
    def roll(num_dice: int) -> str:
        """Roll num_dice six-sided dice."""
        return f"total: {num_dice * 3}"

    @server.tool()
    def flip() -> str:
        """Flip a coin."""
        return "heads"

    seen: list[str] = []
    bearers: list[str | None] = []
    with _serve(server, 8939, seen, wrap=lambda app: _recording_bearer(app, bearers)) as url:
        yield url, seen, bearers


@pytest.fixture
def tools(tools_server):
    url, seen, bearers = tools_server
    seen.clear()
    bearers.clear()
    return url, seen, bearers


def _configured_replica(url: str, **fields) -> object:
    home = {"name": "home", "url": url, "authorization": {"secret": "ha_token"}, **fields}
    return _replica(McpAppConfig(servers=[home]))


class TestListTools:
    @pytest.mark.asyncio
    async def test_a_client_server_outside_allowed_hosts_is_refused(self, tools, plain_http_mcp_servers):
        url, seen, _ = tools
        replica = _replica(McpConfig(allowed_hosts=["ha.lan"]))
        listing = await replica.list_tools(ClientServerRef("s", ClientTarget(url)))
        assert listing.outcome.error == "mcp server_url host '127.0.0.1' is not in mcp.allowed_hosts."
        assert seen == []

    @pytest.mark.asyncio
    async def test_a_plain_http_client_server_is_refused(self, tools):
        url, seen, _ = tools
        listing = await _replica().list_tools(ClientServerRef("s", ClientTarget(url)))
        assert listing.outcome.error is not None and "https" in listing.outcome.error
        assert seen == []

    @pytest.mark.asyncio
    async def test_an_unknown_configured_server_is_refused(self):
        listing = await _replica().list_tools(ConfiguredServerRef("home"))
        assert listing.outcome.error == "mcp server 'home' isn't configured."

    @pytest.mark.asyncio
    async def test_a_configured_server_offers_its_tools_less_the_declined_with_its_policy(self, tools):
        url, _, bearers = tools
        replica = _configured_replica(url, declined_tools=["flip"], require_approval="never")
        listing = await replica.list_tools(ConfiguredServerRef("home"))
        assert [tool.name for tool in listing.outcome.tools] == ["roll"]
        assert listing.policy == McpServerConfig(name="home", url=url, require_approval="never").policy()
        assert set(bearers) == {"Bearer token"}

    @pytest.mark.asyncio
    async def test_a_listing_carries_the_instructions_the_server_gave_trimmed(self, tools, plain_http_mcp_servers):
        url, _, _ = tools
        listing = await _replica().list_tools(ClientServerRef("s", ClientTarget(url)))
        assert listing.outcome.instructions == "Roll before you flip."

    @pytest.mark.asyncio
    async def test_a_configured_servers_listing_carries_its_description(self, tools):
        url, _, _ = tools
        replica = _configured_replica(url, description="Use for dice.")
        listing = await replica.list_tools(ConfiguredServerRef("home"))
        assert listing.description == "Use for dice."

    @pytest.mark.asyncio
    async def test_a_client_server_offers_its_allowed_tools(self, tools, plain_http_mcp_servers):
        url, _, _ = tools
        policy = ToolPolicy.parse(allowed_tools=["flip"])
        listing = await _replica().list_tools(ClientServerRef("s", ClientTarget(url), policy))
        assert [tool.name for tool in listing.outcome.tools] == ["flip"]
        assert listing.policy == policy
        assert listing.outcome.handshake is not None


class TestCallTool:
    @pytest.mark.asyncio
    async def test_a_refused_server_is_a_tool_execution_error(self, tools):
        _, seen, _ = tools
        outcome = await _replica().call_tool(ConfiguredServerRef("home"), "roll", "{}")
        message = "mcp server 'home' isn't configured."
        assert (outcome.error, outcome.failure) == (message, McpFailure("tool_execution_error", message))
        assert seen == []

    @pytest.mark.asyncio
    async def test_a_configured_servers_call_carries_its_bearer(self, tools):
        url, _, bearers = tools
        outcome = await _configured_replica(url).call_tool(ConfiguredServerRef("home"), "roll", '{"num_dice": 2}')
        assert (outcome.output, outcome.error) == ("total: 6", None)
        assert set(bearers) == {"Bearer token"}

    @pytest.mark.asyncio
    async def test_a_call_given_the_listings_handshake_sends_only_tools_call(self, tools, plain_http_mcp_servers):
        url, seen, _ = tools
        replica = _replica()
        ref = ClientServerRef("s", ClientTarget(url))
        listing = await replica.list_tools(ref)
        seen.clear()
        outcome = await replica.call_tool(ref, "flip", "{}", listing.outcome.handshake)
        assert outcome.output == "heads"
        assert seen == ["tools/call"]
