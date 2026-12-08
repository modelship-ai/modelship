"""The MCP app's replica (`modelship/infer/mcp_deployment.py`): its settings from `user_config` and its `respond`."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from modelship.infer import mcp_deployment
from modelship.infer.mcp_deployment import McpDeployment
from modelship.openai.mcp.credentials import Credentials
from modelship.openai.mcp.egress import EgressPolicy
from modelship.openai.mcp.loop import McpLoopContext
from modelship.openai.protocol import ErrorResponse, ResponsesRequest
from modelship.utils.config_schema import McpAppConfig, McpConfig

_App = McpDeployment.func_or_class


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
        with patch.object(mcp_deployment.serve, "get_app_handle", return_value=MagicMock()):
            items = [i async for i in replica.respond(request, "gw.m-1", McpLoopContext(), {}, None, "r", "a")]
        assert len(items) == 1 and isinstance(items[0], ErrorResponse)
        assert items[0].error.message == "mcp server_url host 'evil.lan' is not in mcp.allowed_hosts."

    def test_a_model_apps_handle_is_looked_up_once(self):
        replica = _replica()
        with patch.object(mcp_deployment.serve, "get_app_handle", return_value=MagicMock()) as lookup:
            first = replica._model("gw.m-1")
            assert replica._model("gw.m-1") is first
        lookup.assert_called_once_with("gw.m-1")
