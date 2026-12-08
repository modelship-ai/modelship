"""The MCP app's replica (`modelship/infer/mcp_deployment.py`): its settings from `user_config` and its `respond`."""

from unittest.mock import MagicMock, patch

import pytest

from modelship.infer import mcp_deployment
from modelship.infer.mcp_deployment import McpDeployment
from modelship.openai.mcp.egress import EgressPolicy
from modelship.openai.mcp.loop import McpLoopContext
from modelship.openai.protocol import ErrorResponse, ResponsesRequest
from modelship.utils.config_schema import McpConfig

_App = McpDeployment.func_or_class


def _replica(block: McpConfig | None = None):
    """A replica outside Serve, configured as Serve would: `reconfigure` with the block's `user_config`."""
    replica = _App.__new__(_App)
    replica.config = block or McpConfig()
    replica._egress = EgressPolicy()
    replica._models = {}
    replica.reconfigure(replica.config.user_config())
    return replica


class TestReconfigure:
    def test_the_egress_policy_follows_user_config(self):
        replica = _replica()
        assert replica._egress == EgressPolicy()
        replica.reconfigure(McpConfig(allowed_hosts=["ha.lan"]).user_config())
        assert replica._egress == EgressPolicy(frozenset({"ha.lan"}))


class TestRespond:
    @pytest.mark.asyncio
    async def test_a_server_outside_allowed_hosts_is_refused_first(self):
        replica = _replica(McpConfig(allowed_hosts=["ha.lan"]))
        request = ResponsesRequest(
            model="m", input="hi", tools=[{"type": "mcp", "server_label": "s", "server_url": "http://evil.lan/mcp"}]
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
