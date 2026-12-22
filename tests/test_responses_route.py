"""How a replica reaches its gateway's Responses app (`modelship/deploy/responses_route.py`): the routing snapshot's
`responses` entry and the app's handle, looked up once per app name."""

from unittest.mock import MagicMock, patch

import pytest

from modelship.deploy import app_handles as route_module
from modelship.deploy.responses_route import ResponsesRoute


def _route(entry: dict | None) -> ResponsesRoute:
    route = ResponsesRoute()
    route.update(entry)
    return route


@pytest.mark.parametrize("entry", [None, {"app": "gw.responses", "ready": False}])
def test_no_handle_without_a_ready_app(entry):
    with patch.object(route_module.serve, "get_app_handle") as lookup:
        assert _route(entry).handle() is None
    lookup.assert_not_called()


def test_no_handle_while_the_app_cant_be_reached():
    route = _route({"app": "gw.responses", "ready": True})
    with patch.object(route_module.serve, "get_app_handle", side_effect=KeyError("gw.responses")):
        assert route.handle() is None
    handle = MagicMock()
    with patch.object(route_module.serve, "get_app_handle", return_value=handle):
        assert route.handle() is handle


def test_the_handle_is_looked_up_once_per_app_name():
    route = _route({"app": "gw.responses", "ready": True})
    first, second = MagicMock(), MagicMock()
    with patch.object(route_module.serve, "get_app_handle", side_effect=[first, second]) as lookup:
        assert route.handle() is first
        assert route.handle() is first
        route.update({"app": "gw2.mcp", "ready": True})
        assert route.handle() is second
    assert [call.args for call in lookup.call_args_list] == [("gw.responses",), ("gw2.mcp",)]


def test_servers_are_the_ones_a_model_selects():
    route = _route({"app": "gw.responses", "ready": True, "servers": {"qwen": ["home", "docs"]}})
    assert route.servers("qwen") == ["home", "docs"]
    assert route.servers("other") == []
    assert route.servers(None) == []
    assert _route(None).servers("qwen") == []
