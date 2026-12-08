"""Tests for modelship.openai.mcp.spec: parsing the Responses ``mcp`` tool type
into servers, and the 400s a malformed one gets. No I/O. The policy itself is in
test_mcp_policy.py."""

import pytest

from modelship.openai.mcp.policy import ToolPolicy
from modelship.openai.mcp.servers import ClientTarget, Configured, McpServer
from modelship.openai.mcp.spec import Collision, find_collision, split_mcp_tools
from modelship.openai.protocol.responses.schemas import McpListToolsTool
from modelship.openai.utils.responses import ResponsesApiError


def _tool(name: str, *, read_only: bool = False) -> McpListToolsTool:
    annotations = {"readOnlyHint": True} if read_only else None
    return McpListToolsTool(name=name, input_schema={"type": "object"}, annotations=annotations)


def _server(label: str) -> McpServer:
    return McpServer(label=label, target=ClientTarget(f"http://{label}"))


class TestSplitMcpTools:
    def test_no_tools_returns_empty(self):
        assert split_mcp_tools(None) == ([], [])
        assert split_mcp_tools([]) == ([], [])

    def test_function_tools_pass_through_untouched(self):
        fn = {"type": "function", "name": "f"}
        specs, other = split_mcp_tools([fn])
        assert specs == []
        assert other == [fn]

    def test_mcp_tool_parsed_into_a_server(self):
        servers, other = split_mcp_tools(
            [
                {
                    "type": "mcp",
                    "server_label": "s",
                    "server_url": "http://x",
                    "headers": {"a": "b"},
                    "allowed_tools": ["roll"],
                    "require_approval": "never",
                }
            ]
        )
        assert other == []
        assert servers == [
            McpServer(
                label="s",
                target=ClientTarget("http://x", {"a": "b"}),
                policy=ToolPolicy(allowed_tools=["roll"], require_approval="never"),
            )
        ]

    def test_authorization_becomes_a_bearer_header(self):
        [server], _ = split_mcp_tools(
            [{"type": "mcp", "server_label": "s", "server_url": "http://x", "authorization": "tok"}]
        )
        assert server.target.headers == {"Authorization": "Bearer tok"}

    def test_an_authorization_header_wins_over_authorization(self):
        tool = {"server_label": "s", "server_url": "http://x", "headers": {"authorization": "Basic x"}}
        [server], _ = split_mcp_tools([{"type": "mcp", **tool, "authorization": "tok"}])
        assert server.target.headers == {"authorization": "Basic x"}

    def test_missing_server_url_rejected(self):
        with pytest.raises(ResponsesApiError, match="server_url"):
            split_mcp_tools([{"type": "mcp", "server_label": "s"}])

    def test_missing_server_label_rejected(self):
        with pytest.raises(ResponsesApiError, match="server_label"):
            split_mcp_tools([{"type": "mcp", "server_url": "http://x"}])

    def test_duplicate_server_label_rejected(self):
        tools = [
            {"type": "mcp", "server_label": "s", "server_url": "http://a"},
            {"type": "mcp", "server_label": "s", "server_url": "http://b"},
        ]
        with pytest.raises(ResponsesApiError, match="duplicate"):
            split_mcp_tools(tools)

    def test_connector_id_rejected(self):
        with pytest.raises(ResponsesApiError, match="connector_id"):
            split_mcp_tools([{"type": "mcp", "server_label": "s", "connector_id": "c1"}])

    def test_non_string_server_url_rejected_as_responses_api_error(self):
        with pytest.raises(ResponsesApiError, match="invalid mcp tool"):
            split_mcp_tools([{"type": "mcp", "server_label": "s", "server_url": 123}])

    def test_non_dict_headers_rejected_as_responses_api_error(self):
        with pytest.raises(ResponsesApiError, match="invalid mcp tool"):
            split_mcp_tools(
                [{"type": "mcp", "server_label": "s", "server_url": "http://x", "headers": ["not", "a", "dict"]}]
            )


class TestPolicyShapesRejectedAtParseTime:
    """Refused by split_mcp_tools, before anything streams, where a refusal can still be a 400."""

    def test_the_message_names_the_server(self):
        with pytest.raises(ResponsesApiError) as exc_info:
            self._split(allowed_tools=[1])
        assert exc_info.value.err.error.message == "'allowed_tools' must be a list of strings for server 's'."
        assert exc_info.value.err.error.param == "tools"

    @staticmethod
    def _split(**extra):
        return split_mcp_tools([{"type": "mcp", "server_label": "s", "server_url": "http://x", **extra}])

    @pytest.mark.parametrize("allowed", ["roll", 5, True])
    def test_unsupported_allowed_tools_shape(self, allowed):
        with pytest.raises(ResponsesApiError, match="allowed_tools"):
            self._split(allowed_tools=allowed)

    def test_allowed_tools_list_with_non_string_elements(self):
        with pytest.raises(ResponsesApiError, match="allowed_tools"):
            self._split(allowed_tools=["ok", 7])

    def test_allowed_tools_dict_with_string_tool_names(self):
        with pytest.raises(ResponsesApiError, match=r"allowed_tools\.tool_names"):
            self._split(allowed_tools={"tool_names": "roll"})

    @pytest.mark.parametrize("setting", ["sometimes", 5, ["always"]])
    def test_unsupported_require_approval_shape(self, setting):
        with pytest.raises(ResponsesApiError, match="require_approval"):
            self._split(require_approval=setting)

    def test_require_approval_non_dict_bucket(self):
        with pytest.raises(ResponsesApiError, match="require_approval"):
            self._split(require_approval={"never": "roll"})

    def test_require_approval_dict_with_string_tool_names(self):
        with pytest.raises(ResponsesApiError, match=r"require_approval\.never\.tool_names"):
            self._split(require_approval={"never": {"tool_names": "roll"}})

    @pytest.mark.parametrize("read_only", ["false", "x", 1, 0])
    def test_non_bool_allowed_tools_read_only(self, read_only):
        with pytest.raises(ResponsesApiError, match=r"allowed_tools\.read_only"):
            self._split(allowed_tools={"read_only": read_only})

    @pytest.mark.parametrize("bucket", [[], 0, "", "roll", 5])
    def test_non_dict_require_approval_bucket(self, bucket):
        """Falsy non-dicts too: only null reads as an absent bucket."""
        with pytest.raises(ResponsesApiError, match=r"require_approval\.never"):
            self._split(require_approval={"never": bucket})

    @pytest.mark.parametrize("key", ["never", "always"])
    def test_non_bool_require_approval_read_only(self, key):
        with pytest.raises(ResponsesApiError, match=rf"require_approval\.{key}\.read_only"):
            self._split(require_approval={key: {"read_only": "false"}})

    def test_valid_shapes_still_accepted(self):
        specs, _ = self._split(
            allowed_tools={"tool_names": ["roll"], "read_only": True},
            require_approval={"never": {"tool_names": ["roll"]}, "always": {"read_only": False}},
        )
        assert len(specs) == 1
        specs, _ = self._split(allowed_tools=["roll"], require_approval="never")
        assert len(specs) == 1
        # An empty bucket is legitimately falsy — only non-dicts are rejected.
        specs, _ = self._split(allowed_tools={"read_only": False}, require_approval={"never": {}})
        assert len(specs) == 1
        # OpenAI reads null as unset at every depth.
        specs, _ = self._split(allowed_tools={"read_only": None}, require_approval={"never": None})
        assert len(specs) == 1

    @pytest.mark.parametrize(
        ("extra", "param"),
        [
            ({"allowed_tools": {"tool_names": ["roll"], "foo": 1}}, "allowed_tools.foo"),
            ({"require_approval": {"sometimes": {}}}, "require_approval.sometimes"),
            ({"require_approval": {"never": {"foo": 1}}}, "require_approval.never.foo"),
        ],
    )
    def test_an_unknown_key_in_a_policy_is_refused(self, extra, param):
        with pytest.raises(ResponsesApiError) as exc_info:
            self._split(**extra)
        assert exc_info.value.err.error.message == f"unknown parameter '{param}' for server 's'."


def _configured(label: str) -> McpServer:
    return McpServer(label=label, target=ClientTarget(f"http://{label}"), configured=Configured(fingerprint="f"))


class TestFindCollision:
    def test_no_collision_is_fine(self):
        discovered = {"a": [_tool("x")], "b": [_tool("y")]}
        assert find_collision([_server("a"), _server("b")], discovered, []) is None

    def test_two_servers_exposing_same_name_collide(self):
        discovered = {"a": [_tool("x")], "b": [_tool("x")]}
        collision = find_collision([_server("a"), _server("b")], discovered, [])
        assert collision == Collision("tool name 'x' is exposed by both 'a' and 'b'.")

    def test_collision_with_client_tool(self):
        discovered = {"a": [_tool("x")]}
        collision = find_collision([_server("a")], discovered, [{"type": "function", "name": "x"}])
        assert collision == Collision("tool name 'x' from server 'a' collides with a client tool.")

    def test_a_client_function_never_shadows_a_configured_tool(self):
        discovered = {"home": [_tool("roll_3")]}
        collision = find_collision([_configured("home")], discovered, [{"type": "function", "name": "roll_3"}])
        assert collision == Collision(
            "tool name 'roll_3' of configured server 'home' collides with a client function tool of that name."
        )

    def test_a_client_server_never_shadows_a_configured_tool(self):
        discovered = {"mine": [_tool("roll_3")], "home": [_tool("roll_3")]}
        collision = find_collision([_server("mine"), _configured("home")], discovered, [])
        assert collision == Collision(
            "tool name 'roll_3' of configured server 'home' collides with client server 'mine' of that name."
        )

    def test_two_configured_servers_offering_one_name_are_the_operators_to_fix(self):
        discovered = {"a": [_tool("x")], "b": [_tool("x")]}
        collision = find_collision([_configured("a"), _configured("b")], discovered, [])
        assert collision is not None and collision.operator
        assert "declined_tools" in collision.message
