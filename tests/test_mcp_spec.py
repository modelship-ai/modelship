"""Tests for modelship.openai.mcp.spec: parsing the Responses ``mcp`` tool type
into servers, and the 400s a malformed one gets. No I/O. The policy itself is in
test_mcp_policy.py."""

import pytest

from modelship.openai.mcp.policy import ToolPolicy
from modelship.openai.mcp.servers import ClientTarget, McpServer
from modelship.openai.mcp.spec import split_mcp_tools
from modelship.openai.responses.errors import ResponsesApiError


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

    @pytest.mark.parametrize("key", ["Authorization", "authorization", "AUTHORIZATION"])
    def test_authorization_and_an_authorization_header_are_refused_in_any_case(self, key):
        tool = {"server_label": "s", "server_url": "http://x", "headers": {key: "Basic x"}, "authorization": "tok"}
        with pytest.raises(ResponsesApiError) as exc_info:
            split_mcp_tools([{"type": "mcp", **tool}])
        error = exc_info.value.err.error
        assert error.message == "Cannot specify both 'authorization' parameter and 'Authorization' header."
        assert (error.code, error.param) == (None, "headers")

    def test_an_authorization_header_alone_is_kept(self):
        tool = {"server_label": "s", "server_url": "http://x", "headers": {"authorization": "Basic x"}}
        [server], _ = split_mcp_tools([{"type": "mcp", **tool}])
        assert server.target.headers == {"authorization": "Basic x"}

    def test_a_server_description_is_kept_on_the_server(self):
        servers, _ = split_mcp_tools(
            [{"type": "mcp", "server_label": "s", "server_url": "http://x", "server_description": "Use for x."}]
        )
        assert servers[0].description == "Use for x."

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
        with pytest.raises(ResponsesApiError) as exc_info:
            split_mcp_tools(tools)
        error = exc_info.value.err.error
        assert error.message == "Duplicate MCP server_label 's' found in 'tools' parameter."
        assert (error.code, error.param) == (None, "tools")

    def test_connector_id_rejected(self):
        with pytest.raises(ResponsesApiError, match="connector_id"):
            split_mcp_tools([{"type": "mcp", "server_label": "s", "connector_id": "c1"}])

    def test_non_string_server_url_rejected_as_responses_api_error(self):
        with pytest.raises(ResponsesApiError) as exc_info:
            split_mcp_tools([{"type": "mcp", "server_label": "s", "server_url": 123}])
        error = exc_info.value.err.error
        assert error.message == "Invalid type for 'tools[0].server_url': expected a string, but got an integer instead."
        assert (error.code, error.param) == ("invalid_type", "tools[0].server_url")

    def test_non_dict_headers_rejected_as_responses_api_error(self):
        with pytest.raises(ResponsesApiError) as exc_info:
            split_mcp_tools(
                [{"type": "mcp", "server_label": "s", "server_url": "http://x", "headers": ["not", "a", "dict"]}]
            )
        error = exc_info.value.err.error
        assert error.message == "Invalid type for 'tools[0].headers': expected an object, but got an array instead."
        assert error.param == "tools[0].headers"


class TestPolicyShapesRejectedAtParseTime:
    """Refused by split_mcp_tools, before anything streams, where a refusal can still be a 400."""

    def test_the_message_names_the_parameter(self):
        with pytest.raises(ResponsesApiError) as exc_info:
            self._split(allowed_tools=[1])
        error = exc_info.value.err.error
        assert (
            error.message
            == "Invalid type for 'tools[0].allowed_tools[0]': expected a string, but got an integer instead."
        )
        assert (error.code, error.param) == ("invalid_type", "tools[0].allowed_tools[0]")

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

    @pytest.mark.parametrize("setting", [5, ["always"]])
    def test_unsupported_require_approval_shape(self, setting):
        with pytest.raises(ResponsesApiError, match="require_approval"):
            self._split(require_approval=setting)

    def test_an_unknown_approval_mode_names_the_supported_ones(self):
        with pytest.raises(ResponsesApiError) as exc_info:
            self._split(require_approval="sometimes")
        error = exc_info.value.err.error
        assert error.message == "Invalid value: 'sometimes'. Supported values are: 'always' and 'never'."
        assert error.code == "invalid_value"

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
        error = exc_info.value.err.error
        assert error.message == f"Unknown parameter: 'tools[0].{param}'."
        assert (error.code, error.param) == ("unknown_parameter", f"tools[0].{param}")


class TestEntryValidation:
    """The problems an ``mcp`` entry gets, worded and located as OpenAI words them."""

    @staticmethod
    def _problem(**entry):
        base = {"type": "mcp", "server_label": "s", "server_url": "https://x"}
        with pytest.raises(ResponsesApiError) as exc_info:
            split_mcp_tools([{**base, **entry}])
        error = exc_info.value.err.error
        return error.code, error.param, error.message

    def test_an_unknown_key_is_refused(self):
        assert self._problem(colour="red") == (
            "unknown_parameter",
            "tools[0].colour",
            "Unknown parameter: 'tools[0].colour'.",
        )

    def test_an_empty_server_url_is_refused(self):
        code, param, _ = self._problem(server_url="")
        assert (code, param) == ("empty_string", "tools[0].server_url")

    @pytest.mark.parametrize("label", ["1s", "_s", "s s", "s.s"])
    def test_a_label_must_start_with_a_letter_and_hold_only_word_characters(self, label):
        code, param, message = self._problem(server_label=label)
        assert (code, param) == ("invalid_value", "tools[0].server_label")
        assert "does not match pattern" in message

    def test_neither_a_url_nor_a_connector_is_refused(self):
        code, param, _ = self._problem(server_url=None)
        assert (code, param) == ("missing_mutually_exclusive_parameters", "tools[0]")

    def test_a_url_with_a_connector_is_refused(self):
        code, param, _ = self._problem(connector_id="connector_gmail")
        assert (code, param) == ("mutually_exclusive_parameters", "tools[0]")

    @pytest.mark.parametrize("key", ["connector_id", "tunnel_id"])
    def test_a_connector_or_tunnel_alone_is_unsupported(self, key):
        code, param, _ = self._problem(server_url=None, **{key: "x"})
        assert code == "unsupported_parameter"
        assert param == f"tools[0].{key}"

    @pytest.mark.parametrize(("key", "value"), [("defer_loading", True), ("allowed_callers", ["code_execution"])])
    def test_an_openai_key_modelship_does_not_act_on_is_refused(self, key, value):
        code, param, _ = self._problem(**{key: value})
        assert (code, param) == ("unsupported_parameter", f"tools[0].{key}")

    @pytest.mark.parametrize("value", ["false", 0, 1])
    def test_defer_loading_is_not_coerced(self, value):
        code, param, _ = self._problem(defer_loading=value)
        assert (code, param) == ("invalid_type", "tools[0].defer_loading")

    def test_a_list_in_an_entry_is_an_array_of_strings(self):
        code, param, message = self._problem(allowed_tools={"tool_names": "roll"})
        assert (code, param) == ("invalid_type", "tools[0].allowed_tools.tool_names")
        assert message.endswith("expected an array of strings, but got a string instead.")

    def test_null_reads_as_unset(self):
        [server], _ = split_mcp_tools(
            [{"type": "mcp", "server_label": "s", "server_url": "https://x", "headers": None, "authorization": None}]
        )
        assert server.target.headers == {}

    def test_a_string_is_not_coerced_into_a_boolean_header_value(self):
        code, param, message = self._problem(headers={"a": 1})
        assert (code, param) == ("invalid_type", "tools[0].headers")
        assert message == "Invalid type for 'tools[0].headers': expected string, but got an integer instead."
