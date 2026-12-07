"""Tests for modelship.openai.mcp.policy: which of a server's tools the model sees
and which need approval. Malformed shapes are refused by ``validate``; the 400s
they become are in test_mcp_spec.py."""

import pytest

from modelship.openai.mcp.policy import ToolPolicy
from modelship.openai.protocol.responses.schemas import McpListToolsTool


def _tool(name: str, *, read_only: bool = False) -> McpListToolsTool:
    annotations = {"readOnlyHint": True} if read_only else None
    return McpListToolsTool(name=name, input_schema={"type": "object"}, annotations=annotations)


class TestFilter:
    def test_no_allowed_tools_returns_all(self):
        tools = [_tool("a"), _tool("b")]
        assert ToolPolicy().filter(tools) == tools

    def test_list_form_filters_by_name(self):
        assert [t.name for t in ToolPolicy(allowed_tools=["a"]).filter([_tool("a"), _tool("b")])] == ["a"]

    def test_dict_tool_names_form(self):
        policy = ToolPolicy(allowed_tools={"tool_names": ["b"]})
        assert [t.name for t in policy.filter([_tool("a"), _tool("b")])] == ["b"]

    def test_dict_read_only_form(self):
        policy = ToolPolicy(allowed_tools={"read_only": True})
        assert [t.name for t in policy.filter([_tool("a", read_only=True), _tool("b")])] == ["a"]


class TestRequiresApproval:
    def test_unset_defaults_to_always(self):
        assert ToolPolicy().requires_approval(_tool("a")) is True

    def test_explicit_always(self):
        assert ToolPolicy(require_approval="always").requires_approval(_tool("a")) is True

    def test_explicit_never(self):
        assert ToolPolicy(require_approval="never").requires_approval(_tool("a")) is False

    def test_dict_never_tool_names(self):
        policy = ToolPolicy(require_approval={"never": {"tool_names": ["a"]}})
        assert policy.requires_approval(_tool("a")) is False
        assert policy.requires_approval(_tool("b")) is True

    def test_dict_always_tool_names(self):
        policy = ToolPolicy(require_approval={"always": {"tool_names": ["a"]}})
        assert policy.requires_approval(_tool("a")) is True
        # Tools not named in either bucket still require approval.
        assert policy.requires_approval(_tool("b")) is True

    def test_dict_never_read_only(self):
        policy = ToolPolicy(require_approval={"never": {"read_only": True}})
        assert policy.requires_approval(_tool("a", read_only=True)) is False
        assert policy.requires_approval(_tool("b")) is True


class TestValidate:
    @pytest.mark.parametrize(
        "policy",
        [
            ToolPolicy(),
            ToolPolicy(allowed_tools=["roll"], require_approval="never"),
            ToolPolicy(
                allowed_tools={"tool_names": ["roll"], "read_only": True},
                require_approval={"never": {"tool_names": ["roll"]}, "always": {"read_only": False}},
            ),
            ToolPolicy(allowed_tools={"read_only": False}, require_approval={"never": {}}),
        ],
    )
    def test_valid_shapes_pass(self, policy):
        policy.validate()

    @pytest.mark.parametrize(
        ("policy", "message"),
        [
            (ToolPolicy(allowed_tools="bogus"), "unsupported 'allowed_tools' shape"),
            # A list of non-strings would match no tool and filter everything out.
            (ToolPolicy(allowed_tools=[1, 2]), "'allowed_tools' must be a list of strings"),
            # A bare string would turn name matching into substring matching.
            (ToolPolicy(allowed_tools={"tool_names": "roll"}), "'allowed_tools.tool_names' must be a list of strings"),
            (ToolPolicy(allowed_tools={"read_only": "false"}), "'allowed_tools.read_only' must be a boolean"),
            (ToolPolicy(require_approval=123), "unsupported 'require_approval' shape"),
            (ToolPolicy(require_approval={"never": "bogus"}), "'require_approval.never' must be an object"),
            (
                ToolPolicy(require_approval={"never": {"tool_names": "roll"}}),
                "'require_approval.never.tool_names' must be a list of strings",
            ),
            (
                ToolPolicy(require_approval={"always": {"read_only": 1}}),
                "'require_approval.always.read_only' must be a boolean",
            ),
        ],
    )
    def test_malformed_shapes_are_refused(self, policy, message):
        with pytest.raises(ValueError) as exc_info:
            policy.validate()
        assert str(exc_info.value) == message
