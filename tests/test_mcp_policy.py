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


class TestParse:
    """What OpenAI accepts and refuses, probed 2026-12-07 (``.claude/plans/mcp/responses-probes``)."""

    @pytest.mark.parametrize(
        ("allowed_tools", "require_approval"),
        [
            (None, None),
            (["roll"], "never"),
            (
                {"tool_names": ["roll"], "read_only": True},
                {"never": {"tool_names": ["roll"]}, "always": {"read_only": False}},
            ),
            ({"read_only": False}, {"never": {}}),
            ({}, {}),
            ({"tool_names": None}, {"never": None}),
            ({"read_only": None}, {"always": {"read_only": None, "tool_names": None}}),
        ],
    )
    def test_valid_shapes_pass(self, allowed_tools, require_approval):
        ToolPolicy.parse(allowed_tools, require_approval)

    def test_null_is_the_same_as_unset(self):
        policy = ToolPolicy.parse({"tool_names": None}, {"never": None})
        assert policy.filter([_tool("a")]) == [_tool("a")]
        assert policy.requires_approval(_tool("a")) is True

    @pytest.mark.parametrize(
        ("allowed_tools", "require_approval", "message"),
        [
            ("bogus", None, "unsupported 'allowed_tools' shape"),
            (7, None, "unsupported 'allowed_tools' shape"),
            # A list of non-strings would match no tool and filter everything out.
            ([1, 2], None, "'allowed_tools' must be a list of strings"),
            # A bare string would turn name matching into substring matching.
            ({"tool_names": "roll"}, None, "'allowed_tools.tool_names' must be a list of strings"),
            ({"tool_names": ["ok", 7]}, None, "'allowed_tools.tool_names' must be a list of strings"),
            ({"read_only": "false"}, None, "'allowed_tools.read_only' must be a boolean"),
            ({"read_only": 1}, None, "'allowed_tools.read_only' must be a boolean"),
            ({"tool_names": ["roll"], "foo": 1}, None, "unknown parameter 'allowed_tools.foo'"),
            (None, 123, "unsupported 'require_approval' shape"),
            (None, "sometimes", "unsupported 'require_approval' shape"),
            (None, ["roll"], "unsupported 'require_approval' shape"),
            (None, {"never": "bogus"}, "'require_approval.never' must be an object"),
            (None, {"never": {"tool_names": "roll"}}, "'require_approval.never.tool_names' must be a list of strings"),
            (None, {"always": {"read_only": 1}}, "'require_approval.always.read_only' must be a boolean"),
            (None, {"never": {}, "sometimes": {}}, "unknown parameter 'require_approval.sometimes'"),
            (None, {"never": {"tool_names": ["roll"], "foo": 1}}, "unknown parameter 'require_approval.never.foo'"),
            # OpenAI refuses the malformed bucket even when the other one names nothing.
            (
                None,
                {"never": {"tool_names": [""]}, "always": {"tool_names": "b"}},
                "'require_approval.always.tool_names' must be a list of strings",
            ),
            # allowed_tools is named first, as OpenAI does.
            ([1], {"never": "x"}, "'allowed_tools' must be a list of strings"),
        ],
    )
    def test_malformed_shapes_are_refused(self, allowed_tools, require_approval, message):
        with pytest.raises(ValueError) as exc_info:
            ToolPolicy.parse(allowed_tools, require_approval)
        assert str(exc_info.value) == message


class TestSameAllowedTools:
    @pytest.mark.parametrize(
        ("current", "stored", "same"),
        [
            (None, None, True),
            (["a"], ["a"], True),
            (["a"], ["b"], False),
            ({"tool_names": ["a"]}, {"tool_names": ["a"], "read_only": None}, True),
            ({"tool_names": ["a"]}, ["a"], False),
            (None, {"read_only": "bogus"}, False),
        ],
    )
    def test_compares_by_meaning(self, current, stored, same):
        assert ToolPolicy.parse(current).same_allowed_tools(stored) is same
