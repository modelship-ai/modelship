"""The `mcp` entries of a realtime session's `tools`: what is refused, and the redacted echo. No I/O."""

from modelship.infer.pipelines.realtime.mcp.config import check_tools, echoed
from modelship.openai.protocol.realtime import FunctionTool, McpTool

LIGHTS = FunctionTool(type="function", name="turn_on")


def _entry(**fields) -> McpTool:
    base = {"type": "mcp", "server_label": "home", "server_url": "https://ha.example/mcp", "require_approval": "never"}
    return McpTool.model_validate(base | fields)


class TestCheckTools:
    def test_function_tools_and_never_approved_servers_are_taken(self):
        assert check_tools([LIGHTS, _entry(), _entry(server_label="docs")], configured=()) is None

    def test_an_entry_by_its_label_alone_needs_no_approval_setting(self):
        assert check_tools([_entry(server_url=None, require_approval=None)], configured=()) is None

    def test_any_approval_setting_is_taken(self):
        filters = {"always": {"tool_names": ["a"]}, "never": {"tool_names": ["b"]}}
        for setting in ("always", "never", filters):
            assert check_tools([_entry(require_approval=setting)], configured=()) is None
            assert check_tools([_entry(server_url=None, require_approval=setting)], configured=()) is None

    def test_a_server_description_is_taken(self):
        assert check_tools([_entry(server_description="Use for the home.")], configured=()) is None

    def test_a_filter_must_name_its_tools(self):
        error = check_tools([_entry(require_approval={"never": {"read_only": True}})], configured=())
        assert error is not None
        assert (error.code, error.param) == (
            "missing_required_parameter",
            "session.tools[0].require_approval.never.tool_names",
        )

    def test_a_repeated_label_is_refused_at_the_tools(self):
        error = check_tools([_entry(), _entry()], configured=())
        assert error is not None
        assert (error.code, error.param) == ("invalid_value", "session.tools")
        assert error.message == "Duplicate MCP tool server_label 'home'. Each MCP tool must have a unique server_label."

    def test_the_param_names_the_entrys_position_among_all_the_tools(self):
        error = check_tools([LIGHTS, _entry(require_approval={"always": {"read_only": True}})], configured=())
        assert error is not None
        assert error.param == "session.tools[1].require_approval.always.tool_names"

    def test_a_configured_servers_name_is_refused_as_a_label(self):
        error = check_tools([_entry()], configured=["home"])
        assert error is not None
        assert (error.code, error.param) == ("invalid_value", "session.tools[0].server_label")


class TestEchoed:
    def test_credentials_are_redacted_and_the_bearer_shows_as_a_header(self):
        [echo] = echoed([_entry(authorization="tok", headers={"X-Room": "kitchen"})])
        assert isinstance(echo, McpTool)
        assert echo.authorization == "<redacted>"
        assert echo.headers == {"X-Room": "<redacted>", "Authorization": "<redacted>"}

    def test_an_entry_with_no_credentials_has_no_headers(self):
        [echo] = echoed([_entry()])
        assert isinstance(echo, McpTool)
        assert (echo.authorization, echo.headers) == (None, None)

    def test_the_entry_it_was_given_keeps_its_credentials(self):
        entry = _entry(authorization="tok")
        echoed([entry])
        assert entry.authorization == "tok"

    def test_function_tools_pass_through(self):
        assert echoed([LIGHTS]) == [LIGHTS]
