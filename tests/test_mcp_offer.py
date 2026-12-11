"""Tests for modelship.openai.mcp.offer: the tools a response offers its model, what a call of one becomes, and the
name clashes that refuse the response. No I/O."""

from modelship.openai.mcp.offer import Ask, Collision, CutOff, ForClient, McpOffer, Run
from modelship.openai.mcp.policy import ToolPolicy
from modelship.openai.mcp.servers import ClientTarget, Configured, McpServer
from modelship.openai.protocol.responses.schemas import McpListToolsTool


def _tool(name: str, *, description: str | None = None) -> McpListToolsTool:
    return McpListToolsTool(name=name, input_schema={"type": "object"}, description=description)


def _server(label: str, *, require_approval: str = "never") -> McpServer:
    policy = ToolPolicy.parse(require_approval=require_approval)
    return McpServer(label=label, target=ClientTarget(f"http://{label}"), policy=policy)


def _configured(label: str) -> McpServer:
    return McpServer(label=label, target=ClientTarget(f"http://{label}"), configured=Configured(fingerprint="f"))


def _offer(*servers: tuple[McpServer, list[McpListToolsTool]]) -> McpOffer:
    offer = McpOffer()
    for server, tools in servers:
        offer.add(server, tools)
    return offer


class TestFunctions:
    def test_each_offered_tool_is_a_function_the_model_may_call(self):
        offer = _offer((_server("a"), [_tool("x", description="Does x.")]), (_server("b"), [_tool("y")]))
        assert offer.functions() == [
            {"type": "function", "name": "mcp_a__x", "description": "Does x.", "parameters": {"type": "object"}},
            {"type": "function", "name": "mcp_b__y", "description": None, "parameters": {"type": "object"}},
        ]

    def test_an_empty_offer_offers_nothing(self):
        assert McpOffer().functions() == []

    def test_two_servers_may_offer_a_tool_of_one_name(self):
        offer = _offer((_server("a"), [_tool("x")]), (_server("b"), [_tool("x")]))
        assert [f["name"] for f in offer.functions()] == ["mcp_a__x", "mcp_b__x"]
        assert offer.collision([]) is None


def _described(label: str, description: str | None) -> McpServer:
    return McpServer(label=label, target=ClientTarget(f"http://{label}"), description=description)


class TestInstructions:
    def test_without_a_description_the_instructions_are_untouched(self):
        offer = _offer((_server("a"), [_tool("x")]))
        assert offer.instructions("Be brief.") == "Be brief."
        assert offer.instructions(None) is None

    def test_each_described_server_follows_the_instructions_in_the_order_it_was_added(self):
        offer = _offer(
            (_described("a", "Use for lights."), [_tool("x")]),
            (_described("b", "Use for media."), [_tool("y")]),
            (_described("c", None), [_tool("z")]),
        )
        assert offer.instructions("Be brief.") == (
            "Be brief.\n\nAbout the MCP servers whose tools you can call:\n\n"
            "[a] tools named mcp_a__*\nUse for lights.\n\n[b] tools named mcp_b__*\nUse for media."
        )

    def test_the_block_stands_alone_without_instructions(self):
        offer = _offer((_described("a", "Use for lights."), [_tool("x")]))
        assert offer.instructions(None) == (
            "About the MCP servers whose tools you can call:\n\n[a] tools named mcp_a__*\nUse for lights."
        )

    def test_the_servers_own_instructions_come_before_its_description(self):
        offer = McpOffer()
        offer.add(_described("a", "Use for lights."), [_tool("x")], "Look up a name first.")
        assert offer.instructions("Be brief.") == (
            "Be brief.\n\nAbout the MCP servers whose tools you can call:\n\n"
            "[a] tools named mcp_a__*\nLook up a name first.\n\nUse for lights."
        )

    def test_a_server_with_only_instructions_gets_its_block(self):
        offer = McpOffer()
        offer.add(_server("a"), [_tool("x")], "Look up a name first.")
        offer.add(_server("b"), [_tool("y")])
        assert offer.instructions(None) == (
            "About the MCP servers whose tools you can call:\n\n[a] tools named mcp_a__*\nLook up a name first."
        )

    def test_instructions_of_a_server_that_offers_no_tool_are_left_out(self):
        offer = McpOffer()
        offer.add(_server("a"), [], "Look up a name first.")
        assert offer.instructions("Be brief.") == "Be brief."

    def test_a_server_that_offers_no_tool_says_nothing(self):
        offer = _offer((_described("a", "Use for lights."), []))
        assert offer.instructions("Be brief.") == "Be brief."

    def test_the_text_is_the_same_each_time(self):
        offer = _offer((_described("a", "Use for lights."), [_tool("x")]))
        assert offer.instructions("Be brief.") == offer.instructions("Be brief.")


class TestDecide:
    def test_a_name_no_server_offers_is_the_clients(self):
        assert _offer((_server("a"), [_tool("x")])).decide("other", complete=True) == ForClient()

    def test_a_tools_bare_name_is_the_clients(self):
        assert _offer((_server("a"), [_tool("x")])).decide("x", complete=True) == ForClient()

    def test_a_call_that_needs_no_approval_runs_on_its_server(self):
        server = _server("a")
        assert _offer((server, [_tool("x")])).decide("mcp_a__x", complete=True) == Run(server, "x")

    def test_a_call_that_needs_approval_asks(self):
        server = _server("a", require_approval="always")
        assert _offer((server, [_tool("x")])).decide("mcp_a__x", complete=True) == Ask(server, "x")

    def test_a_call_the_model_cut_off_is_cut_off_whatever_its_approval(self):
        server = _server("a", require_approval="always")
        assert _offer((server, [_tool("x")])).decide("mcp_a__x", complete=False) == CutOff(server, "x")

    def test_a_cut_off_call_of_an_unknown_name_is_still_the_clients(self):
        assert McpOffer().decide("x", complete=False) == ForClient()


class TestApproved:
    def test_the_server_that_asked_runs_its_approved_call(self):
        server = _server("a")
        assert _offer((server, [_tool("x")])).approved("a", "x", configured=False) is server

    def test_a_tool_the_server_no_longer_offers_has_no_server(self):
        assert _offer((_server("a"), [_tool("y")])).approved("a", "x", configured=False) is None

    def test_a_tool_now_offered_by_another_server_has_no_server(self):
        assert _offer((_server("b"), [_tool("x")])).approved("a", "x", configured=False) is None

    def test_a_server_whose_function_name_runs_together_with_another_s_can_not_answer_for_it(self):
        offer = _offer((_server("a_"), [_tool("x")]))
        assert offer.approved("a", "_x", configured=False) is None

    def test_a_client_server_can_not_answer_for_a_configured_one(self):
        offer = _offer((_server("a"), [_tool("x")]))
        assert offer.approved("a", "x", configured=True) is None

    def test_a_configured_server_runs_its_approved_call(self):
        server = _configured("home")
        assert _offer((server, [_tool("x")])).approved("home", "x", configured=True) is server


class TestCollision:
    def test_no_collision_is_fine(self):
        assert _offer((_server("a"), [_tool("x")]), (_server("b"), [_tool("y")])).collision([]) is None

    def test_a_client_function_may_share_a_tools_bare_name(self):
        offer = _offer((_server("a"), [_tool("x")]))
        assert offer.collision([{"type": "function", "name": "x"}]) is None

    def test_a_client_function_named_like_a_tool_collides(self):
        offer = _offer((_server("a"), [_tool("x")]))
        assert offer.collision([{"type": "function", "name": "mcp_a__x"}]) == Collision(
            "tool name 'mcp_a__x' from server 'a' collides with a client tool."
        )

    def test_labels_and_tool_names_that_run_together_collide(self):
        offer = _offer((_server("a"), [_tool("_x")]), (_server("a_"), [_tool("x")]))
        assert offer.collision([]) == Collision("tool name 'mcp_a___x' is exposed by both 'a' and 'a_'.")

    def test_a_client_function_named_like_a_configured_tool_never_shadows_it(self):
        offer = _offer((_configured("home"), [_tool("roll_3")]))
        assert offer.collision([{"type": "function", "name": "mcp_home__roll_3"}]) == Collision(
            "tool name 'mcp_home__roll_3' of configured server 'home' collides with a client function tool of that "
            "name."
        )

    def test_two_configured_servers_that_run_together_are_the_operators_to_fix(self):
        offer = _offer((_configured("a"), [_tool("_x")]), (_configured("a_"), [_tool("x")]))
        collision = offer.collision([])
        assert collision is not None and collision.operator
        assert "declined_tools" in collision.message
