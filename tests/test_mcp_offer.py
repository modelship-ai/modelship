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
            {"type": "function", "name": "x", "description": "Does x.", "parameters": {"type": "object"}},
            {"type": "function", "name": "y", "description": None, "parameters": {"type": "object"}},
        ]

    def test_an_empty_offer_offers_nothing(self):
        assert McpOffer().functions() == []


class TestDecide:
    def test_a_name_no_server_offers_is_the_clients(self):
        assert _offer((_server("a"), [_tool("x")])).decide("other", complete=True) == ForClient()

    def test_a_call_that_needs_no_approval_runs_on_its_server(self):
        server = _server("a")
        assert _offer((server, [_tool("x")])).decide("x", complete=True) == Run(server)

    def test_a_call_that_needs_approval_asks(self):
        server = _server("a", require_approval="always")
        assert _offer((server, [_tool("x")])).decide("x", complete=True) == Ask(server)

    def test_a_call_the_model_cut_off_is_cut_off_whatever_its_approval(self):
        server = _server("a", require_approval="always")
        assert _offer((server, [_tool("x")])).decide("x", complete=False) == CutOff(server)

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

    def test_a_client_server_can_not_answer_for_a_configured_one(self):
        offer = _offer((_server("a"), [_tool("x")]))
        assert offer.approved("a", "x", configured=True) is None

    def test_a_configured_server_runs_its_approved_call(self):
        server = _configured("home")
        assert _offer((server, [_tool("x")])).approved("home", "x", configured=True) is server


class TestCollision:
    def test_no_collision_is_fine(self):
        assert _offer((_server("a"), [_tool("x")]), (_server("b"), [_tool("y")])).collision([]) is None

    def test_a_server_may_offer_a_name_once(self):
        assert _offer((_server("a"), [_tool("x")])).collision([{"type": "function", "name": "y"}]) is None

    def test_two_servers_exposing_same_name_collide(self):
        offer = _offer((_server("a"), [_tool("x")]), (_server("b"), [_tool("x")]))
        assert offer.collision([]) == Collision("tool name 'x' is exposed by both 'a' and 'b'.")

    def test_collision_with_client_tool(self):
        offer = _offer((_server("a"), [_tool("x")]))
        assert offer.collision([{"type": "function", "name": "x"}]) == Collision(
            "tool name 'x' from server 'a' collides with a client tool."
        )

    def test_a_client_function_never_shadows_a_configured_tool(self):
        offer = _offer((_configured("home"), [_tool("roll_3")]))
        assert offer.collision([{"type": "function", "name": "roll_3"}]) == Collision(
            "tool name 'roll_3' of configured server 'home' collides with a client function tool of that name."
        )

    def test_a_client_server_never_shadows_a_configured_tool(self):
        offer = _offer((_server("mine"), [_tool("roll_3")]), (_configured("home"), [_tool("roll_3")]))
        assert offer.collision([]) == Collision(
            "tool name 'roll_3' of configured server 'home' collides with client server 'mine' of that name."
        )

    def test_two_configured_servers_offering_one_name_are_the_operators_to_fix(self):
        offer = _offer((_configured("a"), [_tool("x")]), (_configured("b"), [_tool("x")]))
        collision = offer.collision([])
        assert collision is not None and collision.operator
        assert "declined_tools" in collision.message
