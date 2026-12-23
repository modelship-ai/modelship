"""Real-cluster integration test for server-side MCP tool execution: a real
deployed model (via the `mship_cluster`/`model_deployer` fixtures) that selects
a configured MCP server, an in-process one over plain-HTTP streamable HTTP, hits
/v1/responses with no `mcp` tool of its own. No mocking in this file."""

import asyncio
import contextlib
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

import httpx
import pytest
import uvicorn
from mcp.server.mcpserver import MCPServer

from tests.conftest import MODEL_CONFIGS, iter_sse_events

OPENAI_API_BASE = "http://localhost:8000/modelship/v1"
_PORT = 8934
_CHATTY_PORT = 8940

_TERMINAL_STATUSES = {"completed", "incomplete", "failed", "cancelled"}


def _poll_until_terminal(client, response_id: str, *, timeout_s: float = 60.0, interval_s: float = 0.5):
    """Poll `GET /v1/responses/{id}` (via the SDK) until `status` is terminal."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        resp = client.responses.retrieve(response_id)
        if resp.status in _TERMINAL_STATUSES:
            return resp
        time.sleep(interval_s)
    raise AssertionError(f"response {response_id} did not reach a terminal status within {timeout_s}s")


@contextlib.contextmanager
def serve_mcp(server: MCPServer, port: int, wrap: Callable[[Any], Any] | None = None) -> Iterator[str]:
    """Runs *server* over streamable HTTP on 127.0.0.1:*port* in a thread, its ASGI app passed through *wrap*
    when given; yields its URL."""
    app = server.streamable_http_app()
    uv_server = uvicorn.Server(
        uvicorn.Config(wrap(app) if wrap else app, host="127.0.0.1", port=port, log_level="warning")
    )
    thread = threading.Thread(target=lambda: asyncio.run(uv_server.serve()), daemon=True)
    thread.start()
    for _ in range(100):
        if uv_server.started:
            break
        threading.Event().wait(0.05)
    assert uv_server.started, "test MCP server failed to start"
    try:
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        uv_server.should_exit = True
        thread.join(timeout=5)


@pytest.fixture(scope="module")
def dice_server():
    server = MCPServer("dice")

    @server.tool()
    def roll(num_dice: int) -> str:
        """Roll num_dice six-sided dice and return the total."""
        return f"total: {num_dice * 3}"

    with serve_mcp(server, _PORT) as url:
        yield url


# The test exercises the gateway and the Responses app, not a loader: llama_server runs it on every variant.
_MODEL = MODEL_CONFIGS["chat-llama-server-plain"]


def _deploy_dice(model_deployer, dice_server: str, require_approval: str) -> None:
    """The model, selecting the configured server `dice`, whose tools need approval as *require_approval* says."""
    model = {**_MODEL, "mcp_servers": ["dice"]}
    server = {"name": "dice", "url": dice_server, "require_approval": require_approval}
    model_deployer.deploy_document([model], {"servers": [server]}, slug=f"dice-{require_approval}")


@pytest.mark.integration
@pytest.mark.llama_server
class TestMcpIntegration:
    """Real model + real MCP server, end to end through the actual gateway
    subprocess (mship deploy --reconcile), not the loop function directly."""

    @pytest.fixture(autouse=True, scope="class")
    def _deploy(self, model_deployer, dice_server):
        _deploy_dice(model_deployer, dice_server, "never")

    def test_model_discovers_and_calls_real_mcp_tool(self, client):
        resp = client.responses.create(
            model=_MODEL["name"],
            input="Use the roll tool to roll 2 dice, then tell me the total.",
            tool_choice="required",
            max_output_tokens=256,
        )

        assert resp.status in {"completed", "incomplete"}, resp.model_dump()
        types = [item.type for item in resp.output]
        assert "mcp_list_tools" in types
        assert "mcp_call" in types

        list_tools_item = next(item for item in resp.output if item.type == "mcp_list_tools")
        assert any(t.name == "roll" for t in list_tools_item.tools)

        mcp_call_item = next(item for item in resp.output if item.type == "mcp_call")
        assert mcp_call_item.name == "roll"
        assert mcp_call_item.status == "completed"
        assert mcp_call_item.output == "total: 6"
        assert mcp_call_item.server_label == "dice"

        assert resp.output_text.strip()

    def test_a_call_past_max_tool_calls_is_refused_and_the_model_answers(self, client):
        resp = client.responses.create(
            model=_MODEL["name"],
            input="Use the roll tool to roll 2 dice, then use it again to roll 3 dice. Then tell me each total.",
            tool_choice="required",
            max_tool_calls=1,
            temperature=0,
            max_output_tokens=512,
        )

        assert [item.type for item in resp.output].count("mcp_call") == 1, resp.output
        assert resp.status == "completed", resp.incomplete_details
        assert resp.output_text.strip()

    def test_streaming_model_discovers_and_calls_real_mcp_tool(self, client):
        stream = client.responses.create(
            model=_MODEL["name"],
            input="Use the roll tool to roll 3 dice, then tell me the total.",
            tool_choice="required",
            max_output_tokens=256,
            stream=True,
        )

        types: list[str] = []
        arg_deltas: list[str] = []
        completed = None
        for event in stream:
            types.append(event.type)
            if event.type == "response.mcp_call_arguments.delta":
                arg_deltas.append(event.delta)
            elif event.type == "response.completed":
                completed = event.response

        assert types[0] == "response.created"
        assert "response.mcp_list_tools.completed" in types
        assert "response.mcp_call.completed" in types
        assert completed is not None
        mcp_call_item = next(item for item in completed.output if item.type == "mcp_call")
        assert mcp_call_item.output == "total: 9"
        assert "".join(arg_deltas) == mcp_call_item.arguments

    def test_require_approval_round_trip_via_previous_response_id(self, client, model_deployer, dice_server):
        _deploy_dice(model_deployer, dice_server, "always")
        try:
            self._approval_round_trip(client)
        finally:
            _deploy_dice(model_deployer, dice_server, "never")

    def _approval_round_trip(self, client):
        first = client.responses.create(
            model=_MODEL["name"],
            input="Use the roll tool to roll 2 dice, then tell me the total.",
            tool_choice="required",
            max_output_tokens=256,
        )
        assert first.status == "completed"
        approval_items = [item for item in first.output if item.type == "mcp_approval_request"]
        assert approval_items, f"expected an mcp_approval_request, got {[i.type for i in first.output]}"
        approval = approval_items[0]
        assert approval.name == "roll"

        second = client.responses.create(
            model=_MODEL["name"],
            previous_response_id=first.id,
            input=[{"type": "mcp_approval_response", "approval_request_id": approval.id, "approve": True}],
            max_output_tokens=256,
        )
        assert second.status in {"completed", "incomplete"}
        mcp_call_items = [item for item in second.output if item.type == "mcp_call"]
        assert mcp_call_items, f"expected an mcp_call after approval, got {[i.type for i in second.output]}"
        assert mcp_call_items[0].status == "completed"
        assert mcp_call_items[0].output == "total: 6"
        assert mcp_call_items[0].approval_request_id == approval.id

    def test_background_mode_completes_with_real_tool_execution(self, client):
        resp = client.responses.create(
            model=_MODEL["name"],
            input="Use the roll tool to roll 2 dice, then tell me the total.",
            tool_choice="required",
            max_output_tokens=256,
            background=True,
        )
        assert resp.status in {"queued", "in_progress"}
        assert resp.background is True

        completed = _poll_until_terminal(client, resp.id)
        assert completed.status in {"completed", "incomplete"}, completed.model_dump()
        types = [item.type for item in completed.output]
        assert "mcp_list_tools" in types
        assert "mcp_call" in types
        mcp_call_item = next(item for item in completed.output if item.type == "mcp_call")
        assert mcp_call_item.status == "completed"
        assert mcp_call_item.output == "total: 6"
        assert completed.output_text.strip()

    def test_background_mode_cancel_mid_flight_stays_cancelled(self, client):
        # No poll delay: gives the cancel a window before the turn finishes on its own.
        resp = client.responses.create(
            model=_MODEL["name"],
            input="Use the roll tool to roll 2 dice, then tell me the total.",
            tool_choice="required",
            max_output_tokens=256,
            background=True,
        )
        cancelled = client.responses.cancel(resp.id)
        assert cancelled.status in {"cancelled", "completed", "incomplete"}
        if cancelled.status != "cancelled":
            pytest.skip("generation finished before the cancel request landed")

        # Give the drain task a moment to wind down, then confirm the status sticks —
        # the MCP loop's own turn-completion write must not clobber the cancel.
        final = _poll_until_terminal(client, resp.id, timeout_s=10)
        assert final.status == "cancelled"

    def test_unreachable_mcp_server_fails_the_response(self):
        response = httpx.post(
            f"{OPENAI_API_BASE}/responses",
            json={
                "model": _MODEL["name"],
                "input": "roll some dice",
                "tools": [{"type": "mcp", "server_label": "far", "server_url": "https://127.0.0.1:1/mcp"}],
            },
            timeout=60,
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["status"] == "failed"
        assert "far" in body["error"]["message"]


# a context the prompt below overflows, so the model refuses it once the response has begun
_SMALL_CONTEXT = {
    **_MODEL,
    "name": "chat-llama-server-small-context",
    "llama_server_config": {**_MODEL["llama_server_config"], "n_ctx": 4096},
    "mcp_servers": ["dice"],
}


@pytest.mark.integration
@pytest.mark.llama_server
class TestMcpRefusalIntegration:
    """A model's refusal once a streamed response has begun, through the real gateway and Responses app."""

    @pytest.fixture(autouse=True, scope="class")
    def _deploy(self, model_deployer, dice_server):
        server = {"name": "dice", "url": dice_server, "require_approval": "never"}
        model_deployer.deploy_document([_SMALL_CONTEXT], {"servers": [server]}, slug="dice-small-context")

    def test_a_refusal_after_the_listing_ends_with_an_error_event_then_response_failed(self):
        """A streamed response has begun once its tools are listed, so the model's refusal of an over-long prompt
        ends it the way OpenAI ends one: an `error` event, then `response.failed` one sequence number on."""
        with httpx.stream(
            "POST",
            f"{OPENAI_API_BASE}/responses",
            json={
                "model": _SMALL_CONTEXT["name"],
                "input": "The quick brown fox jumps over the lazy dog. " * 1000,
                "max_output_tokens": 64,
                "stream": True,
            },
            timeout=120,
        ) as response:
            assert response.status_code == 200, response.read()
            events = list(iter_sse_events(response.iter_lines()))

        types = [e["type"] for e in events]
        assert types[0] == "response.created"
        assert "response.mcp_list_tools.completed" in types
        assert types[-2:] == ["error", "response.failed"]
        error, failed = events[-2:]
        assert failed["sequence_number"] == error["sequence_number"] + 1
        assert failed["response"]["status"] == "failed"
        assert error["error"]["code"] == failed["response"]["error"]["code"]
        assert error["error"]["message"] == failed["response"]["error"]["message"]


# a long note the server gives every client: about 600 prompt tokens or more, however the model's tokenizer splits it
_NOTES = " ".join(f"note{i}" for i in range(300))
_PROMPT_TOKENS_OF_NOTES = 500


@pytest.fixture(scope="module")
def chatty_server():
    """A server whose own `instructions` are a long note, so what reaches the model shows in its prompt tokens."""
    server = MCPServer("chatty", instructions=_NOTES)

    @server.tool()
    def roll(num_dice: int) -> str:
        """Roll num_dice six-sided dice and return the total."""
        return f"total: {num_dice * 3}"

    with serve_mcp(server, _CHATTY_PORT) as url:
        yield url


def _deploy_chatty(model_deployer, chatty_server: str) -> None:
    """The model, selecting the configured server `chatty`, which has a description of its own too."""
    model = {**_MODEL, "mcp_servers": ["chatty"]}
    server = {"name": "chatty", "url": chatty_server, "require_approval": "never", "description": "Rolls dice."}
    model_deployer.deploy_document([model], {"servers": [server]}, slug="chatty")


@pytest.mark.integration
@pytest.mark.llama_server
class TestMcpServerInstructionsReachTheModel:
    """A configured server's own `instructions` (from its handshake) and `description` go into the model's prompt, in
    the response that lists the server and in one that reuses the stored listing."""

    @pytest.fixture(autouse=True, scope="class")
    def _deploy(self, model_deployer, chatty_server):
        _deploy_chatty(model_deployer, chatty_server)

    def test_the_servers_instructions_are_in_the_prompt_and_in_a_continued_conversation(self, client):
        first = client.responses.create(
            model=_MODEL["name"], input="Say hello.", tool_choice="none", max_output_tokens=32
        )
        assert first.status in {"completed", "incomplete"}, first.model_dump()
        assert first.usage is not None and first.usage.input_tokens > _PROMPT_TOKENS_OF_NOTES

        second = client.responses.create(
            model=_MODEL["name"],
            previous_response_id=first.id,
            input="Say hello again.",
            tool_choice="none",
            max_output_tokens=32,
        )
        assert second.status in {"completed", "incomplete"}, second.model_dump()
        # the stored listing is reused, so the notes come from the conversation's state, not from a new listing
        assert "mcp_list_tools" not in [item.type for item in second.output]
        assert second.usage is not None and second.usage.input_tokens > _PROMPT_TOKENS_OF_NOTES

    def test_a_server_without_instructions_adds_none(self, client, model_deployer, dice_server, chatty_server):
        _deploy_dice(model_deployer, dice_server, "never")
        try:
            resp = client.responses.create(
                model=_MODEL["name"], input="Say hello.", tool_choice="none", max_output_tokens=32
            )
            assert resp.usage is not None and resp.usage.input_tokens < _PROMPT_TOKENS_OF_NOTES
        finally:
            _deploy_chatty(model_deployer, chatty_server)
