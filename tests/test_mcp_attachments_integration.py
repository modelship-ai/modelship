"""A picture an MCP tool returns, seen by a real vision model: through /v1/responses, the conversation that continues it
and a realtime session, which also goes on after a picture the engine can't decode."""

import base64

import pytest
import yaml
from mcp.server.mcpserver import Image, MCPServer
from websockets.sync.client import connect

from tests.conftest import MODEL_CONFIGS, RED_IMAGE_DATA_URI
from tests.test_mcp_integration import serve_mcp
from tests.test_realtime_integration import REALTIME, _say, _send, _text, _until

_PORT = 8942
_MODEL = MODEL_CONFIGS["chat-vlm-llama-server"]
_PIPELINE = {"name": "eyes", "type": "realtime", "realtime_config": {"llm": _MODEL["name"]}}
_COLOUR = "What color was the picture? Answer in one word."


@pytest.fixture(scope="module")
def camera_server():
    server = MCPServer("camera")

    @server.tool()
    def take_picture() -> Image:
        """Take a picture with the camera and return it."""
        return Image(data=base64.b64decode(RED_IMAGE_DATA_URI.partition(",")[2]), format="png")

    @server.tool()
    def take_broken_picture() -> Image:
        """Take a picture with the broken camera and return it."""
        return Image(data=b"not a picture", format="png")

    @server.tool()
    def take_webp_picture() -> Image:
        """Take a picture with the webp camera and return it."""
        return Image(data=b"RIFF", format="webp")

    with serve_mcp(server, _PORT) as url:
        yield url


@pytest.mark.integration
@pytest.mark.llama_server
class TestToolPictures:
    @pytest.fixture(autouse=True, scope="class")
    def _deploy(self, model_deployer, tmp_path_factory, camera_server):
        config = tmp_path_factory.mktemp("mcp-images") / "models.yaml"
        server = {"name": "camera", "url": camera_server, "require_approval": "never"}
        document = {
            "models": [{**_MODEL, "mcp_servers": ["camera"]}],
            "pipelines": [_PIPELINE],
            "mcp": {"servers": [server]},
        }
        config.write_text(yaml.dump(document))
        model_deployer.run("--config", str(config), "--reconcile", log_name="mcp-images")
        model_deployer.forget()
        yield
        model_deployer.deploy()

    def test_the_model_sees_it_and_so_does_a_continued_conversation(self, client):
        first = client.responses.create(
            model=_MODEL["name"],
            input="Call the take_picture tool once, then tell me what color the picture is.",
            temperature=0,
            max_output_tokens=256,
        )
        (call,) = [item for item in first.output if item.type == "mcp_call"]
        assert (call.name, call.error, call.output) == ("take_picture", None, "")
        assert "red" in first.output_text.lower(), first.output_text

        second = client.responses.create(
            model=_MODEL["name"],
            previous_response_id=first.id,
            input=_COLOUR,
            tool_choice="none",
            temperature=0,
            max_output_tokens=32,
        )
        assert "red" in second.output_text.lower(), second.output_text
        assert "base64" not in client.responses.retrieve(first.id).model_dump_json()

    def test_the_model_answers_after_a_format_its_engine_cannot_decode(self, client):
        resp = client.responses.create(
            model=_MODEL["name"],
            input="Call the take_webp_picture tool once, then say in one sentence whether you can see the picture.",
            temperature=0,
            max_output_tokens=256,
        )
        assert [item.name for item in resp.output if item.type == "mcp_call"][:1] == ["take_webp_picture"]
        assert resp.status == "completed"
        assert resp.output_text.strip()

    def test_a_realtime_session_sees_it(self):
        with connect(f"{REALTIME}?model=eyes", open_timeout=30) as ws:
            call = _picture_taken(ws, "take_picture")
            assert (call["error"], call["output"]) == (None, "")
            _say(ws, _COLOUR)
            answer = _answer(ws)
        assert answer["status"] == "completed"
        assert "red" in _text(answer).lower(), answer

    def test_a_realtime_session_goes_on_after_one_the_engine_cannot_decode(self):
        with connect(f"{REALTIME}?model=eyes", open_timeout=30) as ws:
            _picture_taken(ws, "take_broken_picture")
            failed = _answer(ws)
            _say(ws, "Say hello.")
            answer = _answer(ws)
        assert failed["status"] == "failed"
        assert answer["status"] == "completed"
        assert _text(answer)


def _picture_taken(ws, tool: str) -> dict:
    """The finished call of *tool*, which the model is asked to make once the session has listed the server."""
    while _until(ws, "conversation.item.done")[-1]["item"]["type"] != "mcp_list_tools":
        pass
    _say(ws, f"Call the {tool} tool once.")
    choice = {"type": "mcp", "server_label": "camera", "name": tool}
    _send(ws, {"type": "response.create", "response": {"tool_choice": choice}})
    events = _until(ws, "response.done")
    assert [event for event in events if event["type"] == "response.mcp_call_arguments.done"], events
    return _until(ws, "response.output_item.done")[-1]["item"]


def _answer(ws) -> dict:
    """The next response, which calls no tool."""
    _send(ws, {"type": "response.create", "response": {"tool_choice": "none"}})
    return _until(ws, "response.done")[-1]["response"]
