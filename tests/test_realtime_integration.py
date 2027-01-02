"""Pipelines on a real cluster: deployed with their models, listed in /v1/models, opening a /v1/realtime session,
a text conversation the pipeline's LLM answers, a spoken turn its stt model transcribes, and spoken answers its tts
model says. `test_realtime_session.py` and the deploy unit tests cover the same logic against fakes."""

import base64
import difflib
import io
import json
import re
import time
import wave

import httpx
import pytest
import yaml
from websockets.exceptions import ConnectionClosed
from websockets.frames import CloseCode
from websockets.sync.client import connect

from modelship.infer.pipelines.realtime.codecs import to_pcm16
from modelship.utils.config_schema import parse_pipeline
from tests.conftest import GATEWAY_APP, MODEL_CONFIGS, kill_replicas, serve_apps, wait_replaced
from tests.test_client_disconnect_integration import LLAMA, MAX_TOKENS, PROMPT, _llama_processing
from tests.test_cluster_join import _poll
from tests.test_mcp_integration import serve_mcp

OPENAI_API_BASE = "http://localhost:8000/modelship/v1"
REALTIME = "ws://localhost:8000/modelship/v1/realtime"

STT = MODEL_CONFIGS["stt-cpp-model"]
VOICE = {
    "name": "voice",
    "type": "realtime",
    "realtime_config": {"stt": STT["name"], "session_defaults": {"instructions": "Be brief."}},
}
GHOST = {"name": "ghost", "type": "realtime", "realtime_config": {"stt": "not-deployed"}}
LLM = MODEL_CONFIGS["chat-llama-server-plain"]
CHAT = {
    "name": "chat",
    "type": "realtime",
    "realtime_config": {"llm": LLM["name"], "session_defaults": {"instructions": "Answer in one short sentence."}},
}
TTS = MODEL_CONFIGS["tts-model"]
# The MCP tests force a tool call, which Qwen3.5 ignores on llama-server.
FORCING_LLM = MODEL_CONFIGS["forced-tools-llama-server"]
FORCING_CHAT = {
    **CHAT,
    "realtime_config": {**CHAT["realtime_config"], "llm": FORCING_LLM["name"]},
}


def _app(raw: dict) -> str:
    return parse_pipeline(raw).deployment_name("modelship")


def _listed() -> dict[str, str]:
    models = httpx.get(f"{OPENAI_API_BASE}/models", timeout=10).json()["data"]
    return {card["id"]: card["owned_by"] for card in models}


def _first_event(query: str) -> dict:
    with connect(f"{REALTIME}{query}", open_timeout=30) as ws:
        return json.loads(ws.recv(timeout=30))


@pytest.mark.integration
class TestPipelines:
    @pytest.fixture(autouse=True, scope="class")
    def _deploy(self, model_deployer, tmp_path_factory):
        config = tmp_path_factory.mktemp("realtime") / "models.yaml"
        config.write_text(yaml.dump({"models": [STT], "pipelines": [VOICE, GHOST]}))
        model_deployer.run("--config", str(config), "--reconcile", log_name="realtime-pipelines")
        model_deployer.forget()
        yield
        model_deployer.deploy()

    def test_each_pipeline_has_its_app(self):
        apps = serve_apps()
        assert apps[_app(VOICE)]["status"] == "RUNNING"
        assert apps[_app(GHOST)]["status"] == "RUNNING"

    def test_models_lists_the_pipelines_beside_the_models(self):
        listed = _listed()
        assert listed[STT["name"]] == "modelship"
        assert listed["voice"] == "modelship-pipeline"

    def test_a_session_opens_on_a_pipeline_with_its_defaults(self):
        event = _first_event("?model=voice")
        assert event["type"] == "session.created"
        assert event["session"]["type"] == "transcription"
        assert event["session"]["instructions"] == "Be brief."

    def test_a_session_updates(self):
        with connect(f"{REALTIME}?model=voice", open_timeout=30) as ws:
            ws.recv(timeout=30)
            ws.send(json.dumps({"type": "session.update", "session": {"instructions": "Be terse."}}))
            event = json.loads(ws.recv(timeout=30))
        assert event["type"] == "session.updated"
        assert event["session"]["instructions"] == "Be terse."

    def test_a_pipeline_whose_model_is_missing_deploys_and_its_session_is_refused(self):
        event = _first_event("?model=ghost")
        assert event["type"] == "error"
        assert "uses model 'not-deployed'" in event["error"]["message"]

    def test_a_reconcile_without_the_pipelines_removes_them(self, model_deployer):
        model_deployer.deploy(STT["name"])
        assert _app(VOICE) not in serve_apps()
        assert "voice" not in _listed()
        assert _first_event("?model=voice")["error"]["code"] == "model_not_found"


def _closed_with(ws, timeout: float) -> int | None:
    """The close code *ws* gets within *timeout* seconds, reading past any events: 1006 for a connection dropped without
    a close frame, None while it stays open."""
    end = time.monotonic() + timeout
    try:
        while (left := end - time.monotonic()) > 0:
            ws.recv(timeout=left)
    except ConnectionClosed as closed:
        return closed.rcvd.code if closed.rcvd else CloseCode.ABNORMAL_CLOSURE
    except TimeoutError:
        pass
    return None


# Serve stops a deleted pipeline's replica after its graceful shutdown timeout (20 s), and the session it held ends then.
_SESSION_ENDS_S = 90


@pytest.mark.integration
class TestSessionsOfADeletedPipeline:
    """A session on a pipeline that is replaced or removed is closed when its replica goes, and a new one opens on
    what replaced it."""

    def _deploy(self, model_deployer, tmp_path_factory, pipelines: list[dict], name: str, *args: str) -> None:
        config = tmp_path_factory.mktemp(name) / "models.yaml"
        config.write_text(yaml.dump({"models": [STT], "pipelines": pipelines}))
        model_deployer.run("--config", str(config), *args, log_name=name)

    @pytest.fixture(autouse=True)
    def _voice(self, model_deployer, tmp_path_factory):
        self._deploy(model_deployer, tmp_path_factory, [VOICE], "realtime-deleted", "--reconcile")
        model_deployer.forget()
        yield
        model_deployer.deploy()

    def test_a_session_on_a_replaced_pipeline_is_closed_and_a_new_one_opens_on_the_replacement(
        self, model_deployer, tmp_path_factory
    ):
        with connect(f"{REALTIME}?model=voice", open_timeout=30) as ws:
            assert json.loads(ws.recv(timeout=30))["type"] == "session.created"
            terse = {
                **VOICE,
                "realtime_config": {**VOICE["realtime_config"], "session_defaults": {"instructions": "Be terse."}},
            }
            self._deploy(model_deployer, tmp_path_factory, [terse], "realtime-replaced")
            assert _closed_with(ws, _SESSION_ENDS_S) == 1011
        event = _first_event("?model=voice")
        assert (event["type"], event["session"]["instructions"]) == ("session.created", "Be terse.")

    def test_a_session_on_a_removed_pipeline_is_closed(self, model_deployer, tmp_path_factory):
        with connect(f"{REALTIME}?model=voice", open_timeout=30) as ws:
            assert json.loads(ws.recv(timeout=30))["type"] == "session.created"
            self._deploy(model_deployer, tmp_path_factory, [], "realtime-removed", "--reconcile")
            assert _closed_with(ws, _SESSION_ENDS_S) == 1011


def _until(ws, kind: str) -> list[dict]:
    """Events up to and including the first of *kind*."""
    events = []
    while True:
        events.append(json.loads(ws.recv(timeout=120)))
        if events[-1]["type"] == kind:
            return events


def _send(ws, event: dict) -> None:
    ws.send(json.dumps(event))


def _say(ws, text: str) -> None:
    item = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}
    _send(ws, {"type": "conversation.item.create", "item": item})
    _until(ws, "conversation.item.done")


def _text(response: dict) -> str:
    messages = [item for item in response["output"] if item["type"] == "message"]
    return "".join(part["text"] for item in messages for part in item["content"])


LIGHTS = {
    "type": "function",
    "name": "turn_on",
    "description": "Turns a room's lights on.",
    "parameters": {"type": "object", "properties": {"room": {"type": "string"}}, "required": ["room"]},
}


@pytest.mark.integration
class TestTextConversation:
    @pytest.fixture(autouse=True, scope="class")
    def _deploy(self, model_deployer, tmp_path_factory):
        config = tmp_path_factory.mktemp("realtime-chat") / "models.yaml"
        config.write_text(yaml.dump({"models": [LLM], "pipelines": [CHAT]}))
        model_deployer.run("--config", str(config), "--reconcile", log_name="realtime-chat")
        model_deployer.forget()
        yield
        model_deployer.deploy()

    @pytest.fixture
    def ws(self):
        with connect(f"{REALTIME}?model=chat", open_timeout=30) as ws:
            _until(ws, "session.created")
            yield ws

    def test_the_answer_streams_as_text_and_the_next_turn_sees_it(self, ws):
        _say(ws, "My name is Ada.")
        _send(ws, {"type": "response.create"})
        events = _until(ws, "response.done")
        first = events[-1]["response"]
        deltas = "".join(event["delta"] for event in events if event["type"] == "response.output_text.delta")
        _say(ws, "What is my name?")
        _send(ws, {"type": "response.create"})
        second = _until(ws, "response.done")[-1]["response"]
        assert (first["status"], second["status"]) == ("completed", "completed")
        assert deltas and deltas == _text(first)
        assert "ada" in _text(second).lower(), _text(second)
        assert second["usage"]["input_tokens"] > first["usage"]["input_tokens"]

    def test_an_out_of_band_answer_stays_out_of_the_conversation(self, ws):
        hello = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Say hello."}]}
        _send(ws, {"type": "response.create", "response": {"conversation": "none", "input": [hello]}})
        events = _until(ws, "response.done")
        assert not [event for event in events if event["type"].startswith("conversation.")]
        assert events[-1]["response"]["conversation_id"] is None
        assert _text(events[-1]["response"])

    def test_a_cancelled_answer_ends_cancelled_and_the_session_answers_again(self, ws):
        _say(ws, "Count from 1 to 300, one number per line.")
        _send(ws, {"type": "response.create", "response": {"instructions": "Do exactly as asked."}})
        _until(ws, "response.output_text.delta")
        _send(ws, {"type": "response.cancel"})
        cancelled = _until(ws, "response.done")[-1]["response"]
        _say(ws, "Now just say hello.")
        _send(ws, {"type": "response.create", "response": {"max_output_tokens": 16}})
        again = _until(ws, "response.done")[-1]["response"]
        assert cancelled["status"] == "cancelled"
        assert again["status"] in ("completed", "incomplete")
        assert _text(again)

    def test_a_forced_tool_call_comes_back_and_its_output_is_answered(self, ws):
        _send(ws, {"type": "session.update", "session": {"tools": [LIGHTS], "tool_choice": "required"}})
        _until(ws, "session.updated")
        _say(ws, "Turn on the kitchen lights.")
        _send(ws, {"type": "response.create"})
        called = _until(ws, "response.done")[-1]["response"]
        calls = [item for item in called["output"] if item["type"] == "function_call"]
        assert calls, called
        assert calls[0]["name"] == "turn_on"
        assert isinstance(json.loads(calls[0]["arguments"]), dict)
        result = {"type": "function_call_output", "call_id": calls[0]["call_id"], "output": '{"ok": true}'}
        _send(ws, {"type": "conversation.item.create", "item": result})
        _until(ws, "conversation.item.done")
        _send(ws, {"type": "response.create", "response": {"tool_choice": "none"}})
        answered = _until(ws, "response.done")[-1]["response"]
        assert answered["status"] == "completed"
        assert _text(answered)


# about 210 tokens
FILLER = "The quick brown fox jumps over the lazy dog. " * 20
RATIO = {"type": "retention_ratio", "retention_ratio": 0.5, "token_limits": {"post_instructions": 1200}}
TRUNCATIONS = {"auto": "auto", "ratio": RATIO, "disabled": "disabled"}


@pytest.mark.integration
class TestAConversationPastTheContext:
    """A session's oldest messages are dropped as its `truncation` says, on both loaders that answer with text."""

    @pytest.fixture(
        autouse=True,
        scope="class",
        params=[
            pytest.param((FORCING_LLM, 4096), marks=pytest.mark.llama_server, id="llama_server"),
            # its prefix cache is on, which the ratio is for
            pytest.param(
                (MODEL_CONFIGS["chat-prefix-cache"], 2048), marks=[pytest.mark.vllm, pytest.mark.cuda], id="vllm"
            ),
        ],
    )
    def context(self, request, model_deployer, tmp_path_factory):
        """The LLM's context length."""
        llm, context = request.param
        pipelines = [
            {
                "name": name,
                "type": "realtime",
                "realtime_config": {
                    "llm": llm["name"],
                    "session_defaults": {"truncation": truncation, "max_output_tokens": 16},
                },
            }
            for name, truncation in TRUNCATIONS.items()
        ]
        config = tmp_path_factory.mktemp("realtime-truncation") / "models.yaml"
        config.write_text(yaml.dump({"models": [llm], "pipelines": pipelines}))
        model_deployer.run("--config", str(config), "--reconcile", log_name="realtime-truncation")
        model_deployer.forget()
        yield context
        model_deployer.deploy()

    def _answer(self, ws, text: str) -> dict:
        _say(ws, text)
        _send(ws, {"type": "response.create"})
        return _until(ws, "response.done")[-1]["response"]

    def _overfill(self, ws, context: int) -> None:
        for n in range(context // 200 + 2):
            _say(ws, f"Note {n}: {FILLER}")

    def test_auto_answers_within_the_context(self, context):
        with connect(f"{REALTIME}?model=auto", open_timeout=30) as ws:
            _until(ws, "session.created")
            self._overfill(ws, context)
            answers = [self._answer(ws, f"Name a colour. {FILLER}") for _ in range(2)]
        assert all(answer["status"] in ("completed", "incomplete") for answer in answers), answers
        first, second = (answer["usage"]["input_tokens"] for answer in answers)
        # about a fifth goes, with room for the next question
        assert context * 0.6 <= first < second <= context

    def test_a_responses_own_input_is_shortened_and_the_conversation_isnt(self, context):
        texts = [*(f"Note {n}: {FILLER}" for n in range(context // 200 + 2)), "Name a colour."]
        own = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": t}]} for t in texts]
        with connect(f"{REALTIME}?model=auto", open_timeout=30) as ws:
            _until(ws, "session.created")
            before = self._answer(ws, "Name a fruit.")
            _send(ws, {"type": "response.create", "response": {"conversation": "none", "input": own}})
            outside = _until(ws, "response.done")[-1]["response"]
            after = self._answer(ws, "Name an animal.")
        assert all(a["status"] in ("completed", "incomplete") for a in (before, outside, after)), (
            before,
            outside,
            after,
        )
        assert context * 0.6 <= outside["usage"]["input_tokens"] <= context
        # the first exchange is still there
        assert after["usage"]["input_tokens"] > before["usage"]["input_tokens"]

    def test_a_ratio_leaves_the_turns_between_two_truncations_cached(self, context):
        with connect(f"{REALTIME}?model=ratio", open_timeout=30) as ws:
            _until(ws, "session.created")
            answers = [self._answer(ws, f"Question {n}: {FILLER}") for n in range(10)]
        assert all(answer["status"] in ("completed", "incomplete") for answer in answers), answers
        usages = [answer["usage"] for answer in answers]
        read = [usage["input_tokens"] for usage in usages]
        shorter = [i for i in range(1, len(read)) if read[i] < read[i - 1]]
        assert shorter, read
        # over the limit by the question that isn't counted before it is sent
        assert max(read) <= 1200 + 300, read
        for i in range(1, len(read)):
            if i not in shorter:
                # vLLM caches whole blocks of 64 tokens
                assert usages[i]["input_token_details"]["cached_tokens"] >= read[i - 1] - 80, (i, usages)

    def test_disabled_fails_the_response_and_the_session_goes_on(self, context):
        with connect(f"{REALTIME}?model=disabled", open_timeout=30) as ws:
            _until(ws, "session.created")
            self._overfill(ws, context)
            failed = self._answer(ws, "Name a colour.")
            assert failed["status"] == "failed"
            assert failed["status_details"]["error"]["type"] == "invalid_request_error"
            _send(ws, {"type": "session.update", "session": {"truncation": "auto"}})
            _until(ws, "session.updated")
            assert self._answer(ws, "Name a fruit.")["status"] in ("completed", "incomplete")


LONG = {"name": "long", "type": "realtime", "realtime_config": {"llm": LLAMA["name"]}}
# a session that lost its client winds down for up to 5 s before it is cancelled
_ANSWER_STOPS_S = 15
# an answer nothing stopped ends by itself within this; a test waits for it so the next one starts idle
_ANSWER_DRAINS_S = 600


@pytest.mark.integration
@pytest.mark.llama_server
class TestAnAnswerStops:
    """A realtime answer stops in its LLM when the session no longer wants it: cancelled, its client gone, or the
    gateway or pipeline replica it ran through dead."""

    @pytest.fixture(autouse=True, scope="class")
    def _deploy(self, model_deployer, tmp_path_factory):
        config = tmp_path_factory.mktemp("realtime-stops") / "models.yaml"
        config.write_text(yaml.dump({"models": [LLAMA], "pipelines": [LONG]}))
        model_deployer.run("--config", str(config), "--reconcile", log_name="realtime-stops")
        model_deployer.forget()
        yield
        model_deployer.deploy()

    @pytest.fixture(autouse=True)
    def _idle_after(self):
        yield
        _poll(lambda: _llama_processing() == 0, _ANSWER_DRAINS_S)

    @pytest.fixture
    def ws(self):
        with connect(f"{REALTIME}?model=long", open_timeout=30) as ws:
            _until(ws, "session.created")
            _say(ws, PROMPT)
            _send(ws, {"type": "response.create", "response": {"max_output_tokens": MAX_TOKENS[LLAMA["name"]]}})
            assert _poll(lambda: _llama_processing() >= 1, 60), "the answer never reached the engine"
            yield ws

    def test_a_cancelled_answer_stops(self, ws):
        _send(ws, {"type": "response.cancel"})
        assert _until(ws, "response.done")[-1]["response"]["status"] == "cancelled"
        assert _poll(lambda: _llama_processing() == 0, _ANSWER_STOPS_S), "the engine kept generating"

    def test_an_answer_whose_client_left_stops(self, ws):
        ws.close()
        assert _poll(lambda: _llama_processing() == 0, _ANSWER_STOPS_S), "the engine kept generating"

    def test_an_answer_whose_gateway_replica_died_stops_and_its_client_is_closed(self, ws):
        killed: set[str] = set()
        try:
            killed = kill_replicas(GATEWAY_APP)
            stopped = _poll(lambda: _llama_processing() == 0, _ANSWER_STOPS_S)
            code = _closed_with(ws, 30)
        finally:
            wait_replaced(GATEWAY_APP, killed, 2)
        assert stopped, "the engine kept generating for a dead gateway replica"
        # Serve's proxy drops the client's connection when the replica behind it dies; nothing alive sends a close frame
        assert code == CloseCode.ABNORMAL_CLOSURE, (
            f"the client's socket {'stayed open' if code is None else f'closed with {code}'}"
        )

    def test_an_answer_whose_pipeline_replica_died_stops_and_its_client_is_closed(self, ws):
        app = _app(LONG)
        killed: set[str] = set()
        try:
            killed = kill_replicas(app)
            stopped = _poll(lambda: _llama_processing() == 0, _ANSWER_STOPS_S)
            code = _closed_with(ws, 30)
        finally:
            wait_replaced(app, killed, 1)
        assert stopped, "the engine kept generating for a dead pipeline replica"
        assert code is not None, "the client's socket stayed open"
        assert code != CloseCode.ABNORMAL_CLOSURE, "the gateway dropped the client's connection without a close frame"


@pytest.fixture(scope="module")
def dice_server():
    from mcp.server.mcpserver import MCPServer

    server = MCPServer("dice")

    @server.tool()
    def roll(num_dice: int) -> str:
        """Roll num_dice six-sided dice and return the total."""
        return f"total: {num_dice * 3}"

    with serve_mcp(server, 8935) as url:
        yield url


@pytest.mark.integration
class TestMcpTools:
    """The pipeline's LLM selects the configured MCP servers `dice` and `ask` (the same server, the second needing
    approval): the session lists them as it opens, the model calls a tool, the call runs after the response (`ask`'s once
    the client approves it) and the next answer reads its output."""

    @pytest.fixture(autouse=True, scope="class")
    def _deploy(self, model_deployer, tmp_path_factory, dice_server):
        config = tmp_path_factory.mktemp("realtime-mcp") / "models.yaml"
        model = {**FORCING_LLM, "mcp_servers": ["dice", "ask"]}
        servers = [
            {"name": "dice", "url": dice_server, "require_approval": "never"},
            {"name": "ask", "url": dice_server, "require_approval": "always"},
        ]
        document = {"models": [model], "pipelines": [FORCING_CHAT], "mcp": {"servers": servers}}
        config.write_text(yaml.dump(document))
        model_deployer.run("--config", str(config), "--reconcile", log_name="realtime-mcp")
        model_deployer.forget()
        yield
        model_deployer.deploy()

    def test_the_model_calls_the_tool_and_the_next_answer_reads_its_output(self):
        with connect(f"{REALTIME}?model=chat", open_timeout=30) as ws:
            _servers_listed(ws)
            _say(ws, "Roll 2 dice with the roll tool.")
            choice = {"type": "mcp", "server_label": "dice", "name": "roll"}
            _send(ws, {"type": "response.create", "response": {"tool_choice": choice}})
            events = _until(ws, "response.done")
            assert [e for e in events if e["type"] == "response.mcp_call_arguments.done"], events
            ran = _until(ws, "response.output_item.done")
            call = ran[-1]["item"]
            assert [e["type"] for e in ran][:2] == ["response.mcp_call.in_progress", "response.mcp_call.completed"]
            assert (call["type"], call["server_label"], call["name"]) == ("mcp_call", "dice", "roll")
            assert call["output"] == f"total: {int(json.loads(call['arguments'])['num_dice']) * 3}"
            _send(ws, {"type": "response.create", "response": {"tool_choice": "none"}})
            answered = _until(ws, "response.done")[-1]["response"]
        assert answered["status"] == "completed"
        assert _text(answered)

    def test_a_call_that_needs_approval_runs_once_the_client_approves_it(self):
        with connect(f"{REALTIME}?model=chat", open_timeout=30) as ws:
            _servers_listed(ws)
            _say(ws, "Roll 2 dice with the roll tool.")
            choice = {"type": "mcp", "server_label": "ask", "name": "roll"}
            _send(ws, {"type": "response.create", "response": {"tool_choice": choice}})
            _until(ws, "response.done")
            request = _until(ws, "conversation.item.done")[-1]["item"]
            assert (request["type"], request["server_label"], request["name"]) == (
                "mcp_approval_request",
                "ask",
                "roll",
            )
            answer = {"type": "mcp_approval_response", "approval_request_id": request["id"], "approve": True}
            _send(ws, {"type": "conversation.item.create", "item": answer})
            ran = _until(ws, "response.output_item.done")
            call = ran[-1]["item"]
            assert "response.mcp_call.completed" in [e["type"] for e in ran]
            assert call["output"] == f"total: {int(json.loads(call['arguments'])['num_dice']) * 3}"

    def test_a_rejected_call_is_told_to_the_model_and_never_runs(self):
        with connect(f"{REALTIME}?model=chat", open_timeout=30) as ws:
            _servers_listed(ws)
            _say(ws, "Roll 2 dice with the roll tool.")
            choice = {"type": "mcp", "server_label": "ask", "name": "roll"}
            _send(ws, {"type": "response.create", "response": {"tool_choice": choice}})
            _until(ws, "response.done")
            request = _until(ws, "conversation.item.done")[-1]["item"]
            answer = {
                "type": "mcp_approval_response",
                "approval_request_id": request["id"],
                "approve": False,
                "reason": "the user said no",
            }
            _send(ws, {"type": "conversation.item.create", "item": answer})
            _until(ws, "conversation.item.done")
            _say(ws, "Was the tool run? Answer yes or no.")
            _send(ws, {"type": "response.create", "response": {"tool_choice": "none"}})
            answered = _until(ws, "response.done")[-1]["response"]
        assert answered["status"] == "completed"
        assert _text(answered)


def _servers_listed(ws) -> None:
    """Reads the listings of the configured servers a session lists as it opens."""
    done = 0
    while done < 2:
        event = json.loads(ws.recv(timeout=120))
        done += event["type"] == "conversation.item.done" and event["item"]["type"] == "mcp_list_tools"


@pytest.mark.integration
class TestAudioInput:
    @pytest.fixture(autouse=True, scope="class")
    def _deploy(self, model_deployer, tmp_path_factory):
        config = tmp_path_factory.mktemp("realtime-audio") / "models.yaml"
        config.write_text(yaml.dump({"models": [STT, TTS], "pipelines": [VOICE]}))
        model_deployer.run("--config", str(config), "--reconcile", log_name="realtime-audio")
        model_deployer.forget()
        yield
        model_deployer.deploy()

    def test_a_spoken_turn_is_streamed_committed_and_transcribed(self):
        rate, pcm = _speech("Turn on the kitchen lights.")
        with connect(f"{REALTIME}?model=voice", open_timeout=30) as ws:
            _until(ws, "session.created")
            audio_input = {"format": {"type": "audio/pcm", "rate": rate}, "turn_detection": None}
            _send(ws, {"type": "session.update", "session": {"audio": {"input": audio_input}}})
            _until(ws, "session.updated")
            events = _speak_turn(ws, pcm, rate)
        done = [event for event in events if event["type"].startswith("conversation.item.input_audio_transcription")]
        assert [event["type"] for event in done] == ["conversation.item.input_audio_transcription.completed"], done
        assert "kitchen" in done[0]["transcript"].lower(), done[0]["transcript"]


def _speech(text: str, voice: str = "af_bella") -> tuple[int, bytes]:
    """Kokoro saying *text*: its rate and 16-bit PCM."""
    body = {"model": TTS["name"], "voice": voice, "input": text, "response_format": "wav"}
    speech = httpx.post(f"{OPENAI_API_BASE}/audio/speech", json=body, timeout=120).content
    with wave.open(io.BytesIO(speech)) as wav:
        return wav.getframerate(), wav.readframes(wav.getnframes())


def _speak_turn(ws, pcm: bytes, rate: int) -> list[dict]:
    """Streams *pcm* in 100 ms appends, as a client streaming its microphone does, and commits it."""
    step = rate // 10 * 2
    for start in range(0, len(pcm), step):
        _send(ws, {"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm[start : start + step]).decode()})
    _send(ws, {"type": "input_audio_buffer.commit"})
    return _until(ws, "conversation.item.done")


def _append_all(ws, pcm: bytes, rate: int) -> None:
    """Appends *pcm* in 100 ms pieces, as fast as the socket takes them."""
    step = rate // 10 * 2
    for start in range(0, len(pcm), step):
        _send(ws, {"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm[start : start + step]).decode()})


def _wav(pcm: bytes, rate: int) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm)
    return out.getvalue()


def _transcribe(wav: bytes) -> str:
    response = httpx.post(
        f"{OPENAI_API_BASE}/audio/transcriptions",
        data={"model": STT["name"]},
        files={"file": ("answer.wav", wav, "audio/wav")},
        timeout=180,
    )
    response.raise_for_status()
    return response.json()["text"]


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


SPOKEN = {
    "name": "spoken",
    "type": "realtime",
    "realtime_config": {
        "stt": STT["name"],
        "llm": LLM["name"],
        "tts": TTS["name"],
        "session_defaults": {"instructions": "You are a voice assistant. Answer in plain sentences, without lists."},
    },
}
PCM_24K = {"format": {"type": "audio/pcm", "rate": 24000}}
PCM_16K = {"format": {"type": "audio/pcm", "rate": 16000}, "voice": "am_michael", "speed": 1.2}
MU_LAW = {"format": {"type": "audio/pcmu"}, "voice": {"id": "bm_george"}}


@pytest.mark.integration
class TestAudioOutput:
    @pytest.fixture(autouse=True, scope="class")
    def _deploy(self, model_deployer, tmp_path_factory):
        config = tmp_path_factory.mktemp("realtime-spoken") / "models.yaml"
        config.write_text(yaml.dump({"models": [STT, LLM, TTS], "pipelines": [SPOKEN]}))
        model_deployer.run("--config", str(config), "--reconcile", log_name="realtime-spoken")
        model_deployer.forget()
        yield
        model_deployer.deploy()

    @pytest.mark.parametrize(
        ("question", "voice", "instructions", "output"),
        [
            ("Hello!", "af_bella", "Answer with one short greeting.", PCM_24K),
            ("What colour is the sky on a clear day?", "am_adam", "Answer in one short sentence.", PCM_16K),
            (
                "I'm cooking dinner for six people tonight, two of them are vegetarian, and I only have an hour,"
                " so what could I make?",
                "bf_emma",
                "Answer in four or five full sentences.",
                PCM_24K,
            ),
            (
                "Tell me about the moon: how far away it is, why it has phases, and what the tides have to do with it.",
                "af_bella",
                "Answer in six full sentences.",
                MU_LAW,
            ),
        ],
        ids=["one-word-question", "short-question", "long-question", "long-answer-g711"],
    )
    def test_a_spoken_question_gets_a_spoken_answer_that_says_its_transcript(
        self, question, voice, instructions, output
    ):
        rate, pcm = _speech(question, voice)
        with connect(f"{REALTIME}?model=spoken", open_timeout=30) as ws:
            session = _until(ws, "session.created")[-1]["session"]
            audio_input = {"format": {"type": "audio/pcm", "rate": rate}, "turn_detection": None}
            audio = {"input": audio_input, "output": output}
            _send(ws, {"type": "session.update", "session": {"audio": audio}})
            _until(ws, "session.updated")
            heard = [e for e in _speak_turn(ws, pcm, rate) if e["type"].endswith("transcription.completed")]
            asked = time.monotonic()
            _send(ws, {"type": "response.create", "response": {"instructions": instructions}})
            events, arrived = [], []
            while not events or events[-1]["type"] != "response.done":
                events.append(json.loads(ws.recv(timeout=180)))
                arrived.append(time.monotonic())
        first_audio = next(i for i, e in enumerate(events) if e["type"] == "response.output_audio.delta")
        print(f"\n{question[:30]!r}: first audio after {arrived[first_audio] - asked:.2f} s")
        assert session["output_modalities"] == ["audio"]
        assert heard and heard[0]["transcript"].strip(), heard
        done = events[-1]["response"]
        assert done["status"] == "completed", done
        (part,) = done["output"][0]["content"]
        transcript = part["transcript"]
        deltas = "".join(e["delta"] for e in events if e["type"] == "response.output_audio_transcript.delta")
        assert (part["type"], deltas) == ("output_audio", transcript)
        spoken = b"".join(base64.b64decode(e["delta"]) for e in events if e["type"] == "response.output_audio.delta")
        audio_format = output["format"]
        if audio_format["type"] == "audio/pcmu":
            spoken, out_rate = to_pcm16(spoken, "audio/pcmu"), 8000
        else:
            out_rate = audio_format["rate"]
        seconds = len(spoken) / 2 / out_rate
        # Kokoro speaks about 15 characters a second
        assert len(transcript) / 40 < seconds < len(transcript) / 5 + 1, (seconds, transcript)
        said = _transcribe(_wav(spoken, out_rate))
        expected, got = _words(transcript), _words(said)
        if len(expected) <= 3:
            assert set(expected) & set(got), (transcript, said)
        else:
            similarity = difflib.SequenceMatcher(None, expected, got).ratio()
            assert similarity > 0.6, (similarity, transcript, said)

    def test_server_vad_finds_each_spoken_turn_and_answers_it(self):
        questions = (
            "Hello there.",
            "What colour is the sky on a clear day?",
            "I'm cooking dinner for six people tonight, two of them are vegetarian, so what could I make in an hour?",
        )
        with connect(f"{REALTIME}?model=spoken", open_timeout=30) as ws:
            session = _until(ws, "session.created")[-1]["session"]
            starts = []
            for question in questions:
                rate, pcm = _speech(question)
                assert rate == 24000
                # half a second before the speech and a second after it, as fast as the socket takes it
                audio = bytes(rate) + pcm + bytes(rate * 2)
                step = rate // 10 * 2
                for start in range(0, len(audio), step):
                    chunk = base64.b64encode(audio[start : start + step]).decode()
                    _send(ws, {"type": "input_audio_buffer.append", "audio": chunk})
                events = _until(ws, "response.done")
                kinds = [event["type"] for event in events]
                assert kinds.count("input_audio_buffer.speech_started") == 1, (question, kinds)
                assert kinds.count("input_audio_buffer.speech_stopped") == 1, (question, kinds)
                started = next(e for e in events if e["type"] == "input_audio_buffer.speech_started")
                committed = next(e for e in events if e["type"] == "input_audio_buffer.committed")
                assert committed["item_id"] == started["item_id"]
                starts.append(started["audio_start_ms"])
                heard = next(e for e in events if e["type"].endswith("transcription.completed"))["transcript"]
                overlap = set(_words(question)) & set(_words(heard))
                assert len(overlap) >= len(set(_words(question))) / 2, (question, heard)
                done = events[-1]["response"]
                assert done["status"] == "completed", done
                assert done["output"][0]["content"][0]["transcript"].strip()
                assert any(e["type"] == "response.output_audio.delta" for e in events)
        assert session["audio"]["input"]["turn_detection"]["type"] == "server_vad"
        # each turn starts later on the session's timeline, its padding before its speech
        assert starts == sorted(starts) and starts[0] >= 200

    def test_semantic_vad_ends_a_finished_question_after_a_short_pause_and_answers_it(self):
        with connect(f"{REALTIME}?model=spoken", open_timeout=30) as ws:
            _until(ws, "session.created")
            audio = {"input": {"turn_detection": {"type": "semantic_vad"}}}
            _send(ws, {"type": "session.update", "session": {"audio": audio}})
            session = _until(ws, "session.updated")[-1]["session"]
            rate, pcm = _speech("What colour is the sky on a clear day?")
            # a second before the speech and two after it
            _append_all(ws, bytes(rate * 2) + pcm + bytes(rate * 4), rate)
            events = _until(ws, "response.done")
        kinds = [event["type"] for event in events]
        assert kinds.count("input_audio_buffer.speech_started") == 1, kinds
        assert kinds.count("input_audio_buffer.speech_stopped") == 1, kinds
        stopped = next(e for e in events if e["type"] == "input_audio_buffer.speech_stopped")
        speech_end_ms = 1000 + len(pcm) // 2 * 1000 // rate
        print(f"\nsemantic_vad turn ended {stopped['audio_end_ms'] - speech_end_ms} ms after the speech's audio")
        # heard finished: 200 ms after the speech stopped, where server_vad waits 500
        assert stopped["audio_end_ms"] < speech_end_ms + 500, (stopped, speech_end_ms)
        heard = next(e for e in events if e["type"].endswith("transcription.completed"))["transcript"]
        assert {"sky", "clear"} & set(_words(heard)), heard
        assert events[-1]["response"]["status"] == "completed", events[-1]
        assert session["audio"]["input"]["turn_detection"]["type"] == "semantic_vad"

    def test_talking_over_the_answer_cuts_it_off_and_the_new_question_is_answered(self):
        with connect(f"{REALTIME}?model=spoken", open_timeout=30) as ws:
            _until(ws, "session.created")
            _send(ws, {"type": "session.update", "session": {"instructions": "Answer in six full sentences."}})
            _until(ws, "session.updated")
            rate, question = _speech("Tell me about the moon.")
            _append_all(ws, bytes(rate) + question + bytes(rate * 2), rate)
            before = _until(ws, "response.output_audio.delta")
            # the user talks over the answer
            rate, interruption = _speech("Actually, what colour is the sky on a clear day?")
            _append_all(ws, bytes(rate) + interruption + bytes(rate * 2), rate)
            cut = _until(ws, "response.done")
            answered = _until(ws, "response.done")
            item_id = cut[-1]["response"]["output"][0]["id"]
            received = b"".join(
                base64.b64decode(e["delta"]) for e in before + cut if e["type"] == "response.output_audio.delta"
            )
            # the client played half of what it got, 16-bit at the session's 24 kHz
            played_ms = len(received) // 2 * 1000 // 24000 // 2
            truncate = {"item_id": item_id, "content_index": 0, "audio_end_ms": played_ms}
            _send(ws, {"type": "conversation.item.truncate", **truncate})
            truncated = _until(ws, "conversation.item.truncated")[-1]
            _send(ws, {"type": "conversation.item.retrieve", "item_id": item_id})
            kept = _until(ws, "conversation.item.retrieved")[-1]["item"]["content"][0]["transcript"]
        kinds = [event["type"] for event in cut]
        assert kinds.index("input_audio_buffer.speech_started") < kinds.index("response.done"), kinds
        done = cut[-1]["response"]
        assert (done["status"], done["status_details"]["reason"]) == ("cancelled", "turn_detected"), done
        heard = next(e for e in answered if e["type"].endswith("transcription.completed"))["transcript"]
        assert {"sky", "clear"} & set(_words(heard)), heard
        assert answered[-1]["response"]["status"] == "completed", answered[-1]
        assert truncated["audio_end_ms"] == played_ms
        written = done["output"][0]["content"][0]["transcript"]
        assert written.startswith(kept) and len(kept) < len(written), (kept, written)


NEMOTRON = MODEL_CONFIGS["stt-nemotron"]
STREAMER = {"name": "streamer", "type": "realtime", "realtime_config": {"stt": NEMOTRON["name"]}}
DELTA = "conversation.item.input_audio_transcription.delta"
COMPLETED = "conversation.item.input_audio_transcription.completed"


@pytest.mark.integration
@pytest.mark.sherpa_onnx
class TestStreamingSpeechToText:
    @pytest.fixture(autouse=True, scope="class")
    def _deploy(self, model_deployer, tmp_path_factory):
        config = tmp_path_factory.mktemp("realtime-streaming") / "models.yaml"
        config.write_text(yaml.dump({"models": [NEMOTRON, TTS], "pipelines": [STREAMER]}))
        model_deployer.run("--config", str(config), "--reconcile", log_name="realtime-streaming")
        model_deployer.forget()
        yield
        model_deployer.deploy()

    def _retrieve(self, ws, item_id: str) -> str:
        _send(ws, {"type": "conversation.item.retrieve", "item_id": item_id})
        return _until(ws, "conversation.item.retrieved")[-1]["item"]["content"][0]["transcript"]

    def test_a_committed_buffer_streams_to_the_model_and_its_transcript_is_kept(self):
        rate, pcm = _speech("Turn on the kitchen lights.")
        with connect(f"{REALTIME}?model=streamer", open_timeout=30) as ws:
            _until(ws, "session.created")
            audio_input = {"format": {"type": "audio/pcm", "rate": rate}, "turn_detection": None}
            _send(ws, {"type": "session.update", "session": {"audio": {"input": audio_input}}})
            _until(ws, "session.updated")
            events = _speak_turn(ws, pcm, rate)
            [completed] = [event for event in events if event["type"] == COMPLETED]
            kept = self._retrieve(ws, completed["item_id"])
        assert DELTA not in [event["type"] for event in events]
        assert {"kitchen", "lights"} <= set(_words(completed["transcript"])), completed["transcript"]
        assert kept == completed["transcript"]

    def test_a_server_vad_turn_streams_its_text_as_deltas(self):
        rate, pcm = _speech("Please turn on the kitchen lights and close the blinds.")
        with connect(f"{REALTIME}?model=streamer", open_timeout=30) as ws:
            _until(ws, "session.created")
            audio_input = {"format": {"type": "audio/pcm", "rate": rate}}
            _send(ws, {"type": "session.update", "session": {"audio": {"input": audio_input}}})
            _until(ws, "session.updated")
            # in real time, as a microphone streams: a turn's text streams once server VAD heard it
            audio = bytes(rate * 2) + pcm + bytes(rate * 2)
            step = rate // 10 * 2
            for start in range(0, len(audio), step):
                chunk = base64.b64encode(audio[start : start + step]).decode()
                _send(ws, {"type": "input_audio_buffer.append", "audio": chunk})
                time.sleep(0.1)
            events = _until(ws, COMPLETED)
            kept = self._retrieve(ws, events[-1]["item_id"])
        turn = next(event["item_id"] for event in events if event["type"] == "input_audio_buffer.speech_started")
        deltas = [event for event in events if event["type"] == DELTA]
        assert deltas, [event["type"] for event in events]
        assert {event["item_id"] for event in deltas} == {turn}
        heard = events[-1]["transcript"]
        assert {"kitchen", "blinds"} <= set(_words(heard)), heard
        # what streamed is how the final transcript starts
        streamed = _words("".join(event["delta"] for event in deltas))
        assert streamed == _words(heard)[: len(streamed)], (streamed, heard)
        assert kept == heard


WAKER = {
    "name": "waker",
    "type": "realtime",
    "realtime_config": {"stt": NEMOTRON["name"], "llm": LLM["name"], "wake": {"words": ["hey_jarvis"]}},
}


@pytest.mark.integration
@pytest.mark.sherpa_onnx
class TestWakeWords:
    @pytest.fixture(autouse=True, scope="class")
    def _deploy(self, model_deployer, tmp_path_factory):
        config = tmp_path_factory.mktemp("realtime-wake") / "models.yaml"
        config.write_text(yaml.dump({"models": [NEMOTRON, LLM, TTS], "pipelines": [WAKER]}))
        model_deployer.run("--config", str(config), "--reconcile", log_name="realtime-wake")
        model_deployer.forget()
        yield
        model_deployer.deploy()

    def _heard(self, text: str) -> list[dict]:
        """What a session hears when Kokoro says *text* into it in real time, as a microphone streams."""
        rate, pcm = _speech(text)
        with connect(f"{REALTIME}?model=waker", open_timeout=30) as ws:
            _until(ws, "session.created")
            detection = {"type": "server_vad", "create_response": False}
            audio_input = {"format": {"type": "audio/pcm", "rate": rate}, "turn_detection": detection}
            _send(ws, {"type": "session.update", "session": {"audio": {"input": audio_input}}})
            _until(ws, "session.updated")
            audio = bytes(rate * 2) + pcm + bytes(rate * 2)
            step = rate // 10 * 2
            for start in range(0, len(audio), step):
                chunk = base64.b64encode(audio[start : start + step]).decode()
                _send(ws, {"type": "input_audio_buffer.append", "audio": chunk})
                time.sleep(0.1)
            # an update's answer comes after every event the audio before it caused
            _send(ws, {"type": "session.update", "session": {}})
            events = _until(ws, "session.updated")
            kinds = [event["type"] for event in events]
            if "input_audio_buffer.speech_started" in kinds and COMPLETED not in kinds:
                events += _until(ws, COMPLETED)
        return events

    def test_the_wake_word_opens_a_turn_that_holds_what_follows_it(self):
        events = self._heard("Hey Jarvis, turn on the kitchen lights.")
        kinds = [event["type"] for event in events]
        assert kinds.count("input_audio_buffer.speech_started") == 1, kinds
        [completed] = [event for event in events if event["type"] == COMPLETED]
        heard = _words(completed["transcript"])
        assert {"kitchen", "lights"} <= set(heard), heard
        assert "jarvis" not in heard, heard

    def test_speech_without_the_wake_word_opens_no_turn(self):
        events = self._heard("Turn on the kitchen lights.")
        assert "input_audio_buffer.speech_started" not in [event["type"] for event in events]
