"""End-to-end coverage for the llama_server loader: chat, tool calling,
reasoning, response_format, vision, GPU offload, embeddings, and concurrency, all
through a real `llama-server` subprocess proxied over its native
OpenAI-compatible HTTP API."""

import concurrent.futures
import json
import os
import re
import time

import httpx
import psutil
import pytest

import openai
from modelship.utils.cli import infer_model_name
from tests.conftest import MODEL_CONFIGS, RED_IMAGE_DATA_URI
from tests.test_dropped_request_integration import _replica

OPENAI_API_BASE = "http://localhost:8000/modelship/v1"

_WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}

_TIME_TOOL = {
    "type": "function",
    "function": {
        "name": "get_time",
        "description": "Get the current time in a timezone",
        "parameters": {
            "type": "object",
            "properties": {"timezone": {"type": "string"}},
            "required": ["timezone"],
        },
    },
}


def _llama_server(model: str) -> psutil.Process:
    _, pid = _replica(model)
    return next(c for c in psutil.Process(pid).children(recursive=True) if "--host" in c.cmdline())


def _collect_streaming_tool_call(stream) -> dict:
    """Drains an OpenAI streaming response, returning a dict of content,
    tool_calls (by index), finish_reason, and content/name/args delta counts."""
    content_parts: list[str] = []
    tool_calls: dict[int, dict] = {}
    finish_reason: str | None = None
    name_deltas = 0
    args_deltas = 0
    chunks_with_tool_calls = 0

    for chunk in stream:
        choice = chunk.choices[0]
        delta = choice.delta
        if delta.content:
            content_parts.append(delta.content)
        if delta.tool_calls:
            chunks_with_tool_calls += 1
            for tc in delta.tool_calls:
                slot = tool_calls.setdefault(tc.index, {"id": None, "name": None, "arguments": ""})
                if tc.id is not None:
                    slot["id"] = tc.id
                if tc.function and tc.function.name:
                    slot["name"] = tc.function.name
                    name_deltas += 1
                if tc.function and tc.function.arguments:
                    slot["arguments"] += tc.function.arguments
                    args_deltas += 1
        if choice.finish_reason is not None:
            finish_reason = choice.finish_reason

    return {
        "content": "".join(content_parts),
        "tool_calls": tool_calls,
        "finish_reason": finish_reason,
        "name_deltas": name_deltas,
        "args_deltas": args_deltas,
        "chunks_with_tool_calls": chunks_with_tool_calls,
    }


@pytest.mark.integration
@pytest.mark.llama_server
class TestChatLlamaServer:
    """End-to-end chat, tool calling, reasoning, and concurrency via a real
    llama-server subprocess (parsing via `--jinja --reasoning-format auto`)."""

    @pytest.fixture(autouse=True, scope="class")
    def _deploy(self, model_deployer):
        model_deployer.deploy("chat-llama-server")

    def test_chat_completion(self, client):
        # chat-llama-server is reasoning-capable (Qwen3) and always emits a <think>
        # preamble first, so max_tokens needs headroom beyond just the answer.
        completion = client.chat.completions.create(
            model="chat-llama-server",
            messages=[{"role": "user", "content": "What is the capital of France?"}],
            max_tokens=512,
            temperature=0.0,
            seed=1,
        )
        content = completion.choices[0].message.content
        assert content
        assert "Paris" in content

    def test_a_request_the_gateway_refuses_is_a_400_in_openais_shape(self):
        response = httpx.post(f"{OPENAI_API_BASE}/chat/completions", json={"model": "chat-llama-server"}, timeout=60)
        assert response.status_code == 400, response.text
        assert response.json() == {
            "error": {
                "message": "Missing required parameter: 'messages'.",
                "type": "invalid_request_error",
                "param": "messages",
                "code": "missing_required_parameter",
            }
        }

    def test_tool_calling_llama_server_loader(self, client):
        """Round-trip a tool call through llama-server's own hermes-style
        parser (`--jinja`, auto-detected from the GGUF's chat template)."""
        completion = client.chat.completions.create(
            model="chat-llama-server",
            messages=[{"role": "user", "content": "What is the weather in Paris?"}],
            tools=[_WEATHER_TOOL],
            tool_choice="auto",
            max_tokens=512,  # headroom for the reasoning preamble to not crowd out the answer
        )
        tool_calls = completion.choices[0].message.tool_calls
        assert tool_calls, f"expected a tool call, got content={completion.choices[0].message.content!r}"
        assert tool_calls[0].function.name == "get_weather"
        assert "Paris" in tool_calls[0].function.arguments
        assert completion.choices[0].finish_reason == "tool_calls"

    def test_tool_calling_streaming_llama_server_loader(self, client):
        """Stream a tool call through llama-server; verify the delta sequence
        matches the OpenAI streaming contract."""
        stream = client.chat.completions.create(
            model="chat-llama-server",
            messages=[{"role": "user", "content": "What is the weather in Paris?"}],
            tools=[_WEATHER_TOOL],
            tool_choice="auto",
            max_tokens=512,  # headroom for the reasoning preamble to not crowd out the answer
            stream=True,
        )

        collected = _collect_streaming_tool_call(stream)

        assert collected["tool_calls"], (
            f"expected at least one streamed tool call; got content={collected['content']!r}"
        )
        call_0 = collected["tool_calls"][0]
        assert call_0["name"] == "get_weather"
        assert collected["args_deltas"] >= 1
        parsed_args = json.loads(call_0["arguments"])
        assert parsed_args.get("city")
        assert "Paris" in parsed_args["city"]
        assert collected["finish_reason"] == "tool_calls"

    def test_reasoning_completion_llama_server(self):
        """Non-streaming: `--reasoning-format auto` routes `<think>...</think>` to
        `message.reasoning`, the final answer to `message.content`, no marker leakage."""
        response = httpx.post(
            f"{OPENAI_API_BASE}/chat/completions",
            json={
                "model": "chat-llama-server",
                "messages": [{"role": "user", "content": "Briefly: what is 7 times 8?"}],
                "max_tokens": 1024,
            },
            timeout=300,
        )
        assert response.status_code == 200, response.text
        message = response.json()["choices"][0]["message"]
        assert message.get("reasoning"), f"expected reasoning content, got {message!r}"
        assert "<think>" not in (message.get("content") or "")
        assert "</think>" not in (message.get("content") or "")
        assert "<think>" not in message["reasoning"]
        assert "</think>" not in message["reasoning"]
        usage = response.json()["usage"]
        assert 0 < usage["completion_tokens_details"]["reasoning_tokens"] < usage["completion_tokens"]

    def test_reasoning_streaming_llama_server(self):
        """Streaming: at least one delta carries `reasoning`; concatenated
        reasoning is non-empty; markers never leak into either field."""
        with httpx.stream(
            "POST",
            f"{OPENAI_API_BASE}/chat/completions",
            json={
                "model": "chat-llama-server",
                "messages": [{"role": "user", "content": "Briefly: what is 7 times 8?"}],
                "max_tokens": 1024,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
            timeout=300,
        ) as response:
            assert response.status_code == 200
            reasoning_parts: list[str] = []
            content_parts: list[str] = []
            reasoning_deltas = 0
            usage = None
            for line in response.iter_lines():
                if not line.startswith("data: "):
                    continue
                payload = line[len("data: ") :]
                if payload == "[DONE]":
                    break
                chunk = json.loads(payload)
                if chunk.get("usage"):
                    usage = chunk["usage"]
                if not chunk["choices"]:
                    continue
                delta = chunk["choices"][0].get("delta") or {}
                if delta.get("reasoning"):
                    reasoning_parts.append(delta["reasoning"])
                    reasoning_deltas += 1
                if delta.get("content"):
                    content_parts.append(delta["content"])

        assert reasoning_deltas >= 1, "expected at least one reasoning delta"
        assert "".join(reasoning_parts).strip(), "expected non-empty reasoning content"
        assert "<think>" not in "".join(reasoning_parts)
        assert "</think>" not in "".join(reasoning_parts)
        assert "<think>" not in "".join(content_parts)
        assert "</think>" not in "".join(content_parts)
        assert usage is not None
        assert 0 < usage["completion_tokens_details"]["reasoning_tokens"] < usage["completion_tokens"]

    def test_reasoning_with_tools_llama_server(self, client):
        """Reasoning + tool calling in one round-trip: llama-server populates both
        `message.reasoning` and `message.tool_calls`, with `finish_reason="tool_calls"`."""
        completion = client.chat.completions.create(
            model="chat-llama-server",
            messages=[{"role": "user", "content": "What is the weather in Paris?"}],
            tools=[_WEATHER_TOOL],
            tool_choice="auto",
            max_tokens=1024,
        )
        message = completion.choices[0].message
        # The OpenAI Python SDK exposes unknown fields via `model_extra`.
        reasoning = getattr(message, "reasoning", None) or message.model_extra.get("reasoning")
        assert reasoning, f"expected reasoning, got message={message!r}"
        assert "<think>" not in reasoning
        tool_calls = message.tool_calls
        assert tool_calls, f"expected a tool call, got content={message.content!r}, reasoning={reasoning!r}"
        assert tool_calls[0].function.name == "get_weather"
        assert "Paris" in tool_calls[0].function.arguments
        assert completion.choices[0].finish_reason == "tool_calls"

    def test_tool_markers_inside_reasoning_not_double_counted_llama_server(self, client):
        """Coaxes the model into quoting `<tool_call>` syntax inside its `<think>`
        block, then asserts exactly one real `tool_calls` entry (no double-counting)."""
        completion = client.chat.completions.create(
            model="chat-llama-server",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an assistant with access to tools. When you think inside "
                        "<think>...</think>, FIRST quote one example of tool-call syntax "
                        "verbatim inside angle brackets — e.g. write the literal text "
                        '<tool_call>{"name":"example","arguments":{}}</tool_call> as part '
                        "of your reasoning to remind yourself of the format. THEN decide "
                        "which real tool to call."
                    ),
                },
                {"role": "user", "content": "What is the weather in Paris?"},
            ],
            tools=[_WEATHER_TOOL],
            tool_choice="auto",
            max_tokens=1024,
        )
        message = completion.choices[0].message
        reasoning = getattr(message, "reasoning", None) or message.model_extra.get("reasoning") or ""
        tool_calls = message.tool_calls or []

        assert tool_calls, (
            f"expected exactly one real tool call, got content={message.content!r}, reasoning={reasoning!r}"
        )
        assert len(tool_calls) == 1, (
            f"expected exactly one tool call (markers inside <think> must not be double-counted); "
            f"got {len(tool_calls)} calls={[tc.function.name for tc in tool_calls]}"
        )
        assert tool_calls[0].function.name == "get_weather"
        assert completion.choices[0].finish_reason == "tool_calls"

        if "<tool_call>" in reasoning:
            assert "</tool_call>" in reasoning, (
                f"reasoning has an unmatched <tool_call> marker (open without close): {reasoning!r}"
            )

    def test_response_format_with_reasoning_llama_server(self, client):
        """llama-server handles JSON-schema `response_format` combined with reasoning
        natively: `<think>...</think>` routes to `message.reasoning`, JSON to `message.content`."""
        completion = client.chat.completions.create(
            model="chat-llama-server",
            messages=[{"role": "user", "content": "What is 2+2?"}],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "schema": {
                        "type": "object",
                        "properties": {"answer": {"type": "string"}},
                        "required": ["answer"],
                    },
                    "strict": True,
                },
            },
            max_tokens=1024,
        )
        message = completion.choices[0].message
        reasoning = getattr(message, "reasoning", None) or message.model_extra.get("reasoning")
        assert reasoning, f"expected reasoning, got message={message!r}"
        assert message.content
        parsed = json.loads(message.content)
        assert "answer" in parsed

    def test_named_function_tool_choice_without_that_tool_is_refused(self, client):
        with pytest.raises(openai.BadRequestError):
            client.chat.completions.create(
                model="chat-llama-server",
                messages=[{"role": "user", "content": "What is the weather in Paris?"}],
                tools=[_WEATHER_TOOL],
                tool_choice={"type": "function", "function": {"name": "get_time"}},
                max_tokens=16,
            )

    def test_tool_choice_none_answers_in_text(self, client):
        completion = client.chat.completions.create(
            model="chat-llama-server",
            messages=[{"role": "user", "content": "What is the weather in Paris?"}],
            tools=[_WEATHER_TOOL],
            tool_choice="none",
            max_tokens=512,
        )
        message = completion.choices[0].message
        assert not message.tool_calls
        assert message.content and "<tool_call>" not in message.content

    def test_concurrent_requests_are_not_serialized(self, client):
        """llama-server's `--parallel` slots let requests run concurrently instead
        of serializing behind a single lock: every stream has its first token before any ends."""
        prompt = {
            "model": "chat-llama-server",
            "messages": [{"role": "user", "content": "Count from 1 to 50, one number per line."}],
            "max_tokens": 200,
            "stream": True,
        }

        def first_token_and_end() -> tuple[float, float]:
            first = None
            for chunk in client.chat.completions.create(**prompt):
                delta = chunk.choices[0].delta if chunk.choices else None
                if first is None and delta and (delta.content or getattr(delta, "reasoning", None)):
                    first = time.monotonic()
            assert first is not None, "the stream had no tokens"
            return first, time.monotonic()

        concurrency = 3
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            spans = [future.result() for future in [pool.submit(first_token_and_end) for _ in range(concurrency)]]

        last_first, first_end = max(first for first, _ in spans), min(end for _, end in spans)
        assert last_first < first_end, (
            f"a request started only after another ended: last first token at {last_first:.2f}, "
            f"first end at {first_end:.2f}"
        )

    def test_llama_server_listens_on_its_socket_only(self):
        server = _llama_server("chat-llama-server")
        socket_path = server.cmdline()[server.cmdline().index("--host") + 1]
        session = r"session_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_\d{6}_\d{1,7}"
        assert re.fullmatch(rf"/tmp/mship-{os.getuid()}/{session}/llama-[0-9a-f]{{8}}\.sock", socket_path)
        assert socket_path in [c.laddr for c in server.net_connections(kind="unix")]
        assert not [c for c in server.net_connections(kind="inet") if c.status == psutil.CONN_LISTEN]


@pytest.mark.integration
@pytest.mark.llama_server
class TestSharedContextLlamaServer:
    """The default: four slots share one context, here of 4096 tokens."""

    @pytest.fixture(autouse=True, scope="class")
    def _deploy(self, model_deployer):
        model_deployer.deploy("chat-llama-server-shared-context")

    def test_a_request_can_use_more_than_its_share_while_others_run(self, client):
        """A quarter of the context is 1024 tokens, which the long prompt alone is over."""

        def ask(content: str):
            return client.chat.completions.create(
                model="chat-llama-server-shared-context",
                messages=[{"role": "user", "content": content}],
                max_tokens=32,
            )

        long_prompt = "The committee met again to discuss the bridge. " * 180 + "What did they discuss?"
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            long = pool.submit(ask, long_prompt)
            short = [pool.submit(ask, f"What is {n} plus {n}?") for n in range(1, 4)]
            answers = [future.result() for future in (long, *short)]

        assert answers[0].usage.prompt_tokens > 1024
        assert all(answer.choices[0].message.content for answer in answers)

    def test_requests_that_overfill_the_context_all_finish(self, client):
        """Three prompts of over 1366 tokens don't fit in 4096 together, so llama-server pauses the newest."""

        def ask(subject: str):
            return client.chat.completions.create(
                model="chat-llama-server-shared-context",
                messages=[{"role": "user", "content": f"The {subject} was discussed again by the committee. " * 180}],
                max_tokens=32,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            answers = list(pool.map(ask, ("bridge", "school", "market")))

        assert sum(answer.usage.prompt_tokens for answer in answers) > 4096
        assert all(answer.choices[0].message.content for answer in answers)

    def test_one_context_is_launched_for_every_slot(self):
        cmdline = _llama_server("chat-llama-server-shared-context").cmdline()
        assert cmdline[cmdline.index("--parallel") + 1] == "4"
        assert cmdline[cmdline.index("-c") + 1] == "4096"
        assert "--kv-unified" in cmdline


@pytest.mark.integration
@pytest.mark.llama_server
class TestForcedToolChoiceLlamaServer:
    """A named `tool_choice` forces that function; runs on the Qwen3 GGUF because Qwen3.5 ignores forcing."""

    @pytest.fixture(autouse=True, scope="class")
    def _deploy(self, model_deployer):
        model_deployer.deploy("forced-tools-llama-server")

    def test_named_function_tool_choice_forces_that_function(self, client):
        # The question asks for the other tool, so only forcing produces a get_time call.
        completion = client.chat.completions.create(
            model="forced-tools-llama-server",
            messages=[{"role": "user", "content": "What is the weather in Paris?"}],
            tools=[_WEATHER_TOOL, _TIME_TOOL],
            tool_choice={"type": "function", "function": {"name": "get_time"}},
            max_tokens=512,
            seed=1,
        )
        tool_calls = completion.choices[0].message.tool_calls
        assert tool_calls, f"expected a forced tool call, got message={completion.choices[0].message!r}"
        assert [call.function.name for call in tool_calls] == ["get_time"]


@pytest.mark.integration
@pytest.mark.llama_server
class TestChatLlamaServerResponseFormat:
    """response_format tests using non-reasoning `chat-llama-server-plain`; the
    reasoning+response_format combo is covered separately (see TestChatLlamaServer)."""

    @pytest.fixture(autouse=True, scope="class")
    def _deploy(self, model_deployer):
        model_deployer.deploy("chat-llama-server-plain")

    def test_response_format_json_object_without_schema_returns_an_object(self, client):
        completion = client.chat.completions.create(
            model="chat-llama-server-plain",
            messages=[
                {
                    "role": "user",
                    "content": 'What is the capital of France? Answer as a JSON object with one key, "capital".',
                }
            ],
            response_format={"type": "json_object"},
            max_tokens=256,
        )
        assert completion.choices[0].finish_reason == "stop"
        assert isinstance(json.loads(completion.choices[0].message.content), dict)

    def test_response_format_json_schema_constrains_unprompted_output(self, client):
        """A natural-language question + json_schema → schema-conformant output."""
        schema = {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "country": {"type": "string"},
            },
            "required": ["city", "country"],
            "additionalProperties": False,
        }
        completion = client.chat.completions.create(
            model="chat-llama-server-plain",
            messages=[{"role": "user", "content": "Where is the Eiffel Tower located?"}],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "location", "schema": schema, "strict": True},
            },
            max_tokens=64,
        )
        content = completion.choices[0].message.content
        assert content
        parsed = json.loads(content)
        assert set(parsed.keys()) == {"city", "country"}
        assert isinstance(parsed["city"], str) and parsed["city"]
        assert isinstance(parsed["country"], str) and parsed["country"]

    def test_response_format_json_schema_streaming_constrains_unprompted_output(self, client):
        """Same intent on the streaming path."""
        schema = {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
            "additionalProperties": False,
        }
        stream = client.chat.completions.create(
            model="chat-llama-server-plain",
            messages=[{"role": "user", "content": "What is the capital of France?"}],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": schema, "strict": True},
            },
            max_tokens=64,
            stream=True,
        )
        chunks = []
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                chunks.append(chunk.choices[0].delta.content)
        content = "".join(chunks)
        assert content
        parsed = json.loads(content)
        assert set(parsed.keys()) == {"answer"}
        assert isinstance(parsed["answer"], str) and parsed["answer"]

    def test_response_format_coexists_with_tool_choice_none(self, client):
        """tool_choice='none' is the safe escape valve: tools listed but inert,
        schema enforced on content output.
        """
        schema = {
            "type": "object",
            "properties": {"city": {"type": "string"}, "country": {"type": "string"}},
            "required": ["city", "country"],
            "additionalProperties": False,
        }
        completion = client.chat.completions.create(
            model="chat-llama-server-plain",
            messages=[{"role": "user", "content": "Where is the Eiffel Tower located?"}],
            tools=[_WEATHER_TOOL],
            tool_choice="none",
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "location", "schema": schema, "strict": True},
            },
            max_tokens=512,  # headroom for the reasoning preamble to not crowd out the answer
        )
        assert not completion.choices[0].message.tool_calls
        content = completion.choices[0].message.content
        assert content
        parsed = json.loads(content)
        assert set(parsed.keys()) == {"city", "country"}


@pytest.mark.integration
@pytest.mark.llama_server
@pytest.mark.cuda
@pytest.mark.vulkan
@pytest.mark.metal
class TestChatLlamaServerGpu:
    """End-to-end GPU offload through the llama_server loader: same shape as
    `TestChatLlamaServerResponseFormat` but deployed with `num_gpus=1`, so the
    loader passes real `-ngl` offload instead of the forced `-ngl 0`."""

    @pytest.fixture(autouse=True, scope="class")
    def _deploy(self, model_deployer):
        model_deployer.deploy("chat-llama-server-gpu")

    def test_chat_completion(self, client):
        completion = client.chat.completions.create(
            model="chat-llama-server-gpu",
            messages=[{"role": "user", "content": "What is the capital of France?"}],
            max_tokens=32,
            temperature=0.0,
            seed=1,
        )
        content = completion.choices[0].message.content
        assert content
        assert "Paris" in content

    def test_tool_calling_llama_server_gpu_loader(self, client):
        completion = client.chat.completions.create(
            model="chat-llama-server-gpu",
            messages=[{"role": "user", "content": "What is the weather in Paris?"}],
            tools=[_WEATHER_TOOL],
            tool_choice="auto",
            max_tokens=128,
        )
        tool_calls = completion.choices[0].message.tool_calls
        assert tool_calls, f"expected a tool call, got content={completion.choices[0].message.content!r}"
        assert tool_calls[0].function.name == "get_weather"
        assert "Paris" in tool_calls[0].function.arguments
        assert completion.choices[0].finish_reason == "tool_calls"


@pytest.mark.integration
@pytest.mark.llama_server
def test_embeddings_llama_server(client, model_deployer):
    """Real embeddings through a live llama-server subprocess (`--embedding`);
    `test_embeddings` covers only the vllm loader."""
    model_deployer.deploy("embed-model-llama-server")
    response = client.embeddings.create(model="embed-model-llama-server", input=["Hello world", "Modelship is great"])
    assert len(response.data) == 2
    assert len(response.data[0].embedding) > 0

    # An encoder needs its whole input in one batch, whose default is 512 tokens.
    response = client.embeddings.create(model="embed-model-llama-server", input="The quick brown fox jumps. " * 150)
    assert response.usage.prompt_tokens > 512
    assert len(response.data[0].embedding) > 0


@pytest.mark.integration
@pytest.mark.llama_server
def test_a_model_on_the_wrong_endpoint_gets_openais_refusal(client, model_deployer):
    model_deployer.deploy("chat-llama-server-plain", "embed-model-llama-server")
    with pytest.raises(openai.PermissionDeniedError, match="not allowed to sample from this model"):
        client.chat.completions.create(
            model="embed-model-llama-server", messages=[{"role": "user", "content": "hi"}], max_tokens=8
        )
    with pytest.raises(openai.NotFoundError) as refused:
        client.responses.create(model="embed-model-llama-server", input="hi", max_output_tokens=16)
    assert refused.value.code == "model_not_found"
    with pytest.raises(openai.PermissionDeniedError, match="not allowed to generate embeddings from this model"):
        client.embeddings.create(model="chat-llama-server-plain", input="hi")


@pytest.mark.integration
@pytest.mark.llama_server
def test_deploy_with_inferred_model_name(client, model_deployer):
    """`--model` with no `--name`: the name inferred from the ref is what the
    gateway serves under."""
    ref = MODEL_CONFIGS["chat-llama-server-plain"]["model"]
    model_deployer.deploy_cli(
        "--model",
        ref,
        "--model.loader",
        "llama_server",
        "--model.usecase",
        "generate",
        "--model.num-cpus",
        "6",
        "--model.llama-server-config.reasoning",
        "off",
    )

    inferred = infer_model_name(ref)
    assert inferred in {m.id for m in client.models.list().data}
    completion = client.chat.completions.create(
        model=inferred,
        messages=[{"role": "user", "content": "Say hi"}],
        max_tokens=16,
    )
    assert completion.choices[0].message.content


@pytest.mark.integration
@pytest.mark.llama_server
class TestChatVlmLlamaServer:
    """Vision through a real llama-server subprocess launched with `--mmproj`, over
    every accepted image part shape. Asserted on `prompt_tokens`: a dropped image
    still answers fluently, and only the token count falls back to the text baseline."""

    _QUESTION = "What color is this image? Answer in one word."

    @pytest.fixture(autouse=True, scope="class")
    def _deploy(self, model_deployer):
        # chat-llama-server rides along with no mmproj — the rejection case.
        model_deployer.deploy_raw(
            [MODEL_CONFIGS["chat-vlm-llama-server"], {**MODEL_CONFIGS["chat-llama-server"], "num_cpus": 2}]
        )

    @pytest.fixture(scope="class")
    def text_only_prompt_tokens(self, client) -> int:
        completion = client.chat.completions.create(
            model="chat-vlm-llama-server",
            messages=[{"role": "user", "content": self._QUESTION}],
            max_tokens=8,
        )
        return completion.usage.prompt_tokens

    @pytest.mark.parametrize(
        "part",
        [
            pytest.param({"type": "image_url", "image_url": {"url": RED_IMAGE_DATA_URI}}, id="image_url-object"),
            pytest.param({"type": "image_url", "image_url": RED_IMAGE_DATA_URI}, id="image_url-bare-string"),
            pytest.param({"type": "input_image", "image_url": RED_IMAGE_DATA_URI}, id="input_image"),
        ],
    )
    def test_every_image_part_shape_reaches_the_backend(self, client, text_only_prompt_tokens, part):
        completion = client.chat.completions.create(
            model="chat-vlm-llama-server",
            messages=[{"role": "user", "content": [{"type": "text", "text": self._QUESTION}, part]}],
            max_tokens=16,
            temperature=0.0,
        )
        assert completion.choices[0].message.content
        # The 64x64 test image is 16 patch tokens at the smallest mmproj encoders; a dropped image adds none.
        assert completion.usage.prompt_tokens > text_only_prompt_tokens + 8
        assert "red" in completion.choices[0].message.content.lower()

    def test_image_url_streaming(self, client):
        stream = client.chat.completions.create(
            model="chat-vlm-llama-server",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": self._QUESTION},
                        {"type": "image_url", "image_url": {"url": RED_IMAGE_DATA_URI}},
                    ],
                }
            ],
            max_tokens=16,
            temperature=0.0,
            stream=True,
        )
        chunks = [c.choices[0].delta.content for c in stream if c.choices[0].delta.content]
        assert "red" in "".join(chunks).lower()

    def test_responses_input_image(self, client, text_only_prompt_tokens):
        response = client.responses.create(
            model="chat-vlm-llama-server",
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": self._QUESTION},
                        {"type": "input_image", "image_url": RED_IMAGE_DATA_URI},
                    ],
                }
            ],
            max_output_tokens=16,
            temperature=0.0,
        )
        assert response.usage.input_tokens > text_only_prompt_tokens + 8
        assert "red" in response.output_text.lower()

    def test_text_only_request_still_works(self, client):
        completion = client.chat.completions.create(
            model="chat-vlm-llama-server",
            messages=[{"role": "user", "content": "Say hi."}],
            max_tokens=8,
        )
        assert completion.choices[0].message.content

    def test_image_rejected_without_mmproj(self, client):
        with pytest.raises(openai.BadRequestError, match="does not support image input"):
            client.chat.completions.create(
                model="chat-llama-server",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": self._QUESTION},
                            {"type": "image_url", "image_url": {"url": RED_IMAGE_DATA_URI}},
                        ],
                    }
                ],
                max_tokens=16,
            )
