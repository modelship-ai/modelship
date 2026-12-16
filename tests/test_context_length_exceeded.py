"""A prompt that doesn't fit the model's context is answered as OpenAI answers it: `context_length_exceeded`, in
OpenAI's words for the endpoint, whichever loader refused it. The engines' own messages are read from their real
validators and error bodies, so a bump of either that rewords them fails here."""

import json
from types import SimpleNamespace

import httpx
import pytest

from modelship.infer.base_infer import BaseInfer, ContentSupport
from modelship.infer.infer_config import RawRequestProxy
from modelship.infer.vllm.vllm_infer import VllmInfer, VllmValidationError, _context_overflow, _to_error_response
from modelship.openai.protocol import (
    CONTEXT_LENGTH_EXCEEDED,
    ChatCompletionRequest,
    ChatCompletionStreamResponse,
    ErrorResponse,
    ResponsesRequest,
    client_safe,
    context_length_error,
    for_responses,
    response_error_code,
)
from tests.test_llama_server_infer import (  # noqa: F401 (the two fixtures run for every test here)
    _infer_with_client,
    _request,
    _responses_request,
    cpu_variant,
    socket_root,
)

CHAT_WORDS = (
    "This model's maximum context length is 256 tokens. However, your messages resulted in 430 tokens. "
    "Please reduce the length of the messages."
)
RESPONSES_WORDS = "Your input exceeds the context window of this model. Please adjust your input and try again."

# what llama-server b12981 sends for a prompt past a slot's context, with HTTP status 400
LLAMA_BODY = {
    "error": {
        "code": 400,
        "message": "request (430 tokens) exceeds the available context size (256 tokens), try increasing it",
        "type": "exceed_context_size_error",
        "n_prompt_tokens": 430,
        "n_ctx": 256,
    }
}


def _raw() -> RawRequestProxy:
    return RawRequestProxy(None, {})


async def _events(stream) -> list[dict]:
    return [event async for event in stream]


class TestErrorShapes:
    def test_chat_names_both_sizes_with_messages_as_the_param(self):
        error = context_length_error(256, 430)

        assert (error.error.message, error.error.param, error.error.code, error.error.type) == (
            CHAT_WORDS,
            "messages",
            CONTEXT_LENGTH_EXCEEDED,
            "invalid_request_error",
        )
        assert error._http_status == 400

    def test_without_the_prompts_size_the_sentence_that_names_it_is_left_out(self):
        assert context_length_error(256).error.message == (
            "This model's maximum context length is 256 tokens. Please reduce the length of the messages."
        )

    def test_responses_words_it_with_input_as_the_param(self):
        error = for_responses(context_length_error(256, 430))

        assert (error.error.message, error.error.param, error.error.code) == (
            RESPONSES_WORDS,
            "input",
            CONTEXT_LENGTH_EXCEEDED,
        )
        assert error._http_status == 400

    def test_any_other_error_is_the_same_on_responses(self):
        other = ErrorResponse.model_validate({"error": {"message": "no", "type": "invalid_request_error"}})

        assert for_responses(other) is other

    def test_a_failed_response_carries_the_code(self):
        assert response_error_code(context_length_error(256, 430)) == CONTEXT_LENGTH_EXCEEDED

    def test_a_failed_event_with_the_code_reaches_the_client(self):
        failed = {"type": "response.failed", "response": {"error": {"code": CONTEXT_LENGTH_EXCEEDED, "message": "m"}}}

        assert client_safe(failed) == failed


class TestLlamaServer:
    @staticmethod
    def _refusing():
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(400, json=LLAMA_BODY)

        return _infer_with_client(handler)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stream", [False, True])
    async def test_chat_is_a_400_in_openais_words(self, stream):
        result = await self._refusing().create_chat_completion(_request(stream=stream), _raw())

        assert isinstance(result, ErrorResponse)
        assert (result._http_status, result.error.code, result.error.param, result.error.message) == (
            400,
            CONTEXT_LENGTH_EXCEEDED,
            "messages",
            CHAT_WORDS,
        )

    @pytest.mark.asyncio
    async def test_a_response_is_a_400_in_the_responses_words(self):
        result = await self._refusing().create_response(_responses_request(), _raw())

        assert isinstance(result, ErrorResponse)
        assert (result._http_status, result.error.code, result.error.param, result.error.message) == (
            400,
            CONTEXT_LENGTH_EXCEEDED,
            "input",
            RESPONSES_WORDS,
        )

    @pytest.mark.asyncio
    async def test_a_streamed_response_is_a_stream_that_fails_at_once(self):
        result = await self._refusing().create_response(_responses_request(stream=True), _raw())

        assert not isinstance(result, ErrorResponse)
        events = await _events(result)
        assert [event["type"] for event in events][-1] == "response.failed"
        assert "response.created" in [event["type"] for event in events]
        failed = events[-1]["response"]
        assert failed["status"] == "failed"
        assert failed["error"] == {"code": CONTEXT_LENGTH_EXCEEDED, "message": RESPONSES_WORDS}

    @pytest.mark.asyncio
    async def test_a_refusal_after_the_stream_started_fails_the_response(self):
        sse = f"data: {json.dumps(LLAMA_BODY)}\n\n"

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=sse.encode(), headers={"content-type": "text/event-stream"})

        result = await _infer_with_client(handler).create_response(_responses_request(stream=True), _raw())

        assert not isinstance(result, ErrorResponse)
        failed = (await _events(result))[-1]["response"]
        assert failed["error"] == {"code": CONTEXT_LENGTH_EXCEEDED, "message": RESPONSES_WORDS}

    @pytest.mark.asyncio
    async def test_another_refusal_keeps_llama_servers_words(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(400, json={"error": {"message": "bad request", "type": "invalid_request_error"}})

        result = await _infer_with_client(handler).create_chat_completion(_request(), _raw())

        assert isinstance(result, ErrorResponse)
        assert (result.error.code, result.error.message) == (None, "bad request")


class TestVllmContextOverflow:
    """vLLM's own validators raise the refusals `_context_overflow` reads; their words are the contract."""

    @staticmethod
    def _tokens(count: int, context: int = 100) -> VllmValidationError:
        from vllm.renderers.params import TokenizeParams

        params = TokenizeParams(max_total_tokens=context, max_output_tokens=0)
        with pytest.raises(VllmValidationError) as raised:
            params._token_len_check(None, list(range(count)))
        return raised.value

    @staticmethod
    def _characters(count: int, context: int = 100) -> VllmValidationError:
        from vllm.renderers.params import TokenizeParams

        params = TokenizeParams(max_total_tokens=context, max_output_tokens=0)
        with pytest.raises(VllmValidationError) as raised:
            params._text_len_check(SimpleNamespace(max_chars_per_token=2), "x" * count)
        return raised.value

    @staticmethod
    def _engine(prompt_len: int, context: int = 100) -> VllmValidationError:
        from vllm.v1.engine.input_processor import InputProcessor

        processor = SimpleNamespace(
            skip_prompt_length_check=False,
            supports_mm_inputs=False,
            model_config=SimpleNamespace(max_model_len=context, runner_type="generate"),
        )
        with pytest.raises(VllmValidationError) as raised:
            InputProcessor._validate_prompt_len(processor, prompt_len, "decoder")
        return raised.value

    def test_a_prompt_past_the_context_names_both_sizes(self):
        error = _context_overflow(self._tokens(150))

        assert error is not None
        assert error.error.message == context_length_error(100, 150).error.message
        assert (error.error.code, error.error.param) == (CONTEXT_LENGTH_EXCEEDED, "messages")

    def test_a_prompt_too_long_in_characters_has_no_token_count(self):
        error = _context_overflow(self._characters(500))

        assert error is not None
        assert error.error.message == context_length_error(100).error.message

    @pytest.mark.parametrize("prompt_len", [101, 100])
    def test_a_prompt_the_engine_refuses_names_both_sizes(self, prompt_len):
        error = _context_overflow(self._engine(prompt_len))

        assert error is not None
        assert error.error.message == context_length_error(100, prompt_len).error.message

    def test_any_other_refusal_is_not_an_overflow(self):
        assert _context_overflow(VllmValidationError("The decoder prompt cannot be empty")) is None
        assert _context_overflow(VllmValidationError("bad", parameter="temperature", value=9)) is None

    def test_the_loader_answers_the_refusal_in_openais_shape(self):
        error = _to_error_response(self._tokens(150))

        assert (error._http_status, error.error.code) == (400, CONTEXT_LENGTH_EXCEEDED)


class _Refusing(BaseInfer[ChatCompletionRequest]):
    """A loader whose engine refuses every prompt as too long."""

    def __init__(self):
        pass

    def shutdown(self) -> None: ...

    async def start(self) -> None: ...

    async def warmup(self) -> None: ...

    def _accepts_chat(self) -> bool:
        return True

    def _content_support(self) -> ContentSupport:
        return ContentSupport(image=False, audio=False)

    async def _build_chat(self, request, raw_request):
        return context_length_error(256, 430)


class TestWhatEveryLoaderGets:
    @pytest.mark.asyncio
    async def test_chat_keeps_the_chat_words(self):
        result = await _Refusing().create_chat_completion(
            ChatCompletionRequest(model="m", messages=[{"role": "user", "content": "hi"}], stream=True), _raw()
        )

        assert isinstance(result, ErrorResponse)
        assert result.error.message == CHAT_WORDS

    @pytest.mark.asyncio
    async def test_a_response_gets_the_responses_words(self):
        result = await _Refusing().create_response(ResponsesRequest(model="m", input="hi"), _raw())

        assert isinstance(result, ErrorResponse)
        assert (result.error.message, result.error.param) == (RESPONSES_WORDS, "input")

    @pytest.mark.asyncio
    async def test_a_streamed_response_pins_the_id_it_was_given(self):
        result = await _Refusing().create_response(
            ResponsesRequest(model="m", input="hi", stream=True), _raw(), response_id="resp_fixed"
        )

        assert not isinstance(result, ErrorResponse)
        events = await _events(result)
        assert {event["response"]["id"] for event in events} == {"resp_fixed"}


def _vllm_chunk() -> ChatCompletionStreamResponse:
    return ChatCompletionStreamResponse(
        id="chatcmpl-1", created=0, model="m", choices=[{"index": 0, "delta": {"content": "hi"}}]
    )


class TestVllmStreamedChat:
    """The engine refuses a prompt it takes, once more, before any chunk: that is an HTTP error, not a stream."""

    @staticmethod
    def _infer(chunks):
        infer = object.__new__(VllmInfer)
        infer._chat_chunks = lambda *args: chunks()  # type: ignore[method-assign]
        return infer

    @pytest.mark.asyncio
    async def test_a_refusal_before_the_first_chunk_is_an_http_error(self):
        async def chunks():
            raise VllmValidationError("The decoder prompt (length 101) is longer than the maximum model length of 100.")
            yield

        result = await self._infer(chunks)._create_chat_completion_stream(_request(stream=True), None, _raw())  # type: ignore[arg-type]

        assert isinstance(result, ErrorResponse)
        assert (result._http_status, result.error.code, result.error.message) == (
            400,
            CONTEXT_LENGTH_EXCEEDED,
            context_length_error(100, 101).error.message,
        )

    @pytest.mark.asyncio
    async def test_a_stream_that_started_goes_out_whole(self):
        async def chunks():
            yield _vllm_chunk()
            yield _vllm_chunk()

        result = await self._infer(chunks)._create_chat_completion_stream(_request(stream=True), None, _raw())  # type: ignore[arg-type]

        assert not isinstance(result, ErrorResponse)
        frames = [frame async for frame in result]
        assert len(frames) == 3 and frames[-1] == "data: [DONE]\n\n"

    @pytest.mark.asyncio
    async def test_a_failure_after_the_first_chunk_is_an_error_chunk(self):
        async def chunks():
            yield _vllm_chunk()
            raise VllmValidationError("The decoder prompt (length 101) is longer than the maximum model length of 100.")

        result = await self._infer(chunks)._create_chat_completion_stream(_request(stream=True), None, _raw())  # type: ignore[arg-type]

        assert not isinstance(result, ErrorResponse)
        frames = [frame async for frame in result]
        assert CONTEXT_LENGTH_EXCEEDED in frames[1] and frames[-1] == "data: [DONE]\n\n"

    @pytest.mark.asyncio
    async def test_an_unexpected_failure_before_the_first_chunk_is_reported_in_the_stream(self):
        async def chunks():
            raise RuntimeError("engine died")
            yield

        result = await self._infer(chunks)._create_chat_completion_stream(_request(stream=True), None, _raw())  # type: ignore[arg-type]

        assert not isinstance(result, ErrorResponse)
        frames = [frame async for frame in result]
        assert "Internal error during generation" in frames[0] and "engine died" not in frames[0]
