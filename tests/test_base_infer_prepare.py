"""`BaseInfer`'s shared chat and Responses preparation, through a loader that
counts each message as 10 tokens."""

import pytest

from modelship.infer.base_infer import BaseInfer, ContentSupport
from modelship.infer.infer_config import ModelLoader, ModelshipModelConfig, ModelUsecase, RawRequestProxy
from modelship.openai.protocol import ChatCompletionRequest, EmbeddingRequest, ErrorResponse, ResponsesRequest

_TOKENS_PER_MESSAGE = 10


class _Infer(BaseInfer[ChatCompletionRequest]):
    def __init__(
        self,
        *,
        context: int | None = 1000,
        count_fails: bool = False,
        accepts: bool = True,
        usecase: ModelUsecase = ModelUsecase.generate,
    ):
        super().__init__(
            ModelshipModelConfig(name="m", model="org/m", usecase=usecase, loader=ModelLoader.llama_server)
        )
        self.context = context
        self.count_fails = count_fails
        self.accepts = accepts

    def shutdown(self) -> None: ...

    async def start(self) -> None: ...

    async def warmup(self) -> None: ...

    def _accepts_chat(self) -> bool:
        return self.accepts

    def _content_support(self) -> ContentSupport:
        return ContentSupport(image_types=frozenset(), audio=False)

    def _context_length(self) -> int | None:
        return self.context

    def _token_counter(self, request):
        async def count(messages: list[dict]) -> int:
            if self.count_fails:
                raise RuntimeError("tokenizer unavailable")
            return _TOKENS_PER_MESSAGE * len(messages)

        return count

    async def _build_chat(self, request, raw_request):
        return request


def _refusal(error: object) -> tuple[int, str, str | None]:
    assert isinstance(error, ErrorResponse)
    assert (error.error.type, error.error.param) == ("invalid_request_error", None)
    return error._http_status, error.error.message, error.error.code


def _conversation(turns: int) -> list[dict]:
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(turns)]


async def _prepare(infer: _Infer, **kwargs) -> ChatCompletionRequest | ErrorResponse:
    request = ResponsesRequest(model="m", input=_conversation(5), **kwargs)
    return await infer._prepare_responses(request, RawRequestProxy({}))


class TestResponsesTruncation:
    @pytest.mark.asyncio
    async def test_auto_drops_the_oldest_messages_to_leave_the_output_room(self):
        prepared = await _prepare(_Infer(context=50), truncation="auto", max_output_tokens=20)

        assert isinstance(prepared, ChatCompletionRequest)
        assert [m["content"] for m in prepared.messages] == ["m2", "m3", "m4"]

    @pytest.mark.asyncio
    async def test_a_prompt_that_fills_the_context_leaves_one_token_for_output(self):
        prepared = await _prepare(_Infer(context=50), truncation="auto")

        assert isinstance(prepared, ChatCompletionRequest)
        assert len(prepared.messages) == 4

    @pytest.mark.asyncio
    @pytest.mark.parametrize("infer", [_Infer(context=None), _Infer(context=20, count_fails=True)])
    async def test_without_a_context_or_a_count_the_messages_go_whole(self, infer):
        prepared = await _prepare(infer, truncation="auto")

        assert isinstance(prepared, ChatCompletionRequest)
        assert len(prepared.messages) == 5

    @pytest.mark.asyncio
    async def test_disabled_keeps_every_message(self):
        prepared = await _prepare(_Infer(context=20))

        assert isinstance(prepared, ChatCompletionRequest)
        assert len(prepared.messages) == 5


class TestRefusals:
    @pytest.mark.asyncio
    async def test_a_model_on_an_endpoint_it_cannot_serve_gets_openais_refusal(self):
        raw = RawRequestProxy({})
        chat = ChatCompletionRequest(model="m", messages=_conversation(1))
        embedding_model, chat_model = _Infer(usecase=ModelUsecase.embed), _Infer()

        message = "You are not allowed to sample from this model"
        assert _refusal(await embedding_model.create_chat_completion(chat, raw)) == (403, message, None)
        message = "The model `m` does not exist or you do not have access to it."
        response = await embedding_model.create_response(ResponsesRequest(model="m", input="hi"), raw)
        assert _refusal(response) == (404, message, "model_not_found")
        message = "You are not allowed to generate embeddings from this model"
        embedding = await chat_model.create_embedding(EmbeddingRequest(model="m", input="hi"), raw)
        assert _refusal(embedding) == (403, message, None)

    @pytest.mark.asyncio
    async def test_a_loader_that_takes_no_chat_answers_unsupported(self):
        infer = _Infer(accepts=False)
        chat = ChatCompletionRequest(model="m", messages=_conversation(1))

        for prepared in (
            await infer._prepare_chat(chat, RawRequestProxy({})),
            await _prepare(infer),
        ):
            assert isinstance(prepared, ErrorResponse)
            assert prepared._http_status == 404

    @pytest.mark.asyncio
    async def test_content_the_model_does_not_take_is_refused(self):
        image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
        chat = ChatCompletionRequest(model="m", messages=[{"role": "user", "content": [image]}])

        prepared = await _Infer()._prepare_chat(chat, RawRequestProxy({}))

        assert isinstance(prepared, ErrorResponse)
        assert prepared.error.type == "invalid_request_error"

    @pytest.mark.asyncio
    async def test_content_a_responses_request_may_not_send_is_named_by_its_input(self):
        # the refusal is of a chat message the adapter built, which the client never sent
        image = {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}
        request = ResponsesRequest(model="m", input=[{"role": "user", "content": [image]}])

        prepared = await _Infer()._prepare_responses(request, RawRequestProxy({}))

        assert isinstance(prepared, ErrorResponse)
        assert (prepared.error.message, prepared.error.param) == ("This model does not support image input.", "input")
