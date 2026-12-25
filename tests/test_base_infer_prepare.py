"""`BaseInfer`'s shared chat and Responses preparation, through a loader that
counts each message as 10 tokens."""

import pytest

from modelship.infer.base_infer import BaseInfer, ContentSupport
from modelship.infer.infer_config import RawRequestProxy
from modelship.openai.protocol import ChatCompletionRequest, ErrorResponse, ResponsesRequest

_TOKENS_PER_MESSAGE = 10


class _Infer(BaseInfer[ChatCompletionRequest]):
    def __init__(self, *, context: int | None = 1000, count_fails: bool = False, accepts: bool = True):
        self.context = context
        self.count_fails = count_fails
        self.accepts = accepts

    def shutdown(self) -> None: ...

    async def start(self) -> None: ...

    async def warmup(self) -> None: ...

    def _accepts_chat(self) -> bool:
        return self.accepts

    def _content_support(self) -> ContentSupport:
        return ContentSupport(image=False, audio=False)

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
