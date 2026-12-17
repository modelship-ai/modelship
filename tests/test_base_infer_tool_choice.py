import pytest

from modelship.infer.base_infer import BaseInfer, ContentSupport
from modelship.infer.infer_config import RawRequestProxy
from modelship.openai.protocol import ChatCompletionRequest, ResponsesRequest, create_error_response
from modelship.openai.utils.call_marker import CallMarker
from modelship.openai.utils.tool_choice_none import BANNED

_TOOL = {"type": "function", "function": {"name": "f"}}
_MARKER = CallMarker(7, "<tool_call>")


class _Infer(BaseInfer[None]):
    def shutdown(self) -> None: ...

    async def start(self) -> None: ...

    async def warmup(self) -> None: ...

    def _accepts_chat(self) -> bool:
        return True

    def _content_support(self) -> ContentSupport:
        return ContentSupport(image=False, audio=False)

    async def _build_chat(self, request, raw_request):
        self.prepared = request
        return create_error_response("stop")


_HISTORY = [
    {"role": "user", "content": "hi"},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
    },
    {"role": "tool", "tool_call_id": "c1", "content": "done"},
]


def _infer(marker: CallMarker | None) -> _Infer:
    infer = object.__new__(_Infer)
    infer.call_marker = marker
    return infer


async def _chat(tool_choice: str, messages: list[dict], marker: CallMarker | None = None) -> ChatCompletionRequest:
    infer = _infer(marker)
    request = ChatCompletionRequest(model="m", messages=messages, tools=[_TOOL], tool_choice=tool_choice)
    await infer.create_chat_completion(request, RawRequestProxy(None, {}))
    return infer.prepared


async def _responses(tool_choice: str, input_: list[dict], marker: CallMarker | None) -> ChatCompletionRequest:
    infer = _infer(marker)
    request = ResponsesRequest(
        model="m", input=input_, tools=[{"type": "function", "name": "f"}], tool_choice=tool_choice
    )
    await infer.create_response(request, RawRequestProxy(None, {}))
    return infer.prepared


_FRESH = [{"role": "user", "content": "hi"}]
_RESPONSES_HISTORY = [
    {"type": "message", "role": "user", "content": "hi"},
    {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"},
    {"type": "function_call_output", "call_id": "c1", "output": "done"},
]


class TestToolChoiceNone:
    @pytest.mark.asyncio
    async def test_a_fresh_question_reaches_the_loader_without_tools(self):
        prepared = await _chat("none", _FRESH, _MARKER)

        assert prepared.tools is None
        assert prepared.tool_choice == "none"

    @pytest.mark.asyncio
    async def test_other_choices_keep_the_tools(self):
        assert (await _chat("auto", _FRESH, _MARKER)).tools == [_TOOL]

    @pytest.mark.asyncio
    async def test_a_history_with_calls_keeps_the_tools_and_bans_the_marker(self):
        prepared = await _chat("none", _HISTORY, _MARKER)

        assert prepared.tools == [_TOOL]
        assert prepared.logit_bias == {"7": BANNED}

    @pytest.mark.asyncio
    async def test_a_loader_without_a_marker_drops_the_tools(self):
        assert (await _chat("none", _HISTORY)).tools is None

    @pytest.mark.asyncio
    async def test_a_responses_history_with_calls_bans_the_marker(self):
        prepared = await _responses("none", _RESPONSES_HISTORY, _MARKER)

        assert prepared.tools is not None
        assert prepared.logit_bias == {"7": BANNED}

    @pytest.mark.asyncio
    async def test_a_fresh_responses_request_reaches_the_loader_without_tools(self):
        prepared = await _responses("none", [{"type": "message", "role": "user", "content": "hi"}], _MARKER)

        assert prepared.tools is None
