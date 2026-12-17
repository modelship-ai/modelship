from modelship.openai.protocol import ChatCompletionRequest
from modelship.openai.utils.call_marker import CallMarker
from modelship.openai.utils.tool_choice_none import BANNED, for_tool_choice_none

_TOOL = {"type": "function", "function": {"name": "f"}}
_CALL = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
_ROUND = [
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": None, "tool_calls": [_CALL]},
    {"role": "tool", "tool_call_id": "c1", "content": "done"},
]
_MARKER = CallMarker(7, "<tool_call>")


def _request(messages: list[dict], tool_choice: str | None = "none", **kwargs) -> ChatCompletionRequest:
    return ChatCompletionRequest(model="m", messages=messages, tools=[_TOOL], tool_choice=tool_choice, **kwargs)


class TestForToolChoiceNone:
    def test_a_history_with_calls_keeps_its_tools_and_bans_the_marker(self):
        shaped = for_tool_choice_none(_request(_ROUND), _MARKER)

        assert shaped.tools == [_TOOL]
        assert shaped.messages == _ROUND
        assert shaped.logit_bias == {"7": BANNED}
        assert shaped.tool_choice == "none"

    def test_a_new_question_after_calls_bans_the_marker_too(self):
        messages = [*_ROUND, {"role": "assistant", "content": "Done."}, {"role": "user", "content": "And now?"}]

        shaped = for_tool_choice_none(_request(messages), _MARKER)

        assert shaped.tools == [_TOOL]
        assert shaped.logit_bias == {"7": BANNED}

    def test_the_clients_own_bias_is_kept(self):
        shaped = for_tool_choice_none(_request(_ROUND, logit_bias={"7": 5.0, "8": -1.0}), _MARKER)

        assert shaped.logit_bias == {"7": 5.0, "8": -1.0}

    def test_a_fresh_question_loses_its_tools(self):
        shaped = for_tool_choice_none(_request([{"role": "user", "content": "hi"}]), _MARKER)

        assert shaped.tools is None
        assert shaped.logit_bias is None

    def test_a_model_without_a_marker_loses_its_tools(self):
        shaped = for_tool_choice_none(_request(_ROUND), None)

        assert shaped.tools is None
        assert shaped.messages == _ROUND

    def test_other_choices_are_left_as_they_are(self):
        for choice in ("auto", "required", None):
            request = _request(_ROUND, choice)
            assert for_tool_choice_none(request, _MARKER) is request

    def test_a_request_without_tools_is_left_as_it_is(self):
        request = ChatCompletionRequest(model="m", messages=_ROUND, tool_choice="none")

        assert for_tool_choice_none(request, _MARKER) is request

    def test_the_request_given_is_not_changed(self):
        request = _request(_ROUND)

        for_tool_choice_none(request, _MARKER)

        assert request.tools == [_TOOL]
        assert request.logit_bias is None
