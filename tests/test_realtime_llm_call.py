"""`LlmCall` and the session's truncation: what a response's LLM call drops of a long conversation, and when."""

from typing import Any

import pytest

from modelship.infer.pipelines.realtime.conversation import Conversation
from modelship.infer.pipelines.realtime.output.llm_call import LlmCall
from modelship.infer.pipelines.realtime.output.truncation import ConversationTruncation, InputTruncation
from modelship.openai.protocol import ErrorResponse, create_error_response
from modelship.openai.protocol.realtime import (
    AssistantMessage,
    InputText,
    Item,
    OutputText,
    RealtimeSession,
    UserMessage,
)
from modelship.openai.protocol.realtime_truncation import RetentionRatio

TOO_LONG = create_error_response("The prompt is too long.", prompt_too_long=True)


def _done(total: int, reasoning: int = 0) -> dict[str, Any]:
    usage = {"total_tokens": total, "output_tokens_details": {"reasoning_tokens": reasoning}}
    return {"type": "response.completed", "response": {"status": "completed", "usage": usage}}


class _Calls:
    """The LLM: answers each call with the next of *answers*, and records how many items each call got."""

    def __init__(self, *answers: dict | ErrorResponse):
        self.answers = list(answers)
        self.sent: list[int] = []
        self.ended = 0

    def respond(self, model: str, request, session_id: str):
        self.sent.append(len(request.input))

        async def answer(event):
            yield event
            self.ended += 1

        return answer(self.answers.pop(0))


def _conversation(exchanges: int = 10) -> Conversation:
    """*exchanges* answered questions and one more, all as long: each item is a 21st of the text when there are ten."""
    conversation = Conversation()
    for n in range(exchanges):
        conversation.insert(_user(n))
        text = OutputText(type="output_text", text="x" * 99)
        conversation.insert(AssistantMessage(id=f"a{n}", type="message", role="assistant", content=[text]))
    conversation.insert(_user(exchanges))
    return conversation


def _user(n: int) -> Item:
    return UserMessage(id=f"q{n}", type="message", role="user", content=[InputText(type="input_text", text="x" * 105)])


def _ratio(ratio: float, post_instructions: int | None = None) -> RetentionRatio:
    limits = {} if post_instructions is None else {"token_limits": {"post_instructions": post_instructions}}
    return RetentionRatio.model_validate({"type": "retention_ratio", "retention_ratio": ratio, **limits})


def _state(truncation: Any) -> RealtimeSession:
    return RealtimeSession(
        id="s1", object="realtime.session", type="realtime", model="assistant", expires_at=0, truncation=truncation
    )


class _Session:
    """A session's *conversation* and its truncation, with the LLM answering as *calls* says."""

    def __init__(
        self,
        calls: _Calls,
        conversation: Conversation | None = None,
        truncation: Any = "auto",
        context_length: int | None = None,
        total: int | None = None,
    ):
        self.calls = calls
        self.conversation = conversation or _conversation()
        self.state = _state(truncation)
        self.truncation = ConversationTruncation(self.state, self.conversation, context_length)
        if total is not None:
            self.truncation.record_total({"total_tokens": total})

    async def respond(self, own_input: list[Item] | None = None, joins: bool = True, **fields: Any) -> list[Any]:
        """The events of one response's call."""
        call = LlmCall(
            self.calls,  # type: ignore[arg-type]
            "qwen",
            "s1",
            self.conversation.context_items if own_input is None else own_input,
            {"instructions": None, "tools": None, "max_output_tokens": None, "stream": True, **fields},
            None,
            self.truncation if own_input is None else InputTruncation(self.state),
            joins_conversation=joins,
        )
        answer = await call.start_once_transcribed()
        assert not hasattr(answer, "message")
        return [event async for event in answer]  # type: ignore[union-attr]


class TestARefusedPrompt:
    @pytest.mark.asyncio
    async def test_it_goes_again_without_the_oldest_part_until_the_model_takes_it(self):
        session = _Session(_Calls(TOO_LONG, TOO_LONG, _done(50)))
        assert await session.respond() == [_done(50)]
        # a fifth of 21 items, then of 15, each to the next question
        assert session.calls.sent == [21, 15, 11]
        assert len(session.conversation.context_items) == 11
        assert len(session.conversation.items) == 21
        # every refused call was read to its end
        assert session.calls.ended == 3

    @pytest.mark.asyncio
    async def test_the_ratio_says_how_much_goes(self):
        session = _Session(_Calls(TOO_LONG, _done(50)), truncation=_ratio(0.5))
        await session.respond()
        assert session.calls.sent == [21, 9]

    @pytest.mark.asyncio
    async def test_with_only_the_last_exchange_left_the_client_gets_the_refusal(self):
        session = _Session(_Calls(*[TOO_LONG] * 3), _conversation(exchanges=2))
        assert await session.respond() == [TOO_LONG]
        assert session.calls.sent == [5, 3, 1]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("own", [False, True])
    async def test_disabled_drops_nothing(self, own):
        session = _Session(_Calls(TOO_LONG), truncation="disabled", context_length=100, total=10_000)
        assert await session.respond(session.conversation.items if own else None) == [TOO_LONG]
        assert session.calls.sent == [21]

    @pytest.mark.asyncio
    async def test_any_other_refusal_is_the_clients(self):
        refusal = create_error_response("No.")
        session = _Session(_Calls(refusal))
        assert await session.respond() == [refusal]
        assert session.calls.sent == [21]

    @pytest.mark.asyncio
    async def test_a_responses_own_input_is_shortened_for_that_response_alone(self):
        # by the total, exchanges would go before the second response
        session = _Session(_Calls(TOO_LONG, _done(50), _done(50)), context_length=1000, total=880)
        await session.respond(session.conversation.items)
        assert session.calls.sent == [21, 15]
        assert len(session.conversation.context_items) == 21
        await session.respond()
        assert session.calls.sent == [21, 15, 15]


class TestTheLimit:
    """The LLM's count after its last answer, against the session's limit."""

    async def _sent(self, total: int | None, context_length: int | None, truncation: Any = "auto", **fields) -> int:
        session = _Session(_Calls(_done(50)), None, truncation, context_length, total)
        await session.respond(**fields)
        (sent,) = session.calls.sent
        return sent

    @pytest.mark.asyncio
    async def test_an_eighth_of_the_context_is_kept_for_the_answer(self):
        assert await self._sent(875, 1000) == 21
        # 80% of the limit is 700 tokens, 16.7 items
        assert await self._sent(880, 1000) == 15

    @pytest.mark.asyncio
    async def test_at_most_4096_tokens_are_kept_for_it(self):
        assert await self._sent(95_900, 100_000) == 21
        assert await self._sent(95_910, 100_000) == 15

    @pytest.mark.asyncio
    async def test_a_set_max_output_tokens_is_what_is_kept(self):
        assert await self._sent(980, 1000, max_output_tokens=20) == 21
        assert await self._sent(601, 1000, max_output_tokens=400) == 15

    @pytest.mark.asyncio
    async def test_the_further_over_the_limit_the_more_goes(self):
        # 700 of 1750 tokens stay
        assert await self._sent(1750, 1000) == 7

    @pytest.mark.asyncio
    async def test_post_instructions_counts_no_instructions_or_tools(self):
        # as much text as the conversation: half of the count is theirs
        assert await self._sent(1900, None, _ratio(0.5, 1000), instructions="x" * 3800) == 21
        assert await self._sent(2200, None, _ratio(0.5, 1000), instructions="x" * 3800) == 9

    @pytest.mark.asyncio
    async def test_the_context_still_holds_under_a_larger_post_instructions(self):
        assert await self._sent(880, 1000, _ratio(0.8, 50_000)) == 15

    @pytest.mark.asyncio
    async def test_without_a_count_or_a_limit_everything_goes_out(self):
        assert await self._sent(None, 10) == 21
        assert await self._sent(10_000, None) == 21


class TestTheCount:
    """What the next response goes by: 875 of 1,000 tokens are the limit."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("reasoning", "sent"), [(0, 15), (120, 21)])
    async def test_it_is_the_last_answers_total_less_its_reasoning(self, reasoning, sent):
        session = _Session(_Calls(_done(900, reasoning), _done(50)), context_length=1000)
        for _ in range(2):
            await session.respond()
        assert session.calls.sent == [21, sent]

    @pytest.mark.asyncio
    async def test_dropping_exchanges_forgets_it_so_that_they_go_once(self):
        failed = create_error_response("The engine died.", status_code=500)
        session = _Session(_Calls(failed, _done(700), _done(700)), context_length=1000, total=880)
        for _ in range(3):
            await session.respond()
        assert session.calls.sent == [15, 15, 15]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("own", [False, True])
    async def test_an_answer_outside_the_conversation_leaves_it_alone(self, own):
        session = _Session(_Calls(_done(900), _done(50)), context_length=1000, total=70)
        await session.respond(session.conversation.items if own else None, joins=own)
        await session.respond()
        assert session.calls.sent == [21, 21]
