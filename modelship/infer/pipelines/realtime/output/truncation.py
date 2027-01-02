"""What a session's `truncation` drops from the input of its LLM calls: `InputTruncation` for a response with an input
of its own, `ConversationTruncation` for one that answers the conversation. Whole exchanges go, the oldest first: a user
message with everything up to the next one."""

import json
from dataclasses import dataclass
from itertools import chain, takewhile
from typing import Any

from modelship.infer.pipelines.realtime.conversation import Conversation, as_input
from modelship.openai.protocol.realtime import (
    FunctionCall,
    FunctionCallOutput,
    Item,
    RealtimeSession,
    SystemMessage,
    UserMessage,
)
from modelship.openai.protocol.realtime_truncation import AUTO_RETENTION, RetentionRatio
from modelship.openai.protocol.responses.adapter import IMAGE_PART_TYPES

# the context kept free for an answer without `max_output_tokens`: this share of it, at most OpenAI's 4,096 tokens
_ANSWER_SHARE = 1 / 8
_ANSWER_TOKENS = 4096


@dataclass(frozen=True)
class Truncated:
    """What became of a list of items."""

    dropped: list[Item]
    kept: list[Item]


def drop_oldest_exchanges(items: list[Item], share_to_keep: float) -> Truncated | None:
    """Drops the oldest exchanges of *items*, at least one, until *share_to_keep* of the text is left. System messages
    at the start and the last exchange always stay; None when nothing else is left."""
    # a message without text yet isn't sent, so it can't be what the prompt starts with
    sent = [item for item in items if as_input([item])]
    system = list(takewhile(lambda item: isinstance(item, SystemMessage), sent))
    exchanges = _exchanges(sent[len(system) :])
    if len(exchanges) < 2:
        return None
    lengths = [_text_length_without_images(as_input(exchange)) for exchange in exchanges]
    to_drop = (1 - share_to_keep) * (_text_length_without_images(as_input(system)) + sum(lengths))
    count = 1
    while count < len(exchanges) - 1 and sum(lengths[:count]) < to_drop:
        count += 1
    return Truncated(dropped=list(chain(*exchanges[:count])), kept=[*system, *chain(*exchanges[count:])])


def _exchanges(items: list[Item]) -> list[list[Item]]:
    """*items* split before each user message, which every chat template takes first, but never between a call and its
    output."""
    output_at = {item.call_id: i for i, item in enumerate(items) if isinstance(item, FunctionCallOutput)}
    exchanges: list[list[Item]] = []
    # where the last output of the calls so far is
    outputs_end = -1
    for i, item in enumerate(items):
        if not exchanges or (isinstance(item, UserMessage) and i > outputs_end):
            exchanges.append([])
        exchanges[-1].append(item)
        if isinstance(item, FunctionCall):
            outputs_end = max(outputs_end, output_at.get(item.call_id, -1))
    return exchanges


def _text_length_without_images(value: Any) -> int:
    """The characters of *value*'s JSON. An image counts as nothing: the length of its data doesn't tell its tokens."""
    return len(json.dumps(_without_images(value), ensure_ascii=False))


def _without_images(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _without_images(part) for key, part in value.items()}
    if isinstance(value, list):
        return [
            _without_images(part)
            for part in value
            if not (isinstance(part, dict) and part.get("type") in IMAGE_PART_TYPES)
        ]
    return value


class InputTruncation:
    """Shortens the input a response brings along, as the `truncation` of the session whose settings are *state* says.
    Nothing tells how many tokens it has, so exchanges go only once the LLM refuses it."""

    def __init__(self, state: RealtimeSession):
        self._state = state

    def drop_exchanges_over_limit(self, items: list[Item], fields: dict[str, Any]) -> list[Item]:
        """What to send of *items* with the request *fields*."""
        return items

    def drop_exchanges_after_refusal(self, items: list[Item]) -> list[Item] | None:
        """What to send of *items*, which the LLM refused as too long; None when nothing more is dropped."""
        retention = self._retention()
        truncated = None if retention is None else self._drop(items, retention.retention_ratio)
        return None if truncated is None else truncated.kept

    def record_total(self, usage: dict[str, Any]) -> None:
        """Takes the LLM's *usage* for an answer that joined the conversation."""

    def _retention(self) -> RetentionRatio | None:
        """How much stays of an input over its limit; None when nothing is dropped."""
        truncation = self._state.truncation
        if truncation == "disabled":
            return None
        return truncation if isinstance(truncation, RetentionRatio) else AUTO_RETENTION

    def _drop(self, items: list[Item], share_to_keep: float) -> Truncated | None:
        return drop_oldest_exchanges(items, share_to_keep)


class ConversationTruncation(InputTruncation):
    """Shortens *conversation* for the rest of the session. *context_length* is the tokens the LLM's prompt and answer
    share, None when unknown."""

    def __init__(self, state: RealtimeSession, conversation: Conversation, context_length: int | None):
        super().__init__(state)
        self._conversation = conversation
        self._context_length = context_length
        # the prompt and the answer by the LLM's own count; None before the first answer and once exchanges went
        self._total_after_last_answer: int | None = None

    def drop_exchanges_over_limit(self, items: list[Item], fields: dict[str, Any]) -> list[Item]:
        """Goes by the LLM's count after its last answer, and drops until the session's share of the limit is used. The
        count covers the instructions and tools too; the conversation's part of it goes by its part of the text."""
        retention, total = self._retention(), self._total_after_last_answer
        if retention is None or total is None:
            return items
        text = _text_length_without_images(as_input(items))
        size = total * text / (text + _text_length_without_images([fields["instructions"], fields["tools"]]))
        limit = self._limit(retention, fields["max_output_tokens"], total - size)
        if limit is None or size <= limit:
            return items
        truncated = self._drop(items, retention.retention_ratio * max(limit, 0) / size)
        return items if truncated is None else truncated.kept

    def record_total(self, usage: dict[str, Any]) -> None:
        # the reasoning doesn't join the conversation
        reasoning = (usage.get("output_tokens_details") or {}).get("reasoning_tokens") or 0
        self._total_after_last_answer = usage["total_tokens"] - reasoning

    def _limit(self, retention: RetentionRatio, max_output_tokens: int | None, other_tokens: float) -> float | None:
        """The most tokens the conversation takes beside the *other_tokens* of the prompt; None without a limit."""
        limits: list[float] = []
        if self._context_length is not None:
            answer = max_output_tokens or min(int(self._context_length * _ANSWER_SHARE), _ANSWER_TOKENS)
            limits.append(self._context_length - answer - other_tokens)
        if retention.token_limits is not None and retention.token_limits.post_instructions is not None:
            limits.append(retention.token_limits.post_instructions)
        return min(limits, default=None)

    def _drop(self, items: list[Item], share_to_keep: float) -> Truncated | None:
        """Drops the exchanges from the conversation's context too."""
        truncated = super()._drop(items, share_to_keep)
        if truncated is not None:
            self._conversation.drop_from_context(item.id for item in truncated.dropped)
            self._total_after_last_answer = None
        return truncated
