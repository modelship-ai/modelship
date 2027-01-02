"""Which of a conversation's oldest exchanges truncation drops (`modelship.infer.pipelines.realtime.output.truncation`)."""

import pytest

from modelship.infer.pipelines.realtime.output.truncation import drop_oldest_exchanges
from modelship.openai.protocol.realtime import (
    AssistantMessage,
    FunctionCall,
    FunctionCallOutput,
    InputAudio,
    InputText,
    Item,
    McpCall,
    McpListTools,
    OutputText,
    SystemMessage,
    UserMessage,
)


def _user(length: int = 105) -> Item:
    return UserMessage(type="message", role="user", content=[InputText(type="input_text", text="x" * length)])


def _assistant(length: int = 99) -> Item:
    content = [OutputText(type="output_text", text="x" * length)]
    return AssistantMessage(type="message", role="assistant", content=content)


def _system() -> Item:
    return SystemMessage(type="message", role="system", content=[InputText(type="input_text", text="x" * 103)])


def _exchanges(count: int) -> list[Item]:
    """*count* answered questions and one more, each item as long as the others."""
    return [item for _ in range(count) for item in (_user(), _assistant())] + [_user()]


def _dropped(items: list[Item], share_to_keep: float) -> int | None:
    """How many of *items* go; None when nothing can."""
    truncated = drop_oldest_exchanges(items, share_to_keep)
    if truncated is None:
        return None
    assert len(truncated.dropped) + len(truncated.kept) == len(items)
    return len(truncated.dropped)


@pytest.mark.parametrize(
    ("share_to_keep", "dropped"),
    # a fifth of 21 items is 4.2 of them, and it waits for the next user message
    [(0.8, 6), (0.5, 12), (0.0, 20)],
)
def test_the_oldest_exchanges_go_until_the_share_of_the_text_is_left(share_to_keep, dropped):
    items = _exchanges(10)
    assert _dropped(items, share_to_keep) == dropped
    truncated = drop_oldest_exchanges(items, share_to_keep)
    assert truncated is not None and truncated.dropped == items[:dropped]


def test_it_goes_by_the_text_and_not_by_the_number_of_items():
    assert _dropped([_user(), _assistant(5000), *_exchanges(9)], 0.5) == 2


def test_an_images_data_is_not_text():
    image = {"type": "input_image", "image_url": "data:image/png;base64," + "A" * 50_000}
    call = McpCall(type="mcp_call", server_label="cam", name="look", output="x", attachments=[image])
    assert _dropped([*_exchanges(10), call, _assistant(), _user()], 0.8) == 6


def test_at_least_one_exchange_goes_even_when_all_of_the_text_may_stay():
    assert _dropped(_exchanges(10), 1.0) == 2


def test_system_messages_at_the_start_stay():
    items = [_system(), _system(), *_exchanges(3)]
    truncated = drop_oldest_exchanges(items, 0.0)
    assert truncated is not None and truncated.kept == [*items[:2], items[-1]]


@pytest.mark.parametrize("items", [[], [_user()], [_system(), _user(), _assistant()], [_assistant()]])
def test_nothing_goes_when_only_the_last_exchange_is_left(items):
    assert _dropped(items, 0.0) is None


def test_an_output_never_stays_without_its_call():
    call = FunctionCall(type="function_call", call_id="a", name="look", arguments="{}")
    output = FunctionCallOutput(type="function_call_output", call_id="a", output="x")
    assert _dropped([_user(), call, _user(), output, _assistant(), _user()], 1.0) == 5


def test_what_is_left_never_starts_at_a_message_without_text():
    silent = UserMessage(type="message", role="user", content=[InputAudio(type="input_audio", transcript="")])
    truncated = drop_oldest_exchanges([*_exchanges(1), silent, _assistant(), last := _user()], 1.0)
    assert truncated is not None and truncated.kept[0] is not silent
    truncated = drop_oldest_exchanges([_user(), silent, _assistant(), last], 1.0)
    assert truncated is not None and truncated.kept == [last]
    assert silent not in truncated.dropped


def test_system_messages_after_a_tool_listing_are_at_the_start():
    listing = McpListTools(type="mcp_list_tools", server_label="cam")
    truncated = drop_oldest_exchanges([listing, system := _system(), *_exchanges(2)], 0.0)
    assert truncated is not None and truncated.kept[0] is system
