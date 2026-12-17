"""The token a chat template opens a tool call with. `for_tool_choice_none` bans it; each loader finds it when it
starts, `LlamaServerInfer` through llama-server's own template and `VllmInfer` through its tool probe."""

import os
from collections.abc import Container, Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class CallMarker:
    """A tool call's opening token: its id in the model's vocabulary and its text."""

    token_id: int
    text: str


def turn_text(plain: str, turn: str) -> str:
    """What *turn* writes after the text it shares with *plain*, two renderings of a conversation that differ from
    one assistant turn on."""
    start = len(os.path.commonprefix([plain, turn]))
    # A cut inside a tag moves back to the tag's opening bracket.
    opened = turn.rfind("<", 0, start)
    if opened > turn.rfind(">", 0, start):
        start = opened
    return turn[start:]


def call_marker(tokens: Iterable[tuple[int, str]], markers: Container[int]) -> CallMarker | None:
    """The call's marker among *tokens*, a rendered call up to its function name: the last of *markers* that opens a
    tag, since a template may write an empty reasoning block before the call. None when the call has none, as a
    template that writes a call as bare JSON."""
    opening = [CallMarker(token_id, text) for token_id, text in tokens if token_id in markers]
    opening = [marker for marker in opening if not marker.text.startswith("</")]
    return opening[-1] if opening else None
