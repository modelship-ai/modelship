"""The request a loader gets for one whose ``tool_choice`` is ``"none"``; `BaseInfer` applies it to every chat and
Responses request."""

from typing import Any

from modelship.openai.protocol.chat import ChatCompletionRequest
from modelship.openai.utils.call_marker import CallMarker

# OpenAI's bias for a token that must not be sampled; llama-server and vLLM add it to the token's logit.
BANNED = -100.0


def for_tool_choice_none(request: ChatCompletionRequest, marker: CallMarker | None) -> ChatCompletionRequest:
    """*request* as its loader gets it when its ``tool_choice`` is ``"none"``; any other request unchanged.

    A chat template renders the tools whatever the ``tool_choice``, and a model offered them writes a call as text,
    which no loader parses under ``"none"``. One whose history holds tool calls keeps its tools, so its prompt is the
    one the round before it sent and that round's cache holds, and the model's *marker* is banned, the client's own
    bias for it kept. Any other one, or one for a model without a marker, loses its tools: banned with no call in
    the history, a model writes that it will call one instead of answering."""
    if request.tool_choice != "none" or not request.tools:
        return request
    if marker is not None and _holds_tool_calls(request.messages):
        bias = {str(marker.token_id): BANNED, **(request.logit_bias or {})}
        return request.model_copy(update={"logit_bias": bias})
    return request.model_copy(update={"tools": None})


def _holds_tool_calls(messages: list[dict[str, Any]]) -> bool:
    return any(message.get("tool_calls") or message.get("role") == "tool" for message in messages)
