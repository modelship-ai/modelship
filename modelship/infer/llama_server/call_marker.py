"""Finds the token a llama-server model's chat template opens a tool call with (`CallMarker`), from the server itself
once it is healthy; `LlamaServerInfer` sets it as its `call_marker`."""

from typing import Any

import httpx

from modelship.logging import get_logger
from modelship.openai.utils.call_marker import CallMarker, call_marker, turn_text

logger = get_logger("infer.llama_server.call_marker")

_NAME = "get_weather"
_TOOL = {
    "type": "function",
    "function": {
        "name": _NAME,
        "description": "Get the weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}
_USER = {"role": "user", "content": "What is the weather in Paris?"}
# Mistral templates accept only 9-character alphanumeric call ids.
_CALL_ID = "probe0001"
_CALL = {
    "role": "assistant",
    "content": None,
    "tool_calls": [{"id": _CALL_ID, "type": "function", "function": {"name": _NAME, "arguments": '{"city": "Paris"}'}}],
}
# A template refuses a conversation that ends with an assistant's call, so each rendering goes on past its turn.
_ANSWERED = [_USER, {"role": "assistant", "content": "PROBE-CONTENT"}, {"role": "user", "content": "Thanks."}]
_CALLED = [_USER, _CALL, {"role": "tool", "tool_call_id": _CALL_ID, "content": "Sunny."}]


async def find_call_marker(client: httpx.AsyncClient, model: str) -> CallMarker | None:
    """The marker of *model*'s calls: the start of a call its template renders, up to the function name, read
    against the tokens llama-server's own call parser preserves. None when the template writes no call, writes
    one without such a token, or the server can't say."""
    try:
        answered = await _render(client, _ANSWERED)
        called = await _render(client, _CALLED)
        call = turn_text(answered, called)
        if _NAME not in call:
            logger.info("'%s' writes no tool call to find a marker in", model)
            return None
        tokens = await _tokens(client, call[: call.index(_NAME)])
        preserved = await _preserved_tokens(client)
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        logger.warning("could not find the tool-call marker of '%s': %s", model, exc)
        return None
    marker = call_marker(tokens, preserved)
    logger.info("tool-call marker of '%s': %s", model, marker)
    return marker


async def _render(client: httpx.AsyncClient, messages: list[dict[str, Any]]) -> str:
    response = await client.post("/apply-template", json={"messages": messages, "tools": [_TOOL]})
    response.raise_for_status()
    return response.json()["prompt"]


async def _tokens(client: httpx.AsyncClient, text: str) -> list[tuple[int, str]]:
    response = await client.post("/tokenize", json={"content": text, "with_pieces": True})
    response.raise_for_status()
    return [(token["id"], str(token["piece"])) for token in response.json()["tokens"]]


async def _preserved_tokens(client: httpx.AsyncClient) -> set[int]:
    """The tokens llama-server's call parser keeps for a request offering tools, which a verbose response reports."""
    response = await client.post(
        "/v1/chat/completions",
        json={"messages": [_USER], "tools": [_TOOL], "max_tokens": 1, "verbose": True},
        timeout=120.0,
    )
    response.raise_for_status()
    return set(response.json()["__verbose"]["generation_settings"]["preserved_tokens"])
