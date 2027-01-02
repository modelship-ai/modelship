"""Checks the ``input`` items a client sends to ``/v1/responses`` and ``/v1/responses/compact``. The gateway runs them
before it puts the stored conversation in front, so a refusal names an item by its place in what the client sent. The
adapter then translates the items without checking them again."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from modelship.openai.protocol import create_error_response
from modelship.openai.protocol.responses.adapter import IMAGE_PART_TYPES, TEXT_PART_TYPES
from modelship.openai.responses.errors import ResponsesApiError
from modelship.openai.responses.history import as_input_items
from modelship.openai.utils.chat import part_url
from modelship.openai.utils.openai_errors import (
    InvalidRequestError,
    required,
    required_string,
)


def client_input_items(input_: str | list[Any]) -> list[Any]:
    """The client's *input_* as items (see ``as_input_items``); a malformed one is a 400 ``ResponsesApiError``."""
    items = as_input_items(input_)
    try:
        for index, item in enumerate(items):
            _check_item(item, f"input[{index}]")
    except InvalidRequestError as exc:
        raise ResponsesApiError(create_error_response(exc)) from None
    return items


def _check_item(item: dict[str, Any], where: str) -> None:
    kind = item.get("type")
    if kind not in tuple(_CHECKS):
        if "role" not in item:
            raise InvalidRequestError.unsupported_value(f"{where}.type", required(item, "type", where), tuple(_CHECKS))
        kind = "message"
    _CHECKS[kind](item, where)


def _check_message(item: dict[str, Any], where: str) -> None:
    content = item.get("content")
    _check_text(content, f"{where}.content")
    if isinstance(content, list) and item.get("role") not in ("system", "developer"):
        for index, part in enumerate(content):
            _check_part(part, f"{where}.content[{index}]")


def _check_part(part: Any, where: str) -> None:
    if not isinstance(part, dict):
        raise InvalidRequestError.wrong_type(where, "an object", part)
    kind = required(part, "type", where)
    if kind in TEXT_PART_TYPES:
        text = part.get("text")
        if text is not None and not isinstance(text, str):
            raise InvalidRequestError.wrong_type(f"{where}.text", "a string", text)
    elif kind in IMAGE_PART_TYPES:
        part_url(part, "image_url", where)
    else:
        raise InvalidRequestError.unsupported_value(f"{where}.type", kind, (*TEXT_PART_TYPES, *IMAGE_PART_TYPES))


def _check_function_call(item: dict[str, Any], where: str) -> None:
    if not item.get("id"):
        required(item, "call_id", where)
    required(item, "name", where)


def _check_function_call_output(item: dict[str, Any], where: str) -> None:
    required(item, "call_id", where)
    _check_text(item.get("output"), f"{where}.output")


def _check_mcp_call(item: dict[str, Any], where: str) -> None:
    required(item, "id", where)
    required(item, "name", where)
    if item.get("output") is None and item.get("error") is None:
        raise InvalidRequestError.missing(f"{where}.output")
    # the key a stored call keeps its images under, which only the store sets
    if "attachments" in item:
        param = f"{where}.attachments"
        raise InvalidRequestError(f"Unknown parameter: {param!r}.", param=param, code="unknown_parameter")
    for key in ("output", "error"):
        _check_text(item.get(key), f"{where}.{key}")


def _check_reasoning(item: dict[str, Any], where: str) -> None:
    for key in ("content", "summary"):
        _check_text(item.get(key), f"{where}.{key}")


def _check_compaction(item: dict[str, Any], where: str) -> None:
    required_string(item, "encrypted_content", where)


def _check_nothing(item: dict[str, Any], where: str) -> None:
    """For the MCP bookkeeping items, which the adapter skips when it can't use them."""


def _check_text(value: Any, param: str) -> None:
    if value is not None and not isinstance(value, str | list):
        raise InvalidRequestError.wrong_type(param, "a string or an array", value)


# every item type `input` takes
_CHECKS: dict[str, Callable[[dict[str, Any], str], None]] = {
    "message": _check_message,
    "function_call": _check_function_call,
    "function_call_output": _check_function_call_output,
    "reasoning": _check_reasoning,
    "compaction": _check_compaction,
    "mcp_call": _check_mcp_call,
    "mcp_list_tools": _check_nothing,
    "mcp_approval_request": _check_nothing,
    "mcp_approval_response": _check_nothing,
}


__all__ = ["client_input_items"]
