"""A request's validation problem as OpenAI words it: its ``code``, the ``param`` path it names and its message. The
``/v1/responses`` ``mcp`` tool entry and the Realtime API's client events both turn a pydantic error into one.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from typing import Any

from pydantic_core import ErrorDetails


@dataclass(frozen=True)
class Problem:
    """What OpenAI tells a client about one invalid field."""

    message: str
    code: str | None
    param: str


# what pydantic's type errors expect, as OpenAI says it
_EXPECTED = {
    "string_type": "a string",
    "int_type": "an integer",
    "float_type": "a number",
    "bool_type": "a boolean",
    "dict_type": "an object",
    "model_type": "an object",
    "list_type": "an array",
}


def param_path(prefix: str, loc: tuple[int | str, ...], skip: Collection[str] = ()) -> str:
    """The param path of a validation error's location *loc* below *prefix*, such as ``tools[0].allowed_tools[1]``;
    the names in *skip* are union members pydantic puts in a location, which aren't part of the path."""
    path = prefix
    for part in loc:
        if isinstance(part, int):
            path += f"[{part}]"
        elif part not in skip:
            path += f".{part}" if path else part
    return path


def problem_of(error: ErrorDetails, param: str, list_of: str = "") -> Problem:
    """OpenAI's problem for the pydantic *error*, which names the field *param*. *list_of* names what the schema's
    lists hold (``"strings"``) when every one holds the same, as in an ``mcp`` entry; pydantic's error doesn't say."""
    kind = error["type"]
    if kind == "missing":
        return Problem(f"Missing required parameter: {param!r}.", "missing_required_parameter", param)
    if kind == "extra_forbidden":
        return Problem(f"Unknown parameter: {param!r}.", "unknown_parameter", param)
    if kind in ("union_tag_not_found", "union_tag_invalid") and not _is_computed(error):
        return _tag_problem(error, param)
    if kind in _EXPECTED:
        expected = f"{_EXPECTED[kind]} of {list_of}" if kind == "list_type" and list_of else _EXPECTED[kind]
        message = f"Invalid type for {param!r}: expected {expected}, but got {given(error['input'])} instead."
        return Problem(message, "invalid_type", param)
    if kind == "string_too_short" and error["input"] == "":
        message = (
            f"Invalid {param!r}: empty string. Expected a string with minimum length 1, but got an empty string "
            "instead."
        )
        return Problem(message, "empty_string", param)
    if kind == "string_pattern_mismatch":
        pattern = error.get("ctx", {}).get("pattern")
        message = (
            f"Invalid {param!r}: string does not match pattern. Expected a string that matches the pattern {pattern!r}."
        )
        return Problem(message, "invalid_value", param)
    if kind == "literal_error":
        values = str(error.get("ctx", {}).get("expected")).replace(" or ", " and ")
        return Problem(f"Invalid value: {error['input']!r}. Supported values are: {values}.", "invalid_value", param)
    return Problem(f"Invalid {param!r}: {error['msg']}", "invalid_value", param)


def _is_computed(error: ErrorDetails) -> bool:
    """Whether the union's tag comes from a function (pydantic names it ``_shape()``), not from a field of the input."""
    return str(error.get("ctx", {}).get("discriminator", "")).endswith("()")


def _tag_problem(error: ErrorDetails, param: str) -> Problem:
    """OpenAI's problem for a tagged union whose tag field (``type``, ``role``) the client left out or gave a value the
    union lacks."""
    ctx = error.get("ctx", {})
    tag = f"{param}.{str(ctx.get('discriminator')).strip(chr(39))}"
    if error["type"] == "union_tag_not_found":
        return Problem(f"Missing required parameter: {tag!r}.", "missing_required_parameter", tag)
    tags = str(ctx.get("expected_tags")).split(", ")
    values = tags[0] if len(tags) == 1 else f"{', '.join(tags[:-1])} and {tags[-1]}"
    return Problem(f"Invalid value: {ctx.get('tag')!r}. Supported values are: {values}.", "invalid_value", tag)


def given(value: Any) -> str:
    """The kind of value OpenAI says it got."""
    if value is None:
        return "a null"
    if isinstance(value, bool):
        return "a boolean"
    if isinstance(value, int):
        return "an integer"
    if isinstance(value, float):
        return "a number"
    if isinstance(value, str):
        return "a string"
    if isinstance(value, list):
        return "an array"
    return "an object"


__all__ = ["Problem", "given", "param_path", "problem_of"]
