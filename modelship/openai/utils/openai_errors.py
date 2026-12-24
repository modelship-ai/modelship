"""What is wrong with a client's request, the same whichever check found it: a :class:`Problem` holds OpenAI's ``code``,
the ``param`` path of the field and a message, with one wording per kind. ``first_problem`` reads one from a pydantic
error; a check written by hand raises an :class:`InvalidRequestError` with one from ``missing``, ``wrong_type`` or
``unsupported_value``. ``create_error_response`` renders either.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic_core import ErrorDetails


@dataclass(frozen=True)
class Problem:
    """What OpenAI tells a client about one invalid field."""

    message: str
    code: str | None
    param: str | None


class InvalidRequestError(ValueError):
    """A check's refusal of a client's request. A ``ValueError``, so it is a 400 wherever it surfaces."""

    def __init__(self, problem: Problem):
        super().__init__(problem)
        self.problem = problem

    def __str__(self) -> str:
        return self.problem.message


# what pydantic's type errors expect, as OpenAI says it
_EXPECTED = {
    "string_type": "a string",
    "int_type": "an integer",
    "int_parsing": "an integer",
    "int_from_float": "an integer",
    "float_type": "a number",
    "float_parsing": "a number",
    "bool_type": "a boolean",
    "bool_parsing": "a boolean",
    "dict_type": "an object",
    "model_type": "an object",
    "list_type": "an array",
}


_NOT_JSON = (
    "We could not parse the JSON body of your request. (HINT: This likely means you aren't using your HTTP library "
    "correctly. The OpenAI API expects a JSON payload, but what was sent was not valid JSON. If you have trouble "
    "figuring out how to fix this, please contact us through our help center at help.openai.com.)"
)


# how pydantic names a union's built-in members in an error's location, such as `str` or `list[int]`
_UNION_MEMBER = re.compile(r"(str|int|float|bool|list|dict)(\[.*\])?")


def missing(param: str) -> Problem:
    return Problem(f"Missing required parameter: {param!r}.", "missing_required_parameter", param)


def wrong_type(param: str, expected: str, value: Any) -> Problem:
    """*expected* is what the field takes, article included: ``"a string or an array"``."""
    message = f"Invalid type for {param!r}: expected {expected}, but got {given(value)} instead."
    return Problem(message, "invalid_type", param)


def unsupported_value(param: str, value: Any, supported: Sequence[str]) -> Problem:
    return _unsupported(param, value, _listed([repr(name) for name in supported], "and"))


def required(fields: Mapping[str, Any], key: str, where: str) -> Any:
    """The value of *key* in *fields*, the object at the param path *where*; refuses one that is absent or empty."""
    value = fields.get(key)
    if not value:
        raise InvalidRequestError(missing(f"{where}.{key}"))
    return value


def required_string(fields: Mapping[str, Any], key: str, where: str) -> str:
    """``required``, for a key that takes only a string."""
    value = required(fields, key, where)
    if not isinstance(value, str):
        raise InvalidRequestError(wrong_type(f"{where}.{key}", "a string", value))
    return value


def _unsupported(param: str, value: Any, supported: str) -> Problem:
    return Problem(f"Invalid value: {value!r}. Supported values are: {supported}.", "invalid_value", param)


def _listed(names: Sequence[str], last: str) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} {last} {names[-1]}"


def param_path(prefix: str, loc: tuple[int | str, ...], skip: Collection[str] = ()) -> str:
    """The param path of a validation error's location *loc* below *prefix*, such as ``tools[0].allowed_tools[1]``;
    the union members pydantic puts in a location aren't part of the path: the built-in types, and those *skip* names."""
    path = prefix
    for part in loc:
        if isinstance(part, int):
            path += f"[{part}]"
        elif part not in skip and not _is_union_member(part):
            path += f".{part}" if path else part
    return path


def first_problem(
    errors: Sequence[ErrorDetails], prefix: str = "", skip: Collection[str] = (), list_of: str = "", drop: int = 0
) -> Problem:
    """OpenAI's problem for the first of a validation's *errors*: its param path (see ``param_path``, which *prefix* and
    *skip* go to) and its words (see ``problem_of``, which *list_of* goes to). *drop* is how many leading parts of its
    location say where the data came from, not which field: FastAPI's ``body``, a Realtime event's type."""
    if errors[0]["type"] == "json_invalid":
        return Problem(_NOT_JSON, None, None)
    paths = [param_path(prefix, error["loc"][drop:], skip) for error in errors]
    error, param = errors[0], paths[0]
    union = _union_errors(errors)
    if len(union) > 1:
        # the member whose error lies deepest is the one the client meant; those that lie equally deep are all options
        param = max((paths[i] for i in union), key=lambda path: path.count("[") + path.count("."))
        same_field = [errors[i] for i in union if paths[i] == param]
        error = same_field[0]
        if all(e["type"] in _EXPECTED for e in same_field):
            expected = list(dict.fromkeys(_EXPECTED[e["type"]] for e in same_field))
            return wrong_type(param, _listed(expected, "or"), error["input"])
    return problem_of(error, param, list_of)


def _union_errors(errors: Sequence[ErrorDetails]) -> list[int]:
    """The indexes of the errors about the same union as the first one: pydantic reports one or more per member."""
    loc = errors[0]["loc"]
    depth = next((i for i, part in enumerate(loc) if _is_union_member(part)), None)
    if depth is None:
        return []
    return [i for i, e in enumerate(errors) if len(e["loc"]) > depth and e["loc"][:depth] == loc[:depth]]


def _is_union_member(part: int | str) -> bool:
    return isinstance(part, str) and _UNION_MEMBER.fullmatch(part) is not None


def problem_of(error: ErrorDetails, param: str, list_of: str = "") -> Problem:
    """OpenAI's problem for the pydantic *error*, which names the field *param*. *list_of* names what the schema's
    lists hold (``"strings"``) when every one holds the same, as in an ``mcp`` entry; pydantic's error doesn't say."""
    kind = error["type"]
    if kind == "missing":
        return missing(param)
    if kind == "extra_forbidden":
        return Problem(f"Unknown parameter: {param!r}.", "unknown_parameter", param)
    if kind in ("union_tag_not_found", "union_tag_invalid") and not _is_computed(error):
        return _tag_problem(error, param)
    if kind in _EXPECTED:
        expected = f"{_EXPECTED[kind]} of {list_of}" if kind == "list_type" and list_of else _EXPECTED[kind]
        return wrong_type(param, expected, error["input"])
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
    minimum = error.get("ctx", {}).get("ge")
    if kind == "greater_than_equal" and isinstance(minimum, int):
        message = (
            f"Invalid {param!r}: integer below minimum value. Expected a value >= {minimum}, but got {error['input']} "
            "instead."
        )
        return Problem(message, "integer_below_min_value", param)
    if kind == "literal_error":
        values = str(error.get("ctx", {}).get("expected")).replace(" or ", " and ")
        return _unsupported(param, error["input"], values)
    if not param:
        # a check on the whole input, which names no field: its own words
        return Problem(error["msg"].removeprefix("Value error, "), None, None)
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
        return missing(tag)
    return _unsupported(tag, ctx.get("tag"), _listed(str(ctx.get("expected_tags")).split(", "), "and"))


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


__all__ = [
    "InvalidRequestError",
    "Problem",
    "first_problem",
    "given",
    "missing",
    "param_path",
    "problem_of",
    "required",
    "required_string",
    "unsupported_value",
    "wrong_type",
]
