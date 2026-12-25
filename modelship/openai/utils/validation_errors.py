"""Turns pydantic's errors about a client's request into the one :class:`InvalidRequestError` the client gets. Used for
request bodies, a Responses ``mcp`` tool and Realtime client events.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence

from pydantic_core import ErrorDetails

from modelship.openai.utils.openai_errors import (
    InvalidRequestError,
    listed,
    missing_parameter,
    unsupported_value,
    wrong_type,
)

_NOT_JSON = (
    "We could not parse the JSON body of your request. (HINT: This likely means you aren't using your HTTP library "
    "correctly. The OpenAI API expects a JSON payload, but what was sent was not valid JSON. If you have trouble "
    "figuring out how to fix this, please contact us through our help center at help.openai.com.)"
)

# what the field takes, for each of pydantic's type errors
_EXPECTED_TYPE = {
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

# how pydantic names a union's built-in members in an error's location, such as `str` or `list[int]`
_BUILTIN_MEMBER = re.compile(r"(str|int|float|bool|list|dict)(\[.*\])?")


def to_invalid_request(
    errors: Sequence[ErrorDetails], *, parent: str = "", union_members: Collection[str] = (), loc_start: int = 0
) -> InvalidRequestError:
    """The refusal for the first field *errors* complain about.

    *parent* is the param path of the validated object, such as ``tools[0]``. *union_members* are the names the
    schema's own unions put in an error's location, which aren't fields. *loc_start* is where the field's path starts
    in a location: 1 when the first part says where the data came from, as FastAPI's ``body`` does.
    """
    if errors[0]["type"] == "json_invalid":
        return InvalidRequestError(_NOT_JSON)
    candidates = [(param_path(parent, e["loc"][loc_start:], union_members), e) for e in _about_first_field(errors)]
    # in a union, the member whose error lies deepest is the one the client meant
    param = max((path for path, _ in candidates), key=_depth)
    same_field = [error for path, error in candidates if path == param]
    if all(error["type"] in _EXPECTED_TYPE for error in same_field):
        expected = list(dict.fromkeys(_EXPECTED_TYPE[error["type"]] for error in same_field))
        return wrong_type(param, listed(expected, "or"), same_field[0]["input"])
    return _invalid_field(same_field[0], param)


def param_path(parent: str, loc: tuple[int | str, ...], union_members: Collection[str] = ()) -> str:
    """The param path of an error's location *loc* below *parent*, such as ``tools[0].allowed_tools[1]``, without the
    union members pydantic puts in it: the built-in types and *union_members*."""
    path = parent
    for part in loc:
        if isinstance(part, int):
            path += f"[{part}]"
        elif part not in union_members and not _is_builtin_member(part):
            path += f".{part}" if path else part
    return path


def _depth(path: str) -> int:
    return path.count("[") + path.count(".")


def _about_first_field(errors: Sequence[ErrorDetails]) -> list[ErrorDetails]:
    """The first error, with the others about the same union: pydantic reports one or more per member."""
    loc = errors[0]["loc"]
    member_at = next((i for i, part in enumerate(loc) if _is_builtin_member(part)), None)
    if member_at is None:
        return [errors[0]]
    return [e for e in errors if len(e["loc"]) > member_at and e["loc"][:member_at] == loc[:member_at]]


def _is_builtin_member(part: int | str) -> bool:
    return isinstance(part, str) and _BUILTIN_MEMBER.fullmatch(part) is not None


def _invalid_field(error: ErrorDetails, param: str) -> InvalidRequestError:
    """The refusal for *error*, which is not about the type of the field at *param*."""
    kind, value, ctx = error["type"], error["input"], error.get("ctx", {})
    minimum = ctx.get("ge")
    if kind == "missing":
        return missing_parameter(param)
    if kind == "extra_forbidden":
        return InvalidRequestError(f"Unknown parameter: {param!r}.", param=param, code="unknown_parameter")
    # pydantic names a tag that a function computes `_shape()`; the client sent no such field
    if kind in ("union_tag_not_found", "union_tag_invalid") and not str(ctx.get("discriminator")).endswith("()"):
        return _invalid_tag(error, param)
    if kind == "string_too_short" and value == "":
        message = (
            f"Invalid {param!r}: empty string. Expected a string with minimum length 1, but got an empty string "
            "instead."
        )
        return InvalidRequestError(message, param=param, code="empty_string")
    if kind == "string_pattern_mismatch":
        message = (
            f"Invalid {param!r}: string does not match pattern. Expected a string that matches the pattern "
            f"{ctx.get('pattern')!r}."
        )
        return InvalidRequestError(message, param=param, code="invalid_value")
    if kind == "greater_than_equal" and isinstance(minimum, int):
        message = (
            f"Invalid {param!r}: integer below minimum value. Expected a value >= {minimum}, but got {value} instead."
        )
        return InvalidRequestError(message, param=param, code="integer_below_min_value")
    if kind == "literal_error":
        return unsupported_value(param, value, _unquoted(ctx.get("expected"), r", | or "))
    if not param:
        # a check on the whole input, which names no field: its own words
        return InvalidRequestError(error["msg"].removeprefix("Value error, "))
    return InvalidRequestError(f"Invalid {param!r}: {error['msg']}", param=param, code="invalid_value")


def _invalid_tag(error: ErrorDetails, param: str) -> InvalidRequestError:
    """The refusal for a tagged union whose tag field (``type``, ``role``) is absent or holds no member's value."""
    ctx = error.get("ctx", {})
    [field] = _unquoted(ctx.get("discriminator"), ", ")
    tag_param = f"{param}.{field}"
    if error["type"] == "union_tag_not_found":
        return missing_parameter(tag_param)
    return unsupported_value(tag_param, ctx.get("tag"), _unquoted(ctx.get("expected_tags"), ", "))


def _unquoted(names: object, separator: str) -> list[str]:
    """The names in pydantic's quoted list of them, such as ``'a', 'b' or 'c'``."""
    return [name.strip("'") for name in re.split(separator, str(names))]


__all__ = ["param_path", "to_invalid_request"]
