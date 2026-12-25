"""The refusal of a client's request, as every hand-written check raises it: :class:`InvalidRequestError` with OpenAI's
``code``, the ``param`` path of the field and a message, one wording per kind. ``create_error_response`` renders it;
``validation_errors.py`` makes one from pydantic's errors.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


class InvalidRequestError(ValueError):
    """A request the client has to change. A ``ValueError``, so it is a 400 wherever it surfaces. The class methods make
    the kinds that several checks share."""

    def __init__(self, message: str, param: str | None = None, code: str | None = None):
        super().__init__(message, param, code)
        self.message = message
        self.param = param
        self.code = code

    def __str__(self) -> str:
        return self.message

    @classmethod
    def missing(cls, param: str) -> InvalidRequestError:
        return cls(f"Missing required parameter: {param!r}.", param=param, code="missing_required_parameter")

    @classmethod
    def wrong_type(cls, param: str, expected: str, value: Any) -> InvalidRequestError:
        """*expected* is what the field takes, article included: ``"a string or an array"``."""
        message = f"Invalid type for {param!r}: expected {expected}, but got {_json_type(value)} instead."
        return cls(message, param=param, code="invalid_type")

    @classmethod
    def unsupported_value(cls, param: str, value: Any, supported: Sequence[str]) -> InvalidRequestError:
        names = listed([repr(name) for name in supported], "and")
        message = f"Invalid value: {value!r}. Supported values are: {names}."
        return cls(message, param=param, code="invalid_value")

    @classmethod
    def unsupported_parameter(cls, param: str, message: str) -> InvalidRequestError:
        """For a field OpenAI takes and modelship doesn't; *message* says so."""
        return cls(message, param=param, code="unsupported_parameter")


def required(fields: Mapping[str, Any], key: str, parent: str) -> Any:
    """The value of *key* in *fields*, the object at the param path *parent*; refuses one that is absent or empty."""
    value = fields.get(key)
    if not value:
        raise InvalidRequestError.missing(f"{parent}.{key}")
    return value


def required_string(fields: Mapping[str, Any], key: str, parent: str) -> str:
    """``required``, for a key that takes only a string."""
    value = required(fields, key, parent)
    if not isinstance(value, str):
        raise InvalidRequestError.wrong_type(f"{parent}.{key}", "a string", value)
    return value


def listed(names: Sequence[str], last: str) -> str:
    """*names* as a sentence lists them, *last* (``"and"``, ``"or"``) before the final one."""
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} {last} {names[-1]}"


def _json_type(value: Any) -> str:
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
    "listed",
    "required",
    "required_string",
]
