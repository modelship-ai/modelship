"""Tests for modelship.openai.utils.openai_errors: a pydantic error in OpenAI's code, param and words. No I/O."""

from typing import Annotated, Literal

import pytest
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from modelship.openai.protocol import create_error_response
from modelship.openai.utils.openai_errors import (
    InvalidRequestError,
    first_problem,
    given,
    missing,
    param_path,
    problem_of,
)


class _Inner(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    name: str = Field(pattern=r"^[a-z]+$")


class _Circle(BaseModel):
    type: Literal["circle"]


class _Square(BaseModel):
    type: Literal["square"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    label: str = Field(min_length=1)
    count: int | None = Field(default=None, ge=1)
    ratio: float | None = Field(default=None, ge=0.5)
    on: bool | None = None
    names: list[str] | None = None
    inner: _Inner | None = None
    shape: Annotated[_Circle | _Square, Field(discriminator="type")] | None = None


def _problem(**fields):
    base = {"label": "x"}
    with pytest.raises(ValidationError) as exc_info:
        _Model.model_validate({**base, **fields})
    error = exc_info.value.errors()[0]
    found = problem_of(error, param_path("p", error["loc"]))
    return found.code, found.param, found.message


class TestProblemOf:
    def test_a_missing_key(self):
        with pytest.raises(ValidationError) as exc_info:
            _Model.model_validate({})
        error = exc_info.value.errors()[0]
        found = problem_of(error, "label")
        assert (found.code, found.message) == ("missing_required_parameter", "Missing required parameter: 'label'.")

    def test_an_unknown_key(self):
        assert _problem(other=1) == ("unknown_parameter", "p.other", "Unknown parameter: 'p.other'.")

    @pytest.mark.parametrize(
        ("field", "value", "expected", "got"),
        [
            ("label", 3, "a string", "an integer"),
            ("count", "3", "an integer", "a string"),
            ("ratio", "1", "a number", "a string"),
            ("on", "yes", "a boolean", "a string"),
            ("inner", [], "an object", "an array"),
            ("names", "a", "an array", "a string"),
            ("count", True, "an integer", "a boolean"),
        ],
    )
    def test_a_wrong_type_says_what_it_expected_and_what_it_got(self, field, value, expected, got):
        code, param, message = _problem(**{field: value})
        assert (code, param) == ("invalid_type", f"p.{field}")
        assert message == f"Invalid type for 'p.{field}': expected {expected}, but got {got} instead."

    def test_a_list_says_what_it_holds_when_the_caller_knows(self):
        with pytest.raises(ValidationError) as exc_info:
            _Model.model_validate({"label": "x", "names": "a"})
        error = exc_info.value.errors()[0]
        found = problem_of(error, "p.names", list_of="strings")
        assert found.message == "Invalid type for 'p.names': expected an array of strings, but got a string instead."

    def test_an_unknown_tag_names_the_type_and_the_tags_it_takes(self):
        assert _problem(shape={"type": "star"}) == (
            "invalid_value",
            "p.shape.type",
            "Invalid value: 'star'. Supported values are: 'circle' and 'square'.",
        )

    def test_a_missing_tag_is_a_missing_type(self):
        assert _problem(shape={}) == (
            "missing_required_parameter",
            "p.shape.type",
            "Missing required parameter: 'p.shape.type'.",
        )

    @pytest.mark.parametrize(
        ("field", "value", "expected"),
        [("count", "x", "an integer"), ("ratio", "x", "a number"), ("on", "x", "a boolean")],
    )
    def test_a_lax_models_parsing_error_is_a_wrong_type(self, field, value, expected):
        class Lax(BaseModel):
            count: int | None = None
            ratio: float | None = None
            on: bool | None = None

        with pytest.raises(ValidationError) as exc_info:
            Lax.model_validate({field: value})
        found = first_problem(exc_info.value.errors())
        assert (found.code, found.message) == (
            "invalid_type",
            f"Invalid type for '{field}': expected {expected}, but got a string instead.",
        )

    def test_a_check_on_the_whole_input_names_no_field(self):
        class Whole(BaseModel):
            @model_validator(mode="after")
            def _check(self):
                raise ValueError("Needs more.")

        with pytest.raises(ValidationError) as exc_info:
            Whole.model_validate({})
        found = first_problem(exc_info.value.errors())
        assert (found.code, found.param, found.message) == (None, None, "Needs more.")

    def test_the_first_problem_drops_where_the_data_came_from(self):
        with pytest.raises(ValidationError) as exc_info:
            _Model.model_validate({})
        errors = [{**exc_info.value.errors()[0], "loc": ("body", "label")}]
        assert first_problem(errors, drop=1).param == "label"
        assert first_problem(errors, "p", drop=1).param == "p.label"

    def test_an_empty_string(self):
        code, _, message = _problem(label="")
        assert code == "empty_string"
        assert message.endswith("Expected a string with minimum length 1, but got an empty string instead.")

    def test_an_integer_below_its_minimum(self):
        assert _problem(count=0) == (
            "integer_below_min_value",
            "p.count",
            "Invalid 'p.count': integer below minimum value. Expected a value >= 1, but got 0 instead.",
        )

    def test_a_number_below_its_minimum_is_not_called_an_integer(self):
        assert _problem(ratio=0)[0] == "invalid_value"

    def test_a_pattern_mismatch(self):
        code, param, message = _problem(inner={"name": "A"})
        assert (code, param) == ("invalid_value", "p.inner.name")
        assert message == (
            "Invalid 'p.inner.name': string does not match pattern. Expected a string that matches the pattern "
            "'^[a-z]+$'."
        )


class TestUnions:
    """Pydantic reports a union's every member; the client gets one problem, about the field."""

    class _Fields(BaseModel):
        text: str | list[dict] | None = None
        tokens: list[int] | list[list[int]] | str | None = None

    @pytest.mark.parametrize(
        ("fields", "param", "expected", "got"),
        [
            ({"text": 5}, "text", "a string or an array", "an integer"),
            ({"text": [{}, "x"]}, "text[1]", "an object", "a string"),
            ({"tokens": {}}, "tokens", "an array or a string", "an object"),
            ({"tokens": [1.5]}, "tokens[0]", "an integer or an array", "a number"),
        ],
    )
    def test_the_field_is_named_with_everything_it_takes(self, fields, param, expected, got):
        with pytest.raises(ValidationError) as exc_info:
            self._Fields.model_validate(fields)
        found = first_problem(exc_info.value.errors())
        assert (found.param, found.code) == (param, "invalid_type")
        assert found.message == f"Invalid type for {param!r}: expected {expected}, but got {got} instead."


class TestCreateErrorResponse:
    def test_a_refusal_keeps_its_param_and_code(self):
        error = create_error_response(InvalidRequestError(missing("a.b")))
        assert error._http_status == 400
        assert error.error.model_dump() == {
            "message": "Missing required parameter: 'a.b'.",
            "type": "invalid_request_error",
            "param": "a.b",
            "code": "missing_required_parameter",
        }

    def test_a_pydantic_error_is_its_first_problem(self):
        with pytest.raises(ValidationError) as exc_info:
            _Model.model_validate({})
        error = create_error_response(exc_info.value).error
        assert (error.param, error.code) == ("label", "missing_required_parameter")


class TestParamPath:
    def test_indexes_are_bracketed_and_names_dotted(self):
        assert param_path("tools", (0, "allowed_tools", 1)) == "tools[0].allowed_tools[1]"

    def test_no_prefix_starts_at_the_first_name(self):
        assert param_path("", ("session", "audio")) == "session.audio"

    def test_union_members_are_left_out(self):
        assert param_path("p", ("allowed_tools", "object", "foo"), {"object"}) == "p.allowed_tools.foo"


class TestGiven:
    @pytest.mark.parametrize(
        ("value", "kind"),
        [
            (None, "a null"),
            (True, "a boolean"),
            (1, "an integer"),
            (1.5, "a number"),
            ("a", "a string"),
            ([], "an array"),
            ({}, "an object"),
        ],
    )
    def test_names_the_kind_of_value(self, value, kind):
        assert given(value) == kind
