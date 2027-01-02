import inspect
import pickle
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel, ValidationError

from modelship.infer.model_deployment import ModelDeployment
from modelship.infer.replica_errors import ReplicaError, ReplicaRequestError, replica_error
from modelship.openai.protocol import validation_error_from_cause

_ModelDeployment = ModelDeployment.func_or_class


def _foreign(*bases: type[BaseException], **attrs) -> BaseException:
    """An instance of an exception type from a package only one env has."""
    cls = type("EngineError", bases, {"__module__": "vllm.exceptions"})
    exc = cls("max_tokens is too large")
    exc.__dict__.update(attrs)
    return exc


class TestReplicaError:
    def test_a_value_error_keeps_its_message_and_parameter(self):
        error = replica_error(_foreign(ValueError, parameter="max_tokens"))

        assert type(error) is ReplicaRequestError
        response = validation_error_from_cause(error)
        assert (response.error.message, response.error.param) == ("max_tokens is too large", "max_tokens")

    def test_a_pydantic_validation_error_is_a_request_error_with_its_rendered_message(self):
        class Model(BaseModel):
            n: int

        with pytest.raises(ValidationError) as raised:
            Model(n="x")
        error = replica_error(raised.value)

        assert type(error) is ReplicaRequestError
        assert str(error) == str(raised.value)

    @pytest.mark.parametrize("exc", [_foreign(RuntimeError), _foreign(Exception), KeyError("max_tokens is too large")])
    def test_anything_else_is_a_replica_error_naming_the_original_type(self, exc):
        error = replica_error(exc)

        assert type(error) is ReplicaError
        assert str(error) == f"{type(exc).__name__}: max_tokens is too large"

    @pytest.mark.parametrize("error", [ReplicaRequestError("bad", "n"), ReplicaError("EngineError: boom")])
    def test_both_survive_pickling(self, error):
        copy = pickle.loads(pickle.dumps(error))

        assert (type(copy), str(copy), vars(copy)) == (type(error), str(error), vars(error))


class _FailingInfer:
    """A loader whose every method raises *exc*, an exception type only the replica's env has."""

    def __init__(self, exc: BaseException):
        self._exc = exc

    def context_length(self):
        # the one method replicas call that isn't async
        raise self._exc

    def __getattr__(self, name):
        async def fail(*_args, **_kwargs):
            raise self._exc

        return fail


def _request_methods() -> list[str]:
    """Every method a caller reaches a model replica through: the public async ones ModelDeployment defines."""
    return sorted(
        name
        for name, member in vars(_ModelDeployment).items()
        if not name.startswith("_") and (inspect.iscoroutinefunction(member) or inspect.isasyncgenfunction(member))
    )


def test_the_request_methods_are_found():
    assert {"generate", "stt_capabilities", "transcribe_close", "vary_image"} <= set(_request_methods())


@pytest.mark.asyncio
@pytest.mark.parametrize("name", _request_methods())
@pytest.mark.parametrize(("base", "expected"), [(ValueError, ReplicaRequestError), (RuntimeError, ReplicaError)])
async def test_every_request_method_raises_only_replica_errors(name, base, expected):
    inst = _ModelDeployment.__new__(_ModelDeployment)
    inst.config = MagicMock()
    inst.config.name = "m"
    inst.infer = _FailingInfer(_foreign(base))
    method = getattr(inst, name)
    params = inspect.signature(method).parameters.values()
    args = [MagicMock() for p in params if p.default is inspect.Parameter.empty]

    with pytest.raises(expected):
        if inspect.isasyncgenfunction(method):
            async for _ in method(*args):
                pass
        else:
            await method(*args)
