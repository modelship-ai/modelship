import pickle
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel, ValidationError

from modelship.infer.infer_config import CallContext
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


@pytest.mark.asyncio
class TestReplicaMethods:
    def _deployment(self, infer):
        inst = _ModelDeployment.__new__(_ModelDeployment)
        inst.config = MagicMock()
        inst.config.name = "m"
        inst.infer = infer
        return inst

    async def test_a_streamed_call_raises_a_replica_error(self):
        async def fail(*_args):
            raise _foreign(ValueError)

        infer = MagicMock()
        infer.create_chat_completion = fail

        with pytest.raises(ReplicaRequestError):
            async for _ in self._deployment(infer).generate(MagicMock(), CallContext({}, MagicMock(), "r", "a")):
                pass

    async def test_a_direct_call_raises_a_replica_error(self):
        async def fail():
            raise _foreign(RuntimeError)

        infer = MagicMock()
        infer.stt_capabilities = fail

        with pytest.raises(ReplicaError):
            await self._deployment(infer).stt_capabilities()
