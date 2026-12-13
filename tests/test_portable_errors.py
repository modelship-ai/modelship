import json
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel, ValidationError

from modelship.infer.infer_config import CallContext
from modelship.infer.model_deployment import ModelDeployment
from modelship.infer.portable_errors import portable_exception
from modelship.openai.protocol import validation_error_from_cause

_ModelDeployment = ModelDeployment.func_or_class


def _foreign(*bases: type[BaseException], **attrs) -> BaseException:
    """An instance of an exception type from a package only one env has."""
    cls = type("EngineError", bases, {"__module__": "vllm.exceptions"})
    exc = cls("max_tokens is too large")
    exc.__dict__.update(attrs)
    return exc


class TestPortableException:
    def test_a_foreign_value_error_stays_one_with_its_message_and_parameter(self):
        portable = portable_exception(_foreign(ValueError, parameter="max_tokens"))

        assert type(portable) is ValueError
        error = validation_error_from_cause(portable)
        assert (error.error.message, error.error.param) == ("max_tokens is too large", "max_tokens")

    def test_takes_the_nearest_builtin_ancestor(self):
        base = type("EngineBase", (RuntimeError,), {"__module__": "torch.cuda"})

        assert type(portable_exception(_foreign(base))) is RuntimeError

    def test_skips_a_builtin_that_needs_more_than_a_message(self):
        cls = type("EngineDecodeError", (UnicodeDecodeError,), {"__module__": "vllm.tokenizers"})

        portable = portable_exception(cls("utf-8", b"\xff", 0, 1, "bad byte"))

        assert type(portable) is UnicodeError

    @pytest.mark.parametrize("exc", [ValueError("x"), json.JSONDecodeError("x", "", 0), KeyError("x")])
    def test_keeps_a_type_every_env_has(self, exc):
        assert portable_exception(exc) is exc

    def test_keeps_a_pydantic_validation_error(self):
        class Model(BaseModel):
            n: int

        with pytest.raises(ValidationError) as raised:
            Model(n="x")
        assert portable_exception(raised.value) is raised.value


@pytest.mark.asyncio
class TestReplicaMethods:
    def _deployment(self, infer):
        inst = _ModelDeployment.__new__(_ModelDeployment)
        inst.config = MagicMock()
        inst.config.name = "m"
        inst.infer = infer
        return inst

    async def test_a_streamed_call_raises_the_portable_error(self):
        async def fail(*_args):
            raise _foreign(ValueError)

        infer = MagicMock()
        infer.create_chat_completion = fail

        with pytest.raises(ValueError) as raised:
            async for _ in self._deployment(infer).generate(MagicMock(), CallContext({}, MagicMock(), "r", "a")):
                pass
        assert type(raised.value) is ValueError

    async def test_a_direct_call_raises_the_portable_error(self):
        async def fail():
            raise _foreign(RuntimeError)

        infer = MagicMock()
        infer.stt_capabilities = fail

        with pytest.raises(RuntimeError) as raised:
            await self._deployment(infer).stt_capabilities()
        assert type(raised.value) is RuntimeError
