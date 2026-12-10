"""Streaming-aware latency instrumentation in ModelDeployment's handle methods (`_serve`)."""

import asyncio
from unittest.mock import MagicMock, patch

import pytest

from modelship.infer.infer_config import CallContext
from modelship.infer.model_deployment import ModelDeployment

# Bypass the @serve.deployment wrapper.
_ModelDeployment = ModelDeployment.func_or_class
CALL = CallContext({}, MagicMock(), "rid", "anon")


def _patch_metric(mock, name: str = "GENERATION_DURATION_SECONDS"):
    """Patch metric *name* on the handle methods' own globals.

    `@serve.deployment` cloudpickles the class, so the unwrapped method carries a
    reconstructed globals dict — patching the module attribute wouldn't reach it."""
    return patch.dict(_ModelDeployment.generate.__globals__, {name: mock})


def _make_deployment(infer):
    """Build a ModelDeployment without running its async __init__."""
    inst = _ModelDeployment.__new__(_ModelDeployment)
    inst.config = MagicMock()
    inst.config.name = "test-model"
    inst.infer = infer
    return inst


@pytest.mark.asyncio
async def test_streaming_generation_observed_after_drain():
    """For streaming, GENERATION_DURATION_SECONDS must be observed after the
    async generator is exhausted, capturing the full decode time."""
    delay = 0.02

    async def fake_stream():
        for i in range(3):
            await asyncio.sleep(delay)
            yield f"chunk{i}"

    infer = MagicMock()
    infer.create_chat_completion = MagicMock(return_value=_awaitable(fake_stream()))

    dep = _make_deployment(infer)
    gen = MagicMock()
    with _patch_metric(gen):
        chunks = [c async for c in dep.generate(MagicMock(), CALL)]

    assert chunks == ["chunk0", "chunk1", "chunk2"]
    gen.observe.assert_called_once()
    observed = gen.observe.call_args.args[0]
    assert observed >= delay * 3


@pytest.mark.asyncio
async def test_non_streaming_generation_observed_once():
    infer = MagicMock()
    infer.create_chat_completion = MagicMock(return_value=_awaitable("full-response"))

    dep = _make_deployment(infer)
    gen = MagicMock()
    with _patch_metric(gen):
        chunks = [c async for c in dep.generate(MagicMock(), CALL)]

    assert chunks == ["full-response"]
    gen.observe.assert_called_once()


def _awaitable(value):
    async def _coro():
        return value

    return _coro()


@pytest.mark.asyncio
async def test_streamed_speech_is_observed_after_drain():
    """Every handle method times its whole result: a streamed speech's duration covers its chunks too."""
    delay = 0.02

    async def fake_stream():
        for i in range(3):
            await asyncio.sleep(delay)
            yield f"chunk{i}"

    infer = MagicMock()
    infer.create_speech = MagicMock(return_value=_awaitable(fake_stream()))

    dep = _make_deployment(infer)
    tts = MagicMock()
    with _patch_metric(tts, "TTS_GENERATION_DURATION_SECONDS"):
        chunks = [c async for c in dep.speak(MagicMock(), CALL)]

    assert chunks == ["chunk0", "chunk1", "chunk2"]
    tts.observe.assert_called_once()
    assert tts.observe.call_args.args[0] >= delay * 3


@pytest.mark.asyncio
async def test_a_single_result_is_observed_before_it_is_sent():
    infer = MagicMock()
    infer.create_embedding = MagicMock(return_value=_awaitable("vectors"))

    dep = _make_deployment(infer)
    emb = MagicMock()
    with _patch_metric(emb, "EMBEDDING_DURATION_SECONDS"):
        gen = dep.embed(MagicMock(), CALL)
        assert await anext(gen) == "vectors"
        emb.observe.assert_called_once()
