"""`RemoteStream` cancels a Serve call its reader leaves before the end, and `validation_error_of` reads a replica's
validation error across Ray."""

from unittest.mock import AsyncMock

import pytest
from ray.exceptions import RayTaskError

from modelship.openai.utils.remote_stream import RemoteStream, remote_items, validation_error_of
from tests.conftest import CancellableStream


def _stream(*items, fail: Exception | None = None) -> CancellableStream:
    async def gen():
        for item in items:
            yield item
        if fail is not None:
            raise fail

    return CancellableStream(gen())


class TestRemoteStream:
    @pytest.mark.asyncio
    async def test_a_stream_read_to_its_end_is_left_alone(self):
        stream, abandon = _stream(1, 2), AsyncMock()
        async with RemoteStream(stream, on_abandon=abandon) as items:
            assert [item async for item in items] == [1, 2]
        assert not stream.cancelled
        abandon.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_reader_that_leaves_early_cancels_the_call(self):
        stream, abandon = _stream(1, 2), AsyncMock()
        async with RemoteStream(stream, on_abandon=abandon) as items:
            async for _ in items:
                break
        assert stream.cancelled
        abandon.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_a_failed_stream_is_cancelled(self):
        stream, abandon = _stream(1, fail=RuntimeError("died")), AsyncMock()
        with pytest.raises(RuntimeError):
            async with RemoteStream(stream, on_abandon=abandon) as items:
                async for _ in items:
                    pass
        assert stream.cancelled
        abandon.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_a_reader_that_saw_the_end_leaves_the_call_to_run_out(self):
        stream = _stream(1, 2)
        async with RemoteStream(stream, ended=lambda: True) as items:
            async for _ in items:
                break
        assert not stream.cancelled

    @pytest.mark.asyncio
    async def test_a_call_cancelled_by_its_reader_is_not_abandoned_again(self):
        stream, abandon = _stream(1, 2), AsyncMock()
        async with RemoteStream(stream, on_abandon=abandon) as items:
            items.cancel()
        assert stream.cancelled
        abandon.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_closing_remote_items_early_cancels_the_call(self):
        stream = _stream(1, 2)
        items = remote_items(stream)
        assert await anext(items) == 1
        await items.aclose()
        assert stream.cancelled


class TestValidationErrorOf:
    def test_a_replicas_value_error_is_a_validation_error(self):
        exc = RayTaskError("respond", "Traceback", ValueError("bad input")).as_instanceof_cause()
        error = validation_error_of(exc)
        assert error is not None
        assert (error.error.type, error.error.message) == ("invalid_request_error", "bad input")

    @pytest.mark.parametrize(
        "exc",
        [RayTaskError("respond", "Traceback", RuntimeError("boom")).as_instanceof_cause(), ValueError("local")],
        ids=["other cause", "not across ray"],
    )
    def test_any_other_failure_is_not(self, exc):
        assert validation_error_of(exc) is None
