import asyncio
import logging
from unittest.mock import MagicMock, call, patch

import pytest

from modelship import metrics
from modelship.metrics import RequestTracker, _CreatedStampedCounter
from modelship.openai.protocol import ERROR_SSE_PREFIX, create_error_response, encode_error_sse, encode_sse_event
from modelship.openai.protocol.responses.streaming import RESPONSE_FAILED_SSE_PREFIX


def test_a_series_is_stamped_with_its_creation_time_before_its_first_count():
    calls = MagicMock()
    counter = _CreatedStampedCounter(calls.inner, calls.created)

    with patch("modelship.metrics.time.time", return_value=1800000000.0):
        counter.inc(2, tags={"gateway": "g", "action": "add"})

    assert calls.mock_calls == [
        call.created.inc(1800000000.0, {"gateway": "g", "action": "add"}),
        call.inner.inc(2, {"gateway": "g", "action": "add"}),
    ]


def test_each_series_is_stamped_once():
    inner, created = MagicMock(), MagicMock()
    counter = _CreatedStampedCounter(inner, created)

    counter.inc(tags={"gateway": "g", "action": "add"})
    counter.inc(tags={"action": "add", "gateway": "g"})
    counter.inc(tags={"gateway": "g", "action": "remove"})

    assert [c.args[1] for c in created.inc.call_args_list] == [
        {"gateway": "g", "action": "add"},
        {"gateway": "g", "action": "remove"},
    ]
    assert inner.inc.call_count == 3


@pytest.mark.skipif(not metrics._ENABLED, reason="MSHIP_METRICS is off")
@pytest.mark.parametrize(
    "name",
    ["DEPLOY_REQUESTS_TOTAL", "DEPLOY_MODELS_CHANGED_TOTAL", "MODEL_LOAD_FAILURES_TOTAL", "BACKEND_DEATHS_TOTAL"],
)
def test_the_deploy_coordinators_counters_are_stamped(name):
    assert isinstance(getattr(metrics, name), _CreatedStampedCounter)


def test_engine_tokens_carry_their_model_and_loader():
    with (
        patch.object(metrics, "ENGINE_PROMPT_TOKENS_TOTAL") as prompt,
        patch.object(metrics, "ENGINE_GENERATION_TOKENS_TOTAL") as generated,
    ):
        metrics.record_engine_tokens("m", "vllm", 5, 2)

    tags = {"model": "m", "loader": "vllm"}
    prompt.inc.assert_called_once_with(5, tags=tags)
    generated.inc.assert_called_once_with(2, tags=tags)


def test_zero_engine_tokens_are_not_counted():
    with (
        patch.object(metrics, "ENGINE_PROMPT_TOKENS_TOTAL") as prompt,
        patch.object(metrics, "ENGINE_GENERATION_TOKENS_TOTAL") as generated,
    ):
        metrics.record_engine_tokens("m", "vllm", 0, 0)

    prompt.inc.assert_not_called()
    generated.inc.assert_not_called()


def test_a_request_is_recorded_once(request_outcomes):
    tracker = RequestTracker("m", "create_chat_completion")

    tracker.finish("error", "stream_error")
    tracker.finish("ok")

    assert request_outcomes() == [("m", "create_chat_completion", "error", "stream_error")]


def test_a_requests_duration_carries_its_status():
    with patch.object(metrics, "REQUEST_DURATION_SECONDS") as duration:
        RequestTracker("m", "create_embeddings").finish("cancelled")

    assert duration.observe.call_args.kwargs["tags"] == {
        "model": "m",
        "operation": "create_embeddings",
        "status": "cancelled",
    }


def test_an_error_chunk_starts_with_the_prefix_the_gateway_detects():
    assert encode_error_sse(create_error_response("boom")).startswith(ERROR_SSE_PREFIX)


def test_a_failed_event_starts_with_the_prefix_the_gateway_detects():
    assert encode_sse_event({"type": "response.failed", "response": {}}).startswith(RESPONSE_FAILED_SSE_PREFIX)


@pytest.mark.parametrize(("final", "status"), [(False, "cancelled"), (True, "ok")])
def test_a_finished_request_logs_how_it_ended(caplog, final, status):
    tracker = RequestTracker("m", "create_chat_completion")
    tracker.chunk_sent(final=False)
    tracker.chunk_sent(final=final)

    with caplog.at_level(logging.DEBUG, logger="modelship.metrics"):
        tracker.finish("cancelled", cause=asyncio.CancelledError())

    [line] = [r.getMessage() for r in caplog.records]
    assert line.startswith(f"request finished: operation=create_chat_completion model=m status={status}")
    assert "cause=CancelledError" in line
    assert line.endswith(f"chunks=2 last_chunk_final={final}")


def test_a_request_logs_nothing_above_debug(caplog):
    with caplog.at_level(logging.INFO, logger="modelship.metrics"):
        RequestTracker("m", "create_embeddings").finish("ok")

    assert not caplog.records
