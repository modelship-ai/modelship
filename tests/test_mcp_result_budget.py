"""The limit on what one turn's MCP calls return, text and images together."""

import base64

import pytest

from modelship.openai.mcp import result_budget
from modelship.openai.mcp.attachments import notice_part
from modelship.openai.mcp.outcomes import CallOutcome, McpFailure
from modelship.openai.mcp.result_budget import ResultBudget
from modelship.openai.protocol.responses.call_notices import file_not_supported, tool_results_too_large

TOO_LARGE = notice_part(tool_results_too_large(10))


@pytest.fixture(autouse=True)
def _ten_bytes(monkeypatch):
    monkeypatch.setattr(result_budget, "MAX_RESULT_BYTES", 10)


def _image(size: int) -> dict:
    return {"type": "input_image", "image_url": "data:image/png;base64," + base64.b64encode(b"x" * size).decode()}


@pytest.mark.parametrize("size", [8, 9, 10])
def test_an_image_of_up_to_the_limit_fits_whatever_its_padding(size):
    outcome = CallOutcome(attachments=[_image(size)])
    assert ResultBudget().fit(outcome) == outcome
    assert ResultBudget().fit(CallOutcome(attachments=[_image(11)])).attachments == [TOO_LARGE]


def test_text_and_images_of_every_call_count_together():
    results = ResultBudget()
    first = results.fit(CallOutcome(output="four", attachments=[_image(4), _image(3)]))
    second = results.fit(CallOutcome(output="", attachments=[_image(3), _image(2)]))

    # an image that doesn't fit takes nothing from the ones after it
    assert first.attachments == [_image(4), TOO_LARGE]
    assert second.attachments == [TOO_LARGE, _image(2)]


def test_text_that_does_not_fit_fails_the_call():
    results = ResultBudget()
    assert results.fit(CallOutcome(output="12345678")).error is None
    failed = results.fit(CallOutcome(output="\u00e9\u00e9", attachments=[_image(1)]))

    assert (failed.output, failed.attachments) == ("", [])
    assert failed.error == "The tool results of this turn exceed 10 bytes."
    assert failed.failure == McpFailure("tool_execution_error", failed.error)


def test_an_errors_text_counts_too():
    error = "x" * 11
    failed = ResultBudget().fit(CallOutcome(error=error, failure=McpFailure("protocol_error", error, -1)))
    assert failed.error == "The tool results of this turn exceed 10 bytes."


def test_a_notice_takes_nothing():
    pdf = notice_part(file_not_supported("application/pdf"))
    assert ResultBudget().fit(CallOutcome(attachments=[pdf, _image(10)])).attachments == [pdf, _image(10)]
