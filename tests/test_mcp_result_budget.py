"""The limit on what one turn's MCP calls return, text and images together."""

import pytest

from modelship.openai.mcp import result_budget
from modelship.openai.mcp.outcomes import CallOutcome, McpFailure
from modelship.openai.mcp.result_budget import ResultBudget
from modelship.openai.protocol.responses.call_notices import file_not_supported, tool_results_too_large

TOO_LARGE = {"type": "input_text", "text": tool_results_too_large(10)}


@pytest.fixture(autouse=True)
def _ten_bytes(monkeypatch):
    monkeypatch.setattr(result_budget, "MAX_TURN_BYTES", 10)


def _image(size: int) -> dict:
    """An image part whose base64 stands for *size* bytes."""
    return {"type": "input_image", "image_url": "x" * -(-size * 4 // 3)}


def test_an_image_of_up_to_the_limit_fits():
    outcome = CallOutcome(attachments=[_image(10)])
    assert ResultBudget().cut_to_fit(outcome) == outcome
    assert ResultBudget().cut_to_fit(CallOutcome(attachments=[_image(12)])).attachments == [TOO_LARGE]


def test_text_and_images_of_every_call_count_together():
    budget = ResultBudget()
    first = budget.cut_to_fit(CallOutcome(output="four", attachments=[_image(4), _image(3)]))
    second = budget.cut_to_fit(CallOutcome(output="", attachments=[_image(3), _image(2)]))

    # an image that doesn't fit takes nothing from the ones after it
    assert first.attachments == [_image(4), TOO_LARGE]
    assert second.attachments == [TOO_LARGE, _image(2)]


def test_text_that_does_not_fit_fails_the_call():
    budget = ResultBudget()
    assert budget.cut_to_fit(CallOutcome(output="12345678")).error is None
    failed = budget.cut_to_fit(CallOutcome(output="\u00e9\u00e9", attachments=[_image(1)]))

    assert (failed.output, failed.attachments) == ("", [])
    assert failed.error == "The tool results of this turn exceed 10 bytes."
    assert failed.failure == McpFailure("tool_execution_error", failed.error)


def test_an_errors_text_counts_too():
    error = "x" * 11
    failed = ResultBudget().cut_to_fit(CallOutcome(error=error, failure=McpFailure("protocol_error", error, -1)))
    assert failed.error == "The tool results of this turn exceed 10 bytes."


def test_a_notice_takes_nothing():
    pdf = {"type": "input_text", "text": file_not_supported("application/pdf")}
    assert ResultBudget().cut_to_fit(CallOutcome(attachments=[pdf, _image(10)])).attachments == [pdf, _image(10)]
