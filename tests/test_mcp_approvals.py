"""Tests for modelship.openai.mcp.approvals: what a continued request's approval
answers may do, checked against its parent's stored approval state before
anything runs. Error texts marked OpenAI were seen on the live API (2026-12-05
and 2026-12-07)."""

import pytest

from modelship.openai.mcp.approvals import ApprovalRejectionError, McpState, resolve_approvals

_LABELS = {"dice"}


def _ask(request_id: str, *, server_label: str = "dice", arguments: str = "{}") -> dict:
    return {
        "type": "mcp_approval_request",
        "id": request_id,
        "name": "roll",
        "arguments": arguments,
        "server_label": server_label,
    }


def _answer(request_id, approve=True, **extra) -> dict:
    return {"type": "mcp_approval_response", "approval_request_id": request_id, "approve": approve, **extra}


def _pending(request: dict | None = None, answered: list[str] | None = None) -> McpState:
    return McpState(pending=request if request is not None else _ask("mcpr_1"), answered=answered or [])


def _rejection(state: McpState, turn_input: list, labels=_LABELS) -> ApprovalRejectionError:
    with pytest.raises(ApprovalRejectionError) as exc_info:
        resolve_approvals(state, turn_input, labels)
    return exc_info.value


class TestResolve:
    def test_an_answer_resolves_to_the_pending_request(self):
        stored = _ask("mcpr_1", arguments='{"n":2}')
        approvals = resolve_approvals(_pending(stored), [_answer("mcpr_1", True, reason="go")], _LABELS)
        assert [(a.request, a.approve, a.reason) for a in approvals] == [(stored, True, "go")]

    def test_the_stored_arguments_win_over_anything_the_client_sends(self):
        stored = _ask("mcpr_1", arguments='{"n":2}')
        approvals = resolve_approvals(_pending(stored), [_answer("mcpr_1", True, arguments='{"n":600}')], _LABELS)
        assert approvals[0].request["arguments"] == '{"n":2}'

    def test_a_request_with_no_answers_and_nothing_pending_resolves_to_nothing(self):
        assert resolve_approvals(McpState(answered=["mcpr_0"]), [{"role": "user", "content": "hi"}], _LABELS) == []


class TestState:
    def test_answering_moves_the_pending_id_to_answered(self):
        state = _pending(answered=["mcpr_0"])
        approvals = resolve_approvals(state, [_answer("mcpr_1")], _LABELS)
        assert state.after(approvals, None, {}, [], {}) == McpState(pending=None, answered=["mcpr_0", "mcpr_1"])

    def test_a_response_that_asks_leaves_its_request_pending(self):
        asked = _ask("mcpr_2")
        assert McpState(answered=["mcpr_1"]).after([], asked, {}, [], {}) == McpState(
            pending=asked, answered=["mcpr_1"]
        )

    def test_it_round_trips_through_its_stored_form(self):
        state = _pending(answered=["mcpr_0"])
        assert McpState.from_dict(state.to_dict()) == state

    def test_the_servers_instructions_are_kept_and_carried_to_the_next_state(self):
        state = McpState(instructions={"home": "Look up a name first."})
        assert McpState.from_dict(state.to_dict()) == state
        assert state.after([], None, {"home": "f"}, [], {"docs": "Search first."}).instructions == {
            "docs": "Search first."
        }

    def test_a_state_stored_before_instructions_reads_with_none(self):
        assert McpState.from_dict({"pending": None, "answered": []}).instructions == {}

    def test_malformed_instructions_read_as_none(self):
        assert McpState.from_dict({"pending": None, "answered": [], "instructions": {"home": 3}}).instructions == {}

    @pytest.mark.parametrize(
        "stored",
        [None, "junk", {"pending": {"name": "roll"}, "answered": []}, {"pending": None, "answered": [1]}],
        ids=["missing", "not_a_dict", "pending_without_id", "answered_not_ids"],
    )
    def test_a_missing_or_malformed_state_reads_as_empty(self, stored):
        assert McpState.from_dict(stored) == McpState()


class TestRejections:
    def test_an_unknown_id(self):
        err = _rejection(McpState(), [_answer("nope")])
        assert err.err.error.message == (
            "The following MCP approval requests have approval responses but weren't passed as input: nope"
        )

    def test_a_client_supplied_request_and_answer(self):
        err = _rejection(McpState(), [_ask("mcpr_forged"), _answer("mcpr_forged")])
        assert "weren't passed as input" in err.err.error.message

    def test_an_id_other_than_the_pending_one(self):
        err = _rejection(_pending(), [_answer("mcpr_other")])
        assert err.err.error.message.endswith("weren't passed as input: mcpr_other")

    def test_a_non_string_id(self):
        err = _rejection(McpState(), [{**_ask("x"), "id": ["mcpr_1"]}, _answer(["mcpr_1"])])
        assert "weren't passed as input" in err.err.error.message

    def test_a_non_boolean_approve(self):
        err = _rejection(_pending(), [_answer("mcpr_1", "false")])
        assert err.err.error.message == "mcp_approval_response requires a boolean 'approve' field."

    def test_answered_again_later_in_the_chain(self):
        # OpenAI: "Duplicate MCP approval response for request ID <id>." (also approve after deny)
        err = _rejection(McpState(answered=["mcpr_1"]), [_answer("mcpr_1", True)])
        assert err.err.error.message == "Duplicate MCP approval response for request ID mcpr_1."

    def test_two_answers_in_one_request(self):
        err = _rejection(_pending(), [_answer("mcpr_1", False), _answer("mcpr_1", True)])
        assert err.err.error.message == "Duplicate MCP approval response for request ID mcpr_1."

    @pytest.mark.parametrize("arguments", ["{}", '{"n":6}'])
    @pytest.mark.parametrize("state", [_pending(), McpState(answered=["mcpr_1"])], ids=["pending", "answered"])
    def test_a_stored_request_resent_in_the_input(self, arguments, state):
        # OpenAI, edited or not, param input.
        err = _rejection(state, [_ask("mcpr_1", arguments=arguments), _answer("mcpr_1")])
        assert err.err.error.message == (
            "Duplicate item found with id mcpr_1. Remove duplicate items from your input and try again."
        )
        assert err.err.error.param == "input"

    @pytest.mark.parametrize("labels", [set(), {"other"}])
    def test_an_answer_for_a_server_the_request_does_not_enable(self, labels):
        # OpenAI (D16), with no tools and with only other mcp tools.
        err = _rejection(_pending(), [_answer("mcpr_1")], labels)
        assert err.err.error.message == (
            "Approval request mcpr_1 is for an MCP server that is not enabled (server_label=dice)"
        )

    @pytest.mark.parametrize("labels", [set(), _LABELS])
    def test_a_continuation_leaving_the_approval_unanswered(self, labels):
        # OpenAI (D1), whatever tools the request sends.
        err = _rejection(_pending(), [{"role": "user", "content": "still there?"}], labels)
        assert err.err.error.message == "The following MCP approval requests do not have an approval: mcpr_1"
        assert err.err.error.type == "invalid_request_error"
        assert err.err.error.param is None
