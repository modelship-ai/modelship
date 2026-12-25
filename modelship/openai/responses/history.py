"""Where a ``/v1/responses`` request's conversation comes from: its parent's ``History``, read through a
``HistorySource``, and the approvals its own input answers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Collection
from typing import Any

from modelship.logging import get_logger
from modelship.openai.mcp.approvals import Approval, ApprovalRejectionError, McpState, resolve_approvals
from modelship.openai.responses.errors import (
    ResponsesApiError,
    not_found_error,
    previous_in_progress_error,
    store_unavailable_error,
)
from modelship.openai.responses.stored_responses import RESPONSE_ID_RE
from modelship.openai.state import responses as responses_state
from modelship.state import StateStore, StateStoreUnavailableError

logger = get_logger("openai.responses.history")


def as_input_items(input_: str | list[Any]) -> list[Any]:
    """Normalize a Responses ``input`` to item form, so stored history and this turn's
    input concatenate."""
    if isinstance(input_, str):
        return [{"type": "message", "role": "user", "content": input_}]
    return list(input_)


async def resolve_previous(store: StateStore, identity: str, previous_response_id: str) -> responses_state.History:
    """The conversation stored up to *previous_response_id* as a ``History``;
    400 if unknown, 503 if the store is down."""
    if not RESPONSE_ID_RE.match(previous_response_id):
        raise not_found_error(previous_response_id, previous=True)
    try:
        record = await responses_state.read_async(store, identity, previous_response_id, with_output=False)
        if record is None:
            raise not_found_error(previous_response_id, previous=True)
        if record["response"].get("status") in ("queued", "in_progress"):
            # No output yet to continue from.
            raise previous_in_progress_error(previous_response_id)
        resolved = await responses_state.history_async(store, identity, record)
    except StateStoreUnavailableError:
        logger.exception("State store unavailable resolving previous_response_id=%s", previous_response_id)
        raise store_unavailable_error() from None
    if resolved is None:
        raise not_found_error(previous_response_id, previous=True)
    return resolved


def resume_from(state: McpState, turn_input: list[Any], mcp_labels: Collection[str]) -> list[Approval]:
    """The approvals a continued request answers, resolved against its parent's
    approval *state* before anything runs; a 400 ``ResponsesApiError`` when they
    don't hold."""
    try:
        return resolve_approvals(state, turn_input, mcp_labels)
    except ApprovalRejectionError as exc:
        raise ResponsesApiError(exc.err) from None


class HistorySource(ABC):
    """Gives the conversation a request continues, by its ``previous_response_id``; raises
    ``ResponsesApiError`` when there is none to give."""

    @abstractmethod
    async def parent(self, response_id: str) -> responses_state.History: ...


class StoreHistory(HistorySource):
    """The conversations the state store holds, as *identity* sees them."""

    def __init__(self, store: StateStore, identity: str) -> None:
        self._store = store
        self._identity = identity

    async def parent(self, response_id: str) -> responses_state.History:
        return await resolve_previous(self._store, self._identity, response_id)


class CachedHistory(HistorySource):
    """A WebSocket connection's store:false turns, which the store never sees, over the store's conversations."""

    def __init__(self, cache: dict[str, responses_state.History], store: HistorySource) -> None:
        self._cache = cache
        self._store = store

    async def parent(self, response_id: str) -> responses_state.History:
        cached = self._cache.get(response_id)
        return cached if cached is not None else await self._store.parent(response_id)


__all__ = ["CachedHistory", "HistorySource", "StoreHistory", "as_input_items", "resolve_previous", "resume_from"]
