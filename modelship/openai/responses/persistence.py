"""Storing a ``/v1/responses`` turn as it passes and reading stored records back, for the gateway's routes."""

from __future__ import annotations

import contextlib
import re
from collections.abc import Callable
from http import HTTPStatus
from typing import Any

from modelship.logging import get_logger
from modelship.openai.mcp.approvals import McpState
from modelship.openai.protocol import ResponseObject, create_error_response
from modelship.openai.protocol.responses.streaming import ending, store_failure_event
from modelship.openai.responses.errors import not_found_error, store_unavailable_error
from modelship.openai.state import responses as responses_state
from modelship.state import StateStore, StateStoreUnavailableError

logger = get_logger("openai.responses.persistence")

# Shape of the response ids we mint (`resp_<uuid>`). Ids arriving from a client are
# checked against it before becoming a state-store key segment, so a malformed id is
# a clean 404 rather than a lookup for something we could never have written.
RESPONSE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


async def persist_response(
    gen,
    store: StateStore,
    *,
    identity: str,
    parent: dict | None = None,
    input_items: list[Any] | None = None,
    conditional: bool = False,
    mcp_state: Callable[[], McpState],
):
    """Tee `respond`'s output, storing the turn as it passes. `conditional=True`
    (background mode) routes the terminal write through `write_terminal_if_not_terminal`
    so a concurrent cancel/delete always wins over a genuine completion. *mcp_state*,
    read once the terminal arrives, gives the response's approval state to store."""
    async for item in gen:
        if isinstance(item, ResponseObject):
            try:
                if conditional:
                    await responses_state.write_terminal_if_not_terminal(
                        store, identity, item.id, response=item.model_dump(mode="json"), mcp=mcp_state()
                    )
                else:
                    await responses_state.write_async(
                        store,
                        identity,
                        item.id,
                        response=item.model_dump(mode="json"),
                        parent=parent,
                        input_items=input_items or [],
                        mcp=mcp_state(),
                    )
            except StateStoreUnavailableError:
                logger.exception("State store unavailable persisting response %s", item.id)
                yield create_error_response(
                    "Conversation state store is unavailable; the response was generated but not stored.",
                    err_type="api_error",
                    status_code=HTTPStatus.SERVICE_UNAVAILABLE,
                )
                return
            yield item
            continue

        if ending(item) != "finished":
            yield item
            continue

        response = item.get("response")
        response_id = response.get("id") if isinstance(response, dict) else None
        if not isinstance(response, dict) or not response_id:
            logger.warning("Terminal Responses event has no usable response id; not storing.")
            yield item
            continue

        try:
            if conditional:
                await responses_state.write_terminal_if_not_terminal(
                    store, identity, response_id, response=response, mcp=mcp_state()
                )
            else:
                await responses_state.write_async(
                    store,
                    identity,
                    response_id,
                    response=response,
                    parent=parent,
                    input_items=input_items or [],
                    mcp=mcp_state(),
                )
        except StateStoreUnavailableError:
            logger.exception("State store unavailable persisting streamed response %s", response.get("id"))
            yield store_failure_event(
                item, "Conversation state store is unavailable; the response was generated but not stored."
            )
            return
        yield item


async def load_record(store: StateStore, identity: str, response_id: str) -> dict:
    """The stored record for *response_id*, scoped to the caller's identity."""
    if not RESPONSE_ID_RE.match(response_id):
        raise not_found_error(response_id)
    try:
        record = await responses_state.read_async(store, identity, response_id)
    except StateStoreUnavailableError:
        logger.exception("State store unavailable reading response %s", response_id)
        raise store_unavailable_error() from None
    if record is None:
        raise not_found_error(response_id)
    return record


async def load_input_items(store: StateStore, identity: str, response_id: str) -> list[dict]:
    """The items that went into *response_id*'s turn, scoped to the caller's identity."""
    if not RESPONSE_ID_RE.match(response_id):
        raise not_found_error(response_id)
    try:
        record = await responses_state.read_async(store, identity, response_id, with_output=False)
        items = None if record is None else await responses_state.input_items_async(store, identity, record)
    except StateStoreUnavailableError:
        logger.exception("State store unavailable reading input items of %s", response_id)
        raise store_unavailable_error() from None
    if items is None:
        raise not_found_error(response_id)
    return items


async def delete_record(store: StateStore, identity: str, response_id: str) -> None:
    """Delete the record for *response_id*, and its stream buffer if it had one
    (a no-op if it didn't). Caller must confirm existence first via :func:`load_record`."""
    try:
        await responses_state.delete_async(store, identity, response_id)
    except StateStoreUnavailableError:
        logger.exception("State store unavailable deleting response %s", response_id)
        raise store_unavailable_error() from None
    with contextlib.suppress(StateStoreUnavailableError):
        await responses_state.discard_stream_buffer(store, identity, response_id)


__all__ = ["RESPONSE_ID_RE", "delete_record", "load_input_items", "load_record", "persist_response"]
