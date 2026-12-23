"""What the gateway's routes do with a stored ``/v1/responses`` response, named after the OpenAI SDK's methods:
:func:`retrieve`, :func:`input_items`, :func:`cancel` and :func:`delete`, each scoped to the caller's identity. A
background run whose worker stopped is marked failed when it's read (:func:`fail_if_orphaned`)."""

from __future__ import annotations

import asyncio
import contextlib
import re

from modelship.logging import get_logger
from modelship.openai.protocol import SERVER_ERROR
from modelship.openai.responses.errors import not_background_error, not_found_error, store_unavailable_error
from modelship.openai.state import responses as responses_state
from modelship.state import StateStore, StateStoreUnavailableError

logger = get_logger("openai.responses.stored")

# Shape of the response ids we mint (`resp_<uuid>`). Ids arriving from a client are
# checked against it before becoming a state-store key segment, so a malformed id is
# a clean 404 rather than a lookup for something we could never have written.
RESPONSE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")

# A missing heartbeat key is read again after this, two of the run's writes later: a key that expired while the store
# was unreachable is back by then if the run is still going.
_RECHECK_AFTER_S = 2 * responses_state.HEARTBEAT_INTERVAL_S


async def retrieve(store: StateStore, identity: str, response_id: str) -> dict:
    """The stored record for *response_id*."""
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


async def input_items(store: StateStore, identity: str, response_id: str) -> list[dict]:
    """The items that went into *response_id*'s turn."""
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


async def delete(store: StateStore, identity: str, response_id: str) -> None:
    """Deletes *response_id*'s record and its event buffer, if it had one; 404 for one that doesn't exist. A
    background run still going stops once it finds its record gone."""
    # Read first: deleting is idempotent, so it alone can't tell an unknown id from a real removal.
    await retrieve(store, identity, response_id)
    try:
        await responses_state.delete_async(store, identity, response_id)
    except StateStoreUnavailableError:
        logger.exception("State store unavailable deleting response %s", response_id)
        raise store_unavailable_error() from None
    with contextlib.suppress(StateStoreUnavailableError):
        await responses_state.discard_stream_buffer(store, identity, response_id)


async def cancel(store: StateStore, identity: str, response_id: str) -> dict:
    """Cancels an in-flight background response: marks its record `cancelled`, which the run's heartbeat loop finds
    and stops on. Idempotent on an already-terminal response; 400s if it was never a background run."""
    record = await retrieve(store, identity, response_id)
    response = record["response"]
    if not response.get("background"):
        raise not_background_error(response_id)
    if response.get("status") in responses_state.TERMINAL_STATUSES:
        return response

    cancelled = {**response, "status": "cancelled", "completed_at": None}
    try:
        await responses_state.write_terminal_if_not_terminal(store, identity, response_id, response=cancelled)
    except StateStoreUnavailableError:
        logger.exception("State store unavailable cancelling response %s", response_id)
        raise store_unavailable_error() from None
    with contextlib.suppress(StateStoreUnavailableError):
        await responses_state.discard_stream_buffer(store, identity, response_id)
    updated = await retrieve(store, identity, response_id)
    return updated["response"]


async def fail_if_orphaned(store: StateStore, identity: str, response_id: str, record: dict) -> dict:
    """*record*, marked failed and stored that way if it's a background run still going whose heartbeat stopped."""
    response = record.get("response") or {}
    if response.get("status") not in ("queued", "in_progress"):
        return record
    try:
        alive = await responses_state.is_alive(store, identity, response_id)
        if not alive:
            await asyncio.sleep(_RECHECK_AFTER_S)
            alive = await responses_state.is_alive(store, identity, response_id)
    except StateStoreUnavailableError:
        # an outage says nothing about the run, so it isn't marked failed
        logger.warning("State store unavailable reading the heartbeat of response %s", response_id)
        return record
    if alive:
        return record
    failed = failed_response(
        response, "Background response orphaned: its worker stopped reporting progress.", SERVER_ERROR
    )
    try:
        await responses_state.write_terminal_if_not_terminal(store, identity, response_id, response=failed)
    except StateStoreUnavailableError:
        logger.exception("State store unavailable reconciling staleness for response %s", response_id)
        raise store_unavailable_error() from None
    with contextlib.suppress(StateStoreUnavailableError):
        await responses_state.discard_stream_buffer(store, identity, response_id)
    try:
        updated = await responses_state.read_async(store, identity, response_id)
    except StateStoreUnavailableError:
        logger.exception("State store unavailable reconciling staleness for response %s", response_id)
        raise store_unavailable_error() from None
    return updated if updated is not None else record


def failed_response(response: dict, message: str, code: str) -> dict:
    """*response* as failed with *message* and *code*."""
    return {**response, "status": "failed", "error": {"code": code, "message": message}}


__all__ = ["RESPONSE_ID_RE", "cancel", "delete", "fail_if_orphaned", "failed_response", "input_items", "retrieve"]
