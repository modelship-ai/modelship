"""Storing a ``/v1/responses`` turn's record as its end passes (:func:`persist_response`), the way its
:class:`TerminalWrite` says: a foreground turn creates the whole record, a background run completes the one it
started with."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import Any

from modelship.logging import get_logger
from modelship.openai.mcp.approvals import McpState
from modelship.openai.mcp.attachments import CallAttachments
from modelship.openai.protocol import ResponseObject, create_error_response
from modelship.openai.protocol.responses.streaming import ending, store_failure_event
from modelship.openai.state import responses as responses_state
from modelship.state import StateStore, StateStoreUnavailableError

logger = get_logger("openai.responses.persistence")

_NOT_STORED = "Conversation state store is unavailable; the response was generated but not stored."


class TerminalWrite(ABC):
    """How a turn's record is written once its response ends."""

    @abstractmethod
    async def write(
        self,
        store: StateStore,
        identity: str,
        response_id: str,
        response: dict[str, Any],
        mcp: McpState,
        attachments: CallAttachments,
    ) -> None:
        """Writes *response*, the turn's final response, with its approval state *mcp* and the *attachments* of its
        MCP calls."""


@dataclass
class CreateRecord(TerminalWrite):
    """A foreground turn: its whole record is written once, at the end, after its *parent*'s position in the
    conversation and with the *input_items* it stores."""

    parent: dict | None = None
    input_items: list[Any] = field(default_factory=list)

    async def write(
        self,
        store: StateStore,
        identity: str,
        response_id: str,
        response: dict[str, Any],
        mcp: McpState,
        attachments: CallAttachments,
    ) -> None:
        await responses_state.write_async(
            store,
            identity,
            response_id,
            response=response,
            parent=self.parent,
            input_items=self.input_items,
            mcp=mcp,
            attachments=attachments,
        )


class CompleteRecord(TerminalWrite):
    """A background run: the `queued` record it wrote at its start is filled in, unless a cancel or a delete got
    there first."""

    async def write(
        self,
        store: StateStore,
        identity: str,
        response_id: str,
        response: dict[str, Any],
        mcp: McpState,
        attachments: CallAttachments,
    ) -> None:
        await responses_state.write_terminal_if_not_terminal(
            store, identity, response_id, response=response, mcp=mcp, attachments=attachments
        )


async def persist_response(
    gen,
    store: StateStore,
    *,
    identity: str,
    write: TerminalWrite,
    mcp_state: Callable[[], McpState],
    attachments: Callable[[], CallAttachments],
):
    """Tee `respond`'s output, writing the turn's record with *write* once its response ends: a response sent whole, or
    the terminal event of a finished stream. *mcp_state* and *attachments*, read then, give the response's approval
    state and its MCP calls' attachments to store. A store outage replaces the end with a refusal or a failed event."""
    async for item in gen:
        if isinstance(item, ResponseObject):
            response_id, response = item.id, item.model_dump(mode="json")
        elif ending(item) == "finished":
            response = item.get("response")
            response_id = response.get("id") if isinstance(response, dict) else None
            if not isinstance(response, dict) or not response_id:
                logger.warning("Terminal Responses event has no usable response id; not storing.")
                yield item
                continue
        else:
            yield item
            continue

        try:
            await write.write(store, identity, response_id, response, mcp_state(), attachments())
        except StateStoreUnavailableError:
            logger.exception("State store unavailable persisting response %s", response_id)
            if isinstance(item, ResponseObject):
                yield create_error_response(
                    _NOT_STORED, err_type="api_error", status_code=HTTPStatus.SERVICE_UNAVAILABLE
                )
            else:
                yield store_failure_event(item, _NOT_STORED)
            return
        yield item


__all__ = ["CompleteRecord", "CreateRecord", "TerminalWrite", "persist_response"]
