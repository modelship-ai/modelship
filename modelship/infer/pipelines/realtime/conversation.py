"""A realtime session's conversation: its items, in order, and which of them the LLM no longer gets."""

from collections.abc import Iterable
from typing import Any

from modelship.openai.protocol.realtime import (
    AssistantMessage,
    Item,
    McpApprovalRequest,
    McpApprovalResponse,
    McpCall,
    McpListTools,
    UserMessage,
    server_event,
)
from modelship.openai.protocol.responses.adapter import mcp_function_name, output_with_attachments
from modelship.openai.protocol.responses.call_notices import CALL_IN_PROGRESS, IMAGE_DROPPED, call_rejected
from modelship.utils import random_uuid

# each audio part as the text part of its transcript
_AS_TEXT = {"input_audio": "input_text", "output_audio": "output_text"}


def _input_part(part: dict[str, Any]) -> dict[str, Any] | None:
    kind = _AS_TEXT.get(part["type"])
    if kind is None:
        return part
    return {"type": kind, "text": part["transcript"]} if part["transcript"] else None


def _mcp_call_as_input(call: McpCall) -> list[dict[str, Any]]:
    """An `mcp_call` as the function call the model made and the output it got: the tool's result, the error's own
    message when the call failed, `call_rejected` with the client's reason when the client rejected it, or
    `CALL_IN_PROGRESS` while it waits or runs. The item id is the call's id."""
    name = mcp_function_name(call.server_label, call.name)
    if call.rejection is not None:
        output = call_rejected(call.rejection)
    elif call.output is not None:
        output = output_with_attachments(call.output, call.attachments)
    elif call.error is not None:
        output = str(call.error.get("message", ""))
    else:
        output = CALL_IN_PROGRESS
    return [
        {"type": "function_call", "call_id": call.id, "name": name, "arguments": call.arguments},
        {"type": "function_call_output", "call_id": call.id, "output": output},
    ]


def as_input(items: list[Item]) -> list[dict[str, Any]]:
    """*items* as Responses input items: without the Realtime-only `id`, `object` and `status`. Audio, the client's
    or the answer's, becomes its transcript; a message left with no text (a turn that failed or is still being
    transcribed) is left out, as are an `mcp_list_tools` item, which the model sees as the functions it can call, and
    the approval items, which the call they belong to tells of."""
    found: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, McpListTools | McpApprovalRequest | McpApprovalResponse):
            continue
        if isinstance(item, McpCall):
            found.extend(_mcp_call_as_input(item))
            continue
        dumped = item.model_dump(exclude={"id", "object", "status"})
        if isinstance(item, UserMessage | AssistantMessage):
            dumped["content"] = [part for part in map(_input_part, dumped["content"]) if part is not None]
            if not dumped["content"]:
                continue
        found.append(dumped)
    return found


class Conversation:
    """The session's items, in order. Those truncation dropped stay in it, for the client; the LLM gets the others."""

    def __init__(self) -> None:
        self.id = f"conv_{random_uuid()[:20]}"
        self._items: list[Item] = []
        # ids of the items truncation dropped
        self._dropped_ids: set[str] = set()

    @property
    def items(self) -> list[Item]:
        return list(self._items)

    @property
    def context_items(self) -> list[Item]:
        """The items the LLM gets."""
        return [item for item in self._items if item.id not in self._dropped_ids]

    def drop_from_context(self, item_ids: Iterable[str]) -> None:
        """Keeps the items *item_ids* name from the LLM for the rest of the session."""
        self._dropped_ids.update(item_ids)

    def get(self, item_id: str) -> Item | None:
        return next((item for item in self._items if item.id == item_id), None)

    def before(self, item_id: str) -> str | None:
        """The id of the item before *item_id*, None when it is first."""
        position = next(i for i, item in enumerate(self._items) if item.id == item_id)
        return self._items[position - 1].id if position else None

    def done_event(self, item_id: str) -> dict | None:
        """``conversation.item.done`` for the item *item_id* names, as the conversation holds it; None once it has
        left the conversation."""
        item = self.get(item_id)
        if item is None:
            return None
        return server_event("conversation.item.done", previous_item_id=self.before(item_id), item=item)

    def insert(self, item: Item, previous_item_id: str | None = None) -> str | None:
        """Puts *item* after the item *previous_item_id* names: first for "root", last for None. The id of the item
        now before it, None when it is first. *previous_item_id* names an item of the conversation."""
        if previous_item_id is None:
            position = len(self._items)
        elif previous_item_id == "root":
            position = 0
        else:
            position = next(i for i, other in enumerate(self._items) if other.id == previous_item_id) + 1
        self._items.insert(position, item)
        return self._items[position - 1].id if position else None

    def replace_tool_images_with_notices(self) -> None:
        notice = {"type": "input_text", "text": IMAGE_DROPPED}
        for item in self.items:
            if isinstance(item, McpCall):
                item.attachments = [notice if part["type"] == "input_image" else part for part in item.attachments]

    def replace(self, item: Item) -> None:
        """Puts *item* in place of the item with its id, which the conversation holds."""
        position = next(i for i, other in enumerate(self._items) if other.id == item.id)
        self._items[position] = item

    def delete(self, item_id: str) -> bool:
        for i, item in enumerate(self._items):
            if item.id == item_id:
                del self._items[i]
                self._dropped_ids.discard(item_id)
                return True
        return False
