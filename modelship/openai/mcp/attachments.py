"""What an MCP tool's result holds besides text: its images, and a notice for each file no model reads. They stay beside
the call's ``output``, which is text, as OpenAI's is: only the model reads them, and the client never gets them.
``mcp/client.py`` makes them from a tool's result; the Responses loop, the stored conversation and a realtime session
keep them by call and put them back where the model reads it.
"""

from __future__ import annotations

from typing import Any

from modelship.openai.protocol.responses.call_notices import IMAGE_NOT_READ, file_not_supported
from modelship.openai.utils.image_format import image_type

# The content parts that follow a call's output, one per attachment, by the id of its `mcp_call` item.
CallAttachments = dict[str, list[dict[str, Any]]]


def attachment(data: str, mime_type: str) -> dict[str, Any]:
    """The content part for the file whose base64 is *data*: an image, or a notice in place of any other file, naming
    the *mime_type* the tool gave it. Whether the model takes images is for its replica to say."""
    found = image_type(data)
    if found is None:
        return notice_part(file_not_supported(mime_type))
    return {"type": "input_image", "image_url": f"data:{found};base64,{data}"}


def image_size(part: dict[str, Any]) -> int:
    """The bytes of the image file in *part*, an `input_image` that `attachment` made."""
    data = part["image_url"].partition(",")[2]
    return len(data) * 3 // 4 - data[-2:].count("=")


def without_images(attachments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A call's *attachments* once the response that was to read them failed: a notice in each image's place."""
    return [notice_part(IMAGE_NOT_READ) if part["type"] == "input_image" else part for part in attachments]


def output_with_attachments(output: str, attachments: list[dict[str, Any]]) -> str | list[dict[str, Any]]:
    """A call's *output* as the model reads it: followed by its *attachments*, when it has any."""
    if not attachments:
        return output
    return [*([{"type": "input_text", "text": output}] if output else []), *attachments]


def items_with_attachments(items: list[dict[str, Any]], attachments: CallAttachments) -> list[dict[str, Any]]:
    """Responses *items* as the model reads them, each `mcp_call` with its *attachments*."""
    return [
        {**item, "output": output_with_attachments(item.get("output") or "", attachments[item["id"]])}
        if item.get("type") == "mcp_call" and item.get("id") in attachments
        else item
        for item in items
    ]


def notice_part(notice: str) -> dict[str, Any]:
    """The content part that is *notice* (``call_notices.py``), in place of a file."""
    return {"type": "input_text", "text": notice}


__all__ = [
    "CallAttachments",
    "attachment",
    "image_size",
    "items_with_attachments",
    "notice_part",
    "output_with_attachments",
    "without_images",
]
