"""The images an MCP tool returned, and a notice for each other file, as content parts only the model reads: a call's
``output`` is the text of its result, as OpenAI's is. A stored ``mcp_call`` item holds them under ``attachments``, which
a client never gets.
"""

from __future__ import annotations

import re
from typing import Any

from modelship.openai.protocol.responses.call_notices import file_not_supported

# By the id of the `mcp_call` item.
CallAttachments = dict[str, list[dict[str, Any]]]

# The image formats OpenAI takes (https://developers.openai.com/api/docs/guides/images-vision), by how a file's base64
# starts: a tool can label a file wrongly.
_IMAGE_STARTS = {
    "image/png": re.compile("iVBORw0KGgo"),
    "image/jpeg": re.compile("/9j/"),
    "image/gif": re.compile("R0lGOD"),
    "image/webp": re.compile("UklGR.{7}RUJQ"),
}


def attachment(data: str, label: str) -> dict[str, Any]:
    """The part for the file whose base64 is *data*: an image, or a notice naming *label*, the type the tool gave it."""
    for mime_type, start in _IMAGE_STARTS.items():
        if start.match(data):
            return {"type": "input_image", "image_url": f"data:{mime_type};base64,{data}"}
    return {"type": "input_text", "text": file_not_supported(label)}


def with_attachments(items: list[dict[str, Any]], attachments: CallAttachments) -> list[dict[str, Any]]:
    """*items*, each `mcp_call` holding its *attachments*."""
    return [
        {**item, "attachments": attachments[item["id"]]} if item.get("id") in attachments else item for item in items
    ]


def without_attachments(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Stored *items* as the client gets them."""
    return [{key: value for key, value in item.items() if key != "attachments"} for item in items]


__all__ = ["CallAttachments", "attachment", "with_attachments", "without_attachments"]
