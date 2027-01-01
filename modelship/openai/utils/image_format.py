"""Which files count as images in a tool's result: OpenAI's list for image input, read from the file itself, since a
tool can label a file wrongly. ``mcp/attachments.py`` asks for an MCP tool's files, ``normalize_chat_messages``
(``chat.py``) for the images a client sends as its own tool's result.
"""

import base64
import binascii
import re

# https://developers.openai.com/api/docs/guides/images-vision: PNG, JPEG, WebP and GIF.
_SIGNATURES = {
    "image/png": re.compile(rb"\x89PNG\r\n\x1a\n"),
    "image/jpeg": re.compile(rb"\xff\xd8\xff"),
    "image/gif": re.compile(rb"GIF8[79]a"),
    "image/webp": re.compile(rb"RIFF.{4}WEBP", re.DOTALL),
}

# The base64 of the first 12 bytes, the longest signature.
_HEAD_CHARS = 16


def image_type(data: str) -> str | None:
    """The MIME type of the image whose base64 is *data*; None when it is no image in OpenAI's list."""
    try:
        head = base64.b64decode(data[:_HEAD_CHARS])
    except binascii.Error:
        return None
    return next((mime_type for mime_type, signature in _SIGNATURES.items() if signature.match(head)), None)


__all__ = ["image_type"]
