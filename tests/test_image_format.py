"""Which files count as images: OpenAI's list, by content."""

import base64

import pytest

from modelship.openai.utils.chat import normalize_chat_messages
from modelship.openai.utils.image_format import image_type


@pytest.mark.parametrize(
    ("head", "found"),
    [
        (b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR", "image/png"),
        (b"\xff\xd8\xff\xe0\0\x10JFIF", "image/jpeg"),
        (b"GIF89a\0\1\0\1", "image/gif"),
        (b"GIF87a\0\1\0\1", "image/gif"),
        (b"RIFF\n\0\0\0WEBPVP8 ", "image/webp"),
        (b"RIFF\n\0\0\0WAVEfmt ", None),
        (b"BM\x46\0\0\0\0\0\0\0\0\0", None),
        (b"%PDF-1.4\n%%EOF", None),
        (b"<svg xmlns=", None),
        (b"", None),
    ],
)
def test_an_image_is_known_by_its_first_bytes(head, found):
    assert image_type(base64.b64encode(head).decode()) == found


@pytest.mark.parametrize("data", ["not base64!", "iVBORw0KGgoé"])
def test_what_is_not_base64_is_no_image(data):
    assert image_type(data) is None


PNG = "data:image/png;base64,iVBORw0KGgo="
LINK = "https://example.com/x"


@pytest.mark.parametrize(
    ("url", "supports_image", "notice"),
    [
        (PNG, True, None),
        (LINK, True, None),
        (PNG, False, "image/png"),
        (LINK, False, "image"),
        ("data:image/png;base64,JVBERi0xLjQ=", True, "image/png"),
    ],
)
def test_a_tools_image_is_shown_to_a_model_that_takes_images(url, supports_image, notice):
    image = {"type": "image_url", "image_url": {"url": url}}
    messages = [{"role": "tool", "tool_call_id": "c", "name": "look", "content": [image]}]

    (message,) = normalize_chat_messages(messages, supports_image=supports_image)

    shown = [image] if notice is None else f'{{"error": "file_not_supported", "type": "{notice}"}}'
    assert message["content"] == shown
