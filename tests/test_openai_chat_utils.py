import pytest

from modelship.openai.utils.chat import normalize_chat_messages
from modelship.openai.utils.openai_errors import InvalidRequestError

PNG = frozenset({"image/png"})


def test_string_content_passthrough():
    messages = [{"role": "user", "content": "hello"}]
    assert normalize_chat_messages(messages) == messages


def test_none_content_passthrough():
    messages = [{"role": "assistant", "content": None}]
    assert normalize_chat_messages(messages) == messages


def test_text_only_list_collapses_to_string():
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "hello"},
                {"type": "text", "text": "world"},
            ],
        }
    ]
    expected = [{"role": "user", "content": "hello\nworld"}]
    assert normalize_chat_messages(messages) == expected
    assert normalize_chat_messages(messages, image_types=PNG) == expected


@pytest.mark.parametrize(
    ("url", "image_types", "shown"),
    [
        ("data:image/png;base64,AA", PNG, True),
        ("data:IMAGE/PNG;base64,AA", PNG, True),
        ("data:image/webp;base64,AA", PNG, False),
        ("data:image/png;base64,AA", frozenset(), False),
        ("https://example.com/x", PNG, True),
        ("https://example.com/x", frozenset(), False),
    ],
)
def test_a_tools_image_is_shown_only_in_a_format_the_model_reads(url, image_types, shown):
    image = {"type": "image_url", "image_url": {"url": url}}
    messages = [{"role": "tool", "tool_call_id": "c", "content": [image]}]
    (message,) = normalize_chat_messages(messages, image_types=image_types)
    if shown:
        assert message["content"] == [image]
    else:
        assert "file_not_supported" in message["content"]


def test_text_aliases_collapse_to_text():
    messages = [
        {
            "role": "assistant",
            "content": [
                {"type": "input_text", "text": "a"},
                {"type": "output_text", "text": "b"},
                {"type": "refusal", "refusal": "no"},
                {"type": "thinking", "thinking": "hmm"},
            ],
        }
    ]
    assert normalize_chat_messages(messages) == [{"role": "assistant", "content": "a\nb\nno\nhmm"}]


def test_plain_string_part_treated_as_text():
    messages = [{"role": "user", "content": ["hello", {"type": "text", "text": "world"}]}]
    assert normalize_chat_messages(messages) == [{"role": "user", "content": "hello\nworld"}]


def test_image_rejected_when_not_supported():
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": "https://example.com/x.png"}},
            ],
        }
    ]
    with pytest.raises(InvalidRequestError, match="image"):
        normalize_chat_messages(messages, image_types=frozenset())


def test_image_url_object_passes_through_when_supported():
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "https://example.com/x.png"}},
                {"type": "text", "text": "describe"},
            ],
        }
    ]
    result = normalize_chat_messages(messages, image_types=PNG)
    assert result[0]["content"][0] == messages[0]["content"][0]
    assert result[0]["content"][1] == {"type": "text", "text": "describe"}


def test_image_url_data_uri():
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
                {"type": "text", "text": "what is this"},
            ],
        }
    ]
    result = normalize_chat_messages(messages, image_types=PNG)
    assert result[0]["content"][0]["image_url"]["url"] == "data:image/png;base64,AAA"


def test_image_url_as_bare_string_is_nested():
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": "https://example.com/x.png"},
                {"type": "text", "text": "what is this"},
            ],
        }
    ]
    result = normalize_chat_messages(messages, image_types=PNG)
    assert result[0]["content"][0] == {"type": "image_url", "image_url": {"url": "https://example.com/x.png"}}


def test_input_image_normalized_to_image_url():
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "input_image", "image_url": "data:image/png;base64,AAA", "detail": "low"},
                {"type": "input_text", "text": "what is this"},
            ],
        }
    ]
    result = normalize_chat_messages(messages, image_types=PNG)
    assert result[0]["content"][0] == {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64,AAA", "detail": "low"},
    }


def test_input_image_missing_url_rejected():
    messages = [{"role": "user", "content": [{"type": "input_image", "image_url": {}}]}]
    with pytest.raises(InvalidRequestError, match="url"):
        normalize_chat_messages(messages, image_types=PNG)


def test_image_url_detail_preserved():
    part = {"type": "image_url", "image_url": {"url": "https://example.com/x.png", "detail": "high"}}
    result = normalize_chat_messages([{"role": "user", "content": [part]}], image_types=PNG)
    assert result[0]["content"][0] == part


def test_image_url_missing_url_field_rejected():
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]
    with pytest.raises(InvalidRequestError, match="url"):
        normalize_chat_messages(messages, image_types=PNG)


def test_image_url_empty_string_rejected():
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": ""}}]}]
    with pytest.raises(InvalidRequestError, match="url"):
        normalize_chat_messages(messages, image_types=PNG)


def test_image_url_wrong_type_rejected():
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": 42}]}]
    with pytest.raises(InvalidRequestError):
        normalize_chat_messages(messages, image_types=PNG)


def test_input_audio_rejected_when_not_supported():
    messages = [
        {
            "role": "user",
            "content": [{"type": "input_audio", "input_audio": {"data": "AAA", "format": "wav"}}],
        }
    ]
    with pytest.raises(InvalidRequestError, match="audio"):
        normalize_chat_messages(messages, supports_audio=False)


def test_input_audio_passes_through_when_supported():
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "input_audio", "input_audio": {"data": "AAA", "format": "wav"}},
                {"type": "text", "text": "transcribe"},
            ],
        }
    ]
    result = normalize_chat_messages(messages, supports_audio=True)
    assert result[0]["content"][0] == messages[0]["content"][0]


def test_input_audio_malformed_rejected():
    messages = [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "AAA"}}]}]
    with pytest.raises(InvalidRequestError, match="format"):
        normalize_chat_messages(messages, supports_audio=True)


def test_unknown_type_rejected():
    messages = [{"role": "user", "content": [{"type": "video_url", "video_url": "..."}]}]
    with pytest.raises(InvalidRequestError, match="video_url"):
        normalize_chat_messages(messages)


def test_missing_type_rejected():
    messages = [{"role": "user", "content": [{"text": "hi"}]}]
    with pytest.raises(InvalidRequestError, match="type"):
        normalize_chat_messages(messages)


def test_part_must_be_dict_or_string():
    messages = [{"role": "user", "content": [123]}]
    with pytest.raises(InvalidRequestError):
        normalize_chat_messages(messages)


def test_empty_text_part_skipped():
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "hello"},
                {"type": "text"},
            ],
        }
    ]
    assert normalize_chat_messages(messages) == [{"role": "user", "content": "hello"}]


def test_empty_image_part_skipped_when_supported():
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "hi"},
                {"type": "image_url"},
            ],
        }
    ]
    assert normalize_chat_messages(messages, image_types=PNG) == [{"role": "user", "content": "hi"}]


def test_preserves_other_message_fields():
    messages = [
        {
            "role": "tool",
            "tool_call_id": "abc",
            "content": [{"type": "text", "text": "result"}],
        }
    ]
    assert normalize_chat_messages(messages) == [{"role": "tool", "tool_call_id": "abc", "content": "result"}]


def test_multiple_messages():
    messages = [
        {"role": "system", "content": "you are a bot"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "a"},
                {"type": "text", "text": "b"},
            ],
        },
    ]
    assert normalize_chat_messages(messages) == [
        {"role": "system", "content": "you are a bot"},
        {"role": "user", "content": "a\nb"},
    ]


@pytest.mark.parametrize(
    ("part", "param", "code"),
    [
        (123, "", "invalid_type"),
        ({"text": "hi"}, ".type", "missing_required_parameter"),
        ({"type": "video_url"}, ".type", "invalid_value"),
        ({"type": "text", "text": 5}, ".text", "invalid_type"),
        ({"type": "refusal", "refusal": 5}, ".refusal", "invalid_type"),
        ({"type": "image_url", "image_url": 42}, ".image_url", "invalid_type"),
        ({"type": "image_url", "image_url": {}}, ".image_url.url", "missing_required_parameter"),
        ({"type": "image_url", "image_url": {"url": 5}}, ".image_url.url", "invalid_type"),
        ({"type": "audio_url", "audio_url": {}}, ".audio_url.url", "missing_required_parameter"),
        ({"type": "input_audio", "input_audio": "x"}, ".input_audio", "invalid_type"),
        (
            {"type": "input_audio", "input_audio": {"data": "A"}},
            ".input_audio.format",
            "missing_required_parameter",
        ),
    ],
)
def test_a_malformed_part_is_named_by_its_place(part, param, code):
    messages = [{"role": "user", "content": "hi"}, {"role": "user", "content": ["look", part]}]
    with pytest.raises(InvalidRequestError) as refused:
        normalize_chat_messages(messages, image_types=PNG, supports_audio=True)
    assert (refused.value.param, refused.value.code) == (f"messages[1].content[1]{param}", code)


@pytest.mark.parametrize(("kind", "part"), [("image", {"type": "image_url"}), ("audio", {"type": "input_audio"})])
def test_a_part_the_model_cannot_take_is_named(kind, part):
    with pytest.raises(InvalidRequestError) as refused:
        normalize_chat_messages([{"role": "user", "content": [part]}])
    assert (refused.value.message, refused.value.param) == (
        f"This model does not support {kind} input.",
        "messages[0].content[0]",
    )
