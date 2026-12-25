"""`client_input_items` (`modelship/openai/responses/input_items.py`): the gateway's checks of the input items a client
sends, each refused by its place in what the client sent."""

import pytest

from modelship.openai.responses.errors import ResponsesApiError
from modelship.openai.responses.input_items import client_input_items

_CALL = {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"}
_OUTPUT = {"type": "function_call_output", "call_id": "c1", "output": "ok"}
_MCP_CALL = {"type": "mcp_call", "id": "mcp_1", "name": "roll", "arguments": "{}", "server_label": "dice"}


def _user(*parts):
    return {"role": "user", "content": list(parts)}


def _without(item: dict, key: str) -> dict:
    return {k: v for k, v in item.items() if k != key}


def test_a_string_is_one_user_message():
    assert client_input_items("hi") == [{"type": "message", "role": "user", "content": "hi"}]


@pytest.mark.parametrize(
    "item",
    [
        {"role": "user", "content": "hi"},
        {"type": "message", "role": "assistant", "content": None},
        # a role makes it a message, whatever its type says
        {"type": "EasyInputMessage", "role": "user", "content": "hi"},
        _user({"type": "input_text", "text": "a"}, {"type": "input_image", "image_url": "https://x/y.png"}),
        _user({"type": "image_url", "image_url": {"url": "https://x/y.png"}}),
        _user({"type": "input_text"}, {"type": "input_image"}),
        _CALL,
        {**_without(_CALL, "call_id"), "id": "fc_1"},
        _OUTPUT,
        _without(_OUTPUT, "output"),
        {**_MCP_CALL, "output": "9"},
        {**_MCP_CALL, "error": "boom"},
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "x"}]},
        {"type": "compaction", "encrypted_content": "blob"},
        {"type": "mcp_list_tools", "server_label": "dice", "tools": []},
        {"type": "mcp_approval_request"},
        {"type": "mcp_approval_response"},
    ],
)
def test_an_item_the_adapter_can_read_passes_unchanged(item):
    assert client_input_items([item]) == [item]


@pytest.mark.parametrize(
    ("item", "param", "code"),
    [
        ({"text": "hi"}, "type", "missing_required_parameter"),
        ({"type": "image_generation_call"}, "type", "invalid_value"),
        ({"type": []}, "type", "missing_required_parameter"),
        ({"type": ["message"]}, "type", "invalid_value"),
        ({"role": "user", "content": 5}, "content", "invalid_type"),
        ({"role": "system", "content": {"type": "input_text"}}, "content", "invalid_type"),
        (_user("oops"), "content[0]", "invalid_type"),
        (_user({"text": "hi"}), "content[0].type", "missing_required_parameter"),
        (_user({"type": "input_text", "text": "hi"}, {"type": "input_audio"}), "content[1].type", "invalid_value"),
        (_user({"type": "input_text", "text": 5}), "content[0].text", "invalid_type"),
        (_user({"type": "input_image", "image_url": 5}), "content[0].image_url", "invalid_type"),
        (_user({"type": "input_image", "image_url": ""}), "content[0].image_url", "missing_required_parameter"),
        (_user({"type": "image_url", "image_url": {}}), "content[0].image_url.url", "missing_required_parameter"),
        (_without(_CALL, "name"), "name", "missing_required_parameter"),
        (_without(_CALL, "call_id"), "call_id", "missing_required_parameter"),
        (_without(_OUTPUT, "call_id"), "call_id", "missing_required_parameter"),
        ({**_OUTPUT, "output": {"bad": "shape"}}, "output", "invalid_type"),
        (_without({**_MCP_CALL, "output": "9"}, "id"), "id", "missing_required_parameter"),
        (_without({**_MCP_CALL, "output": "9"}, "name"), "name", "missing_required_parameter"),
        (_MCP_CALL, "output", "missing_required_parameter"),
        ({**_MCP_CALL, "output": {"total": 9}}, "output", "invalid_type"),
        ({**_MCP_CALL, "error": {"code": 1}}, "error", "invalid_type"),
        ({"type": "reasoning", "summary": 5}, "summary", "invalid_type"),
        ({"type": "compaction"}, "encrypted_content", "missing_required_parameter"),
        ({"type": "compaction", "encrypted_content": 5}, "encrypted_content", "invalid_type"),
    ],
)
def test_a_malformed_item_is_named_by_its_place(item, param, code):
    with pytest.raises(ResponsesApiError) as refused:
        client_input_items([{"role": "user", "content": "hi"}, item])
    error = refused.value.err.error
    assert (refused.value.status_code, error.param, error.code) == (400, f"input[1].{param}", code)
