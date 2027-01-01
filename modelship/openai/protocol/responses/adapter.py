"""Translation between the Responses API and chat completions: request-side shaping
(``responses_request_to_chat``) plus the response-envelope helpers every loader's
native ``create_response`` and the streaming translator share.

Never import from the top-level ``modelship.openai.protocol`` package here — it
imports this module, so that would be a cycle.
"""

from __future__ import annotations

from typing import Any, Literal, get_args

from cryptography.fernet import InvalidToken
from pydantic import ValidationError

from modelship.logging import get_logger
from modelship.openai import compaction_crypto
from modelship.openai.protocol.chat import ChatCompletionRequest, ReasoningEffort, StreamOptions
from modelship.openai.protocol.responses.call_notices import call_rejected, file_not_supported
from modelship.openai.protocol.responses.schemas import (
    McpApprovalRequestItem,
    McpCallItem,
    McpListToolsItem,
    ResponseFunctionToolCall,
    ResponseInputTokensDetails,
    ResponseObject,
    ResponseOutputItem,
    ResponseOutputMessage,
    ResponseOutputTokensDetails,
    ResponseReasoningItem,
    ResponsesRequest,
    ResponseUsage,
)
from modelship.openai.protocol.usage import UsageInfo
from modelship.openai.utils.openai_errors import (
    InvalidRequestError,
    required,
)
from modelship.openai.utils.validation_errors import to_invalid_request

logger = get_logger("openai.protocol.responses.adapter")


# ---------------------------------------------------------------------------
# Request: Responses → chat
# ---------------------------------------------------------------------------


_REASONING_CONTEXTS = ("auto", "current_turn", "all_turns")
_REASONING_EFFORTS = get_args(ReasoningEffort)


def responses_request_to_chat(request: ResponsesRequest) -> ChatCompletionRequest:
    """Translate a ``ResponsesRequest`` into a ``ChatCompletionRequest``.

    ``previous_response_id`` is already resolved into ``input`` by the gateway before
    the Ray hop, which also checked the items the client sent; it survives here only to
    be echoed back. Raises :class:`InvalidRequestError` for a field it can't translate.
    ``background`` is handled entirely at the gateway; here it's just an echoed flag.
    """
    reasoning = request.reasoning or {}
    context, effort = reasoning.get("context"), reasoning.get("effort")
    for key, value, supported in (("context", context, _REASONING_CONTEXTS), ("effort", effort, _REASONING_EFFORTS)):
        if value is not None and value not in supported:
            raise InvalidRequestError.unsupported_value(f"reasoning.{key}", value, supported)
    messages = messages_from_input(request.input, request.instructions)
    if context == "current_turn":
        last_user = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=0)
        for message in messages[:last_user]:
            message.pop("reasoning", None)

    kwargs: dict[str, Any] = {
        "model": request.model,
        "messages": messages,
        "stream": bool(request.stream),
    }
    if request.stream:
        # Needed for the streaming translator to get a usage-bearing final chunk; only
        # legal when stream=True, so this must stay conditional.
        kwargs["stream_options"] = StreamOptions(include_usage=True)
    if request.max_output_tokens is not None:
        kwargs["max_completion_tokens"] = request.max_output_tokens
    if request.temperature is not None:
        kwargs["temperature"] = request.temperature
    if request.top_p is not None:
        kwargs["top_p"] = request.top_p
    if request.parallel_tool_calls is not None:
        kwargs["parallel_tool_calls"] = request.parallel_tool_calls
    if request.user is not None:
        kwargs["user"] = request.user

    tools = _tools_to_chat(request.tools)
    if tools is not None and request.tool_choice != "none":
        kwargs["tools"] = tools
    tool_choice = _tool_choice_to_chat(request.tool_choice)
    if tool_choice is not None:
        kwargs["tool_choice"] = tool_choice

    response_format = _response_format_from_text(request.text)
    if response_format is not None:
        kwargs["response_format"] = response_format

    if effort is not None:
        kwargs["reasoning_effort"] = effort

    try:
        return ChatCompletionRequest(**kwargs)
    except ValidationError as exc:
        raise to_invalid_request(exc.errors(), kwargs) from exc


def messages_from_input(input_: str | list[dict[str, Any]], instructions: str | None) -> list[dict[str, Any]]:
    """Build chat messages from Responses ``input``, merging every system-level item
    (``instructions`` plus any ``system``- or ``developer``-role item found anywhere in
    ``input``, at any nesting depth) into a single leading system message. Some chat
    templates (e.g. Qwen3.5) hard-reject a second system-level message or one not in
    slot 0; clients like Codex CLI send ``instructions``, a separate ``system``-role
    item, *and* a ``developer``-role item (OpenAI's system-equivalent role for newer
    models), so a naive per-item translation trips that template restriction."""
    system_parts: list[str] = [instructions] if instructions else []
    messages = _messages_from_items(input_, system_parts)
    if system_parts:
        messages.insert(0, {"role": "system", "content": "\n\n".join(system_parts)})
    return messages


def _messages_from_items(input_: str | list[dict[str, Any]], system_parts: list[str]) -> list[dict[str, Any]]:
    if isinstance(input_, str):
        return [{"role": "user", "content": input_}]

    messages: list[dict[str, Any]] = []
    # call_ids seen from a function_call earlier in this list; an unmatched
    # function_call_output is orphaned. Reset per call, not shared across recursion.
    seen_call_ids: set[str] = set()
    approval_requests: dict[str, dict[str, Any]] = {}
    carried: dict[str, str] = {}
    for item in input_:
        itype = item.get("type")
        reasoning, carried = carried, {}
        if itype == "function_call":
            call_id = item.get("call_id") or item["id"]
            seen_call_ids.add(call_id)
            messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": item["name"],
                                "arguments": item.get("arguments", ""),
                            },
                        }
                    ],
                    **reasoning,
                }
            )
        elif itype == "mcp_call":
            # Mirrors the function_call branch: an assistant tool_calls message plus its
            # tool-result message, synthesized as a pair since mcp_call has no call_id.
            call_id, error = item["id"], item.get("error")
            messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": mcp_function_name(item.get("server_label") or "", item["name"]),
                                "arguments": item.get("arguments", ""),
                            },
                        }
                    ],
                    **reasoning,
                }
            )
            if error is not None:
                content = _text_of(error)
            else:
                content = _tool_result_to_chat(
                    output_for_model(item.get("output") or "", item.get("attachments") or [])
                )
            messages.append({"role": "tool", "tool_call_id": call_id, "content": content})
        elif itype == "mcp_approval_request":
            # Prompt material only once answered: an approved call shows up as its own
            # mcp_call item, a denied one through the response below.
            if isinstance(item.get("id"), str):
                approval_requests[item["id"]] = item
        elif itype == "mcp_approval_response":
            # A denied call leaves no mcp_call item, so this is the model's only record
            # of its call: the call plus a rejected result.
            request = approval_requests.get(item.get("approval_request_id") or "")
            if request is None or item.get("approve") is not False:
                continue
            messages.extend(_denied_call_messages(request, item.get("reason"), reasoning))
        elif itype == "mcp_list_tools":
            # Discovery bookkeeping, not prompt material.
            continue
        elif itype == "function_call_output":
            # An orphaned tool result is a 400, not passed through. Checked here, since the call may be in the
            # stored conversation.
            call_id = item["call_id"]
            if call_id not in seen_call_ids:
                message = f"No tool call found for function call output with call_id {call_id}."
                raise InvalidRequestError(message, param="input", code="validation_error")
            content = _tool_result_to_chat(item.get("output"))
            messages.append({"role": "tool", "tool_call_id": call_id, "content": content})
        elif itype == "reasoning":
            text = _text_of(item.get("content")) or _text_of(item.get("summary"))
            if text:
                carried = {"reasoning": text}
        elif itype == "compaction":
            # Round-trip half of /v1/responses/compact: decrypt the opaque blob back
            # into the items it was built from. Nesting is rejected below rather than
            # trusted, since the crypto layer can't tell a forged blob from a real one.
            try:
                decoded_items = compaction_crypto.decrypt_items(item["encrypted_content"])
            except InvalidToken:
                message = "A compaction item could not be decoded."
                raise InvalidRequestError(message, param="input", code="invalid_encrypted_content") from None
            if any(isinstance(d, dict) and d.get("type") == "compaction" for d in decoded_items):
                message = "A compaction item cannot hold another one."
                raise InvalidRequestError(message, param="input", code="invalid_encrypted_content")
            messages.extend(_messages_from_items(decoded_items, system_parts))
        else:
            role = item.get("role", "user")
            if role in ("system", "developer"):
                text = _text_of(item.get("content"))
                if text:
                    system_parts.append(text)
                continue
            if role != "assistant":
                reasoning = {}
            messages.append({"role": role, "content": _content_to_chat(item.get("content")), **reasoning})

    return messages


def mcp_function_name(server_label: str, tool_name: str) -> str:
    """The name an MCP server's tool carries as a function the model calls: the label scopes it, so two servers may
    each offer a tool of one name."""
    return f"mcp_{server_label}__{tool_name}" if server_label else tool_name


def _denied_call_messages(request: dict[str, Any], reason: Any, reasoning: dict[str, str]) -> list[dict[str, Any]]:
    """An MCP call the client denied, as the model sees it: its tool call and a
    result saying it was rejected, with the client's reason when given."""
    call_id = request["id"]
    return [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": mcp_function_name(request.get("server_label") or "", request.get("name", "")),
                        "arguments": request.get("arguments", ""),
                    },
                }
            ],
            **reasoning,
        },
        {
            "role": "tool",
            "tool_call_id": call_id,
            "content": call_rejected(reason if isinstance(reason, str) else None),
        },
    ]


def _text_of(content: Any) -> str | None:
    """Reduce a Responses content value to plain text."""
    if content is None or isinstance(content, str):
        return content
    parts = [p["text"] for p in content if isinstance(p, dict) and isinstance(p.get("text"), str)]
    return "".join(parts) if parts else None


# the content part types a message in ``input`` takes
TEXT_PART_TYPES = ("input_text", "output_text", "text")
IMAGE_PART_TYPES = ("input_image", "image_url")


def _content_to_chat(content: str | list[dict[str, Any]] | None) -> str | list[dict[str, Any]] | None:
    """Translate a Responses message ``content`` value into chat message content.

    Unlike ``_text_of``, this preserves images: ``input_image`` becomes chat's
    ``image_url`` shape.
    """
    if content is None or isinstance(content, str):
        return content

    parts: list[dict[str, Any]] = []
    for p in content:
        if p["type"] in TEXT_PART_TYPES:
            parts.append({"type": "text", "text": p.get("text")})
        else:
            # Both part types carry the URL/data-URI under `image_url` (string or {"url": ...}).
            url = p.get("image_url")
            parts.append({"type": "image_url", "image_url": {"url": url} if isinstance(url, str) else url})

    if all(part["type"] == "text" for part in parts):
        return "".join(part["text"] or "" for part in parts)
    return parts


def output_for_model(output: str, attachments: list[dict[str, Any]]) -> str | list[dict[str, Any]]:
    """What the model is given for an MCP call: the *output* the client gets, then the *attachments* it doesn't
    (``mcp/attachments.py``)."""
    if not attachments:
        return output
    return [{"type": "input_text", "text": output}, *attachments] if output else attachments


def _tool_result_to_chat(output: str | list[dict[str, Any]] | None) -> str | list[dict[str, Any]] | None:
    """A tool result's text and images as chat content, with a notice for a file. Anything else is left out, since a
    client may send back whatever its function returned."""
    if output is None or isinstance(output, str):
        return output
    parts: list[dict[str, Any]] = []
    for part in output:
        if not isinstance(part, dict):
            continue
        if isinstance(part.get("text"), str):
            parts.append({"type": "input_text", "text": part["text"]})
        elif part.get("type") in IMAGE_PART_TYPES:
            parts.append(part)
        elif part.get("type") == "input_file":
            parts.append({"type": "input_text", "text": file_not_supported("input_file")})
    return _content_to_chat(parts) if parts else None


def _tools_to_chat(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    out: list[dict[str, Any]] = []
    for tool in tools:
        ttype = tool.get("type")
        if ttype == "mcp":
            # The gateway expands mcp tools into plain function tools before the Ray hop;
            # reaching here means a loader was called directly, bypassing that expansion.
            raise ValueError("mcp tools are handled at the gateway and must not reach the loader directly.")
        if ttype != "function":
            # Hosted tool types (e.g. OpenAI's own web_search, or Codex CLI's
            # 'namespace') have no client-defined equivalent a self-hosted backend can
            # fulfill. Drop them rather than failing the whole request over a
            # capability the client didn't ask the model to actually use — llama.cpp's
            # server took the same approach for the same Codex CLI incompatibility
            # (ggml-org/llama.cpp#23041).
            logger.warning("dropping unsupported Responses tool type %r", ttype)
            continue
        # Responses flattens the function fields onto the tool; chat nests them.
        fn = {k: tool[k] for k in ("name", "description", "parameters", "strict") if k in tool}
        out.append({"type": "function", "function": fn})
    return out or None


def _tool_choice_to_chat(tool_choice: str | dict[str, Any] | None) -> str | dict[str, Any] | None:
    if tool_choice is None or isinstance(tool_choice, str):
        return tool_choice
    if tool_choice.get("type") == "function":
        return {"type": "function", "function": {"name": tool_choice.get("name")}}
    raise InvalidRequestError.unsupported_value(
        "tool_choice.type", required(tool_choice, "type", "tool_choice"), ("function",)
    )


def _response_format_from_text(text: dict[str, Any] | None) -> dict[str, Any] | None:
    """Translate Responses ``text.format`` into chat ``response_format``."""
    if not text:
        return None
    fmt = text.get("format")
    if not fmt:
        return None
    if not isinstance(fmt, dict):
        raise InvalidRequestError.wrong_type("text.format", "an object", fmt)
    ftype = required(fmt, "type", "text.format")
    if ftype == "json_schema":
        # Responses flattens name/schema/strict; chat nests them under json_schema.
        nested = {k: fmt[k] for k in ("name", "schema", "strict", "description") if k in fmt}
        return {"type": "json_schema", "json_schema": nested}
    if ftype in ("json_object", "text"):
        return {"type": ftype}
    raise InvalidRequestError.unsupported_value("text.format.type", ftype, ("text", "json_object", "json_schema"))


# ---------------------------------------------------------------------------
# Response envelope: shared by every loader's native create_response and by
# the streaming translator.
# ---------------------------------------------------------------------------


def build_response_object(
    request: ResponsesRequest,
    *,
    status: str,
    output: list[Any],
    usage: ResponseUsage | None,
    incomplete: dict[str, Any] | None,
    model: str | None = None,
    response_id: str | None = None,
    created_at: int | None = None,
    completed_at: int | None = None,
    error: Any | None = None,
    background: bool = False,
) -> ResponseObject:
    """Build a ``ResponseObject``, echoing the request settings OpenAI returns. Shared
    by the non-streaming adapter and the streaming translator for an identical envelope
    shape. ``response_id``/``created_at`` let streaming keep one stable id across events."""
    kwargs: dict[str, Any] = {
        "model": model or request.model or "",
        "status": status,
        "output": output,
        "usage": usage,
        "incomplete_details": incomplete,
        "background": background,
        "instructions": request.instructions,
        "max_output_tokens": request.max_output_tokens,
        # Effective values, not a bare echo: OpenAI's own defaults when unset.
        "temperature": request.temperature if request.temperature is not None else 1.0,
        "top_p": request.top_p if request.top_p is not None else 1.0,
        "tools": _echo_tools(request.tools),
        "tool_choice": request.tool_choice if request.tool_choice is not None else "auto",
        "parallel_tool_calls": request.parallel_tool_calls if request.parallel_tool_calls is not None else True,
        "text": request.text if request.text else {"format": {"type": "text"}},
        "reasoning": request.reasoning,
        "truncation": request.truncation,
        "metadata": request.metadata or {},
        "prompt_cache_key": request.prompt_cache_key,
        # OpenAI stores by default; only an explicit `store: false` opts out.
        "store": request.store is not False,
        "previous_response_id": request.previous_response_id,
    }
    if response_id is not None:
        kwargs["id"] = response_id
    if created_at is not None:
        kwargs["created_at"] = created_at
    if completed_at is not None:
        kwargs["completed_at"] = completed_at
    if error is not None:
        kwargs["error"] = error
    return ResponseObject(**kwargs)


def _echo_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Backfill echoed ``tools[]`` so every ``FunctionTool`` carries all five spec keys
    (the request may omit optional ones, but the echo requires them present, nullable).
    ``mcp`` tools keep each header's key and redact its value and ``authorization``, as OpenAI does, since
    this echo is both returned to the client and written into the state-store record."""
    if not tools:
        return []
    out: list[dict[str, Any]] = []
    for tool in tools:
        ttype = tool.get("type")
        if ttype == "mcp":
            out.append(_redacted_mcp_tool(tool))
            continue
        if ttype != "function":
            out.append(tool)
            continue
        out.append(
            {
                "type": "function",
                "name": tool.get("name"),
                "description": tool.get("description"),
                "parameters": tool.get("parameters"),
                "strict": tool.get("strict"),
            }
        )
    return out


_REDACTED = "<redacted>"


def _redacted_mcp_tool(tool: dict[str, Any]) -> dict[str, Any]:
    """The ``mcp`` tool *tool* as OpenAI echoes it: the keys of its ``headers`` stay, every value of them and its
    ``authorization`` become ``<redacted>``."""
    headers = tool.get("headers")
    return {
        **tool,
        "headers": {key: _REDACTED for key in headers} if isinstance(headers, dict) else None,
        **({"authorization": _REDACTED} if tool.get("authorization") is not None else {}),
    }


def _usage_from_chat(usage: UsageInfo) -> ResponseUsage:
    """Remap chat usage to Responses usage; a direct field copy since both use the same
    ``cached_tokens``/``reasoning_tokens`` sub-field names. Loaders reporting no details
    leave them at the zero default."""
    prompt_details = usage.prompt_tokens_details
    completion_details = usage.completion_tokens_details
    return ResponseUsage(
        input_tokens=usage.prompt_tokens,
        output_tokens=usage.completion_tokens or 0,
        total_tokens=usage.total_tokens,
        input_tokens_details=ResponseInputTokensDetails(
            cached_tokens=(prompt_details.cached_tokens or 0) if prompt_details else 0
        ),
        output_tokens_details=ResponseOutputTokensDetails(
            reasoning_tokens=(completion_details.reasoning_tokens or 0) if completion_details else 0
        ),
    )


_OUTPUT_ITEM_CLASSES: dict[str, type[ResponseOutputItem]] = {
    "reasoning": ResponseReasoningItem,
    "message": ResponseOutputMessage,
    "function_call": ResponseFunctionToolCall,
    "mcp_list_tools": McpListToolsItem,
    "mcp_call": McpCallItem,
    "mcp_approval_request": McpApprovalRequestItem,
}


def parse_output_item(d: dict[str, Any]) -> ResponseOutputItem:
    """Rebuild a typed output item from a dict, dispatching explicitly on ``type``.
    ``ResponseOutputItem`` is a plain (non-discriminated) union, so letting pydantic
    smart-match a dict against it risks mis-coercion between the similarly-shaped
    item classes."""
    cls = _OUTPUT_ITEM_CLASSES.get(d.get("type", ""))
    if cls is None:
        raise ValueError(f"unsupported output item type {d.get('type')!r}.")
    return cls.model_validate(d)


def _status_for(
    finish_reason: str | None,
) -> tuple[Literal["completed", "incomplete"], dict[str, Any] | None]:
    # chat finish_reason -> Responses status + incomplete_details.reason.
    if finish_reason == "length":
        return "incomplete", {"reason": "max_output_tokens"}
    if finish_reason == "content_filter":
        return "incomplete", {"reason": "content_filter"}
    return "completed", None
