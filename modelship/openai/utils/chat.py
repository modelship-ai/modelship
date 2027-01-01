"""Validation and normalization helpers for OpenAI chat-completion messages.

Responses-specific shaping (parsed chat output -> Responses items) and gateway-side
Responses helpers live in the sibling :mod:`.responses` module instead.
"""

import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from modelship.logging import get_logger
from modelship.openai.protocol import (
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatCompletionStreamResponse,
    ChatMessage,
    ToolCall,
    UsageInfo,
)
from modelship.openai.protocol.responses.call_notices import file_not_supported
from modelship.openai.utils.openai_errors import (
    InvalidRequestError,
    required,
    required_string,
)

logger = get_logger("openai.utils.chat")


# Part types that collapse to plain text (mirrors vllm's chat_utils text aliases).
_TEXT_TYPES = ("text", "input_text", "output_text", "refusal", "thinking")

_IMAGE_TYPES = ("image_url", "input_image")
_AUDIO_TYPES = ("input_audio", "audio_url")


def _tool_name_by_call_id(messages: list[dict]) -> dict[str, str]:
    """Map tool_call_id -> function name from assistant tool_calls.

    Strict chat templates (FunctionGemma, Mistral) require ``role: tool``
    messages to carry ``name``, but the OpenAI API makes it optional and clients
    like Home Assistant omit it. Recover it from the assistant turn that issued
    the matching call.
    """
    mapping: dict[str, str] = {}
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        calls = msg.get("tool_calls")
        if not isinstance(calls, list):
            continue
        for call in calls:
            if not isinstance(call, dict):
                continue
            fn = call.get("function")
            call_id = call.get("id")
            name = fn.get("name") if isinstance(fn, dict) else None
            if isinstance(call_id, str) and isinstance(name, str):
                mapping[call_id] = name
    return mapping


def normalize_chat_messages(
    messages: list[dict],
    *,
    image_types: frozenset[str] = frozenset(),
    supports_audio: bool = False,
) -> list[dict]:
    """Validate and normalize OpenAI chat-completion messages.

    Aimed at backends that consume the OpenAI message shape directly (e.g. llama.cpp),
    where the underlying chat template is strict about input structure.

    Behavior:

    - String / ``None`` content passes through unchanged.
    - List content is validated part-by-part:
        - Plain strings inside the list are accepted as text.
        - Text-like parts (``text`` / ``input_text`` / ``output_text`` /
          ``refusal`` / ``thinking``) are normalized to ``{"type": "text", "text": ...}``.
        - Image parts (``image_url`` / ``input_image``) require a model that takes
          images (*image_types*, the formats it reads, isn't empty); otherwise
          :class:`InvalidRequestError` is raised. In a ``role: tool`` message the model reads
          ``file_not_supported`` in place of an image it can't read, in a format outside
          *image_types* included: no one chose to send it that image. Both are
          normalized to ``{"type": "image_url", "image_url": {"url": ...}}``.
        - Audio parts (``input_audio`` / ``audio_url``) require ``supports_audio``;
          otherwise :class:`InvalidRequestError` is raised.
        - Parts with empty / missing content are dropped with a warning
          (matches vllm's tolerant behavior).
        - Unknown part types raise :class:`InvalidRequestError`.
        - Malformed parts (wrong types for required fields) raise :class:`InvalidRequestError`.
    - List content that ends up text-only is collapsed to a single string
      joined with ``"\\n"`` so loaders whose Jinja templates only accept string
      content keep working.
    - ``role: tool`` messages missing ``name`` get it backfilled from the
      matching assistant ``tool_calls`` entry — strict templates require it.
    """
    tool_names = _tool_name_by_call_id(messages)
    normalized: list[dict] = []
    for idx, msg in enumerate(messages):
        out = dict(msg)
        if out.get("role") == "tool" and not out.get("name"):
            call_id = out.get("tool_call_id")
            name = tool_names.get(call_id) if isinstance(call_id, str) else None
            if name:
                out["name"] = name
        content = msg.get("content")
        if not isinstance(content, list):
            normalized.append(out)
            continue

        validated: list[dict] = []
        all_text = True
        if out.get("role") == "tool":
            content = [_unreadable_image_as_notice(part, image_types) for part in content]
        for part_idx, part in enumerate(content):
            where = f"messages[{idx}].content[{part_idx}]"
            v = _validate_part(part, where, supports_image=bool(image_types), supports_audio=supports_audio)
            if v is None:
                continue
            validated.append(v)
            if v.get("type") != "text":
                all_text = False

        if all_text:
            out["content"] = "\n".join(p["text"] for p in validated)
        else:
            out["content"] = validated
        normalized.append(out)
    return normalized


def _unreadable_image_as_notice(part: Any, image_types: frozenset[str]) -> Any:
    """*part*, or the notice for an image in none of *image_types*. One given by a link, whose format isn't known, is
    left to the engine when the model takes images."""
    if not isinstance(part, dict) or part.get("type") not in _IMAGE_TYPES:
        return part
    image = part.get("image_url")
    url = image.get("url") if isinstance(image, dict) else image
    mime_type = _data_uri_type(url) if isinstance(url, str) else None
    if mime_type in image_types or (mime_type is None and image_types):
        return part
    return {"type": "text", "text": file_not_supported(mime_type or "image")}


def _data_uri_type(url: str) -> str | None:
    """The MIME type of the data URI *url*; None for any other URL."""
    if not url.startswith("data:"):
        return None
    return url[len("data:") :].partition(",")[0].partition(";")[0].strip().lower()


def _validate_part(part: Any, where: str, *, supports_image: bool, supports_audio: bool) -> dict | None:
    """The content part at the param path *where*, normalized; None for an empty one."""
    if isinstance(part, str):
        return {"type": "text", "text": part}
    if not isinstance(part, dict):
        raise InvalidRequestError.wrong_type(where, "a string or an object", part)

    ptype = required(part, "type", where)
    if ptype in _TEXT_TYPES:
        key = "text" if part.get("text") else ptype
        text = part.get("text") or part.get(ptype)
        if text is None:
            logger.warning("%s: skipping empty %r part", where, ptype)
            return None
        if not isinstance(text, str):
            raise InvalidRequestError.wrong_type(f"{where}.{key}", "a string", text)
        return {"type": "text", "text": text}

    if ptype in _IMAGE_TYPES:
        if not supports_image:
            raise InvalidRequestError("This model does not support image input.", param=where)
        url = part_url(part, "image_url", where)
        if url is None:
            logger.warning("%s: skipping empty %r part", where, ptype)
            return None
        # Both types carry the URL under `image_url`: bare string for input_image, {"url": ...} for image_url.
        img = part["image_url"]
        if ptype == "image_url" and isinstance(img, dict):
            return part
        detail = (img if isinstance(img, dict) else part).get("detail")
        image_url: dict[str, Any] = {"url": url}
        if isinstance(detail, str):
            image_url["detail"] = detail
        return {"type": "image_url", "image_url": image_url}

    if ptype in _AUDIO_TYPES:
        if not supports_audio:
            raise InvalidRequestError("This model does not support audio input.", param=where)
        if part.get(ptype) is None:
            logger.warning("%s: skipping empty %r part", where, ptype)
            return None
        if ptype == "audio_url":
            part_url(part, "audio_url", where)
            return part
        audio = part["input_audio"]
        if not isinstance(audio, dict):
            raise InvalidRequestError.wrong_type(f"{where}.input_audio", "an object", audio)
        for key in ("data", "format"):
            required_string(audio, key, f"{where}.input_audio")
        return part

    raise InvalidRequestError.unsupported_value(f"{where}.type", ptype, (*_TEXT_TYPES, *_IMAGE_TYPES, *_AUDIO_TYPES))


def part_url(part: dict[str, Any], key: str, where: str) -> str | None:
    """The URL the content part at *where* holds under *key*, as a string or in an object's ``url``; None when the part
    has none."""
    value = part.get(key)
    if value is None:
        return None
    if isinstance(value, dict):
        return required_string(value, "url", f"{where}.{key}")
    if not isinstance(value, str):
        raise InvalidRequestError.wrong_type(f"{where}.{key}", "a string or an object", value)
    return required_string(part, key, where)


async def truncate_messages_to_fit(
    messages: list[dict],
    budget: int,
    count_tokens: Callable[[list[dict]], Awaitable[int]],
) -> list[dict]:
    """Drop oldest messages until ``count_tokens`` of the kept list fits ``budget``,
    always keeping leading system/developer messages, the final message, and each
    tool result's preceding call. Binary-searches the drop point, assuming
    ``count_tokens`` never rises as messages are dropped."""
    if budget <= 0 or await count_tokens(messages) <= budget:
        return messages
    head = 0
    while head < len(messages) and messages[head].get("role") in ("system", "developer"):
        head += 1
    leading, rest = messages[:head], messages[head:]
    if len(rest) <= 1:
        return messages
    max_drop = len(rest) - 1
    while max_drop > 0 and rest[max_drop].get("role") == "tool":
        max_drop -= 1
    starts = [i for i in range(1, max_drop + 1) if rest[i].get("role") != "tool"]
    lo, hi, drop = 0, len(starts) - 1, None
    while lo <= hi:
        mid = (lo + hi) // 2
        if await count_tokens(leading + rest[starts[mid] :]) <= budget:
            drop, hi = starts[mid], mid - 1
        else:
            lo = mid + 1
    if drop is None:
        return leading + rest[max_drop:]
    return leading + rest[drop:]


@dataclass(frozen=True)
class ParsedChatOutput:
    """Aggregate result of parsing a model's full chat-completion text.

    This is a loader-agnostic 3-field DTO representing the parsed output.
    """

    content: str | None
    reasoning: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)


def build_from_parsed(
    *,
    request_id: str,
    model_name: str,
    choices: list[ParsedChatOutput],
    usage: UsageInfo,
    finish_reasons: list[str | None] | str | None = None,
    created: int | None = None,
    logprobs: list[Any] | None = None,
) -> ChatCompletionResponse:
    """Build a ChatCompletionResponse from parsed choice DTOs.

    Allows multi-choice responses from day one.
    """
    if created is None:
        created = int(time.time())

    response_choices = []
    for idx, parsed in enumerate(choices):
        # Determine finish reason for this choice
        if isinstance(finish_reasons, list) and idx < len(finish_reasons):
            fr = finish_reasons[idx]
        elif isinstance(finish_reasons, str):
            fr = finish_reasons
        else:
            fr = "tool_calls" if parsed.has_tool_calls else "stop"

        choice_logprobs = None
        if logprobs is not None and idx < len(logprobs):
            choice_logprobs = logprobs[idx]

        response_choices.append(
            ChatCompletionResponseChoice(
                index=idx,
                message=ChatMessage(
                    role="assistant",
                    content=parsed.content,
                    reasoning=parsed.reasoning,
                    tool_calls=parsed.tool_calls,
                ),
                logprobs=choice_logprobs,
                finish_reason=fr,
            )
        )

    return ChatCompletionResponse(
        id=request_id,
        model=model_name,
        choices=response_choices,
        usage=usage,
        created=created,
    )


def encode_chat_sse_chunk(chunk: ChatCompletionStreamResponse) -> str:
    """Encode one chat-completion stream chunk as an SSE `data:` line."""
    return f"data: {chunk.model_dump_json()}\n\n"
