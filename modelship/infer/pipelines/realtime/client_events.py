"""Parsing the client's frames into Realtime client events, and the OpenAI error each one that doesn't parse gets."""

import json

from pydantic import ValidationError

from modelship.openai.protocol.realtime import CLIENT_EVENTS, ClientEvent, RealtimeError
from modelship.openai.utils.openai_errors import missing_parameter, unsupported_value
from modelship.openai.utils.validation_errors import to_invalid_request

# the union members pydantic names in a validation error's location; they aren't part of the client's param path
_UNION_MEMBERS = frozenset(
    {
        "user",
        "system",
        "assistant",
        "message",
        "function",
        "mcp",
        "function_call",
        "function_call_output",
        "mcp_approval_response",
        "item_reference",
        "input_text",
        "input_audio",
        "output_text",
        "output_audio",
        "audio/pcm",
        "audio/pcmu",
        "audio/pcma",
        "str",
        "object",
        "VoiceId",
        "server_vad",
        "semantic_vad",
    }
)


def parse_event(text: str, accepted: list[str]) -> ClientEvent | RealtimeError:
    """The client event in the text frame *text*, or the error the client gets for it. *accepted* are the event types
    the session takes: a type outside them is the error, whatever else is wrong with the event."""
    try:
        event: ClientEvent = CLIENT_EVENTS.validate_json(text)
    except ValidationError as e:
        kind = _raw_field(text, "type")
        error = unsupported_type(kind, accepted) if kind is not None and kind not in accepted else _invalid(e, accepted)
        error.event_id = _raw_field(text, "event_id")
        return error
    if event.type not in accepted:
        error = unsupported_type(event.type, accepted)
        error.event_id = event.event_id
        return error
    return event


def unsupported_type(given: str, accepted: list[str]) -> RealtimeError:
    """The error for an event of type *given*, which the session doesn't take."""
    return RealtimeError.refusal(unsupported_value("type", given, accepted))


def _invalid(error: ValidationError, accepted: list[str]) -> RealtimeError:
    """The error for a client event that isn't valid."""
    errors = error.errors()
    first = errors[0]
    if not first["loc"]:
        if first["type"] == "json_invalid":
            return RealtimeError(message="The event is not valid JSON.")
        if first["type"] == "union_tag_invalid":
            return unsupported_type(str(first.get("ctx", {}).get("tag")), accepted)
        if first["type"] == "union_tag_not_found":
            return RealtimeError.refusal(missing_parameter("type"))
        return RealtimeError(message='An event is a JSON object with a "type".')
    # a location starts with the event's type
    return RealtimeError.refusal(to_invalid_request(errors, union_members=_UNION_MEMBERS, loc_start=1))


def _raw_field(text: str, name: str) -> str | None:
    """Field *name* of an event that didn't validate, if it is a string."""
    try:
        raw = json.loads(text)
    except ValueError:
        return None
    found = raw.get(name) if isinstance(raw, dict) else None
    return found if isinstance(found, str) else None
