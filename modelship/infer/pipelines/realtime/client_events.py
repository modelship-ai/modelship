"""Parsing the client's frames into Realtime client events, and the OpenAI error each one that doesn't parse gets."""

import json
from typing import Any

from pydantic import ValidationError

from modelship.openai.protocol.realtime import CLIENT_EVENTS, ClientEvent, RealtimeError
from modelship.openai.utils.openai_errors import InvalidRequestError
from modelship.openai.utils.validation_errors import to_invalid_request


def parse_event(text: str, accepted: list[str]) -> ClientEvent | RealtimeError:
    """The client event in the text frame *text*, or the error the client gets for it. *accepted* are the event types
    the session takes: a type outside them is the error, whatever else is wrong with the event."""
    try:
        event: ClientEvent = CLIENT_EVENTS.validate_json(text)
    except ValidationError as e:
        sent = _json_object(text)
        kind, event_id = sent.get("type"), sent.get("event_id")
        if isinstance(kind, str) and kind not in accepted:
            error = unsupported_type(kind, accepted)
        else:
            error = _invalid(e, sent, accepted)
        error.event_id = event_id if isinstance(event_id, str) else None
        return error
    if event.type not in accepted:
        error = unsupported_type(event.type, accepted)
        error.event_id = event.event_id
        return error
    return event


def unsupported_type(given: str, accepted: list[str]) -> RealtimeError:
    """The error for an event of type *given*, which the session doesn't take."""
    return RealtimeError.refusal(InvalidRequestError.unsupported_value("type", given, accepted))


def _invalid(error: ValidationError, sent: dict[str, Any], accepted: list[str]) -> RealtimeError:
    """The error for the client event *sent*, which isn't valid."""
    errors = error.errors()
    first = errors[0]
    if not first["loc"]:
        if first["type"] == "json_invalid":
            return RealtimeError(message="The event is not valid JSON.")
        if first["type"] == "union_tag_invalid":
            return unsupported_type(str(first.get("ctx", {}).get("tag")), accepted)
        if first["type"] == "union_tag_not_found":
            return RealtimeError.refusal(InvalidRequestError.missing("type"))
        return RealtimeError(message='An event is a JSON object with a "type".')
    return RealtimeError.refusal(to_invalid_request(errors, sent))


def _json_object(text: str) -> dict[str, Any]:
    """The JSON object in *text*, or an empty one when it holds none."""
    try:
        value = json.loads(text)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}
