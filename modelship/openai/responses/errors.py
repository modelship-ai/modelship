"""The errors the gateway's ``/v1/responses`` paths raise before anything runs, in OpenAI's shape."""

from http import HTTPStatus

from modelship.openai.gateway_call import GatewayError
from modelship.openai.protocol import ErrorResponse, create_error_response


class ResponsesApiError(GatewayError):
    """A :class:`GatewayError` whose metrics record its HTTP status."""

    def __init__(self, err: ErrorResponse):
        super().__init__(err, f"http_{err._http_status}")


def not_found_error(response_id: str, *, previous: bool = False) -> ResponsesApiError:
    if previous:
        # OpenAI answers this one with a 400, not a 404
        return ResponsesApiError(
            create_error_response(
                f"Previous response with id '{response_id}' not found.",
                err_type="invalid_request_error",
                status_code=HTTPStatus.BAD_REQUEST,
                param="previous_response_id",
                code="previous_response_not_found",
            )
        )
    return ResponsesApiError(
        create_error_response(
            f"Response with id '{response_id}' not found.",
            err_type="invalid_request_error",
            status_code=HTTPStatus.NOT_FOUND,
        )
    )


def store_unavailable_error() -> ResponsesApiError:
    return ResponsesApiError(
        create_error_response(
            "Conversation state store is unavailable; retry shortly.",
            err_type="api_error",
            status_code=HTTPStatus.SERVICE_UNAVAILABLE,
        )
    )


def previous_in_progress_error(response_id: str) -> ResponsesApiError:
    return ResponsesApiError(
        create_error_response(
            f"Previous response with id '{response_id}' is still in progress.",
            err_type="invalid_request_error",
            status_code=HTTPStatus.BAD_REQUEST,
            param="previous_response_id",
        )
    )


def responses_not_ready() -> ErrorResponse:
    """The gateway has no Responses app that can take the request, or the app didn't answer it in time."""
    return create_error_response("responses not ready", status_code=HTTPStatus.SERVICE_UNAVAILABLE)


def responses_not_ready_error() -> GatewayError:
    return GatewayError(responses_not_ready(), "responses_not_ready")


def background_store_false_error() -> ResponsesApiError:
    return ResponsesApiError(
        create_error_response(
            "background:true requires store:true; a background response can't be polled if it isn't stored.",
            err_type="invalid_request_error",
            status_code=HTTPStatus.BAD_REQUEST,
            param="background",
        )
    )


def not_background_error(response_id: str) -> ResponsesApiError:
    return ResponsesApiError(
        create_error_response(
            f"Response with id '{response_id}' is not a background response.",
            err_type="invalid_request_error",
            status_code=HTTPStatus.BAD_REQUEST,
        )
    )


__all__ = [
    "ResponsesApiError",
    "background_store_false_error",
    "not_background_error",
    "not_found_error",
    "previous_in_progress_error",
    "responses_not_ready",
    "responses_not_ready_error",
    "store_unavailable_error",
]
