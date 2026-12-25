"""One gateway request on its way to a model (:class:`GatewayCall`), finding the model's handle
(:func:`model_handle`), the refusals raised before the model runs (:class:`GatewayError`) and recording how the
request ended (:func:`recorded`). The gateway's routes open a call with ``ModelshipAPI._gateway_call``."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Iterator
from dataclasses import dataclass
from http import HTTPStatus
from typing import TYPE_CHECKING

from fastapi import HTTPException, Request, WebSocket
from ray.serve.handle import DeploymentHandle

from modelship.infer.infer_config import CallContext
from modelship.logging import identity_tier_var, identity_var, request_id_var
from modelship.metrics import RequestTracker
from modelship.openai.auth import resolve_identity
from modelship.openai.protocol import ErrorResponse, create_error_response
from modelship.openai.utils.openai_errors import InvalidRequestError

if TYPE_CHECKING:
    from modelship.deploy.routes import GatewayRoutes


class GatewayError(HTTPException):
    """A refusal raised before the model runs: *err*, which the client gets with its status, and *error_type*, what the
    request's metrics record."""

    def __init__(self, err: ErrorResponse, error_type: str):
        super().__init__(status_code=err._http_status, detail=err.error.message)
        self.err = err
        self.error_type = error_type


@dataclass
class GatewayCall:
    """One gateway request on its way to a model: the model's handle, the context every handle call carries, and the
    tracker that records how the request ended."""

    handle: DeploymentHandle
    context: CallContext
    tracker: RequestTracker

    @property
    def identity(self) -> str:
        return self.context.identity


async def model_handle(routes: GatewayRoutes, model: str | None, tracker: RequestTracker) -> DeploymentHandle:
    """*model*'s handle in *routes*; before the replica's first table a request waits a while for it, and a model the
    gateway expects but nothing serves yet, or any model while there is no table, is 503. A request that names no model
    is 400. An unknown model's name is dropped from *tracker*, so its metrics don't keep it."""
    if model is None:
        raise GatewayError(_missing_model(), "validation_error")
    ready = await routes.ready()
    if (handle := routes.handle(model)) is not None:
        return handle
    if not ready or routes.state(model) == "starting":
        err = create_error_response("model not ready", status_code=HTTPStatus.SERVICE_UNAVAILABLE)
        raise GatewayError(err, "model_not_ready")
    tracker.model = ""
    raise GatewayError(_unknown_model(model), "model_not_found")


def _missing_model() -> ErrorResponse:
    return create_error_response(InvalidRequestError.missing("model"))


def _unknown_model(model: str) -> ErrorResponse:
    return create_error_response(
        f"The model `{model}` does not exist or you do not have access to it.",
        status_code=HTTPStatus.NOT_FOUND,
        code="model_not_found",
    )


@contextlib.contextmanager
def recorded(tracker: RequestTracker) -> Iterator[None]:
    """Records the request's outcome on *tracker* when the block raises: a :class:`GatewayError`'s own error type,
    another ``HTTPException``'s status, a cancel, or anything else as unhandled."""
    try:
        yield
    except GatewayError as exc:
        tracker.finish("error", exc.error_type)
        raise
    except HTTPException as exc:
        tracker.finish("error", f"http_{exc.status_code}")
        raise
    except asyncio.CancelledError as exc:
        tracker.finish("cancelled", cause=exc)
        raise
    except BaseException as exc:
        tracker.finish("error", "unhandled", cause=exc)
        raise


def bind_request_id(request_id: str) -> None:
    """Tags this request's log lines with *request_id*."""
    request_id_var.set(request_id)


def bind_identity(raw_request: Request | WebSocket) -> str:
    """The caller's identity, which also tags this request's log lines."""
    identity, tier = resolve_identity(raw_request)
    identity_var.set(identity)
    identity_tier_var.set(tier)
    return identity


__all__ = ["GatewayCall", "GatewayError", "bind_identity", "bind_request_id", "recorded"]
