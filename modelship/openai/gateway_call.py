"""One gateway request on its way to a model (:class:`GatewayCall`), the refusals raised before the model runs
(:class:`GatewayError`) and recording how the request ended (:func:`recorded`). The gateway's routes open a call with
``ModelshipAPI._gateway_call``."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Iterator
from dataclasses import dataclass

from fastapi import HTTPException, Request, WebSocket
from ray.serve.handle import DeploymentHandle

from modelship.infer.infer_config import CallContext
from modelship.logging import identity_tier_var, identity_var, request_id_var
from modelship.metrics import RequestTracker
from modelship.openai.auth import resolve_identity
from modelship.openai.protocol import ErrorResponse


class GatewayError(HTTPException):
    """A refusal raised before the model runs: the status and detail the client gets, or the OpenAI-shaped *err* when
    one is given, and *error_type*, what the request's metrics record."""

    def __init__(self, status: int, detail: str, error_type: str, *, err: ErrorResponse | None = None):
        super().__init__(status_code=int(status), detail=detail)
        self.error_type = error_type
        self.err = err

    @classmethod
    def from_error(cls, err: ErrorResponse, error_type: str) -> GatewayError:
        """A refusal the client gets as *err*, with its status."""
        return cls(err._http_status, err.error.message, error_type, err=err)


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
