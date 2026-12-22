"""Request-path plumbing that crosses Ray process boundaries.

The models.yaml schemas live in modelship/utils/config_schema.py, re-exported below.
"""

import time
from dataclasses import dataclass, replace

from starlette.datastructures import Headers, State

from modelship.infer.callers import Caller
from modelship.utils.config_schema import (
    AutoscalingConfig,
    ChatTemplateContentFormatOption,
    DiffusersConfig,
    LlamaServerConfig,
    LlamaServerSpecConfig,
    ModelLoader,
    ModelshipConfig,
    ModelshipModelConfig,
    ModelUsecase,
    SherpaOnnxConfig,
    StableDiffusionCppConfig,
    VllmEngineConfig,
    WhispercppConfig,
)

__all__ = [
    "AutoscalingConfig",
    "ChatTemplateContentFormatOption",
    "DiffusersConfig",
    "LlamaServerConfig",
    "LlamaServerSpecConfig",
    "ModelLoader",
    "ModelUsecase",
    "ModelshipConfig",
    "ModelshipModelConfig",
    "RawRequestProxy",
    "SherpaOnnxConfig",
    "StableDiffusionCppConfig",
    "VllmEngineConfig",
    "WhispercppConfig",
]


class RawRequestProxy:
    """Stands in for a FastAPI Request inside a model replica, where the real one can't go: it holds a live socket
    and ASGI callables that don't pickle. Built from a `CallContext`, it gives a loader the client's headers, the
    gateway's request id, the caller's identity (`identity_key()`, resolved at the gateway) and when the replica got
    the call."""

    def __init__(self, headers: dict, request_id: str | None = None, identity: str | None = None):
        self.headers = Headers(headers=headers)
        self.state = State()  # per-request state a loader keeps in the replica
        self.request_id = request_id
        self.identity = identity
        self.received_at = time.monotonic()


@dataclass(frozen=True)
class CallContext:
    """Who a model call is for, as the gateway, a realtime session and the Responses app pass it: the client's headers,
    the gateway's request id, the caller's identity, and the replicas the call came through, which the callee
    watches."""

    headers: dict[str, str]
    request_id: str
    identity: str
    callers: tuple[Caller, ...] = ()

    def via(self, caller: Caller | None) -> "CallContext":
        """This call as *caller* forwards it; unchanged for None, outside a replica."""
        if caller is None:
            return self
        return replace(self, callers=(*self.callers, caller))

    def proxy(self) -> RawRequestProxy:
        """The FastAPI request a loader reads, rebuilt in the replica."""
        return RawRequestProxy(self.headers, self.request_id, self.identity)
