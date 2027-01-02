"""Shared test fixtures, including the integration suite's session-scoped cluster
infrastructure shared by every `@pytest.mark.integration` file."""

import asyncio
import json
import os
import pickle
import re
import secrets
import signal
import subprocess
import sys
import textwrap
import time
from collections.abc import Coroutine
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import yaml

from modelship.deploy.serve_utils import local_ray_clusters
from modelship.utils.loader_envs import OPTIONAL_LOADERS
from modelship.utils.model_flags import GENERATED_MODEL_ARGS
from openai import OpenAI
from tests.bootstrapped_envs import ParserDetector, bootstrapped_variant, require_loader_env
from tests.cluster_record import ClusterRecord, stop_leftover_cluster
from tests.environments import ignored_here
from tests.model_downloads import ensure_models

collect_ignore = sorted(ignored_here({path.name for path in Path(__file__).parent.glob("test_*.py")}))

# Parent of the own-head tests' RAY_TMPDIRs: macOS's $TMPDIR pushes Ray's socket paths past AF_UNIX's 104 bytes.
RAY_TMP_PARENT = "/tmp"


@pytest.fixture(autouse=True)
def mship_home(monkeypatch, tmp_path_factory):
    """Every engine process has MSHIP_HOME, from the bootstrapper or the image; an integration run's own is kept."""
    if not os.environ.get("MSHIP_HOME"):
        monkeypatch.setenv("MSHIP_HOME", str(tmp_path_factory.getbasetemp() / "mship-home"))


@pytest.fixture
def request_outcomes():
    from modelship import metrics

    with patch.object(metrics, "REQUEST_TOTAL") as total, patch.object(metrics, "REQUEST_ERRORS_TOTAL") as errors:

        def outcomes():
            error_types = iter(c.kwargs["tags"]["error_type"] for c in errors.inc.call_args_list)
            return [
                (t["model"], t["operation"], t["status"], next(error_types) if t["status"] == "error" else None)
                for t in (c.kwargs["tags"] for c in total.inc.call_args_list)
            ]

        yield outcomes


@pytest.fixture
def plain_http_mcp_servers(monkeypatch):
    """Lets a request name a plain-http MCP server, as tests that serve one on 127.0.0.1 need; the https rule itself
    is tested in test_mcp_egress.py."""
    from modelship.openai.mcp.egress import EgressPolicy

    check = EgressPolicy.check

    def plain_http_allowed(self, url: str) -> str | None:
        return check(self, "https://" + url.removeprefix("http://"))

    monkeypatch.setattr(EgressPolicy, "check", plain_http_allowed)


def run_mcp_in_process(
    handle,
    request,
    headers,
    req_id,
    identity,
    *,
    context=None,
    executor=None,
    response_id=None,
    egress=None,
    configured=None,
):
    """An MCP response run in this process: the app's stream (`stream_mcp_response`) through the gateway's relay
    (`relay_events`), what a client gets."""
    from modelship.infer.infer_config import CallContext
    from modelship.openai.mcp.context import McpLoopContext
    from modelship.openai.mcp.egress import EgressPolicy
    from modelship.openai.mcp.loop import stream_mcp_response
    from modelship.openai.mcp.relay import relay_events

    context = context if context is not None else McpLoopContext()
    stream = stream_mcp_response(
        handle,
        request,
        CallContext(headers, req_id, identity),
        egress=egress if egress is not None else EgressPolicy(),
        context=context,
        response_id=response_id,
        executor=executor,
        configured=configured,
    )
    return relay_events(stream, request, context)


def responses_replica(block=None, store=None):
    """A Responses app replica outside Serve, configured as Serve would, `reconfigure` with *block*'s `user_config`,
    whose background runs store in *store*."""
    from modelship.infer.responses_deployment import ResponsesDeployment
    from modelship.openai.mcp.credentials import Credentials
    from modelship.openai.responses.background import BackgroundRuns
    from modelship.utils.config_schema import McpConfig

    cls = ResponsesDeployment.func_or_class
    replica = cls.__new__(cls)
    replica.config = block or McpConfig()
    replica._models = {}
    replica._credentials = Credentials(AsyncMock(return_value="token"))
    replica._background = BackgroundRuns(store if store is not None else MagicMock())
    replica.reconfigure(replica.config.user_config())
    return replica


class InProcessResponsesApp:
    """Stands in for the Responses app's handle: `respond.options(stream=True).remote(...)` runs the app's loop in this
    process against *model*, given a copy of the context as Ray would give the app, and `start_background.remote(...)`
    a background run in a replica over *store*, given a pickled copy of the turn."""

    def __init__(self, model, egress=None, store=None):
        self.model = model
        self.egress = egress
        self.respond = self
        self.start_background = SimpleNamespace(remote=self._start_background)
        self.calls: list[dict] = []
        self.replica = responses_replica(store=store)
        self.replica._model = lambda _app: model

    @property
    def background_runs(self) -> set[asyncio.Task]:
        return self.replica._background.running

    def _start_background(self, turn, target, call, response_id, buffered):
        turn = pickle.loads(pickle.dumps(turn))
        return InProcessResponse(self.replica.start_background(turn, target, call, response_id, buffered))

    def options(self, **_):
        return self

    def remote(self, request, model_app, context, call, response_id=None):
        import copy

        from modelship.openai.mcp.egress import EgressPolicy
        from modelship.openai.mcp.loop import stream_mcp_response

        self.calls.append({"request": request, "model_app": model_app, "context": context, "call": call})
        return CancellableStream(
            stream_mcp_response(
                self.model,
                request,
                call,
                egress=self.egress if self.egress is not None else EgressPolicy(),
                context=copy.deepcopy(context),
                response_id=response_id,
            )
        )


class InProcessResponse:
    """A unary handle call's response: *call* runs at once, and `cancel()` stops it."""

    def __init__(self, call: Coroutine):
        self._task = asyncio.ensure_future(call)

    def __await__(self):
        return self._task.__await__()

    def cancel(self):
        self._task.cancel()


class CancellableStream:
    """An async generator with a handle stream's `cancel()`."""

    def __init__(self, gen):
        self._gen = gen
        self.cancelled = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        return await self._gen.__anext__()

    def cancel(self):
        self.cancelled = True


def wire_responses_app(gateway, app, name: str = "gw.responses", servers: dict[str, list[str]] | None = None) -> None:
    """Routes *gateway*'s MCP requests to *app*, a ready Responses app whose models select *servers*; a handle the table
    held for *name* is replaced."""
    gateway.routes._handles.keep(set(gateway.routes._handles._held) - {name})
    gateway.routes.responses.update({"app": name, "ready": True, "servers": servers or {}})
    with patch("modelship.deploy.app_handles.serve.get_app_handle", return_value=app):
        gateway.routes.responses.handle()


def route_models(
    gateway,
    models: dict[str, Any],
    *,
    expected: list[str] | None = None,
    pipelines: dict[str, dict] | None = None,
    mcp: dict | None = None,
    generation: int = 1,
    routing: int | None = None,
) -> None:
    """Loads a routing snapshot into *gateway*'s table (a gateway or its `GatewayRoutes`): *models* maps each model to
    the handle of its app, `<model>-app`, or to an exception its lookup raises; a handle the table held for one of
    those apps is replaced."""
    routes = getattr(gateway, "routes", gateway)
    handles = {f"{model}-app": handle for model, handle in models.items()}
    routes._handles.keep(set(routes._handles._held) - set(handles))

    def get_app_handle(app: str):
        handle = handles.get(app, MagicMock())
        if isinstance(handle, BaseException):
            raise handle
        return handle

    snapshot = {
        "models": {f"{model}-app": model for model in models},
        "expected": expected or [],
        "pipelines": pipelines or {},
        "mcp": mcp,
        "generation": generation,
        "routing": routing,
    }
    with patch("modelship.deploy.app_handles.serve.get_app_handle", side_effect=get_app_handle):
        routes.apply(snapshot)


def build_gateway(gateway_name: str, store=None):
    """A ModelshipAPI instance outside Serve, whose ingress wrapper makes __init__ a coroutine, over *store* when
    given. Its routing follower isn't started; it holds an empty table, which tests replace with `route_models`."""
    from modelship.deploy.routes import GatewayRoutes
    from modelship.openai.api import ModelshipAPI

    cls = ModelshipAPI.func_or_class
    inst = cls.__new__(cls)
    stores = {} if store is None else {"get_state_store": lambda: store}
    with patch.object(GatewayRoutes, "start"), patch.dict(cls.health.__globals__, stores):
        init = inst.__init__(gateway_name)
        try:
            init.send(None)
        except StopIteration:
            route_models(inst, {})
            return inst
    init.close()
    raise RuntimeError("ModelshipAPI.__init__ awaited; build it in an event loop")


def serve_details(apps: dict[str, dict[str, str]]) -> dict:
    from ray.serve.schema import (
        ApplicationDetails,
        ApplicationStatus,
        DeploymentDetails,
        DeploymentSchema,
        DeploymentStatus,
        DeploymentStatusTrigger,
        ReplicaDetails,
        ServeInstanceDetails,
    )

    return ServeInstanceDetails(
        proxies={},
        applications={
            name: ApplicationDetails(
                name=name,
                route_prefix=f"/{name}",
                docs_path=None,
                status=ApplicationStatus.RUNNING,
                message=f"{name} app",
                last_deployed_time_s=1.5,
                source="declarative",
                external_scaler_enabled=False,
                deployments={
                    "d": DeploymentDetails(
                        name="d",
                        status=DeploymentStatus.HEALTHY,
                        status_trigger=DeploymentStatusTrigger.CONFIG_UPDATE_COMPLETED,
                        message=f"{name} deployment",
                        deployment_config=DeploymentSchema(name="d"),
                        target_num_replicas=len(replicas),
                        required_resources={},
                        replicas=[ReplicaDetails(replica_id=r, state=s, start_time_s=0.0) for r, s in replicas.items()],
                    )
                },
            )
            for name, replicas in apps.items()
        },
    ).model_dump(exclude_unset=True)


# ---------------------------------------------------------------------------
# Integration suite: real Ray cluster + real models, `@pytest.mark.integration`.
# ---------------------------------------------------------------------------

OPENAI_API_BASE = "http://localhost:8000/modelship/v1"
HEALTH_URL = "http://localhost:8000/modelship/health"
SERVE_STATUS_URL = "http://localhost:8265/api/serve/applications/"

MSHIP_BIN = os.environ.get("MSHIP_TEST_BIN", "")
MSHIP = [MSHIP_BIN]
MSHIP_CWD = os.path.dirname(MSHIP_BIN)


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    if any(item.get_closest_marker("integration") for item in items) and not os.access(MSHIP_BIN, os.X_OK):
        raise pytest.UsageError(
            "integration tests run the mship that `make bootstrap` installs: run them with `make integration`"
        )
    items.sort(key=lambda item: item.get_closest_marker("own_head") is None)


@pytest.hookimpl(tryfirst=True)
def pytest_runtestloop(session):
    # Before the own_head tests, which skip while a Ray node runs.
    if not session.config.option.collectonly and any(item.get_closest_marker("integration") for item in session.items):
        stop_leftover_cluster()


def wait_for_no_ray_node(timeout_s: float = 120) -> set[str]:
    deadline = time.time() + timeout_s
    while (running := local_ray_clusters()) and time.time() < deadline:
        time.sleep(2)
    return running


# The session cluster runs with token auth; only processes aimed at it get the token.
CLUSTER_TOKEN = secrets.token_hex(16)


def iter_sse_events(lines):
    """Parse raw SSE lines (as yielded by `httpx.Response.iter_lines`) into event dicts."""
    event_type = None
    for line in lines:
        if line.startswith("event: "):
            event_type = line[len("event: ") :]
        elif line.startswith("data: "):
            data = line[len("data: ") :]
            if data == "[DONE]":
                return
            payload = json.loads(data)
            payload.setdefault("type", event_type)
            yield payload


def cluster_env(**extra: str) -> dict[str, str]:
    return {**os.environ, "MSHIP_RAY_AUTH_TOKEN": CLUSTER_TOKEN, **extra}


def serve_apps() -> dict[str, dict]:
    """Serve's applications by name, from the dashboard's REST status API."""
    resp = httpx.get(SERVE_STATUS_URL, headers={"Authorization": f"Bearer {CLUSTER_TOKEN}"}, timeout=10)
    resp.raise_for_status()
    return resp.json().get("applications", {})


GATEWAY_APP = "modelship"


def running_replicas(app: str) -> list[dict]:
    """The RUNNING replicas of Serve app *app*'s one deployment."""
    (deployment,) = serve_apps()[app]["deployments"].values()
    return [replica for replica in deployment["replicas"] if replica["state"] == "RUNNING"]


def kill_replicas(app: str) -> set[str]:
    """SIGKILLs every running replica of *app*, as a crash or the OOM killer would; their replica ids."""
    replicas = running_replicas(app)
    for replica in replicas:
        os.kill(replica["pid"], signal.SIGKILL)
    return {replica["replica_id"] for replica in replicas}


def wait_replaced(app: str, killed: set[str], count: int, deadline_s: float = 180) -> None:
    """Waits until *app* runs *count* replicas, none of them one in *killed*; the gateway also answers its health
    check."""
    end = time.time() + deadline_s
    while time.time() < end:
        fresh = [replica for replica in running_replicas(app) if replica["replica_id"] not in killed]
        if len(fresh) >= count and (app != GATEWAY_APP or _healthy()):
            return
        time.sleep(1)
    raise TimeoutError(f"{app} wasn't replaced in {deadline_s:.0f} s")


def _healthy() -> bool:
    try:
        return httpx.get(HEALTH_URL, timeout=10).status_code == 200
    except httpx.HTTPError:
        return False


def run_on_cluster(code: str) -> str:
    """Runs *code* in a Ray driver attached to the session cluster; returns its stdout."""
    script = "import ray\nray.init(address='auto', log_to_driver=False)\n" + textwrap.dedent(code)
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=cluster_env(RAY_ENABLE_UV_RUN_RUNTIME_ENV="0", RAY_AUTH_MODE="token", RAY_AUTH_TOKEN=CLUSTER_TOKEN),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    if result.returncode != 0:
        pytest.fail(f"Ray driver script failed (exit {result.returncode}):\n{result.stderr[-4000:]}")
    return result.stdout


# Per-model configs; Deployer.deploy(*names) writes a subset into a one-shot
# models.yaml and runs `mship deploy --reconcile` to swap the deployed set.
# 64x64 solid red PNG — one unambiguous color, large enough to survive image preprocessing.
RED_IMAGE_DATA_URI = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAUElEQVR42u3PQREAAAQAMGTQP5kwUni42xos"
    "pzs+q3hOQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBA4N4CQ5MBhMgt2OkA"
    "AAAASUVORK5CYII="
)


def _vllm_num_gpus(share: float) -> float:
    """A vLLM test model's `num_gpus`: *share* on a CUDA install, 0 on any other, whose vLLM runs on the CPU only."""
    return share if not MSHIP_BIN or bootstrapped_variant() == "cuda" else 0


# For the tests that send no image: loading Qwen3.5, vLLM encodes the largest image it takes, ~6 min on a CPU.
VLLM_TEXT_ONLY = {"limit_mm_per_prompt": {"image": 0, "video": 0}}

MODEL_CONFIGS: dict[str, dict] = {
    "chat-capable": {
        "name": "chat-capable",
        "model": "cyankiwi/Qwen3.5-4B-AWQ-4bit",
        "usecase": "generate",
        "loader": "vllm",
        # num_gpus is also wired into vllm's gpu_memory_utilization; 0.1 leaves no room for KV cache
        "num_gpus": _vllm_num_gpus(0.5),
        "vllm_engine_kwargs": {
            **VLLM_TEXT_ONLY,
            "max_model_len": 2048,
            # Qwen3.5 thinks unless the template is told not to; chat-reasoning is the one that does.
            "default_chat_template_kwargs": {"enable_thinking": False},
        },
    },
    "chat-prefix-cache": {
        "name": "chat-prefix-cache",
        # Attention only: vLLM keeps the prefix cache off or unusable for a hybrid model (Qwen3.5), and the
        # identity-scoped prefix cache test needs real hits.
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "usecase": "generate",
        "loader": "vllm",
        "num_gpus": _vllm_num_gpus(0.5),
        "vllm_engine_kwargs": {
            "max_model_len": 2048,
        },
    },
    "chat-reasoning": {
        "name": "chat-reasoning",
        # Qwen3-0.6B natively emits <think>...</think>; max_model_len is bumped for reasoning headroom.
        "model": "cyankiwi/Qwen3.5-4B-AWQ-4bit",
        "usecase": "generate",
        "loader": "vllm",
        "num_gpus": _vllm_num_gpus(0.5),
        "vllm_engine_kwargs": {
            **VLLM_TEXT_ONLY,
            "max_model_len": 4096,
            # Qwen3.5 answers without thinking unless the template is told to.
            "default_chat_template_kwargs": {"enable_thinking": True},
            # Qwen3.5 thinks at length; the tests leave 512 tokens for the answer.
            "thinking_token_budget": 256,
        },
    },
    "chat-vlm": {
        "name": "chat-vlm",
        "model": "cyankiwi/Qwen3.5-4B-AWQ-4bit",
        "usecase": "generate",
        "loader": "vllm",
        "num_gpus": _vllm_num_gpus(1),
        "vllm_engine_kwargs": {
            "max_model_len": 8192,
            "default_chat_template_kwargs": {"enable_thinking": False},
            "limit_mm_per_prompt": {"image": 2},
            "mm_processor_kwargs": {"min_pixels": 50176, "max_pixels": 200704},
        },
    },
    "autoscale-llama": {
        "name": "autoscale-llama",
        # Tiny CPU GGUF so the host can hold several replicas at once;
        # target_ongoing_requests=1 drives scale-out under light concurrent load.
        "model": "unsloth/Qwen3.5-4B-MTP-GGUF:*Q4_K_M.gguf",
        "usecase": "generate",
        "loader": "llama_server",
        "num_cpus": 1,
        "autoscaling_config": {
            "min_replicas": 1,
            "max_replicas": 3,
            "target_ongoing_requests": 1,
            "upscale_delay_s": 2,
            "downscale_delay_s": 10,
        },
        "llama_server_config": {"reasoning": "off", "n_ctx": 4096},
    },
    "chat-llama-server": {
        "name": "chat-llama-server",
        # Each slot has a context of its own: launched with -c n_ctx*parallel.
        "model": "unsloth/Qwen3.5-4B-MTP-GGUF:*Q4_K_M.gguf",
        "usecase": "generate",
        "loader": "llama_server",
        "num_cpus": 6,
        "llama_server_config": {
            "n_ctx": 4096,
            "parallel": 4,
            "kv_unified": False,
            # Qwen3.5 thinks at length; the tests leave 512 tokens for the answer.
            "reasoning_budget": 256,
        },
    },
    "chat-llama-server-shared-context": {
        "name": "chat-llama-server-shared-context",
        "model": "unsloth/Qwen3.5-4B-MTP-GGUF:*Q4_K_M.gguf",
        "usecase": "generate",
        "loader": "llama_server",
        "num_cpus": 6,
        # The default slots: four, sharing one context.
        "llama_server_config": {"reasoning": "off", "n_ctx": 4096},
    },
    "chat-vlm-llama-server": {
        "name": "chat-vlm-llama-server",
        # Smallest GGUF VLM that fits a CPU deploy; mmproj is what gates image input.
        "model": "unsloth/Qwen3.5-4B-MTP-GGUF:*Q4_K_M.gguf",
        "usecase": "generate",
        "loader": "llama_server",
        "num_cpus": 6,
        "llama_server_config": {
            "reasoning": "off",
            "mmproj": "unsloth/Qwen3.5-4B-MTP-GGUF:mmproj-F16.gguf",
            "n_ctx": 4096,
        },
    },
    "chat-llama-server-plain": {
        "name": "chat-llama-server-plain",
        # Same GGUF as chat-llama-server but without a <think> preamble; needed for response_format tests.
        "model": "unsloth/Qwen3.5-4B-MTP-GGUF:*Q4_K_M.gguf",
        "usecase": "generate",
        "loader": "llama_server",
        "llama_server_config": {"reasoning": "off"},
        "num_cpus": 6,
    },
    "forced-tools-llama-server": {
        "name": "forced-tools-llama-server",
        # Qwen3.5 doesn't always follow a named tool_choice on llama-server and ignores `required` (b13710); Qwen3's
        # JSON tool format honours both, so the tests that force a call run on this one.
        "model": "lmstudio-community/Qwen3-0.6B-GGUF:*Q4_K_M.gguf",
        "usecase": "generate",
        "loader": "llama_server",
        "llama_server_config": {"reasoning": "off", "n_ctx": 4096},
        "num_cpus": 2,
    },
    "chat-llama-server-gpu": {
        "name": "chat-llama-server-gpu",
        # Same GGUF as chat-llama-server-plain, on a whole GPU (exercises the -ngl offload path).
        "model": "unsloth/Qwen3.5-4B-MTP-GGUF:*Q4_K_M.gguf",
        "usecase": "generate",
        "loader": "llama_server",
        "llama_server_config": {"reasoning": "off"},
        "num_gpus": 1,
        "num_cpus": 1,
    },
    "frac-share-vllm": {
        # Paired with frac-share-llama-server (0.6 + 0.3 = 0.9). No max_model_len
        # — preflight sizes it from num_gpus alone.
        "name": "frac-share-vllm",
        "model": "cyankiwi/Qwen3.5-4B-AWQ-4bit",
        "usecase": "generate",
        "loader": "vllm",
        "num_gpus": 0.6,
        "vllm_engine_kwargs": {
            "default_chat_template_kwargs": {"enable_thinking": False},
        },
    },
    "frac-share-llama-server": {
        # Paired with frac-share-vllm. Same GGUF as chat-llama-server-gpu, fractional.
        "name": "frac-share-llama-server",
        "model": "unsloth/Qwen3.5-4B-MTP-GGUF:*Q4_K_M.gguf",
        "usecase": "generate",
        "loader": "llama_server",
        "llama_server_config": {"reasoning": "off"},
        "num_gpus": 0.3,
    },
    "embed-model-llama-server": {
        "name": "embed-model-llama-server",
        # Real embeddings via llama-server subprocess (--embedding), distinct from
        # the vllm-loader embed-model below.
        "model": "nomic-ai/nomic-embed-text-v1.5-GGUF:nomic-embed-text-v1.5.Q4_K_M.gguf",
        "usecase": "embed",
        "loader": "llama_server",
        "num_cpus": 1,
    },
    "embed-model": {
        "name": "embed-model",
        "model": "nomic-ai/nomic-embed-text-v1.5",
        "usecase": "embed",
        "loader": "vllm",
        "num_gpus": _vllm_num_gpus(0.15),
        "vllm_engine_kwargs": {
            "trust_remote_code": True,
        },
    },
    "mtp-drafter-llama-server": {
        "name": "mtp-drafter-llama-server",
        # The MTP head is a separate GGUF, passed as `draft_model`.
        "model": "unsloth/gemma-4-E2B-it-GGUF:*Q4_K_M.gguf",
        "usecase": "generate",
        "loader": "llama_server",
        "num_cpus": 6,
        "preflight": False,
        "llama_server_config": {
            "n_ctx": 4096,
            "parallel": 2,
            "spec": {
                "type": "draft-mtp",
                "draft_model": "unsloth/gemma-4-E2B-it-GGUF:mtp-gemma-4-E2B-it.gguf",
                "draft_n_max": 2,
            },
        },
    },
    "mtp-in-model-llama-server": {
        "name": "mtp-in-model-llama-server",
        # The MTP layers are in the model's own GGUF.
        "model": "unsloth/Qwen3.5-4B-MTP-GGUF:*Q4_K_M.gguf",
        "usecase": "generate",
        "loader": "llama_server",
        "num_cpus": 6,
        "preflight": False,
        "llama_server_config": {
            "n_ctx": 4096,
            "parallel": 2,
            "spec": {"type": "draft-mtp", "draft_n_max": 2},
        },
    },
    "stt-model": {
        "name": "stt-model",
        "model": "openai/whisper-tiny",
        "usecase": "transcription",
        "loader": "vllm",
        "num_gpus": _vllm_num_gpus(0.15),
        "vllm_engine_kwargs": {
            "trust_remote_code": True,
        },
    },
    "stt-cpp-model": {
        "name": "stt-cpp-model",
        "model": "tiny.en",
        "usecase": "transcription",
        "loader": "whispercpp",
        "num_cpus": 1,
    },
    "stt-cpp-multilingual": {
        "name": "stt-cpp-multilingual",
        # Multilingual counterpart of stt-cpp-model: exercises auto-detection and translate.
        "model": "tiny",
        "usecase": "transcription",
        "loader": "whispercpp",
        "num_cpus": 1,
    },
    "stt-parakeet": {
        "name": "stt-parakeet",
        "model": "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
        "usecase": "transcription",
        "loader": "sherpa_onnx",
        "num_cpus": 2,
    },
    "stt-nemotron": {
        "name": "stt-nemotron",
        "model": "sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-160ms-int8-2026-06-11",
        "usecase": "transcription",
        "loader": "sherpa_onnx",
        "num_cpus": 2,
    },
    "tts-model": {
        "name": "tts-model",
        "model": "kokoro-en-v0_19",
        "usecase": "tts",
        "loader": "sherpa_onnx",
        "num_cpus": 1,
    },
    "tts-multi-model": {
        "name": "tts-multi-model",
        "model": "kokoro-multi-lang-v1_0",
        "usecase": "tts",
        "loader": "sherpa_onnx",
        "num_cpus": 1,
    },
    "image-model": {
        "name": "image-model",
        # A distilled SD 1.x, 1 GiB against sd-turbo's 12: the tests check the image's size and format, never its content.
        "model": "segmind/tiny-sd",
        "usecase": "image",
        "loader": "diffusers",
        "num_gpus": 1,
        "diffusers_config": {"num_inference_steps": 2, "guidance_scale": 0.0},
    },
    "image-cpu-model": {
        "name": "image-cpu-model",
        "model": "gpustack/stable-diffusion-v2-1-turbo-GGUF:*Q4_1.gguf",
        "usecase": "image",
        "loader": "stable_diffusion_cpp",
        "num_cpus": 4,
        "stable_diffusion_cpp_config": {"sample_steps": 4, "cfg_scale": 1.0},
    },
    "image-gpu-sdcpp-model": {
        "name": "image-gpu-sdcpp-model",
        "model": "gpustack/stable-diffusion-v2-1-turbo-GGUF:*Q4_1.gguf",
        "usecase": "image",
        "loader": "stable_diffusion_cpp",
        "num_gpus": 0.25,
        "stable_diffusion_cpp_config": {"sample_steps": 4, "cfg_scale": 1.0},
    },
}


# Half the models deploy through the CLI flags and half through a
# models.yaml, so the same integration suite covers both surfaces. Split on sorted
# position rather than hash(): str hashing is salted per process.
CLI_ROUTED = frozenset(name for i, name in enumerate(sorted(MODEL_CONFIGS)) if i % 2 == 0)

_OPTION_BY_PATH = {arg.path: arg.option for arg in GENERATED_MODEL_ARGS}
_BLOCK_PATHS = {arg.path[:-1] for arg in GENERATED_MODEL_ARGS if len(arg.path) > 1}


def cli_routed(config: dict) -> bool:
    """Whether a model deploys via the `--model` flags rather than a config file."""
    return config["name"] in CLI_ROUTED


def _model_flags(config: dict) -> list[str]:
    """The `mship deploy` flags for one models.yaml entry: `--model REF`, then a
    flag per leaf at its config path. Generated flags take YAML text, and json.dumps
    emits valid YAML for every value shape here."""
    flags = ["--model", config["model"]]

    def leaves(node: dict, parent: tuple[str, ...]) -> None:
        for key, value in node.items():
            path = (*parent, key)
            if path == ("model",):
                continue
            if isinstance(value, dict) and path in _BLOCK_PATHS:
                leaves(value, path)
            else:
                flags.extend([_OPTION_BY_PATH[path], json.dumps(value)])

    leaves(config, ())
    return flags


# What `mship start` and `mship deploy` log once their request is in the gateway's deploy queue.
_DEPLOY_SENT = re.compile(r"Deploy (\w+) sent to gateway")


def _fail_deploy(log_path: Path, code: int, expected: int) -> None:
    tail = log_path.read_text()[-4000:]
    pytest.fail(f"mship deploy exited {code}, expected {expected}.\nLog file: {log_path}\nLast 4KB:\n{tail}")


class _DeployProcess:
    def __init__(self, args: list[str], log_path: Path) -> None:
        ensure_models("deploy", *args)
        self._log_path = log_path
        self._log_file = open(log_path, "w")  # noqa: SIM115 — closed in wait()
        self._proc = subprocess.Popen(
            [*MSHIP, "deploy", "--wait", *args],
            cwd=MSHIP_CWD,
            env=cluster_env(),
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    def log(self) -> str:
        return self._log_path.read_text()

    def request_id(self, timeout: float = 120) -> str:
        """The deploy request's id, once the deploy has printed it."""
        end = time.time() + timeout
        while time.time() < end:
            if match := _DEPLOY_SENT.search(self.log()):
                return match.group(1)
            time.sleep(0.5)
        pytest.fail(f"mship deploy printed no request id within {timeout:.0f}s.\nLog file: {self._log_path}")

    def kill(self) -> None:
        """Kills the deploy's process group; its request carries on."""
        os.killpg(self._proc.pid, signal.SIGKILL)
        self._proc.wait(timeout=10)
        self._log_file.close()

    def wait(self, expect_code: int = 0, timeout: float = 900) -> str:
        """The deploy's log once it exits, failing the test on any other exit code."""
        try:
            code = self._proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(self._proc.pid, signal.SIGKILL)
            code = self._proc.wait(timeout=10)
        finally:
            self._log_file.close()
        if code != expect_code:
            _fail_deploy(self._log_path, code, expect_code)
        return self._log_path.read_text()


class _Deployer:
    """Runs `mship deploy --reconcile` against the running gateway to swap the
    deployed set; re-deploying the same set is a no-op. A lone CLI-expressible model
    goes through the `--model` flags, everything else through a one-shot models.yaml.
    """

    def __init__(self, tmp_dir: Path) -> None:
        self._tmp = tmp_dir
        # None when the deployed set is unknown
        self._current: frozenset[str] | None = frozenset()
        # The optional loaders some node of the session cluster serves, read once.
        self._loaders: frozenset[str] | None = None

    def require_loaders(self, models: list[dict]) -> None:
        """Skips the test when a model's loader runs in an environment the bootstrapped mship lacks. Fails it at once
        when the environment is installed and no node has it: the deploy would wait for such a node to join, until the
        deploy timeout."""
        needed = sorted({m["loader"] for m in models if m.get("loader") in OPTIONAL_LOADERS})
        for loader in needed:
            require_loader_env(loader)
        if self._loaders is None:
            labels = run_on_cluster(
                "import json\n"
                "print(json.dumps([key for node in ray.nodes() if node['Alive'] for key in node.get('Labels', {})]))"
            )
            prefix = "modelship/loader-"
            self._loaders = frozenset(k.removeprefix(prefix) for k in json.loads(labels) if k.startswith(prefix))
        if missing := [loader for loader in needed if loader not in self._loaders]:
            pytest.fail(f"no node of the test cluster has the installed {', '.join(missing)} environment")

    def forget(self) -> None:
        """Marks the deployed set unknown, so the next deploy() runs."""
        self._current = None

    def run(self, *args: str, log_name: str, expect_code: int = 0) -> str:
        """Runs `mship deploy --wait` with *args*; returns its log, failing the test on any other exit code."""
        self._current = None
        ensure_models("deploy", *args)
        log_path = self._tmp / f"{log_name}.log"
        with open(log_path, "w") as log_file:
            result = subprocess.run(
                [*MSHIP, "deploy", "--wait", *args],
                cwd=MSHIP_CWD,
                env=cluster_env(),
                stdout=log_file,
                stderr=subprocess.STDOUT,
                check=False,
                timeout=900,
            )
        if result.returncode != expect_code:
            _fail_deploy(log_path, result.returncode, expect_code)
        return log_path.read_text()

    def cancel(self, request_id: str, *args: str, log_name: str, expect_code: int = 0) -> str:
        """Runs `mship deploy --cancel` with *args*; returns its log."""
        log_path = self._tmp / f"{log_name}.log"
        with open(log_path, "w") as log_file:
            result = subprocess.run(
                [*MSHIP, "deploy", "--cancel", request_id, *args],
                cwd=MSHIP_CWD,
                env=cluster_env(),
                stdout=log_file,
                stderr=subprocess.STDOUT,
                check=False,
                timeout=120,
            )
        if result.returncode != expect_code:
            pytest.fail(
                f"mship deploy --cancel exited {result.returncode}, expected {expect_code}.\n"
                f"{log_path.read_text()[-4000:]}"
            )
        return log_path.read_text()

    def spawn(self, *args: str, log_name: str) -> _DeployProcess:
        """Starts `mship deploy --wait` with *args* in the background."""
        self._current = None
        return _DeployProcess(list(args), self._tmp / f"{log_name}.log")

    def deploy(self, *model_names: str) -> None:
        wanted = frozenset(model_names)
        if wanted == self._current:
            return

        slug = "+".join(sorted(wanted)) or "empty"
        configs = [MODEL_CONFIGS[n] for n in sorted(wanted)]
        self.require_loaders(configs)
        if configs and all(cli_routed(config) for config in configs):
            input_args = [flag for config in configs for flag in _model_flags(config)]
        else:
            input_args = ["--config", str(self._write_config(f"models-{slug}.yaml", configs))]

        self._run(input_args, slug, "stop_start")
        self._current = wanted

    def deploy_raw(self, models: list[dict], *, replace_strategy: str = "stop_start") -> None:
        """Like deploy(), but takes raw model dicts directly and lets the caller pick
        --replace-strategy."""
        self.require_loaders(models)
        slug = "raw-" + ("+".join(sorted(m["name"] for m in models)) or "empty")
        config_path = self._write_config(f"models-{slug}-{replace_strategy}.yaml", models)
        self._run(["--config", str(config_path)], slug, replace_strategy)

    def deploy_document(self, models: list[dict], mcp: dict, *, slug: str, expect_code: int = 0) -> str:
        """Reconciles to *models* and the `mcp:` block *mcp*; returns the deploy's log."""
        self.require_loaders(models)
        config_path = self._tmp / f"document-{slug}.yaml"
        with open(config_path, "w") as f:
            yaml.dump({"models": models, "mcp": mcp}, f)
        return self.run(
            "--config",
            str(config_path),
            "--reconcile",
            "--replace-strategy",
            "stop_start",
            log_name=f"document-{slug}",
            expect_code=expect_code,
        )

    def deploy_cli(self, *flags: str) -> None:
        """Deploy straight from `--model` flags."""
        self._run(list(flags), "cli", "stop_start")

    def _write_config(self, filename: str, models: list[dict]) -> Path:
        config_path = self._tmp / filename
        with open(config_path, "w") as f:
            yaml.dump({"models": models}, f)
        return config_path

    def _run(self, input_args: list[str], slug: str, replace_strategy: str) -> None:
        self.run(
            *input_args,
            "--reconcile",
            "--replace-strategy",
            replace_strategy,
            log_name=f"reconcile-{slug}-{replace_strategy}",
        )


@pytest.fixture(scope="session")
def mship_cluster(tmp_path_factory, pytestconfig):
    """Starts a cluster with a long-lived `mship start` process bound to an empty
    models.yaml; per-test code swaps the deployed set through `_Deployer`."""
    tmp_dir = tmp_path_factory.mktemp("mship_integration")
    empty_config = tmp_dir / "empty-models.yaml"
    log_path = tmp_dir / "mship_start.log"

    # `start` refuses while another Ray node runs on this machine; an own_head test's may still be stopping.
    if running := wait_for_no_ray_node():
        owner = ClusterRecord.read()
        whose = f"test run {owner.run.pid}'s" if owner is not None else "not one the integration suite started"
        pytest.exit(
            f"a Ray node already runs on this machine (GCS at {', '.join(sorted(running))}; {whose}): "
            "stop it or wait for it, then run the suite again",
            returncode=1,
        )

    with open(empty_config, "w") as f:
        yaml.dump({"models": []}, f)

    log_file = open(log_path, "w")  # noqa: SIM115 — kept open for subprocess lifetime, closed in cleanup
    proc = subprocess.Popen(
        # At least 2 gateway replicas exercise multi-replica convergence; num_cpus=0 makes this cheap.
        [
            *MSHIP,
            "start",
            "--config",
            str(empty_config),
            "--gateway-min-replicas",
            "2",
            "--prune-ray-sessions",
            "false",
            "--enable-ray-auth",
        ],
        cwd=MSHIP_CWD,
        # MSHIP_TRUSTED_IDENTITY_HEADER lets tests simulate distinct identities via
        # extra_headers; MSHIP_RAY_DASHBOARD_HOST binds the dashboard to 0.0.0.0.
        env=cluster_env(
            # not created: a test writes it when it needs a secret
            MSHIP_SECRETS_FILE=str(tmp_dir / "secrets.yaml"),
            MSHIP_TRUSTED_IDENTITY_HEADER="X-Mship-Test-Identity",
            MSHIP_RAY_DASHBOARD_HOST="0.0.0.0",
            # One visible card, so Ray has nowhere to spread fractional deploys.
            # No fixture uses tensor/pipeline parallelism, so nothing needs a second.
            CUDA_VISIBLE_DEVICES="0",
        ),
        stdout=log_file,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    record = ClusterRecord.write(proc.pid)

    def cleanup():
        log_file.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        record.stop()

    try:
        deadline = time.time() + 120
        ready = False
        while time.time() < deadline:
            if proc.poll() is not None:
                break
            # The gateway answers before `start` queues its reconcile to no models, which would remove what a test
            # had deployed by then.
            if _healthy() and _DEPLOY_SENT.search(log_path.read_text()):
                ready = True
                break
            time.sleep(2)

        if not ready:
            tail = log_path.read_text()[-4000:] if log_path.exists() else "<no log>"
            cleanup()
            pytest.fail(f"Gateway failed to become ready within timeout.\nLog file: {log_path}\nLast 4KB:\n{tail}")

        with pytestconfig.pluginmanager.get_plugin("capturemanager").global_and_fixture_disabled():
            pytestconfig.pluginmanager.get_plugin("terminalreporter").write_line(
                f"Ray dashboard: http://localhost:8265, token: {CLUSTER_TOKEN}"
            )
        yield tmp_dir
    finally:
        cleanup()


@pytest.fixture(scope="session")
def secrets_file(mship_cluster) -> Path:
    """The session cluster's secrets file, which no test has written at start."""
    return mship_cluster / "secrets.yaml"


@pytest.fixture(scope="session")
def model_deployer(mship_cluster) -> _Deployer:
    return _Deployer(mship_cluster)


@pytest.fixture(scope="session")
def client(mship_cluster) -> OpenAI:
    return OpenAI(base_url=OPENAI_API_BASE, api_key="not-needed")


@pytest.fixture(scope="session")
def parser_detector(tmp_path_factory):
    """The parsers the vllm loader picks for a model, detected in the bootstrapped vllm environment."""
    detector = ParserDetector(tmp_path_factory.mktemp("parser-detector") / "detect_parsers.log")
    yield detector
    detector.close()
