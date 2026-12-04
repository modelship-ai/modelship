import contextlib
import json
import os
import secrets
import time
from collections.abc import AsyncGenerator
from typing import Any

import httpx
from pydantic import ValidationError

from modelship.hardware import discover_hardware
from modelship.hardware.budget import log_budget, memory_budget
from modelship.hardware.devices import device_args
from modelship.hardware.limits import llama_fit_margin_mib
from modelship.infer.base_infer import BaseInfer, ClientDisconnectedError
from modelship.infer.engine_stats import EngineRequestStats
from modelship.infer.infer_config import (
    LlamaServerConfig,
    LlamaServerSpecConfig,
    ModelshipModelConfig,
    ModelUsecase,
    RawRequestProxy,
)
from modelship.infer.server_process import ServerProcess, close_client
from modelship.logging import TRACE, get_logger
from modelship.openai.protocol import (
    ChatCompletionLogProbs,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseStreamChoice,
    ChatCompletionStreamResponse,
    CompletionTokenUsageInfo,
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
    EmbeddingRequest,
    EmbeddingResponse,
    EmbeddingResponseData,
    ErrorResponse,
    FunctionCall,
    PromptTokenUsageInfo,
    ResponseObject,
    ResponsesRequest,
    ToolCall,
    UsageInfo,
    create_error_response,
    encode_error_sse,
)
from modelship.openai.protocol.responses.adapter import (
    UnsupportedResponsesFeatureError,
    responses_request_to_chat,
)
from modelship.openai.utils.chat import (
    ParsedChatOutput,
    UnsupportedContentError,
    build_from_parsed,
    encode_chat_sse_chunk,
    normalize_chat_messages,
    truncate_messages_to_fit,
)
from modelship.openai.utils.responses import build_response_from_parsed, responses_validation_error
from modelship.preflight import recommend_and_merge
from modelship.utils import base_request_id, random_uuid
from modelship.utils.llama_env import llama_cpp_env
from modelship.utils.socket_dir import session_socket_dir
from modelship.utils.variant import current_variant

logger = get_logger("infer.llama_server")

_STARTUP_TIMEOUT_S = float(os.environ.get("MSHIP_LLAMA_SERVER_STARTUP_TIMEOUT", "900"))


def _spec_args(spec: LlamaServerSpecConfig, num_gpus: float) -> list[str]:
    """`llama serve`'s speculative-decoding flags, one for each field set."""
    flags = {
        "--spec-type": spec.type,
        # `ensure_downloaded` made this a local path.
        "-md": spec.draft_model,
        "--spec-draft-n-max": spec.draft_n_max,
        "--spec-draft-n-min": spec.draft_n_min,
        "--spec-draft-p-min": spec.draft_p_min,
        "-ctkd": spec.draft_cache_type_k,
        "-ctvd": spec.draft_cache_type_v,
        # Without a GPU the drafter follows `--device none`.
        "-ngld": spec.draft_n_gpu_layers if num_gpus > 0 else None,
        "--spec-draft-n-ubatch": spec.draft_n_ubatch,
    }
    return [arg for flag, value in flags.items() if value is not None for arg in (flag, str(value))]


def serve_args(
    model_path: str, model_config: ModelshipModelConfig, config: LlamaServerConfig, fit_margin_mib: int | None
) -> list[str]:
    """`llama serve`'s flags after `--host`; `fit_margin_mib` is `llama_fit_margin_mib`'s, None when the budget is
    empty. bench/rawllama_entrypoint.py launches with them too."""
    args = [
        "-m",
        model_path,
        "-b",
        str(config.n_batch),
        "-ub",
        str(config.ubatch_size),
        "-fa",
        config.flash_attn,
        "-lzm",
        config.lazy_mode,
        "-ctk",
        config.cache_type_k,
        "-ctv",
        config.cache_type_v,
        "--parallel",
        str(config.parallel),
        "--jinja",
        "--reasoning-format",
        "auto",
        "--no-webui",
        "--cache-ram",
        str(config.cache_ram_mib),
    ]
    # Unset, llama-server fits each slot's context itself.
    if config.n_ctx is not None:
        args += ["-c", str(config.n_ctx * config.parallel)]
    args += device_args(model_config.num_gpus)
    if fit_margin_mib is not None:
        args += ["-fitt", str(fit_margin_mib)]
    if model_config.num_gpus > 0:
        args += ["-ngl", str(config.n_gpu_layers)]
        if config.tensor_split:
            args += ["-ts", ",".join(str(v) for v in config.tensor_split)]
        if config.override_tensor:
            args += ["-ot", ",".join(config.override_tensor)]
    else:
        args += ["-ngl", "0"]
    if config.threads is not None:
        args += ["--threads", str(config.threads)]
    if config.chat_template:
        flag = "--chat-template-file" if os.path.isfile(config.chat_template) else "--chat-template"
        args += [flag, config.chat_template]
    if config.mmproj:
        # A local path: BaseInfer.ensure_downloaded resolved it before the loader was built.
        args += ["--mmproj", config.mmproj]
    if config.spec is not None:
        args += _spec_args(config.spec, model_config.num_gpus)
    if model_config.usecase == ModelUsecase.embed:
        args += ["--embedding"]
    if config.cache_reuse > 0:
        args += ["--cache-reuse", str(config.cache_reuse)]
    if config.context_shift:
        args += ["--context-shift"]
    if config.reasoning is not None:
        args += ["--reasoning", config.reasoning]
    if config.reasoning_budget is not None:
        args += ["--reasoning-budget", str(config.reasoning_budget)]
    if config.reasoning_budget_message:
        args += ["--reasoning-budget-message", config.reasoning_budget_message]
    if config.reasoning_preserve is not None:
        args += ["--reasoning-preserve" if config.reasoning_preserve else "--no-reasoning-preserve"]
    if config.media_allow_private_urls:
        args += ["--media-allow-private-urls"]
    return args


class LlamaServerInfer(BaseInfer[dict[str, Any]]):
    """Drives a `llama-server` subprocess over its native OpenAI-compatible
    HTTP API. llama-server does its own chat templating, tool-call, and
    reasoning parsing — this loader is a thin, concurrency-safe proxy that
    projects its responses onto modelship's protocol models (never relaying
    its JSON/SSE verbatim, which would leak llama.cpp-only extension fields
    like `timings` to clients)."""

    def __init__(self, model_config: ModelshipModelConfig):
        super().__init__(model_config)
        user_config = model_config.llama_server_config or LlamaServerConfig()
        # `model_copy` below doesn't validate: a dumped `spec` would replace the block with a dict.
        user_overrides = user_config.model_dump(exclude_unset=True, exclude={"spec"})

        hw = discover_hardware()
        budget = memory_budget(model_config, hw)
        self._fit_margin_mib = llama_fit_margin_mib(budget)
        log_budget(
            model_config, budget, "no -fitt" if self._fit_margin_mib is None else f"-fitt {self._fit_margin_mib}"
        )
        merged = recommend_and_merge(model_config, hw, budget, user_overrides)
        self.config = user_config.model_copy(update=merged)

        self._server: ServerProcess | None = None
        self._socket: str | None = None
        self._client: httpx.AsyncClient | None = None
        # Each slot's context as llama-server reports it in /props, the configured n_ctx until then.
        self._slot_ctx: int | None = self.config.n_ctx

    def shutdown(self) -> None:
        if self._server is not None:
            self._server.stop()
            self._server = None
        if self._socket is not None:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(self._socket)
            self._socket = None
        if self._client is not None:
            client, self._client = self._client, None
            close_client(client)

    def __del__(self):
        with contextlib.suppress(BaseException):
            self.shutdown()

    async def start(self) -> None:
        binary = os.environ.get("MSHIP_LLAMA_SERVER_BIN")
        if not binary or not os.path.isfile(binary):
            raise ValueError(
                f"llama_server deployment '{self.model_config.name}' requires MSHIP_LLAMA_SERVER_BIN "
                f"to point at a llama-server executable; got {binary!r}. The node's start log says why the bootstrapper "
                f"set none, and `mship bootstrap --{current_variant()}` provisions one. From source, see "
                "docs/development.md."
            )

        model_path = self.model_config._resolved_path
        if not model_path:
            raise ValueError(
                f"LlamaServer deployment '{self.model_config.name}' is missing a resolved model path. "
                f"Check driver logs for resolution errors."
            )

        logger.info("Starting llama-server for model: %s", self.model_config.name)
        try:
            await self._launch(binary, model_path)
            await self._wait_healthy()
        except Exception:
            self.shutdown()
            raise

        assert self._socket is not None
        assert self._server is not None
        self._server.watch()
        self._client = httpx.AsyncClient(
            transport=httpx.AsyncHTTPTransport(uds=self._socket),
            base_url="http://llama-server",
            timeout=httpx.Timeout(timeout=None, connect=10.0),
        )

    async def _launch(self, binary: str, model_path: str) -> None:
        self._socket = os.path.join(session_socket_dir(), f"llama-{secrets.token_hex(4)}.sock")

        args = [
            binary,
            "serve",
            "--host",
            self._socket,
            *serve_args(model_path, self.model_config, self.config, self._fit_margin_mib),
        ]

        self._server = ServerProcess("llama-server", self.model_config.name, self.backend_died)
        await self._server.launch(args, env=llama_cpp_env())

    async def _wait_healthy(self) -> None:
        assert self._server is not None
        assert self._socket is not None
        async with httpx.AsyncClient(
            transport=httpx.AsyncHTTPTransport(uds=self._socket),
            base_url="http://llama-server",
        ) as probe:
            await self._server.wait_healthy(probe, "/health", _STARTUP_TIMEOUT_S)
            logger.info("llama-server healthy for '%s' on %s", self.model_config.name, self._socket)
            await self._read_deployed_context(probe)

    async def _read_deployed_context(self, probe: httpx.AsyncClient) -> None:
        try:
            resp = await probe.get("/props", timeout=5.0)
            resp.raise_for_status()
            props = resp.json()
            n_ctx = props.get("default_generation_settings", {}).get("n_ctx")
            logger.info(
                "deployed context for '%s': n_ctx=%s total_slots=%s",
                self.model_config.name,
                n_ctx,
                props.get("total_slots"),
            )
            if isinstance(n_ctx, int) and n_ctx > 0:
                self._slot_ctx = n_ctx
        except (httpx.HTTPError, ValueError, AttributeError):
            logger.warning("could not read deployed context from /props for '%s'", self.model_config.name)

    async def warmup(self) -> None:
        if self.model_config.usecase == ModelUsecase.embed:
            logger.info("Warming up llama-server embedding model: %s", self.model_config.name)
            request = EmbeddingRequest(
                model=self.model_config.name,
                input="warmup",
            )
            result = await self.create_embedding(request, RawRequestProxy(None, {}))
            if isinstance(result, ErrorResponse):
                logger.warning("warmup embedding failed for '%s': %s", self.model_config.name, result.error.message)
            else:
                logger.info("warmup embedding done for %s", self.model_config.name)
            return

        logger.info("Warming up llama-server chat model: %s", self.model_config.name)
        request = ChatCompletionRequest(
            model=self.model_config.name,
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=1,
        )
        result = await self.create_chat_completion(request, RawRequestProxy(None, {}))
        if isinstance(result, ErrorResponse):
            logger.warning("warmup chat failed for '%s': %s", self.model_config.name, result.error.message)
        else:
            logger.info("warmup chat done for %s", self.model_config.name)

    async def create_embedding(
        self, request: EmbeddingRequest, raw_request: RawRequestProxy
    ) -> ErrorResponse | EmbeddingResponse:
        if self._client is None:
            return await super().create_embedding(request, raw_request)

        request_id = f"embd-{base_request_id(raw_request)}"
        logger.info("embedding request %s", request_id)

        payload = request.model_dump(exclude_none=True, exclude={"model"})
        payload["model"] = self.model_config.name

        try:
            return await self.run_cancellable(self._send_embedding(payload, request_id), raw_request)
        except ClientDisconnectedError:
            logger.info("embedding request %s aborted: client disconnected", request_id)
            return create_error_response("Client disconnected")

    async def _send_embedding(self, payload: dict[str, Any], request_id: str) -> ErrorResponse | EmbeddingResponse:
        assert self._client is not None
        try:
            resp = await self._client.post("/v1/embeddings", json=payload)
            resp.raise_for_status()
        except httpx.HTTPStatusError as e:
            detail = _extract_error_detail(e.response)
            logger.warning("embedding request %s failed: %s", request_id, detail)
            return create_error_response(detail, status_code=e.response.status_code)
        except httpx.HTTPError as e:
            logger.warning("embedding request %s failed: %s", request_id, e)
            return create_error_response(f"llama-server request failed: {e}", status_code=502)

        data = _parse_json_object(resp)
        logger.log(TRACE, "embedding response %s: %s", request_id, data)
        if data is None:
            logger.warning("embedding request %s returned a malformed response: %s", request_id, resp.text)
            return create_error_response("llama-server returned a malformed response", status_code=502)
        if "error" in data:
            error_data = data["error"] or {}
            message = error_data.get("message") if isinstance(error_data, dict) else str(error_data)
            logger.warning("embedding request %s failed with inline error: %s", request_id, message)
            return create_error_response(message or "Unknown error returned from llama-server", status_code=502)
        return _project_embedding_response(data, model_name=self.model_config.name)

    async def _prepare_chat(
        self, request: ChatCompletionRequest, raw_request: RawRequestProxy
    ) -> ErrorResponse | dict[str, Any]:
        if self._client is None:
            return await super()._prepare_chat(request, raw_request)

        request_id = f"chat-{base_request_id(raw_request)}"
        logger.info("chat completion request %s: stream=%s", request_id, request.stream)
        logger.log(
            TRACE,
            "chat request %s: messages=%s tools=%s tool_choice=%s",
            request_id,
            request.messages,
            request.tools,
            request.tool_choice,
        )

        supports_image = bool(self.config.mmproj)
        try:
            messages = normalize_chat_messages(request.messages, supports_image=supports_image, supports_audio=False)
        except UnsupportedContentError as e:
            logger.warning("chat request %s rejected: %s", request_id, e)
            return create_error_response(e)

        return _build_payload(
            request,
            messages,
            model_name=self.model_config.name,
            reasoning_budget=self.config.reasoning_budget,
            reasoning_preserve=self.config.reasoning_preserve,
        )

    async def _create_chat_completion_no_stream(
        self, request: ChatCompletionRequest, prepared: dict[str, Any], raw_request: RawRequestProxy
    ) -> ErrorResponse | ChatCompletionResponse:
        request_id = f"chat-{base_request_id(raw_request)}"
        try:
            return await self.run_cancellable(self._send_chat_completion(prepared, request_id), raw_request)
        except ClientDisconnectedError:
            logger.info("chat request %s aborted: client disconnected", request_id)
            return create_error_response("Client disconnected")

    async def _send_chat_completion(
        self, payload: dict[str, Any], request_id: str
    ) -> ErrorResponse | ChatCompletionResponse:
        data = await self._post_chat(payload, request_id)
        if isinstance(data, ErrorResponse):
            return data
        return _project_chat_response(data, model_name=self.model_config.name, request_id=request_id)

    async def _prepare_responses(
        self, request: ResponsesRequest, raw_request: RawRequestProxy
    ) -> ErrorResponse | dict[str, Any]:
        if self._client is None:
            return await super()._prepare_responses(request, raw_request)

        try:
            chat_request = responses_request_to_chat(request)
        except UnsupportedResponsesFeatureError as e:
            return create_error_response(e)
        except ValidationError as e:
            return responses_validation_error(e)

        request_id = f"resp-{base_request_id(raw_request)}"
        logger.log(
            TRACE,
            "responses request %s: messages=%s tools=%s tool_choice=%s",
            request_id,
            chat_request.messages,
            chat_request.tools,
            chat_request.tool_choice,
        )
        supports_image = bool(self.config.mmproj)
        try:
            messages = normalize_chat_messages(
                chat_request.messages, supports_image=supports_image, supports_audio=False
            )
        except UnsupportedContentError as e:
            logger.warning("responses request %s rejected: %s", request_id, e)
            return create_error_response(e)

        if request.truncation == "auto":

            async def _count_tokens(msgs: list[dict]) -> int:
                assert self._client is not None
                payload = _build_payload(
                    chat_request,
                    msgs,
                    model_name=self.model_config.name,
                    reasoning_budget=self.config.reasoning_budget,
                    reasoning_preserve=self.config.reasoning_preserve,
                )
                body = {k: payload[k] for k in ("messages", "tools", "chat_template_kwargs") if k in payload}
                rendered = await self._client.post("/apply-template", json=body)
                rendered.raise_for_status()
                counted = await self._client.post("/tokenize", json={"content": rendered.json()["prompt"]})
                counted.raise_for_status()
                return len(counted.json()["tokens"])

            if self._slot_ctx is None:
                logger.warning("responses request %s: truncation skipped (context size unknown)", request_id)
            else:
                budget = self._slot_ctx - (request.max_output_tokens or 0)
                try:
                    messages = await truncate_messages_to_fit(messages, budget, _count_tokens)
                except (httpx.HTTPError, ValueError, KeyError, TypeError) as e:
                    logger.warning("responses request %s: truncation skipped (%s)", request_id, e)

        chat_request.stream = bool(request.stream)
        return _build_payload(
            chat_request,
            messages,
            model_name=self.model_config.name,
            reasoning_budget=self.config.reasoning_budget,
            reasoning_preserve=self.config.reasoning_preserve,
        )

    async def _create_response_no_stream(
        self, request: ResponsesRequest, prepared: dict[str, Any], raw_request: RawRequestProxy
    ) -> ErrorResponse | ResponseObject:
        request_id = f"resp-{base_request_id(raw_request)}"
        try:
            return await self.run_cancellable(self._send_response(prepared, request, request_id), raw_request)
        except ClientDisconnectedError:
            logger.info("responses request %s aborted: client disconnected", request_id)
            return create_error_response("Client disconnected")

    async def _send_response(
        self, payload: dict[str, Any], request: ResponsesRequest, request_id: str
    ) -> ErrorResponse | ResponseObject:
        data = await self._post_chat(payload, request_id)
        if isinstance(data, ErrorResponse):
            return data
        return _project_response(data, request, model_name=self.model_config.name)

    async def _post_chat(self, payload: dict[str, Any], request_id: str) -> ErrorResponse | dict:
        """POST `/v1/chat/completions` and return the parsed JSON body, or an `ErrorResponse`."""
        assert self._client is not None
        try:
            resp = await self._client.post("/v1/chat/completions", json=payload)
            resp.raise_for_status()
        except httpx.HTTPStatusError as e:
            detail = _extract_error_detail(e.response)
            logger.warning("chat request %s failed: %s", request_id, detail)
            return create_error_response(detail, status_code=e.response.status_code)
        except httpx.HTTPError as e:
            logger.warning("chat request %s failed: %s", request_id, e)
            return create_error_response(f"llama-server request failed: {e}", status_code=502)

        data = _parse_json_object(resp)
        logger.log(TRACE, "chat response %s: %s", request_id, data)
        if data is None:
            logger.warning("chat request %s returned a malformed response: %s", request_id, resp.text)
            return create_error_response("llama-server returned a malformed response", status_code=502)
        if "error" in data:
            error_data = data["error"] or {}
            message = error_data.get("message") if isinstance(error_data, dict) else str(error_data)
            logger.warning("chat request %s failed with inline error: %s", request_id, message)
            return create_error_response(message or "Unknown error returned from llama-server", status_code=502)
        reasoning = [(choice.get("message") or {}).get("reasoning_content") for choice in data.get("choices", [])]
        await _add_reasoning_tokens(self._client, data, reasoning, request_id)
        if timings := data.get("timings"):
            _report_timings(self.model_config.name, request_id, timings)
        return data

    async def _create_chat_completion_stream(
        self, request: ChatCompletionRequest, prepared: dict[str, Any], raw_request: RawRequestProxy
    ) -> ErrorResponse | AsyncGenerator[str, None]:
        request_id = f"chat-{base_request_id(raw_request)}"
        upstream = await self._open_stream(prepared, request_id, raw_request)
        if isinstance(upstream, ErrorResponse):
            return upstream
        return self._relay_chat_stream(upstream, request_id, raw_request)

    async def _open_stream(
        self, payload: dict[str, Any], request_id: str, raw_request: RawRequestProxy
    ) -> ErrorResponse | httpx.Response:
        """Send a streamed request and wait for llama-server's status, which it sends before reading the prompt.
        A request it refuses comes back as an `ErrorResponse`, so the client gets an HTTP error rather than a
        stream that fails at once."""
        assert self._client is not None
        try:
            return await self.run_cancellable(_send_stream_request(self._client, payload, request_id), raw_request)
        except ClientDisconnectedError:
            logger.info("chat request %s aborted: client disconnected", request_id)
            return create_error_response("Client disconnected")
        except _LlamaServerStreamError as e:
            return create_error_response(str(e), status_code=e.status_code)
        except httpx.HTTPError as e:
            logger.warning("chat request %s failed: %s", request_id, e)
            return create_error_response(f"llama-server request failed: {e}", err_type="api_error", status_code=502)

    async def _relay_chat_stream(
        self, upstream: httpx.Response, request_id: str, raw_request: RawRequestProxy
    ) -> AsyncGenerator[str, None]:
        """Race the llama-server SSE stream against the client's disconnect signal.

        Ray Serve gives replicas no automatic disconnect propagation across the
        process boundary, so without this a gone client would leave `_stream_chat_completion_body`
        (and its `httpx` stream against llama-server) running to completion,
        holding a `--parallel` slot until the response finishes on its own.
        """
        stream = self._stream_chat_completion_body(upstream, request_id, raw_request)
        try:
            async for chunk in self.run_cancellable_stream(stream, raw_request):
                yield chunk
        except ClientDisconnectedError:
            logger.info("chat request %s aborted: client disconnected", request_id)
            return

    async def _stream_chat_completion_body(
        self, upstream: httpx.Response, request_id: str, raw_request: RawRequestProxy
    ) -> AsyncGenerator[str, None]:
        assert self._client is not None
        trace = logger.isEnabledFor(TRACE)
        buffered: list[str] = []
        stream = _raw_stream_chunks(self._client, upstream, model_name=self.model_config.name, request_id=request_id)
        try:
            async for chunk in self._observe_first_token(stream, raw_request):
                if trace:
                    for choice in chunk.choices:
                        if choice.delta.content:
                            buffered.append(choice.delta.content)
                yield encode_chat_sse_chunk(chunk)
            yield "data: [DONE]\n\n"
        except _LlamaServerStreamError as e:
            yield encode_error_sse(create_error_response(str(e), status_code=e.status_code))
            yield "data: [DONE]\n\n"
        except httpx.HTTPError as e:
            logger.warning("chat request %s failed mid-stream: %s", request_id, e)
            yield encode_error_sse(
                create_error_response(f"llama-server request failed: {e}", err_type="api_error", status_code=502)
            )
            yield "data: [DONE]\n\n"
        finally:
            if trace:
                logger.log(TRACE, "chat response %s (stream): %r", request_id, "".join(buffered))

    async def _create_response_stream(
        self,
        request: ResponsesRequest,
        prepared: dict[str, Any],
        raw_request: RawRequestProxy,
        *,
        response_id: str | None = None,
    ) -> ErrorResponse | AsyncGenerator[dict[str, Any], None]:
        """Native streaming Responses path: feeds `BaseInfer._stream_responses` directly
        from `_raw_stream_chunks`'s typed chunks, same source `_stream_chat_completion_body`
        uses — no chat SSE text round trip."""
        assert self._client is not None
        request_id = f"resp-{base_request_id(raw_request)}"
        upstream = await self._open_stream(prepared, request_id, raw_request)
        if isinstance(upstream, ErrorResponse):
            return upstream
        stream = _raw_stream_chunks(self._client, upstream, model_name=self.model_config.name, request_id=request_id)
        chunks = self.run_cancellable_stream(stream, raw_request)
        return self._stream_responses(
            request,
            chunks,
            request_id=request_id,
            raw_request=raw_request,
            client_error=_llama_stream_error,
            response_id=response_id,
        )


# ---------------------------------------------------------------------------
# Request / response projection — never relay llama-server's JSON verbatim,
# it's `extra="allow"`-shaped and would leak extension fields (e.g. `timings`).
# ---------------------------------------------------------------------------


def _build_payload(
    request: ChatCompletionRequest,
    messages: list[dict],
    *,
    model_name: str,
    reasoning_budget: int | None,
    reasoning_preserve: bool | None,
) -> dict[str, Any]:
    # If request.logprobs is True, we want to forward logprobs and top_logprobs (if > 0) to llama-server.
    exclude_fields = {"messages", "model", "logprobs", "top_logprobs", "timings_per_token"}
    payload = request.model_dump(exclude_none=True, exclude=exclude_fields)
    payload["messages"] = [
        {("reasoning_content" if key == "reasoning" else key): value for key, value in message.items()}
        for message in messages
    ]
    payload["model"] = model_name

    if request.logprobs:
        payload["logprobs"] = True
        if request.top_logprobs is not None and request.top_logprobs > 0:
            payload["top_logprobs"] = request.top_logprobs

    if reasoning_budget is not None:
        for key in ("thinking_budget_tokens", "reasoning_budget_tokens"):
            value = payload.get(key)
            if isinstance(value, int | float) and value >= 0:
                payload[key] = min(value, reasoning_budget)

    if reasoning_preserve is None:
        kwargs = payload.get("chat_template_kwargs", {})
        if isinstance(kwargs, dict):
            payload["chat_template_kwargs"] = {"preserve_reasoning": None, **kwargs}

    return payload


def _parse_json_object(response: httpx.Response) -> dict | None:
    """Parse a response body as JSON, returning None if it isn't a JSON object."""
    try:
        data = response.json()
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _extract_error_detail(response: httpx.Response) -> str:
    try:
        data = response.json()
        error = data.get("error")
        if isinstance(error, dict) and error.get("message"):
            return str(error["message"])
        if isinstance(error, str):
            return error
    except Exception:
        pass
    return response.text or f"HTTP {response.status_code}"


def _project_tool_calls(raw_tool_calls: list[dict] | None) -> list[ToolCall]:
    tool_calls = []
    for tc in raw_tool_calls or []:
        function = tc.get("function") or {}
        tool_calls.append(
            ToolCall(
                id=tc.get("id") or f"chatcmpl-tool-{random_uuid()}",
                type="function",
                function=FunctionCall(name=function.get("name", ""), arguments=function.get("arguments", "")),
            )
        )
    return tool_calls


def _report_timings(model_name: str, request_id: str, timings: dict) -> None:
    """`prompt_n` counts only the prompt tokens llama-server read; `cache_n` the ones it reused."""
    cached = timings.get("cache_n", 0) or 0
    EngineRequestStats(
        prompt_tokens=(timings.get("prompt_n", 0) or 0) + cached,
        cached_tokens=cached,
        generated_tokens=timings.get("predicted_n", 0) or 0,
        prompt_seconds=_ms_to_seconds(timings.get("prompt_ms")),
        generation_seconds=_ms_to_seconds(timings.get("predicted_ms")),
    ).report(model_name, "llama_server", request_id)


def _ms_to_seconds(value: Any) -> float | None:
    return value / 1000 if isinstance(value, int | float) else None


def _project_usage(raw_usage: dict | None) -> UsageInfo:
    usage = raw_usage or {}
    reasoning_tokens = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    cached_tokens = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    return UsageInfo(
        prompt_tokens=usage.get("prompt_tokens", 0) or 0,
        completion_tokens=usage.get("completion_tokens", 0) or 0,
        total_tokens=usage.get("total_tokens", 0) or 0,
        prompt_tokens_details=PromptTokenUsageInfo(cached_tokens=cached_tokens) if cached_tokens is not None else None,
        completion_tokens_details=CompletionTokenUsageInfo(reasoning_tokens=reasoning_tokens)
        if reasoning_tokens is not None
        else None,
    )


async def _add_reasoning_tokens(
    client: httpx.AsyncClient, data: dict, reasoning: list[str | None], request_id: str
) -> None:
    texts = [text for text in reasoning if text]
    if not texts:
        return
    try:
        resp = await client.post("/tokenize", json={"content": texts})
        resp.raise_for_status()
        data.setdefault("usage", {})["completion_tokens_details"] = {"reasoning_tokens": len(resp.json()["tokens"])}
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as e:
        logger.warning("request %s: reasoning tokens not counted: %s", request_id, e)


def _parsed_choices_from_data(
    data: dict,
) -> tuple[list[ParsedChatOutput], list[str | None], list[ChatCompletionLogProbs | None]]:
    """Parse every `choices[]` entry in a llama-server response into `ParsedChatOutput`.

    Shared by both `/v1/chat/completions` and `/v1/responses` projection —
    llama-server's own parsers already did the reasoning/tool-call parsing,
    this just extracts it into modelship's loader-agnostic DTO.
    """
    choices: list[ParsedChatOutput] = []
    finish_reasons: list[str | None] = []
    logprobs_list: list[ChatCompletionLogProbs | None] = []
    for choice in data.get("choices", []):
        message = choice.get("message") or {}
        dto = ParsedChatOutput(
            content=message.get("content"),
            reasoning=message.get("reasoning_content"),
            tool_calls=_project_tool_calls(message.get("tool_calls")),
        )
        choices.append(dto)
        finish_reasons.append(choice.get("finish_reason") or "stop")

        choice_logprobs = None
        if choice.get("logprobs") is not None:
            try:
                choice_logprobs = ChatCompletionLogProbs.model_validate(choice.get("logprobs"))
            except Exception as e:
                logger.warning("Failed to validate choice logprobs: %s", e)
        logprobs_list.append(choice_logprobs)

    return choices, finish_reasons, logprobs_list


def _project_chat_response(data: dict, *, model_name: str, request_id: str) -> ChatCompletionResponse:
    choices, finish_reasons, logprobs_list = _parsed_choices_from_data(data)
    return build_from_parsed(
        request_id=data.get("id") or request_id,
        model_name=model_name,
        choices=choices,
        usage=_project_usage(data.get("usage")),
        finish_reasons=finish_reasons,
        created=data.get("created"),
        logprobs=logprobs_list,
    )


def _project_response(data: dict, request: ResponsesRequest, *, model_name: str) -> ResponseObject:
    choices, finish_reasons, _logprobs_list = _parsed_choices_from_data(data)
    parsed = choices[0] if choices else ParsedChatOutput(content=None, reasoning=None)
    return build_response_from_parsed(
        parsed,
        request,
        usage=_project_usage(data.get("usage")),
        finish_reason=finish_reasons[0] if finish_reasons else None,
        model=model_name,
    )


def _project_stream_chunk(data: dict, *, model_name: str, request_id: str) -> ChatCompletionStreamResponse:
    choices = []
    for choice in data.get("choices", []):
        delta = choice.get("delta") or {}
        tool_calls = []
        for i, tc in enumerate(delta.get("tool_calls") or []):
            function = tc.get("function") or {}
            tool_calls.append(
                DeltaToolCall(
                    index=tc.get("index", i),
                    id=tc.get("id"),
                    type="function" if tc.get("type", "function") == "function" else None,
                    function=DeltaFunctionCall(name=function.get("name"), arguments=function.get("arguments")),
                )
            )

        choice_logprobs = None
        if choice.get("logprobs") is not None:
            try:
                choice_logprobs = ChatCompletionLogProbs.model_validate(choice.get("logprobs"))
            except Exception as e:
                logger.warning("Failed to validate stream choice logprobs: %s", e)

        choices.append(
            ChatCompletionResponseStreamChoice(
                index=choice.get("index", 0),
                delta=DeltaMessage(
                    role=delta.get("role"),
                    content=delta.get("content"),
                    reasoning=delta.get("reasoning_content"),
                    tool_calls=tool_calls or None,
                ),
                logprobs=choice_logprobs,
                finish_reason=choice.get("finish_reason"),
            )
        )
    return ChatCompletionStreamResponse(
        id=data.get("id") or request_id,
        model=model_name,
        choices=choices,
        usage=_project_usage(data["usage"]) if data.get("usage") else None,
    )


class _LlamaServerStreamError(Exception):
    """A llama-server streaming request failed: refused with an HTTP error status, or failed after it started.

    Raised generically so both the chat and Responses streaming wrappers can
    encode it in their own wire format (chat SSE error chunk vs a Responses
    `response.failed` event).
    """

    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.status_code = status_code


def _llama_stream_error(exc: Exception) -> str | None:
    if isinstance(exc, _LlamaServerStreamError) and exc.status_code < 500:
        return str(exc)
    return None


async def _send_stream_request(client: httpx.AsyncClient, payload: dict[str, Any], request_id: str) -> httpx.Response:
    """Send a streamed chat request and return the response once its status arrives, still unread. Raises
    `_LlamaServerStreamError` for an HTTP error status; `httpx.HTTPError` propagates for a transport failure."""
    response = await client.send(client.build_request("POST", "/v1/chat/completions", json=payload), stream=True)
    if response.is_error:
        try:
            await response.aread()
        finally:
            await response.aclose()
        detail = _extract_error_detail(response)
        logger.warning("chat request %s failed: %s", request_id, detail)
        raise _LlamaServerStreamError(detail, response.status_code)
    return response


async def _raw_stream_chunks(
    client: httpx.AsyncClient, resp: httpx.Response, *, model_name: str, request_id: str
) -> AsyncGenerator[ChatCompletionStreamResponse, None]:
    """Yield typed chunks from a stream `_send_stream_request` opened, and close it.

    Shared by `_stream_chat_completion_body` (chat) and `_create_response_stream`
    (Responses) — both need the same parsed chunks, just encoded differently.
    Raises `_LlamaServerStreamError` for an inline `error` field; `httpx.HTTPError`
    propagates uncaught for transport-level failures. `client` counts reasoning tokens.
    """
    try:
        done = False
        reasoning: dict[int, list[str]] = {}
        async for line in resp.aiter_lines():
            if not line.startswith("data:"):
                continue
            data_str = line[len("data:") :].strip()
            if data_str == "[DONE]":
                # Returning here leaves the chunked body unfinished, so httpx
                # discards the connection instead of reusing it.
                done = True
                continue
            if done:
                continue
            try:
                data = json.loads(data_str)
            except json.JSONDecodeError:
                logger.warning("chat request %s: unparseable stream chunk: %r", request_id, data_str)
                continue
            if not isinstance(data, dict):
                logger.warning("chat request %s: skipping non-object stream chunk: %r", request_id, data)
                continue
            if "error" in data:
                error_data = data["error"] or {}
                message = error_data.get("message") if isinstance(error_data, dict) else str(error_data)
                status = error_data.get("code") if isinstance(error_data, dict) else None
                logger.warning("chat request %s failed mid-stream with error: %s", request_id, message)
                raise _LlamaServerStreamError(
                    message or "Unknown mid-stream error from llama-server", status if isinstance(status, int) else 500
                )
            if timings := data.get("timings"):
                _report_timings(model_name, request_id, timings)
            if data.get("usage"):
                await _add_reasoning_tokens(client, data, ["".join(parts) for parts in reasoning.values()], request_id)
            chunk = _project_stream_chunk(data, model_name=model_name, request_id=request_id)
            for choice in chunk.choices:
                if choice.delta.reasoning:
                    reasoning.setdefault(choice.index, []).append(choice.delta.reasoning)
            yield chunk
    finally:
        await resp.aclose()


def _project_embedding_response(data: dict, *, model_name: str) -> EmbeddingResponse:
    raw_data_list = data.get("data", [])
    projected_data = []
    for item in raw_data_list:
        projected_data.append(
            EmbeddingResponseData(
                index=item.get("index", 0), embedding=item.get("embedding", []), object=item.get("object", "embedding")
            )
        )
    usage = _project_usage(data.get("usage"))
    created = data.get("created")
    if created is None:
        created = int(time.time())
    return EmbeddingResponse(
        id=data.get("id") or f"embd-{random_uuid()}",
        object=data.get("object", "list"),
        created=created,
        model=model_name,
        data=projected_data,
        usage=usage,
    )
