import os
import time
import traceback
from collections.abc import AsyncGenerator, Awaitable, Callable
from functools import partial
from typing import Any

import ray
from ray import serve

from modelship.deploy.deploy_leases import DeployLeaseError, wait_for_deploy_lease
from modelship.deploy.replica_reports import report_initialised, report_load_failure, report_stopping
from modelship.deploy.request_router import AffinityRouter, Routing, StickyRouter
from modelship.infer.base_infer import BaseInfer
from modelship.infer.deployment_base import DeploymentBase
from modelship.infer.infer_config import (
    CallContext,
    ModelLoader,
    ModelshipModelConfig,
    ModelUsecase,
    RawRequestProxy,
)
from modelship.infer.replica_errors import replica_errors
from modelship.infer.scope import CallerDiedError, Scope
from modelship.infer.sherpa_onnx.registry import is_streaming
from modelship.logging import configure_logging, get_logger
from modelship.metrics import (
    EMBEDDING_DURATION_SECONDS,
    GENERATION_DURATION_SECONDS,
    IMAGE_GENERATION_DURATION_SECONDS,
    TRANSCRIPTION_DURATION_SECONDS,
    TTS_GENERATION_DURATION_SECONDS,
    stamp_gateway,
)
from modelship.openai.protocol import (
    ChatCompletionRequest,
    EmbeddingRequest,
    ImageEditRequest,
    ImageGenerationRequest,
    ImageVariationRequest,
    ResponsesRequest,
    SpeechRequest,
    SttCapabilities,
    SttStreamOptions,
    TranscriptionRequest,
    TranslationRequest,
    client_safe,
)
from modelship.preflight import ModelNotSizedError
from modelship.utils import vulkan_probe
from modelship.utils.cache import reject_unset_cache_roots
from modelship.utils.loader_envs import current_env
from modelship.utils.sources import ModelDownloadError
from modelship.utils.variant import current_variant

logger = get_logger("infer.deployment")


@serve.deployment
class ModelDeployment(DeploymentBase):
    @classmethod
    def routing(cls, config: ModelshipModelConfig) -> Routing:
        if config.usecase == ModelUsecase.transcription:
            return Routing(StickyRouter, pins=("transcribe_push",), unpins=("transcribe_finish", "transcribe_close"))
        return Routing(AffinityRouter)

    async def __init__(self, config: ModelshipModelConfig):
        configure_logging()
        # MSHIP_GATEWAY_NAME is forwarded to this actor via runtime_env (see
        # actor_options), so the gateway tag is set without threading a param in.
        stamp_gateway(os.environ.get("MSHIP_GATEWAY_NAME", ""))
        self.config = config
        self.infer: BaseInfer
        logger.info("Loading '%s' in the %s environment", config.name, current_env())
        try:
            if current_variant() == "vulkan":
                slots = ray.get_runtime_context().get_accelerator_ids().get("GPU", [])
                os.environ["GGML_VK_VISIBLE_DEVICES"] = vulkan_probe.ggml_visible_devices(slots)
                logger.info("GPU slots %s -> GGML_VK_VISIBLE_DEVICES=%r", slots, os.environ["GGML_VK_VISIBLE_DEVICES"])
            reject_unset_cache_roots()
            # Must run before the loader is constructed: preflight (which
            # needs the model file on disk) runs synchronously inside a
            # loader's own __init__, so `_resolved_path` has to be populated
            # ahead of that, not lazily inside `infer.start()`.
            await BaseInfer.ensure_downloaded(config)

            # after the download, so a replica downloading holds no lease
            await wait_for_deploy_lease(config.name)
            if config.loader == ModelLoader.vllm:
                from modelship.infer.vllm.vllm_infer import VllmInfer

                self.infer = VllmInfer(config)
            elif config.loader == ModelLoader.diffusers:
                from modelship.infer.diffusers.diffusers_infer import DiffusersInfer

                self.infer = DiffusersInfer(config)
            elif config.loader == ModelLoader.llama_server:
                from modelship.infer.llama_server.llama_server_infer import LlamaServerInfer

                self.infer = LlamaServerInfer(config)
            elif config.loader == ModelLoader.stable_diffusion_cpp:
                from modelship.infer.stable_diffusion_cpp.stable_diffusion_cpp_infer import (
                    StableDiffusionCppInfer,
                )

                self.infer = StableDiffusionCppInfer(config)
            elif config.loader == ModelLoader.whispercpp:
                from modelship.infer.whispercpp.whispercpp_infer import WhispercppInfer

                self.infer = WhispercppInfer(config)
            elif config.loader == ModelLoader.sherpa_onnx and config.usecase == ModelUsecase.tts:
                from modelship.infer.sherpa_onnx.tts_infer import SherpaOnnxTtsInfer

                self.infer = SherpaOnnxTtsInfer(config)
            elif config.loader == ModelLoader.sherpa_onnx and is_streaming(config.model or ""):
                from modelship.infer.sherpa_onnx.streaming_stt_infer import SherpaOnnxStreamingSttInfer

                self.infer = SherpaOnnxStreamingSttInfer(config)
            elif config.loader == ModelLoader.sherpa_onnx:
                from modelship.infer.sherpa_onnx.stt_infer import SherpaOnnxSttInfer

                self.infer = SherpaOnnxSttInfer(config)

            await self.infer.start()
            await self.infer.warmup()
        except (ModelDownloadError, DeployLeaseError) as e:
            # Not reported as fatal, so the driver retries the deployment.
            self._graceful_teardown()
            logger.warning("Load failed for '%s', will be retried: %s", config.name, e)
            await report_load_failure(config.name, config.loader.value, str(e), fatal=False)
            raise
        except Exception as e:
            self._graceful_teardown()

            if isinstance(e, ModelNotSizedError):
                logger.error("Model '%s' %s", config.name, e)
                err_msg = f"model '{config.name}' {e}"
                reason = str(e)
            else:
                logger.exception("Engine init failed for '%s'", config.name)
                err_msg = f"{config.loader.value} engine init failed for '{config.name}': {e}"
                reason = f"{err_msg}\n{traceback.format_exc()}"
            refused = isinstance(e, ModelNotSizedError)
            await report_load_failure(config.name, config.loader.value, reason, fatal=True, refused=refused)

            raise RuntimeError(err_msg) from e
        await report_initialised(config.name)

    def __del__(self):
        # Serve calls this on every replica it stops, a loading one included.
        if config := getattr(self, "config", None):
            report_stopping(config.name)
        self._graceful_teardown()

    def _graceful_teardown(self) -> None:
        if infer := getattr(self, "infer", None):
            try:
                infer.shutdown()
            except Exception:
                logger.exception("Failed to shutdown infer for %s", self.config.name)

    @staticmethod
    def _set_request_id(request_id: str | None) -> None:
        from modelship.logging import request_id_var

        request_id_var.set(request_id)

    @staticmethod
    def _set_identity(identity: str | None) -> None:
        from modelship.logging import identity_var

        identity_var.set(identity)

    async def _serve(self, call: CallContext, run: Callable[[RawRequestProxy], Awaitable[Any]], duration: Any):
        """One handle call for *call*: *run* calls the loader with the client's request rebuilt in this replica, and
        its result is streamed back, a single result as one item. *duration* records how long the call took once
        its result is fully sent, a streamed one included. The call stops when a replica it came through dies, as
        it does when its caller cancels it."""
        self._set_request_id(call.request_id)
        self._set_identity(call.identity)
        start = time.monotonic()
        async with Scope(call.callers) as scope:
            with replica_errors():
                try:
                    result = await scope.run(run(call.proxy()))
                    if not isinstance(result, AsyncGenerator):
                        # recorded before the yield: a caller that has its one item needn't resume this generator
                        duration.observe(time.monotonic() - start, tags={"model": self.config.name})
                        yield client_safe(result)
                        return
                    try:
                        async for chunk in scope.stream(result):
                            yield client_safe(chunk)
                    finally:
                        duration.observe(time.monotonic() - start, tags={"model": self.config.name})
                except CallerDiedError as died:
                    logger.info("request %s stopped: %s", call.request_id, died)

    async def generate(self, request: ChatCompletionRequest, call: CallContext):
        run = partial(self.infer.create_chat_completion, request)
        async for item in self._serve(call, run, GENERATION_DURATION_SECONDS):
            yield item

    async def respond(self, request: ResponsesRequest, call: CallContext, response_id: str | None = None):
        run = partial(self.infer.create_response, request, response_id=response_id)
        async for item in self._serve(call, run, GENERATION_DURATION_SECONDS):
            yield item

    async def embed(self, request: EmbeddingRequest, call: CallContext):
        run = partial(self.infer.create_embedding, request)
        async for item in self._serve(call, run, EMBEDDING_DURATION_SECONDS):
            yield item

    async def stt_capabilities(self) -> SttCapabilities | None:
        """What this model can do as speech to text; None when it doesn't transcribe."""
        with replica_errors():
            return await self.infer.stt_capabilities()

    async def transcribe(self, audio_data: bytes, request: TranscriptionRequest, call: CallContext):
        run = partial(self.infer.create_transcription, audio_data, request)
        async for item in self._serve(call, run, TRANSCRIPTION_DURATION_SECONDS):
            yield item

    async def transcribe_push(
        self,
        key: str,
        pcm: bytes,
        rate: int,
        options: SttStreamOptions,
        request_id: str | None = None,
        identity: str | None = None,
    ):
        self._set_request_id(request_id)
        self._set_identity(identity)
        with replica_errors():
            return client_safe(await self.infer.transcribe_push(key, pcm, rate, options))

    async def transcribe_finish(
        self,
        key: str,
        pcm: bytes,
        rate: int,
        options: SttStreamOptions,
        request_id: str | None = None,
        identity: str | None = None,
    ):
        self._set_request_id(request_id)
        self._set_identity(identity)
        with replica_errors():
            return client_safe(await self.infer.transcribe_finish(key, pcm, rate, options))

    async def transcribe_close(self, key: str) -> None:
        with replica_errors():
            await self.infer.transcribe_close(key)

    async def translate(self, audio_data: bytes, request: TranslationRequest, call: CallContext):
        run = partial(self.infer.create_translation, audio_data, request)
        async for item in self._serve(call, run, TRANSCRIPTION_DURATION_SECONDS):
            yield item

    async def speak(self, request: SpeechRequest, call: CallContext):
        run = partial(self.infer.create_speech, request)
        async for item in self._serve(call, run, TTS_GENERATION_DURATION_SECONDS):
            yield item

    async def imagine(self, request: ImageGenerationRequest, call: CallContext):
        run = partial(self.infer.create_image_generation, request)
        async for item in self._serve(call, run, IMAGE_GENERATION_DURATION_SECONDS):
            yield item

    async def edit_image(
        self, image_data: bytes, mask_data: bytes | None, request: ImageEditRequest, call: CallContext
    ):
        run = partial(self.infer.create_image_edit, image_data, mask_data, request)
        async for item in self._serve(call, run, IMAGE_GENERATION_DURATION_SECONDS):
            yield item

    async def vary_image(self, image_data: bytes, request: ImageVariationRequest, call: CallContext):
        run = partial(self.infer.create_image_variation, image_data, request)
        async for item in self._serve(call, run, IMAGE_GENERATION_DURATION_SECONDS):
            yield item
