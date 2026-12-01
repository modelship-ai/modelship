import os
import time
import traceback
from collections.abc import AsyncGenerator
from typing import Any

import ray
from ray import serve

from modelship.deploy.deploy_leases import DeployLeaseError, wait_for_deploy_lease
from modelship.deploy.request_router import AffinityRouter, Routing, StickyRouter
from modelship.infer.base_infer import BaseInfer
from modelship.infer.deployment_base import DeploymentBase
from modelship.infer.infer_config import ModelLoader, ModelshipModelConfig, ModelUsecase, RawRequestProxy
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
from modelship.utils.sources import ModelDownloadError
from modelship.utils.variant import current_variant

logger = get_logger("infer.deployment")


async def _report_load_failure(config: ModelshipModelConfig, reason: str, fatal: bool, refused: bool = False) -> None:
    """Reports the failed load to the deploy coordinator, awaited so a sizing refusal (*refused*) is recorded
    before Serve sees the replica die."""
    try:
        from modelship.deploy.deploy_coordinator import find_coordinator

        if (coordinator := find_coordinator()) is None:
            logger.error("No deploy coordinator to report the load failure of '%s' to", config.name)
        else:
            context = serve.get_replica_context()
            await coordinator.report_load_failure.remote(
                context.app_name, config.loader.value, reason, fatal, context.replica_id.unique_id, refused
            )
    except Exception:
        logger.exception("Failed to report the load failure of '%s' to the deploy coordinator", config.name)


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
            await _report_load_failure(config, str(e), fatal=False)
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
            await _report_load_failure(config, reason, fatal=True, refused=isinstance(e, ModelNotSizedError))

            raise RuntimeError(err_msg) from e

    def __del__(self):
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

    async def generate(
        self,
        request: ChatCompletionRequest,
        request_headers: dict[str, str],
        disconnect_registry: Any,
        request_id: str | None = None,
        identity: str | None = None,
    ):
        self._set_request_id(request_id)
        self._set_identity(identity)
        proxy = RawRequestProxy(disconnect_registry, request_headers, request_id, identity)
        start = time.monotonic()
        result = await self.infer.create_chat_completion(request, proxy)
        if isinstance(result, AsyncGenerator):
            # Streaming: tokens are produced lazily while we iterate, so observe
            # after the generator drains (try/finally also captures a mid-stream
            # client disconnect / cancellation).
            try:
                async for chunk in result:
                    yield client_safe(chunk)
            finally:
                GENERATION_DURATION_SECONDS.observe(time.monotonic() - start, tags={"model": self.config.name})
        else:
            GENERATION_DURATION_SECONDS.observe(time.monotonic() - start, tags={"model": self.config.name})
            yield client_safe(result)

    async def respond(
        self,
        request: ResponsesRequest,
        request_headers: dict[str, str],
        disconnect_registry: Any,
        request_id: str | None = None,
        identity: str | None = None,
        response_id: str | None = None,
    ):
        self._set_request_id(request_id)
        self._set_identity(identity)
        proxy = RawRequestProxy(disconnect_registry, request_headers, request_id, identity)
        start = time.monotonic()
        result = await self.infer.create_response(request, proxy, response_id=response_id)
        if isinstance(result, AsyncGenerator):
            try:
                async for chunk in result:
                    yield client_safe(chunk)
            finally:
                GENERATION_DURATION_SECONDS.observe(time.monotonic() - start, tags={"model": self.config.name})
        else:
            GENERATION_DURATION_SECONDS.observe(time.monotonic() - start, tags={"model": self.config.name})
            yield client_safe(result)

    async def embed(
        self,
        request: EmbeddingRequest,
        request_headers: dict[str, str],
        disconnect_registry: Any,
        request_id: str | None = None,
        identity: str | None = None,
    ):
        self._set_request_id(request_id)
        self._set_identity(identity)
        proxy = RawRequestProxy(disconnect_registry, request_headers, request_id, identity)
        start = time.monotonic()
        result = await self.infer.create_embedding(request, proxy)
        EMBEDDING_DURATION_SECONDS.observe(time.monotonic() - start, tags={"model": self.config.name})
        if isinstance(result, AsyncGenerator):
            async for chunk in result:
                yield client_safe(chunk)
        else:
            yield client_safe(result)

    async def stt_capabilities(self) -> SttCapabilities | None:
        """What this model can do as speech to text; None when it doesn't transcribe."""
        return await self.infer.stt_capabilities()

    async def transcribe(
        self,
        audio_data: bytes,
        request: TranscriptionRequest,
        request_headers: dict[str, str],
        disconnect_registry: Any,
        request_id: str | None = None,
        identity: str | None = None,
    ):
        self._set_request_id(request_id)
        self._set_identity(identity)
        proxy = RawRequestProxy(disconnect_registry, request_headers, request_id, identity)
        start = time.monotonic()
        result = await self.infer.create_transcription(audio_data, request, proxy)
        TRANSCRIPTION_DURATION_SECONDS.observe(time.monotonic() - start, tags={"model": self.config.name})
        if isinstance(result, AsyncGenerator):
            async for chunk in result:
                yield client_safe(chunk)
        else:
            yield client_safe(result)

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
        return client_safe(await self.infer.transcribe_finish(key, pcm, rate, options))

    async def transcribe_close(self, key: str) -> None:
        await self.infer.transcribe_close(key)

    async def translate(
        self,
        audio_data: bytes,
        request: TranslationRequest,
        request_headers: dict[str, str],
        disconnect_registry: Any,
        request_id: str | None = None,
        identity: str | None = None,
    ):
        self._set_request_id(request_id)
        self._set_identity(identity)
        proxy = RawRequestProxy(disconnect_registry, request_headers, request_id, identity)
        start = time.monotonic()
        result = await self.infer.create_translation(audio_data, request, proxy)
        TRANSCRIPTION_DURATION_SECONDS.observe(time.monotonic() - start, tags={"model": self.config.name})
        if isinstance(result, AsyncGenerator):
            async for chunk in result:
                yield client_safe(chunk)
        else:
            yield client_safe(result)

    async def speak(
        self,
        request: SpeechRequest,
        request_headers: dict[str, str],
        disconnect_registry: Any,
        request_id: str | None = None,
        identity: str | None = None,
    ):
        self._set_request_id(request_id)
        self._set_identity(identity)
        proxy = RawRequestProxy(disconnect_registry, request_headers, request_id, identity)
        start = time.monotonic()
        result = await self.infer.create_speech(request, proxy)
        TTS_GENERATION_DURATION_SECONDS.observe(time.monotonic() - start, tags={"model": self.config.name})
        if isinstance(result, AsyncGenerator):
            async for chunk in result:
                yield client_safe(chunk)
        else:
            yield client_safe(result)

    async def imagine(
        self,
        request: ImageGenerationRequest,
        request_headers: dict[str, str],
        disconnect_registry: Any,
        request_id: str | None = None,
        identity: str | None = None,
    ):
        self._set_request_id(request_id)
        self._set_identity(identity)
        proxy = RawRequestProxy(disconnect_registry, request_headers, request_id, identity)
        start = time.monotonic()
        result = await self.infer.create_image_generation(request, proxy)
        IMAGE_GENERATION_DURATION_SECONDS.observe(time.monotonic() - start, tags={"model": self.config.name})
        if isinstance(result, AsyncGenerator):
            async for chunk in result:
                yield client_safe(chunk)
        else:
            yield client_safe(result)

    async def edit_image(
        self,
        image_data: bytes,
        mask_data: bytes | None,
        request: ImageEditRequest,
        request_headers: dict[str, str],
        disconnect_registry: Any,
        request_id: str | None = None,
        identity: str | None = None,
    ):
        self._set_request_id(request_id)
        self._set_identity(identity)
        proxy = RawRequestProxy(disconnect_registry, request_headers, request_id, identity)
        start = time.monotonic()
        result = await self.infer.create_image_edit(image_data, mask_data, request, proxy)
        IMAGE_GENERATION_DURATION_SECONDS.observe(time.monotonic() - start, tags={"model": self.config.name})
        if isinstance(result, AsyncGenerator):
            async for chunk in result:
                yield client_safe(chunk)
        else:
            yield client_safe(result)

    async def vary_image(
        self,
        image_data: bytes,
        request: ImageVariationRequest,
        request_headers: dict[str, str],
        disconnect_registry: Any,
        request_id: str | None = None,
        identity: str | None = None,
    ):
        self._set_request_id(request_id)
        self._set_identity(identity)
        proxy = RawRequestProxy(disconnect_registry, request_headers, request_id, identity)
        start = time.monotonic()
        result = await self.infer.create_image_variation(image_data, request, proxy)
        IMAGE_GENERATION_DURATION_SECONDS.observe(time.monotonic() - start, tags={"model": self.config.name})
        if isinstance(result, AsyncGenerator):
            async for chunk in result:
                yield client_safe(chunk)
        else:
            yield client_safe(result)
