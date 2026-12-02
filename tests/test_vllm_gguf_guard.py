"""Driver preflight GGUF rules: the vllm loader rejects GGUF (0.24 dropped in-tree GGUF), llama_server requires it
(model and mmproj)."""

import re
from unittest.mock import patch

import pytest

from modelship.deploy.config import resolve_all_model_sources
from modelship.infer.infer_config import (
    ModelLoader,
    ModelshipConfig,
    ModelshipModelConfig,
    ModelUsecase,
)
from modelship.utils.sources import HfSource, LocalSource


def _make_cfg(**overrides) -> ModelshipModelConfig:
    base = {
        "name": "m",
        "model": "some/repo-GGUF:*Q4_K_M.gguf",
        "usecase": ModelUsecase.generate,
        "loader": ModelLoader.vllm,
    }
    base.update(overrides)
    return ModelshipModelConfig(**base)


# A single resolved .gguf file — driver knows the filename from the repo
# listing alone, no download needed for the guard to fire.
_GGUF_PIN = HfSource(
    repo="some/repo-GGUF",
    revision="deadbeef",
    filename="model-Q4_K_M.gguf",
    patterns=None,
    first_shard=None,
    total_bytes=None,
)
_SNAPSHOT_PIN = HfSource(
    repo="some/fp8-repo",
    revision="deadbeef",
    filename=None,
    patterns=["*.safetensors"],
    first_shard=None,
    total_bytes=None,
)


class TestVllmGgufGuard:
    def test_vllm_gguf_rejected(self):
        cfg = _make_cfg(loader=ModelLoader.vllm)
        with (
            patch("modelship.utils.sources.check_model_source", return_value=_GGUF_PIN),
            pytest.raises(ValueError, match="GGUF"),
        ):
            resolve_all_model_sources(ModelshipConfig(models=[cfg]))

    def test_llama_server_gguf_allowed(self):
        cfg = _make_cfg(loader=ModelLoader.llama_server, num_gpus=0)
        with patch("modelship.utils.sources.check_model_source", return_value=_GGUF_PIN):
            resolve_all_model_sources(ModelshipConfig(models=[cfg]))
        assert cfg._pinned_source == _GGUF_PIN
        assert _GGUF_PIN.resolves_to_gguf

    def test_vllm_non_gguf_allowed(self):
        cfg = _make_cfg(loader=ModelLoader.vllm, model="some/fp8-repo")
        with patch("modelship.utils.sources.check_model_source", return_value=_SNAPSHOT_PIN):
            resolve_all_model_sources(ModelshipConfig(models=[cfg]))
        assert cfg._pinned_source == _SNAPSHOT_PIN
        assert not _SNAPSHOT_PIN.resolves_to_gguf


class TestLlamaServerGgufRule:
    @pytest.mark.parametrize(
        "pinned",
        [
            _SNAPSHOT_PIN,
            _GGUF_PIN._replace(filename="README.md"),
            LocalSource("/models/snapshot"),
        ],
        ids=["snapshot", "non-gguf-file", "local-directory"],
    )
    def test_a_source_that_is_not_a_gguf_file_is_rejected(self, pinned):
        cfg = _make_cfg(loader=ModelLoader.llama_server, model="some/repo-GGUF:README.md", num_gpus=0)
        with (
            patch("modelship.utils.sources.check_model_source", return_value=pinned),
            pytest.raises(ValueError, match=re.escape("'some/repo-GGUF:README.md' does not resolve to a GGUF file")),
        ):
            resolve_all_model_sources(ModelshipConfig(models=[cfg]))

    @pytest.mark.parametrize(
        "pinned",
        [
            _GGUF_PIN._replace(filename=None, patterns=["*Q4_K_M*.gguf"], first_shard="model-00001-of-00002.gguf"),
            LocalSource("/models/x.gguf"),
        ],
        ids=["sharded", "local-file"],
    )
    def test_a_gguf_source_is_allowed(self, pinned):
        cfg = _make_cfg(loader=ModelLoader.llama_server, num_gpus=0)
        with patch("modelship.utils.sources.check_model_source", return_value=pinned):
            resolve_all_model_sources(ModelshipConfig(models=[cfg]))
        assert cfg._pinned_source == pinned

    def test_an_mmproj_that_is_not_a_gguf_file_is_rejected(self):
        cfg = _make_cfg(
            loader=ModelLoader.llama_server, num_gpus=0, llama_server_config={"mmproj": "some/repo-GGUF:mmproj.bin"}
        )
        with (
            patch(
                "modelship.utils.sources.check_model_source",
                side_effect=[_GGUF_PIN, _GGUF_PIN._replace(filename="mmproj.bin")],
            ),
            pytest.raises(ValueError, match=re.escape("mmproj 'some/repo-GGUF:mmproj.bin' does not resolve to a GGUF")),
        ):
            resolve_all_model_sources(ModelshipConfig(models=[cfg]))

    def test_a_gguf_mmproj_is_allowed(self):
        mmproj_pin = _GGUF_PIN._replace(filename="mmproj-F16.gguf")
        cfg = _make_cfg(
            loader=ModelLoader.llama_server, num_gpus=0, llama_server_config={"mmproj": "some/repo-GGUF:mmproj-*.gguf"}
        )
        with patch("modelship.utils.sources.check_model_source", side_effect=[_GGUF_PIN, mmproj_pin]):
            resolve_all_model_sources(ModelshipConfig(models=[cfg]))
        assert cfg.llama_server_config is not None
        assert cfg.llama_server_config._pinned_mmproj == mmproj_pin


class TestLlamaServerDraftModel:
    def _cfg(self, draft_model: str) -> ModelshipModelConfig:
        return _make_cfg(
            loader=ModelLoader.llama_server,
            num_gpus=0,
            preflight=False,
            llama_server_config={"spec": {"type": "draft-mtp", "draft_model": draft_model}},
        )

    def test_a_gguf_draft_model_is_pinned(self):
        cfg = self._cfg("some/repo-GGUF:mtp-*.gguf")
        draft_pin = _GGUF_PIN._replace(filename="mtp-model.gguf")
        with patch("modelship.utils.sources.check_model_source", side_effect=[_GGUF_PIN, draft_pin]):
            resolve_all_model_sources(ModelshipConfig(models=[cfg]))
        assert cfg.llama_server_config is not None and cfg.llama_server_config.spec is not None
        assert cfg.llama_server_config.spec._pinned_draft_model == draft_pin

    def test_a_draft_model_that_is_not_a_gguf_file_is_rejected(self):
        cfg = self._cfg("some/repo-GGUF:mtp.bin")
        with (
            patch(
                "modelship.utils.sources.check_model_source",
                side_effect=[_GGUF_PIN, _GGUF_PIN._replace(filename="mtp.bin")],
            ),
            pytest.raises(
                ValueError, match=re.escape("draft_model 'some/repo-GGUF:mtp.bin' does not resolve to a GGUF")
            ),
        ):
            resolve_all_model_sources(ModelshipConfig(models=[cfg]))
