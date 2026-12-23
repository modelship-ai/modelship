"""Run by `ensure_models` in a process of its own, whose HF_HOME is the engine's: downloads what the models and
pipelines given as JSON on stdin load, as their replicas would."""

import json
import sys

from modelship.deploy.config import resolve_all_model_sources, validate_models
from modelship.utils.config_schema import ModelshipConfig, RealtimePipelineConfig
from modelship.utils.smart_turn import smart_turn_source
from modelship.utils.sources import PinnedSource, download_model_source
from modelship.utils.vad import silero_vad_source


def pinned_sources(config: ModelshipConfig) -> list[PinnedSource]:
    """Everything `BaseInfer.ensure_downloaded` and `RealtimePipeline.start` fetch for *config*, whose models'
    sources are already resolved."""
    pins: list[PinnedSource | None] = []
    for model in config.models:
        pins += [model._pinned_source, model._pinned_vad]
        if server := model.llama_server_config:
            pins += [server._pinned_mmproj, server.spec._pinned_draft_model if server.spec else None]
    if any(isinstance(p, RealtimePipelineConfig) and p.realtime_config.stt is not None for p in config.pipelines):
        pins += [silero_vad_source(), smart_turn_source()]
    return [pin for pin in pins if pin is not None]


def main() -> None:
    wanted = json.load(sys.stdin)
    config = validate_models(wanted["models"], wanted["pipelines"])
    resolve_all_model_sources(config)
    for pin in pinned_sources(config):
        download_model_source(pin)


if __name__ == "__main__":
    main()
