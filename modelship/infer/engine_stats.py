"""One finished inference request as its engine reports it.

The llama_server and vllm loaders build an `EngineRequestStats` once a request ends and call `report`, which
adds its tokens to the engine token counters and logs it at DEBUG: how much of the prompt the engine read anew
and how much it reused from its cache, and how long it spent reading versus generating.
"""

from dataclasses import dataclass

from modelship.logging import get_logger
from modelship.metrics import record_engine_tokens

logger = get_logger("infer.engine_stats")


@dataclass(frozen=True)
class EngineRequestStats:
    """Token counts and timings of one request. `prompt_tokens` includes the `cached_tokens` reused from the
    engine's prompt cache. A time is None when the engine doesn't report it."""

    prompt_tokens: int
    cached_tokens: int
    generated_tokens: int
    prompt_seconds: float | None = None
    generation_seconds: float | None = None

    def report(self, model_name: str, loader: str, request_id: str) -> None:
        record_engine_tokens(model_name, loader, self.prompt_tokens, self.generated_tokens)
        logger.debug(
            "%s request %s: prompt %d tokens (%d cached, %d read in %s), generated %d tokens in %s",
            loader,
            request_id,
            self.prompt_tokens,
            self.cached_tokens,
            self.prompt_tokens - self.cached_tokens,
            _seconds(self.prompt_seconds),
            self.generated_tokens,
            _seconds(self.generation_seconds),
        )


def _seconds(value: float | None) -> str:
    return "?" if value is None else f"{value:.2f}s"
