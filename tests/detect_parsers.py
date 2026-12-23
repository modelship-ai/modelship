"""Run by `ParserDetector` in the bootstrapped vllm environment: reads a model name per line on stdin and answers each
with a line of JSON on stdout, the tool and reasoning parsers the vllm loader picks for it."""

import json
import os
import sys
import traceback

from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.usage.usage_lib import UsageContext

from modelship.infer.infer_config import ModelLoader, ModelshipModelConfig, ModelUsecase
from modelship.infer.vllm.vllm_infer import VllmInfer


def detect(model: str) -> dict[str, str | None]:
    infer = object.__new__(VllmInfer)
    infer.model_config = ModelshipModelConfig(
        name="m", model=model, usecase=ModelUsecase.generate, loader=ModelLoader.vllm
    )
    try:
        vllm_config = AsyncEngineArgs(model=model, max_model_len=2048).create_engine_config(
            usage_context=UsageContext.OPENAI_API_SERVER
        )
        parsers = infer._resolve_chat_parsers(vllm_config)
    except OSError as e:
        return {"unfetched": str(e)}
    except Exception:
        return {"error": traceback.format_exc()}
    if parsers is None:
        return {"error": "the loader resolved no chat parsers"}
    return {"tool_parser": parsers.tool_parser, "reasoning_parser": parsers.reasoning_parser}


def main() -> None:
    # vLLM logs to stdout: only the answers go to the real one, everything else to stderr.
    answers = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    for line in sys.stdin:
        print(json.dumps(detect(line.strip())), file=answers, flush=True)


if __name__ == "__main__":
    main()
