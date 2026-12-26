<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/modelship-ai/modelship/main/docs/assets/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/modelship-ai/modelship/main/docs/assets/logo-light.svg">
    <img alt="Modelship" src="https://raw.githubusercontent.com/modelship-ai/modelship/main/docs/assets/logo-light.svg" width="160">
  </picture>
</div>

# Modelship

[![CI](https://github.com/modelship-ai/modelship/actions/workflows/ci.yml/badge.svg)](https://github.com/modelship-ai/modelship/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![Docs](https://img.shields.io/badge/docs-docs.model--ship.ai-0E7C86.svg)](https://docs.model-ship.ai/)
[![Discord](https://img.shields.io/badge/Discord-Join%20Chat-5865F2?logo=discord&logoColor=white)](https://discord.gg/apbtTdk2Am)

**Your agents already speak OpenAI. Give them a backend you own: `/v1/responses` for text, `/v1/realtime` for voice.**

Modelship serves the whole agentic surface — reasoning, tool calling, server-side conversation state, and MCP servers it calls for you — and scores **17/17** on the independent [Open Responses](https://github.com/openresponses/openresponses) conformance suite. Realtime voice sessions (experimental) run on your own speech-to-text, chat, and text-to-speech models. Embeddings, transcription, speech, and image generation ride the same `/v1`. Change the base URL and your agent runs unchanged, on hardware you control.

## Why Modelship

- **Conversations that survive the replica that started them.** `previous_response_id`, reasoning, and tool state live in one store every gateway replica shares — a Ray actor by default, Redis when you want it to outlive the cluster. Scale the gateway out without sharding your users onto specific replicas.
- **One endpoint for the whole app.** Chat, embeddings for RAG, speech-to-text, text-to-speech, and image generation on a single OpenAI-compatible `/v1` — instead of a service per modality.
- **Voice on hardware you own.** A [realtime pipeline](docs/model-configuration.md#pipelines-experimental) serves OpenAI's Realtime API from your own speech-to-text, chat, and text-to-speech models, on CPU if that's what you have. It finds each turn in the audio, can wait for a wake word, lets the user talk over an answer, and calls your functions and MCP tools. Experimental.
- **MCP tools without the plumbing.** Name a server in the request, or [configure it on the cluster](docs/model-configuration.md#configured-mcp-servers) with its token in a secrets file on the head. Modelship lists the tools, calls them, and asks for approval where you require it.
- **A stack that fits the hardware you have.** Allocate GPU fractions per model (70% for the LLM, 5% for TTS), or run the same model CPU-only. vLLM, llama.cpp, stable-diffusion.cpp, Diffusers, sherpa-onnx, and whisper.cpp coexist in one deployment.
- **Changes you can ship on a Tuesday.** Edit the model set and reconcile: models are added, replaced, or dropped incrementally, with a blue-green cutover per model and no gateway restart.

<details>
<summary>Full feature list</summary>

- **Multi-model, multi-GPU** — chat, embedding, STT, TTS, and image models running at once across one or more GPUs, with tunable per-model GPU memory allocation
- **CPU-only support** — vLLM or llama.cpp (`llama_server`) without a GPU (chat, embeddings, transcription, vision), stable-diffusion.cpp for images
- **Multiple inference backends** — vLLM, llama.cpp, Diffusers, sherpa-onnx, whisper.cpp, stable-diffusion.cpp
- **Zero-downtime hot-reloads** — reconcile a changed model set incrementally, without interrupting the gateway or unchanged models
- **Reasoning and tool calling** — `<think>`-style reasoning parsed into first-class output, and universal tool/function calling across the vLLM and GGUF (`llama_server`) backends
- **Server-side MCP tool execution** — name a self-hosted MCP server in a `/v1/responses` request or a realtime session (`tools: [{"type": "mcp", ...}]`), or configure it once (`mcp.servers`) and select it per model (`mcp_servers`); modelship discovers its tools, calls them, and feeds the results back to the model, with an approval flow (`require_approval`) client-driven tool calling doesn't have
- **Realtime voice (experimental)** — server or semantic VAD or client-committed turns, streaming transcription, wake words, talking over a spoken answer, function and MCP tools
- **Multiple gateways per cluster** — `--gateway-name` mounts each gateway at its own route prefix on the same port, with its own model set
- **Per-model isolated deployments** — independent lifecycle, health checks, failure isolation, and replica count per model
- **Streaming** — SSE for chat completions, responses, and TTS audio
- **Client disconnect detection** — cancels in-flight inference when the client goes away, freeing the GPU immediately
- **Security** — Ray cluster token auth (`--enable-ray-auth`), caller identity from your auth layer (`MSHIP_TRUSTED_IDENTITY_HEADER`), payload and concurrency limits
- **Built-in observability** — Prometheus metrics, custom `modelship:*` metrics, vLLM engine stats, structured JSON logging, OpenTelemetry export, plus a pre-built Grafana dashboard and alerting rules

</details>

## Quick Start

One command, one model. Pick your hardware:

**NVIDIA GPU** — needs the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html):

```bash
docker run --rm --shm-size=8g --gpus all -p 8000:8000 -v modelship:/data \
  ghcr.io/modelship-ai/modelship:latest-cuda start \
  --model "Qwen/Qwen3-8B-GGUF:*Q4_K_M.gguf" --model.loader llama_server \
  --model.usecase generate --model.num-gpus 1
```

**AMD or Intel GPU** — Linux, through Vulkan:

```bash
docker run --rm --shm-size=8g --device /dev/dri -p 8000:8000 -v modelship:/data \
  ghcr.io/modelship-ai/modelship:latest-vulkan start \
  --model "Qwen/Qwen3-8B-GGUF:*Q4_K_M.gguf" --model.loader llama_server \
  --model.usecase generate --model.num-gpus 1
```

**Apple Silicon** — native, with Metal offload:

```bash
uv tool install mship && mship bootstrap --metal
mship start --model "Qwen/Qwen3-8B-GGUF:*Q4_K_M.gguf" --model.loader llama_server \
  --model.usecase generate --model.num-gpus 1
```

**CPU** — Linux, Windows, or macOS via Docker (images are multi-arch: amd64 + arm64):

```bash
docker run --rm --shm-size=8g -p 8000:8000 -v modelship:/data \
  ghcr.io/modelship-ai/modelship:latest-cpu start \
  --model "Qwen/Qwen3-8B-GGUF:*Q4_K_M.gguf" --model.loader llama_server \
  --model.usecase generate --model.num-cpus 4
```

Wait for the `Deploy … succeeded` log line, then talk to it — this hits the **Responses API** and streams the model's reasoning as it thinks:

```bash
uvx --with httpx llm openai endpoint http://localhost:8000/modelship/v1 \
  -m qwen3-8b --responses "Which is larger, 9.11 or 9.9?"
```

Add `--chat` for an interactive session, `-T` to hand it a tool, or `--models` to list what's deployed.

The model serves as `qwen3-8b`, inferred from the reference. It pulls ~5 GB and wants ~10 GB of free RAM; `--model.num-cpus 4` reserves four cores for it, so lower it if the container has fewer (the deploy waits for resources it can't get). On a small box, swap in `lmstudio-community/Qwen3-0.6B-GGUF:*Q4_K_M.gguf`.

Every key of a model's config has a flag (`--model.llama-server-config.n-ctx 8192`), and repeating `--model` deploys several models at once, each followed by its own flags; a `models.yaml` does the same from a file — see [Model Configuration](docs/model-configuration.md). Hitting an error? Check [Troubleshooting](docs/troubleshooting.md).

<details>
<summary>Prefer <code>curl</code>?</summary>

```bash
curl http://localhost:8000/modelship/v1/responses \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen3-8b", "input": "Which is larger, 9.11 or 9.9?"}'
```

The response carries both `output_text` and a first-class `reasoning` output item. `/modelship/v1/chat/completions` is there too, if that's what your client speaks.

</details>

## Talk to it

A [realtime pipeline](docs/model-configuration.md#pipelines-experimental) serves OpenAI's Realtime API from your own speech-to-text, chat, and text-to-speech models (experimental). This starts a voice assistant on CPU, from [`config/examples/realtime.yaml`](config/examples/realtime.yaml):

```bash
curl -LO https://raw.githubusercontent.com/modelship-ai/modelship/main/config/examples/realtime.yaml
docker run --rm --shm-size=8g -p 8000:8000 -v modelship:/data \
  -v ./realtime.yaml:/realtime.yaml \
  ghcr.io/modelship-ai/modelship:latest-cpu start --config /realtime.yaml
```

It reserves eight CPU cores. Point a Realtime client at `ws://localhost:8000/modelship/v1/realtime?model=assistant`: the [OpenAI SDK and Agents SDK, Pipecat, and LiveKit Agents](docs/integrations/realtime-clients.md) are tested.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/realtime-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/realtime-light.svg">
  <img alt="A realtime session: your app or device sends audio through the gateway to a realtime pipeline, which finds each turn, transcribes it, answers it and speaks the answer with your speech-to-text, chat and text-to-speech models, and runs MCP tools through the Responses app." src="docs/assets/realtime-light.svg">
</picture>

## See it run

A pre-built Grafana dashboard ships with Modelship: request rates and latency per model, time to first token, replica load, GPU and system resources, Ray Serve internals and alert thresholds. Below, two nodes (an AMD Strix Halo on Vulkan and an NVIDIA box with two GPUs) serve seven models on five loaders under load:

<img alt="The Modelship Grafana dashboard scrolling through its overview, latency, cluster, GPU and Ray Serve panels for a two-node cluster serving seven models under load." src="https://raw.githubusercontent.com/modelship-ai/modelship/main/docs/assets/grafana/dashboard-scroll.gif">

Prometheus scrapes `:8079` on every node; see [Monitoring & Logging](docs/monitoring.md) to connect it, import the dashboard, and load the alert rules.

## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-light.svg">
  <img alt="Modelship architecture: an agent app calls Modelship over HTTP; one Ray Serve HTTP proxy on port 8000 fronts any number of replicated gateways, each at its own route prefix with its own model set, sharing one conversation-state store and routing each request by model name to Ray Serve deployments across GPU and CPU cluster nodes." src="docs/assets/architecture-light.svg">
</picture>

Each model runs as an isolated [Ray Serve](https://docs.ray.io/en/latest/serve/index.html) deployment with its own lifecycle, health checks, and resource budget. Six inference backends are available; which ones a node runs, and on which device, depends on its variant (the image suffix or the `mship bootstrap` flag):

| Backend (`loader`) | Best for | `cuda` | `cpu` | `vulkan` | `metal` |
|---|---|---|---|---|---|
| **vLLM** (`vllm`) | High-throughput chat, embeddings, transcription, vision | GPU | CPU¹ | CPU¹ | — |
| **llama.cpp** (`llama_server`) | Quantized GGUF chat, embeddings, vision | GPU, CPU | CPU | GPU, CPU | GPU, CPU |
| **stable-diffusion.cpp** (`stable_diffusion_cpp`) | GGUF image generation (SD, Flux) | GPU, CPU | CPU | GPU, CPU | GPU, CPU |
| **Diffusers** (`diffusers`) | Image generation | GPU, CPU | — | — | — |
| **whisper.cpp** (`whispercpp`) | Speech-to-text | CPU | CPU | CPU | GPU, CPU |
| **sherpa-onnx** (`sherpa_onnx`) | Text-to-speech (Kokoro), speech-to-text (Parakeet) | CPU | CPU | CPU | CPU |

GPU means an NVIDIA GPU on `cuda`, an AMD or Intel GPU through Vulkan on `vulkan`, and Apple Silicon on `metal`. ¹ Linux only. The `thin` variant is a coordinator and runs no models.

A model name maps to exactly one deployment — swapping GPU/CPU or backend replaces it with a blue-green cutover rather than adding a second one alongside it. Each deployment scales horizontally with `num_replicas`, load-balanced by Ray Serve. Multiple gateways can share one cluster and one port (`--gateway-name`), each mounted at `/<name>/v1` with its own model set.

## Open Responses conformance

`/v1/responses` is tested against the independent [Open Responses](https://github.com/openresponses/openresponses) compliance suite (`bun run test:compliance`), which drives the endpoint over real HTTP against a live deployment rather than mocks.

**Latest result: 17/17** — every core, compaction, vision, and WebSocket test (modelship 0.13.0, `Qwen3-VL-8B-Instruct` GGUF Q4_K_M, llama.cpp on Vulkan, 2026-12-12).

**Loader parity:** the `vllm` and `llama_server` loaders returned the same result on all 17 tests when last compared (2026-09-10).

<details>
<summary>Full test breakdown</summary>

| Test | Category | Status |
|---|---|---|
| Basic Text Response | Core | ✅ Pass |
| Assistant Message Phase | Core | ✅ Pass |
| Response Output Phase Schema | Core | ✅ Pass |
| Streaming Response | Core | ✅ Pass |
| System Prompt | Core | ✅ Pass |
| Multi-turn Conversation | Core | ✅ Pass |
| Tool Calling | Core | ✅ Pass |
| Compaction Endpoint | `/v1/responses/compact` | ✅ Pass |
| Compaction Missing Required Model | `/v1/responses/compact` | ✅ Pass |
| Image Input | Vision | ✅ Pass |
| WebSocket Response | WebSocket | ✅ Pass |
| WebSocket Sequential Responses | WebSocket | ✅ Pass |
| WebSocket Continuation | WebSocket | ✅ Pass |
| WebSocket Store False Reconnect Recovery | WebSocket | ✅ Pass |
| WebSocket Missing Previous Response | WebSocket | ✅ Pass |
| WebSocket Failed Continuation Evicts Cache | WebSocket | ✅ Pass |
| WebSocket Compact New Chain | WebSocket | ✅ Pass |

</details>

Sixteen cluster guarantees — zero-downtime model cutover, load-driven autoscaling, engine crash recovery, fractional-GPU multi-tenancy, server-side MCP tool loops — are likewise asserted end-to-end against a live cluster with real models over real HTTP. See [Verified cluster behaviour](docs/production-readiness.md#verified-cluster-behaviour).

## Supported OpenAI endpoints

| Endpoint | Usecase |
|---|---|
| `POST /v1/chat/completions` | Chat / text generation (streaming and non-streaming) |
| `POST /v1/responses` | Responses API — text, reasoning, client-driven tool calls, server-side MCP tool execution, and stored conversations (streaming and non-streaming) |
| `GET`/`DELETE /v1/responses/{id}` | Fetch or drop a stored response (`/input_items` lists its input); `background: true` on create + `POST .../cancel` for queued/pollable runs |
| `POST /v1/embeddings` | Text embeddings |
| `POST /v1/audio/transcriptions` | Speech-to-text |
| `POST /v1/audio/translations` | Audio translation |
| `POST /v1/audio/speech` | Text-to-speech as mp3, opus, flac, wav or pcm, sent as it is generated (`flac` once complete), or as a stream of SSE events |
| `POST /v1/images/generations` | Image generation |
| `GET /v1/models` | List available models and pipelines |
| `WS /v1/realtime` | Realtime API on a `realtime` [pipeline](docs/model-configuration.md#pipelines-experimental). Experimental: text and voice conversations, turn detection (server VAD, semantic VAD or client commit), wake words, talking over a spoken answer, function tools, and MCP tools with approvals |

## More ways to run

**Several models at once** — a `models.yaml` replaces the flags and unlocks the nested tuning blocks (`vllm_engine_kwargs`, `llama_server_config`, `autoscaling_config`):

```bash
docker run --rm --shm-size=8g -p 8000:8000 -v modelship:/data \
  -v ./models.yaml:/models.yaml \
  ghcr.io/modelship-ai/modelship:latest-cpu start --config /models.yaml
```

See [Model Configuration](docs/model-configuration.md) for the full reference, and [config/examples/](config/examples/) for working files per backend. To change the models of a running container without a restart, run `docker exec <container> mship deploy --config /models.yaml`.

**Native install, any node role** — one install command everywhere; pick the role once, at bootstrap:

```bash
uv tool install mship      # or: pipx install mship / pip install mship

mship bootstrap --cuda     # NVIDIA GPU node
mship bootstrap --cpu      # CPU node (--extra-loaders vllm adds vLLM's CPU backend)
mship bootstrap --vulkan   # AMD/Intel GPU node (Linux; --cpu plus llama.cpp and stable-diffusion.cpp on the GPU)
mship bootstrap --metal    # Apple Silicon
mship bootstrap --thin     # coordinator/head only, no capacity

mship start --config models.yaml
```

`mship bootstrap` installs a pinned Python 3.12.15 environment for that role and records it, so `deploy` afterwards needs no variant flag and installs nothing. A new node joins the cluster by running the same two commands. Platform prerequisites apply — see [Native install](docs/install-native.md).

**High-throughput GPU serving** — use `--model.loader vllm` with safetensors or AWQ/GPTQ/FP8 weights instead of GGUF, and set `HF_TOKEN` for gated models. vLLM is installed on request: `mship bootstrap --cuda --extra-loaders vllm`, or `-e MSHIP_EXTRA_LOADERS=vllm` on a container. **Multi-node** — join hosts into one Ray cluster with plain `docker run`, or deploy on Kubernetes with the [Helm chart](helm/modelship/).

> [!TIP]
> Always set `--shm-size=8g` (or higher) — Ray falls back to slower disk-backed storage without enough shared memory.

## Documentation

Full docs are hosted at **[docs.model-ship.ai](https://docs.model-ship.ai/)**. The same source files are browsable in this repo:

- [Installation](docs/installation.md) — requirements, node roles, and the Docker / native / Helm guides
- [CLI Reference](docs/cli.md) — every `mship` command at a glance
- [Model Configuration](docs/model-configuration.md) — full `models.yaml` reference, GPU pinning, environment variables
- [Architecture](docs/architecture.md) — system design, request lifecycle, loaders
- [Production Readiness](docs/production-readiness.md) — verified cluster behaviour and the hardening roadmap
- [Monitoring & Logging](docs/monitoring.md) — Prometheus metrics on port 8079, Grafana dashboard, structured logging, health checks
- [Multi-node without Kubernetes](docs/multi-node-docker.md) — join VMs into one Ray cluster with plain `docker run`
- [Development](docs/development.md) — dev environment setup, building, and running locally
- [Troubleshooting](docs/troubleshooting.md) — common first-run errors and fixes

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines on setting up the dev environment, code style, and submitting pull requests.
