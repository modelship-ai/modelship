# Development

## Prerequisites

- [Docker](https://docs.docker.com/get-docker/)
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) (optional — only required for GPU development)
- [VS Code](https://code.visualstudio.com/) with the [Dev Containers](https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.remote-containers) extension

## Quick start (Dev Container)

The recommended way to develop Modelship is with VS Code Dev Containers. The configuration in `.devcontainer/` builds the dev image, mounts the repo, forwards ports, and installs all required extensions automatically.

1. Set required environment variables on your host:

   ```bash
   export HF_TOKEN=your_token_here
   ```

2. Open the repo in VS Code and run **Dev Containers: Reopen in Container** from the command palette (`Ctrl+Shift+P` / `Cmd+Shift+P`).

3. Once inside the container, sync dependencies:

   ```bash
   make sync VARIANT=cuda   # or cpu
   ```

   It creates one venv per environment of a real install: `.venv` (`/.venv` in the dev image) for the gateway and the light loaders, and `.venv-vllm` and `.venv-diffusers` beside it, which `vllm` and `diffusers` models start in. `make lint` and `make unit-test` run in each of them. In your editor, select `.venv-vllm` to resolve the imports of vLLM code.

4. Start the server. It starts its own Ray head, auto-detecting CPUs/GPUs unless `MSHIP_NODE_NUM_CPUS` / `MSHIP_NODE_NUM_GPUS` are set:

   ```bash
   uv run python -m modelship.launcher start
   ```

> **Why not `mship start`?** That console script ships only in the separate `bootstrap/` package (the `mship` installer), never synced into this repo's venv; `python -m modelship.launcher <command>` is its equivalent here. `mship` also passes the engine its `MSHIP_VARIANT`, which `start`/`join` refuse to run without; the `dev` image sets it from its `MSHIP_VARIANT` build arg.
>
> **Why the extra steps?** The `dev` target is built for source work: it syncs dependencies from `uv.lock` into `/.venv` and a `/.venv-<loader>` per loader, and never installs the project, so you sync and start it yourself. The published images instead run `mship bootstrap` at build time and start at `mship start` — see [Docker install](install-docker.md).

The Dev Container automatically:
- Builds the dev image from `Dockerfile` (target: `dev`), with `redis-server`
- Bind-mounts the repo to `/modelship` for live editing
- Forwards ports `8000` (API), `8265` (Ray Dashboard), and `8079` (Metrics)
- Installs extensions: Ruff, Python, Pyright, and Claude Code
- Configures the Python interpreter and linting to use the container's venv at `/.venv`

### Environment variables

The following environment variables are set in the dev image with sensible defaults. Override them in your host shell or in `.devcontainer/devcontainer.json` under `remoteEnv` as needed:

| Variable | Default | Description |
|---|---|---|
| `MSHIP_NODE_NUM_CPUS` | *(unset)* | **Optional override:** CPUs this node reserves (`--node-num-cpus` flag). Node-scoped, not head-only — the same knob a future worker node sizes itself from. If unset, auto-detects. |
| `MSHIP_NODE_NUM_GPUS` | *(unset)* | **Optional override:** GPUs this node reserves (`--node-num-gpus` flag). If unset, auto-detects. |
| `MSHIP_RAY_DASHBOARD_HOST` | `127.0.0.1` | Ray dashboard bind host, `start` only (`--ray-dashboard-host` flag). The dashboard always starts; this sets *where* it binds — `0.0.0.0` exposes it beyond the container (ShadowRay/CVE-2023-48022 exposure vector; only do this on a trusted/private network, with `--enable-ray-auth` — `start` warns without it). |
| `MSHIP_RAY_AUTH` | `false` | Ray cluster authentication (`--enable-ray-auth` flag), `start` only. `true` makes `start` require a bearer token for the dashboard and cluster-internal RPC. Never gates the OpenAI API or Prometheus metrics. |
| `MSHIP_GCS_PORT` | `6380` | Ray GCS server port, `start` only (`--gcs-port` flag). Pinned by default (not `6379`, which collides with the recommended same-host Redis state store under `--network=host`) so `mship join --gcs-address` has a stable target across head restarts. |
| `MSHIP_RAY_DASHBOARD_PORT` | `8265` | **Optional override:** Ray dashboard port, `start` only (`--ray-dashboard-port` flag). Only needed to run multiple modelship heads on one host under `--network=host`, where Ray's fixed default would otherwise collide between them. |
| `MSHIP_GCS_ADDRESS` | *(unset)* | The head's GCS address as `host[:port]` (port `6380` by default) that `mship join` joins (`--gcs-address` flag). See [Multi-node without Kubernetes](multi-node-docker.md). |
| `MSHIP_RAY_AUTH_TOKEN` | *(unset)* | **Optional:** the Ray auth token (env only, no flag). `join`/`deploy` send it to a cluster started with `--enable-ray-auth`; `start --enable-ray-auth` uses it instead of generating one. |
| `MSHIP_HOME` | `/opt/mship` | Node-local home: the bootstrapper's environments and builds, and the engine's default cache dirs and secrets file. `mship` passes it to the engine (default `~/.modelship` natively); `start`/`join` from source refuse without it. |
| `MSHIP_CACHE_DIR` | `/data/cache` | Model cache directory (`--cache-dir` flag); `$MSHIP_HOME/cache` when unset. May be shared storage. |
| `MSHIP_NODE_CACHE_DIR` | `/data/node-cache` | Node-local vLLM/Triton/FlashInfer compile caches (`--node-cache-dir` flag). Must not be shared storage. |
| `MSHIP_EXTRA_LOADERS` | *(unset)* | Optional loaders `mship bootstrap` installs (`--extra-loaders` flag): `vllm`, `vllm,diffusers` or `all`. In the images, `start`/`join` run that bootstrap first when it is set. |
| `MSHIP_EXTRA_LOADERS_DIR` | `/data/node-cache/envs` | Where those loaders' environments go; `$MSHIP_HOME/envs` when unset. Must stay node-local, and `start`/`join` must see the value `bootstrap` used. |
| `MSHIP_STATE_STORE` | `memory://` | State-store URI for the gateways' deploy versions + `/v1/responses` conversations: `memory://` or `redis://host:port/db`, with any password in `MSHIP_REDIS_PASSWORD` on every node. See [model-configuration.md](model-configuration.md#state-store-mship_state_store). The chart always sets `redis://` for k8s. |
| `MSHIP_GATEWAY_MIN_REPLICAS` | `1` | Fewest replicas each API gateway autoscales down to (`--gateway-min-replicas`). 2 or more gives routing/ingress HA; each replica copies its routing table from the gateway coordinator. |
| `MSHIP_GATEWAY_MAX_REPLICAS` | `4` | Most replicas each API gateway autoscales up to (`--gateway-max-replicas`). |
| `MSHIP_GATEWAY_TARGET_ONGOING_REQUESTS` | `64` | Ongoing requests per gateway replica that autoscaling aims for (`--gateway-target-ongoing-requests`). A streamed response counts until it ends. |
| `MSHIP_GATEWAY_MAX_ONGOING_REQUESTS` | `1024` | Per-replica Ray Serve concurrency cap for the gateway (`--gateway-max-ongoing-requests`). The gateway holds a slot for the whole lifetime of each streamed response, so a low cap throttles before the engine does. |
| `MSHIP_LLAMA_SERVER_BIN` | `/opt/mship/bin/llama-server.sh` in the Dev Container (unset otherwise) | Read only when running from source; `mship` replaces it with its own build. Wrapper of the `llama-server` and `llama-fit-params` executables used by the `llama_server` loader and its preflight; see [llama-server binary](#llama-server-binary-llama_server-loader). |
| `MSHIP_SD_SERVER_BIN` | `/opt/mship/bin/sd-server.sh` in the Dev Container (unset otherwise) | Read only when running from source; `mship` replaces it with its own build. `sd-server` executable used by the `stable_diffusion_cpp` loader; see [sd-server binary](#sd-server-binary-stable_diffusion_cpp-loader). |
| `MSHIP_ESPEAK_NG_LIB` | `/opt/mship/espeak-ng/libespeak-ng.so` in the Dev Container (unset otherwise) | libespeak-ng the Kokoro frontend phonemizes with; see [espeak-ng library](#espeak-ng-library-kokoro-text-to-speech). |
| `MSHIP_ESPEAK_NG_DATA` | `/opt/mship/espeak-ng/espeak-ng-data` in the Dev Container (unset otherwise) | The `espeak-ng-data` directory compiled with that library. |

## Manual setup (without Dev Containers)

If you prefer not to use Dev Containers, you can build and run the dev image directly.

### Building the dev image

**CUDA (GPU):**
```bash
docker build -t modelship_dev_cuda --target dev .
```

**CPU:**
```bash
docker build -t modelship_dev_cpu --target dev --build-arg MSHIP_VARIANT=cpu .
```

**Thin (control/coordinator, no torch/vllm):**
```bash
docker build -t modelship_dev_thin --target dev --build-arg MSHIP_VARIANT=thin .
```

### Running with live source mounting

The dev image does not bake in source files. Mount the repo root so changes take effect without rebuilding:

**CUDA:**
```bash
docker run -it --rm --shm-size=8g --gpus all \
  -e HF_TOKEN=your_token_here \
  --mount type=bind,src=./,dst=/modelship \
  -v ./models-cache:/data/cache \
  -p 8000:8000 modelship_dev_cuda
```

**CPU:**
```bash
docker run -it --rm --shm-size=8g \
  -e HF_TOKEN=your_token_here \
  --mount type=bind,src=./,dst=/modelship \
  -v ./models-cache:/data/cache \
  -p 8000:8000 modelship_dev_cpu
```

The dev image drops into a shell. Start the server — it starts its own Ray head, auto-detecting resources:

```bash
uv run python -m modelship.launcher start
```

## llama-server binary (`llama_server` loader)

The `llama_server` loader and its preflight run llama.cpp's `llama-server` and `llama-fit-params` through one wrapper script, found via `MSHIP_LLAMA_SERVER_BIN`: its first argument names the program (`llama-server.sh server …`, `llama-server.sh fit-params …`). modelship never runs the unified `llama` binary, whose `llama serve` hands the model to a background service shared by the whole machine. `mship bootstrap` provisions it (downloaded, sha256-verified, cached under `$MSHIP_HOME/builds/<variant>/llama.cpp/`) and `mship deploy` points the env var at its wrapper script — see `bootstrap/mship_bootstrap/llama_cpp.py` and its `_SERVER_BUILDS` table. These are modelship's own builds of one llama.cpp tag for every platform it ships, published to [`modelship-ai/engine-builds`](https://github.com/modelship-ai/engine-builds) by `.github/workflows/llama-cpp-build.yml`, so every node in a cluster runs the identical binary. The `cuda` and `vulkan` variants add their ggml backend (`libggml-cuda.so`, `libggml-vulkan.so`) beside it, from its `_GGML_BACKENDS` table. The `thin` variant ships no binary at all — it never loads a model.

The published images run that same bootstrap at build time, so they arrive preconfigured. The `dev` target does **not** run it, but the Dev Container fetches it for you: `.devcontainer/provision-servers.sh` runs from `postCreateCommand`, importing `bootstrap/mship_bootstrap/llama_cpp.py` and `sd_cpp.py` straight from source (they're stdlib-only) to reuse their fetch/verify logic against the `cuda` variant, and `MSHIP_LLAMA_SERVER_BIN` and `MSHIP_SD_SERVER_BIN` are preset (via `remoteEnv`) to the stable symlinks it leaves at `$MSHIP_HOME/bin/llama-server.sh` and `$MSHIP_HOME/bin/sd-server.sh`. Building and running the dev image manually still skips this — set `MSHIP_LLAMA_SERVER_BIN` yourself, run that script, or run `mship bootstrap` inside it, to exercise the `llama_server` loader there.

An installed `mship` always runs its pinned build and ignores a `MSHIP_LLAMA_SERVER_BIN` in its environment. To test another llama.cpp build, run modelship from source: extract a build from [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases) and point `MSHIP_LLAMA_SERVER_BIN` at a small wrapper that runs the program its first argument names, with the extracted directory, where the libraries are, on the loader path:

```bash
#!/bin/sh
# llama-server.sh — use DYLD_LIBRARY_PATH instead on macOS
export LD_LIBRARY_PATH="/path/to/extracted${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
program="$1"
shift
exec "/path/to/extracted/llama-$program" "$@"
```

```bash
export MSHIP_LLAMA_SERVER_BIN=/path/to/llama-server.sh
```

## sd-server binary (`stable_diffusion_cpp` loader)

The `stable_diffusion_cpp` loader runs stable-diffusion.cpp's `sd-server`, found via `MSHIP_SD_SERVER_BIN`. `mship bootstrap` provisions it the same way as llama.cpp (downloaded, sha256-verified, cached under `$MSHIP_HOME/builds/<variant>/stable-diffusion.cpp/`) and `mship deploy` points the env var at its wrapper script — see `bootstrap/mship_bootstrap/sd_cpp.py` and its `_BUILDS` table. The builds come from `.github/workflows/sd-cpp-build.yml`, published to [`modelship-ai/engine-builds`](https://github.com/modelship-ai/engine-builds): one full build per platform and backend (Linux x64/arm64 CPU, Vulkan and CUDA 13, macOS Metal), since stable-diffusion.cpp compiles its GPU kernels into its own library. The CUDA build loads libcudart and libcublas from the base environment's `nvidia-cuda-runtime` and `nvidia-cublas` wheels, so its wrapper puts that environment's `nvidia/cu13/lib` on the loader path. `make sd-cpp-bump TAG=<upstream tag>` builds a new tag from the current branch and opens a PR that pins it.

sd-server listens on `127.0.0.1` on a free port, since it can't listen on a Unix socket yet. Any process on the node can reach that port while the model is deployed.

To test another build, run modelship from source with `MSHIP_SD_SERVER_BIN` pointing at its extracted `sd-server`, since an installed `mship` always runs its pinned one; the Linux builds find their libraries beside the executable.

## espeak-ng library (Kokoro text-to-speech)

The Kokoro frontend phonemizes with libespeak-ng through ctypes (`modelship/utils/phonemes/espeak_ng.py`), in a helper process that restarts if the library crashes (`espeak.py`). It reads the library from `MSHIP_ESPEAK_NG_LIB` and its data from `MSHIP_ESPEAK_NG_DATA`, which `mship` sets for every variant but `thin`. `mship bootstrap` provisions both (downloaded, sha256-verified, cached under `$MSHIP_HOME/builds/<variant>/espeak-ng/`) — see `bootstrap/mship_bootstrap/espeak_ng.py`. The builds come from `.github/workflows/espeak-ng-build.yml`, published to [`modelship-ai/engine-builds`](https://github.com/modelship-ai/engine-builds): one unmodified espeak-ng commit, built for Linux x64/arm64 and macOS arm64 with the `espeak-ng-data` compiled from the same commit. espeak-ng has had no release since 1.52.0, so the pin is a master commit; `make espeak-ng-bump COMMIT=<sha>` builds one from the current branch and opens a PR that pins it.

## Production Builds

Four images are published — a thin control/coordinator image (no torch/vllm) plus three accelerator
node images:

| Variant | Tag suffix | Platforms |
|---|---|---|
| Thin (control/coordinator) | *(none)* — default | amd64, arm64 |
| CUDA (GPU node) | `-cuda` | amd64, arm64 |
| CPU (CPU node) | `-cpu` | amd64, arm64 |
| Vulkan (AMD/Intel GPU node) | `-vulkan` | amd64, arm64 |

All four share the `prod` target; `MSHIP_VARIANT` is what differs. None carries vLLM or Diffusers:
a container installs them at start when `MSHIP_EXTRA_LOADERS` names them
([Docker install](install-docker.md#adding-vllm-or-diffusers)).

Floating tags (`:latest`, `:latest-cuda`, `:latest-cpu`, `:latest-vulkan`) are single-node only — Ray
refuses to form a cluster across mismatched versions, so any multi-node deployment must pin every node
to the same `:X.Y.Z` (or `-cuda`/`-cpu`/`-vulkan`) tag.

The production images install the release wheels rather than the source tree, so build those first —
`release.yml` does the same, from a `wheels` job the image builds depend on:

```bash
uv build -o wheels .
uv build -o wheels bootstrap
```

Then, per variant (`thin` shown; swap in `cpu` or `cuda`):

```bash
docker build -t modelship:dev-thin \
  --target prod \
  --build-arg MSHIP_VARIANT=thin \
  --build-arg MSHIP_VERSION="$(uv version --short)" \
  --build-context wheels=./wheels \
  .
```

`MSHIP_VERSION` must match the wheels in `./wheels` — the build resolves
`mship==<version>` against that directory, so a stale `wheels/` from an earlier version fails to
resolve rather than silently installing the wrong one. Rebuild the wheels after a version bump.

## Ports

| Port | Service |
|---|---|
| `8000` | API |
| `8265` | Ray dashboard |
| `8079` | Metrics (`MSHIP_METRICS=false` to disable) |
