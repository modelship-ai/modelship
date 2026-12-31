# Docker install

The images are built by running the [native install](install-native.md) against the
release wheel — `mship bootstrap` provisions the environment at image-build time, so
a container starts straight into `mship start`. vLLM and Diffusers aren't in any
image: a container adds them when it starts, if you ask for them
([Adding vLLM or Diffusers](#adding-vllm-or-diffusers)).

## Image variants

Four images are published from a single `Dockerfile`, all under
`ghcr.io/modelship-ai/modelship`:

| Variant | Tag suffix | Platforms | Purpose |
|---|---|---|---|
| Thin | *(none)* — bare tag | amd64, arm64 | Control/coordinator image, no torch/vllm. Runs the driver/head role only — cannot serve models by itself |
| CUDA | `-cuda` | amd64, arm64 | GPU node image (llama.cpp and stable-diffusion.cpp on the GPU; adds vLLM and Diffusers on request) |
| CPU | `-cpu` | amd64, arm64 | CPU node image (llama.cpp, stable-diffusion.cpp, whisper.cpp, sherpa-onnx; adds vLLM's CPU backend on request) |
| Vulkan | `-vulkan` | amd64, arm64 | AMD or Intel GPU node image: everything `-cpu` runs, plus llama.cpp and stable-diffusion.cpp on the GPU through Mesa's Vulkan drivers. NVIDIA GPUs use `-cuda` |

Which loaders each variant runs, and on which device: [Architecture](index.md#architecture).

Floating tags (`:latest`, `:latest-cuda`, `:latest-cpu`, `:latest-vulkan`) are
single-node only — multi-node deployments must pin every node to the same
`X.Y.Z` (`-cuda`/`-cpu`/`-vulkan`) tag, or Ray refuses to form the cluster
across mismatched versions.

## Running a single node

The image takes the same subcommands as the `mship` CLI, so the first argument is
`start`:

CPU, no GPU required:

```bash
docker run --rm --shm-size=8g \
  -v ./models.yaml:/models.yaml \
  -v modelship:/data \
  -p 8000:8000 \
  ghcr.io/modelship-ai/modelship:latest-cpu start --config /models.yaml
```

GPU, with the NVIDIA Container Toolkit installed:

```bash
docker run --rm --shm-size=8g --gpus all \
  -e HF_TOKEN=your_token_here \
  -v ./models.yaml:/models.yaml \
  -v modelship:/data \
  -p 8000:8000 \
  ghcr.io/modelship-ai/modelship:latest-cuda start --config /models.yaml
```

AMD or Intel GPU, on a Linux host with the GPU's kernel driver loaded:

```bash
docker run --rm --shm-size=8g --device /dev/dri \
  -v ./models.yaml:/models.yaml \
  -v modelship:/data \
  -p 8000:8000 \
  ghcr.io/modelship-ai/modelship:latest-vulkan start --config /models.yaml
```

`--device /dev/dri` passes the host's GPUs in; the container runs as a user in
the group that owns them, so no `--group-add` is needed. Rootless Podman is the
exception: add `--group-add keep-groups` to keep your own access to them.

Any other [CLI flag](model-configuration.md) goes after `start` too. A single
model needs no config file at all — see [Quick start](index.md#quick-start).

!!! note "Named volume vs. bind mount for the data folder"
    `-v modelship:/data` lets Docker create the volume and inherit the image's
    ownership of `/data`, so nothing has to be chowned first. To keep the
    weights in a directory you can browse, bind-mount instead
    (`-v ./modelship-data:/data`, weights in `modelship-data/cache`) and create
    it up front — a bind-mounted host directory keeps its own ownership, and
    Docker creates it as `root` if it does not exist yet.

!!! tip
    Always set `--shm-size=8g` (or higher) — Ray falls back to slower
    disk-backed storage instead of `/dev/shm` if the container's shared
    memory is too small for the object store.

!!! note "Stopping a node"
    `docker stop` sends `SIGTERM`, waits 10 seconds, then kills the container.
    A node serving a vLLM model takes longer than that to shut down (around 15
    seconds with one small model), so stop it with `docker stop -t 60
    <container>`, or start it with `--stop-timeout 60`. A container killed
    mid-shutdown exits `137`.

## Adding vLLM or Diffusers

The `vllm` and `diffusers` loaders each run in a Python environment of their own,
which no image carries. Set `MSHIP_EXTRA_LOADERS` and the container installs them
before the node starts:

```bash
docker run --rm --shm-size=8g --gpus all \
  -e MSHIP_EXTRA_LOADERS=vllm \
  -v ./models.yaml:/models.yaml \
  -v modelship:/data \
  -p 8000:8000 \
  ghcr.io/modelship-ai/modelship:latest-cuda start --config /models.yaml
```

- The value is a comma-separated list (`vllm,diffusers`), or `all` for every loader
  the image's variant runs: `-cuda` offers `vllm` and `diffusers`, `-cpu` and
  `-vulkan` offer `vllm` (its CPU backend), the thin image none. A loader the
  variant doesn't offer stops the container with an error naming the ones it does.
- The first start downloads them into `/data/node-cache/envs` (vLLM on `-cuda` is
  about 8 GB), so it takes minutes. Later starts of the same version find them
  there and install nothing; after an upgrade, the first start updates them.
  Without a volume at `/data`, every new container downloads them again.
- A loader stays installed once it is: removing it from `MSHIP_EXTRA_LOADERS`
  doesn't remove it. Delete its folder under `/data/node-cache/envs/<variant>/`
  to remove it.
- A failed install stops the container with the error; a node never starts without
  the loaders it was asked for.
- Without them, `mship start` refuses a `vllm` or `diffusers` model in its
  `--config`, naming what to set, and a deploy sends such a model only to nodes
  that have its loader.

Two containers of the same variant on different modelship versions must not share
`/data/node-cache`: each would update the other's loaders to its own version.

### Building your own image

A node that restarts often, or has no internet access when it starts, runs an
image with its loaders built in instead:

```dockerfile
FROM ghcr.io/modelship-ai/modelship:X.Y.Z-cuda
# Inside the image, not on the /data volume a container mounts over it.
ENV MSHIP_EXTRA_LOADERS_DIR=/opt/mship/envs
USER modelship
RUN UV_NO_CACHE=1 mship bootstrap --extra-loaders vllm
USER root
```

`USER root` restores the image's own: its entrypoint starts as root and drops to
the image's user.

## Changing models without a restart

`mship deploy` in the running container changes its model set:

```bash
docker exec <container> mship deploy --config /models.yaml
```

It runs as the same user as the container's `start`. See
[Model configuration](model-configuration.md) for its flags.

## Inspecting an image

```bash
docker run --rm ghcr.io/modelship-ai/modelship:latest-cpu info
```

reports the bootstrapper's state: which variant the image was built for, where its
environment lives, and whether it is current. Adding the variant flag
(`info --cpu`) reports the engine's own view instead — variant, Python, cache
directory, Ray version, and the `llama-server` binary in use.

## What is in the image

```
/opt/mship/envs/<variant>/.venv                              the engine environment (CPython 3.12.15)
/opt/mship/builds/<variant>/llama.cpp/<release>/             llama-server
/opt/mship/builds/<variant>/stable-diffusion.cpp/<release>/  sd-server
/opt/mship/wheels/                                           the engine's wheel, for the loaders' environments
/opt/mship/env                                               the variant the image was built for
/modelship/config/examples/                                  reference models.yaml files
/data/cache/                                                 model weights (MSHIP_CACHE_DIR)
/data/node-cache/                                            compiled kernels (MSHIP_NODE_CACHE_DIR)
/data/node-cache/envs/<variant>/<loader>/.venv               the loaders MSHIP_EXTRA_LOADERS adds (MSHIP_EXTRA_LOADERS_DIR)
/data/node-cache/uv-cache/                                   their downloads, hardlinked into them (UV_CACHE_DIR)
```

Mount your config anywhere and pass it with `--config`, and mount a volume at
`/data` so weights and compiled kernels survive a new container. Several nodes
may share the weights, by mounting the shared directory at `/data/cache`, but
never `/data` or `/data/node-cache`. The engine is installed as an ordinary
wheel into that venv — there is no source tree in the image.

## Scaling beyond one node

To join multiple hosts into one Ray cluster with plain `docker run` (no
Kubernetes), see [Multi-node without Kubernetes](multi-node-docker.md). For
Kubernetes, see the [Helm install](install-helm.md).
