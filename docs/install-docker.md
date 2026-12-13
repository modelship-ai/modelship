# Docker install

The images are built by running the [native install](install-native.md) against the
release wheel — `mship bootstrap` provisions the environment at image-build time, so
a container starts straight into `mship start` and installs nothing at runtime.

## Image variants

Four images are published from a single `Dockerfile`, all under
`ghcr.io/modelship-ai/modelship`:

| Variant | Tag suffix | Platforms | Purpose |
|---|---|---|---|
| Thin | *(none)* — bare tag | amd64, arm64 | Control/coordinator image, no torch/vllm. Runs the driver/head role only — cannot serve models by itself |
| CUDA | `-cuda` | amd64, arm64 | GPU node image (vLLM, Diffusers, llama.cpp and stable-diffusion.cpp on the GPU) |
| CPU | `-cpu` | amd64, arm64 | CPU node image (vLLM CPU backend, llama.cpp, stable-diffusion.cpp, whisper.cpp, sherpa-onnx) |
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
/opt/mship/envs/<variant>/<loader>/.venv                     vllm's and diffusers' own environments, where the variant has them
/opt/mship/builds/<variant>/llama.cpp/<release>/             llama-server
/opt/mship/builds/<variant>/stable-diffusion.cpp/<release>/  sd-server
/opt/mship/env                                               the variant the image was built for
/modelship/config/examples/                                  reference models.yaml files
/data/cache/                                                 model weights (MSHIP_CACHE_DIR)
/data/node-cache/                                            compiled kernels (MSHIP_NODE_CACHE_DIR)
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
