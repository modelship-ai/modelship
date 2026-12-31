# Native install

One install command on every platform, then one bootstrap to pick the node's role:

```bash
uv tool install mship       # or: pipx install mship / pip install mship
```

| Bootstrap command | Node role |
|---|---|
| `mship bootstrap --cuda` | NVIDIA GPU node (llama.cpp and stable-diffusion.cpp on the GPU; vLLM and Diffusers with `--extra-loaders`) |
| `mship bootstrap --cpu` | CPU node (llama.cpp, whisper.cpp, sherpa-onnx, stable-diffusion.cpp; vLLM's CPU backend with `--extra-loaders`) |
| `mship bootstrap --vulkan` | AMD or Intel GPU node, Linux only (everything `--cpu` runs, plus llama.cpp and stable-diffusion.cpp on the GPU) |
| `mship bootstrap --metal` | Apple Silicon on macOS 14 or later (llama.cpp, stable-diffusion.cpp and whisper.cpp on the GPU) |
| `mship bootstrap --thin` | Coordinator/head only — serves nothing itself |

Which loaders each variant runs, and on which device: [Architecture](index.md#architecture).

vLLM and Diffusers are installed only when asked for: see
[Adding vLLM or Diffusers](#adding-vllm-or-diffusers).

Then, with no variant flag:

```bash
mship start --config models.yaml
```

`mship stop`, from any shell on the machine, stops it again (see the [CLI reference](cli.md#mship-stop)).

Bootstrapping with no variant is an error that lists these options; there is no
default and no auto-detection, so a node's role is always something you stated.
`MSHIP_VARIANT` is the environment-variable equivalent, for systemd units and CI,
and overrides the recorded role for a single command.

## What `mship bootstrap` does

The `mship` package is a small installer that runs on any Python 3.10+. Bootstrapping:

1. Refuses unsupported platforms (Windows, musl/Alpine, glibc older than 2.39 for
   every variant but `--thin`, and `--vulkan` off Linux) before downloading anything.
2. Checks the variant's build prerequisites — `--cuda` with vLLM or Diffusers needs `nvcc`.
3. Provisions `~/.modelship/envs/<variant>/` on **CPython 3.12.15**, installing from a
   hash-pinned dependency list shipped inside the package, plus an environment for
   each loader `--extra-loaders` names or an earlier bootstrap installed.
4. Fetches the pinned `llama-server` build for the platform, plus its CUDA backend
   for `--cuda` or its Vulkan backend for `--vulkan`.
5. Records the variant in `~/.modelship/env`.

Every node therefore lands on an identical interpreter and dependency set, which is
what lets a native node join a cluster of Docker nodes — Ray refuses to form a
cluster across mismatched Python versions. The [Docker images](install-docker.md)
run these same steps at image-build time.

A copy of the exact pinned list that built each environment is left at
`~/.modelship/envs/<variant>/pins.txt`. `mship info` reports what is provisioned.

`deploy` itself installs nothing. It stops if the environment is missing or was
built by a different `mship` version:

```
error: the cuda environment was built for mship 0.7.12, but this is 0.7.13.

Run: mship bootstrap --cuda
```

So upgrading is `uv tool upgrade mship` followed by `mship bootstrap`, which also
updates the loaders installed before.

To bootstrap more than one variant on a host, run `bootstrap` for each — the last
one is the recorded default, and `mship start --thin` selects another explicitly.

Bootstrapping never checks for the accelerator itself, so `--cuda` provisions on a
host with no GPU — a golden image, or a node whose driver is not up yet. The variant
flag decides what to install; `start` and `join` are what refuse to run without the
hardware: a `--cuda` node needs a GPU NVML lists, on a driver that supports CUDA 13.0,
a `--vulkan` node a GPU Vulkan lists that llama.cpp can use, and a `--metal` node the GPU
Metal lists. `mship info` with the node's variant flag shows what the node sees, and
`MSHIP_NODE_NUM_GPUS=0` runs a node CPU-only, without looking for a GPU. `bootstrap` fails if the
llama.cpp download fails.

## Adding vLLM or Diffusers

The `vllm` and `diffusers` loaders each run in a Python environment of their own,
which a bare bootstrap doesn't install. Name them:

```bash
mship bootstrap --cuda --extra-loaders vllm,diffusers   # or: --extra-loaders all
```

- `all` is every loader the variant runs: `--cuda` offers `vllm` and `diffusers`,
  `--cpu` and `--vulkan` offer `vllm` (its CPU backend), `--metal` and `--thin` none.
  A loader the variant doesn't offer is an error naming the ones it does.
  `MSHIP_EXTRA_LOADERS` is the environment-variable equivalent.
- Each goes into `~/.modelship/envs/<variant>/<loader>/`, a complete environment (vLLM
  on `--cuda`: about 8 GB). uv stores a package two of them have at the same version
  once, as long as they and its cache are on one filesystem. `MSHIP_EXTRA_LOADERS_DIR`
  puts them elsewhere, as long as it stays node-local and `mship start` sees the same
  value.
- A loader stays installed once it is: a later `mship bootstrap` keeps it up to date
  whether or not it names it. Delete its folder to remove it.
- Without one, `mship start` refuses a model that uses it, naming the command to run,
  and a deploy sends such a model only to nodes that have it.

## Platform prerequisites

These are not installed for you.

On Linux, every variant but `--thin` needs glibc 2.39 or newer: Ubuntu 24.04, Debian 13,
RHEL 10 or later. Older distros run the [Docker images](install-docker.md).

```bash
# Linux, all variants
sudo apt-get install -y build-essential cmake

# Linux --cpu and --vulkan, additionally (lscpu feeds vLLM's CPU NUMA detection; its
# absence surfaces as an opaque `Engine core initialization failed`)
sudo apt-get install -y libnuma1 openssl util-linux

# Linux --vulkan, additionally: the Vulkan loader and the GPU's Vulkan driver
# (Mesa's covers AMD and Intel GPUs)
sudo apt-get install -y libvulkan1 mesa-vulkan-drivers

# Linux --cuda, additionally: flashinfer JIT-compiles kernels at model-load time
sudo apt-get install -y gnupg
curl -fsSL https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/3bf863cc.pub \
  | sudo gpg --dearmor -o /usr/share/keyrings/cuda-keyring.gpg
echo "deb [signed-by=/usr/share/keyrings/cuda-keyring.gpg] https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/ /" \
  | sudo tee /etc/apt/sources.list.d/cuda.list
sudo apt-get update && sudo apt-get install -y \
  cuda-nvcc-13-2 cuda-cuobjdump-13-2 libcurand-dev-13-2
```

`nvcc` does not need to be on `PATH` — those packages create the `/usr/local/cuda`
symlink flashinfer looks for. The first vLLM deploy is slow while kernels compile;
they are cached per GPU architecture under `~/.modelship/cache/flashinfer`.

`mship bootstrap --cuda` with vLLM or Diffusers refuses to run without `nvcc`, rather
than letting the first vLLM deploy fail with `Could not find nvcc` after several GB have
downloaded. `llama_server` and `stable_diffusion_cpp` don't need it, so a bootstrap
without those loaders doesn't check. Being software, it is checkable wherever you
provision — unlike the GPU, which bootstrap does not look for at all. `mship info`
reports the same check afterwards.

**Loader coverage on `--cuda`.** `vllm`, `diffusers` (once added), and `llama_server` all get full
GPU. `llama_server` gets a CUDA ggml backend beside the same binary every other
platform runs. A GPU deploy names its devices (`--device CUDA0`…), so a backend that
didn't load fails the deploy with `invalid device: CUDA0` instead of running on CPU;
`<path> server --list-devices`, with the `llama-server` path `mship info` prints, shows what
llama.cpp loaded. `stable_diffusion_cpp` runs on the GPU too, pinned the same way (`--backend cuda0`).
`whispercpp` and `sherpa_onnx` are CPU-only here, same as in the image.

## Files on disk

```
~/.modelship/
  env                       the variant bootstrap recorded (MSHIP_VARIANT=…)
  cache/                    models and other downloads (MSHIP_CACHE_DIR)
  node-cache/               compiled kernels (MSHIP_NODE_CACHE_DIR)
  envs/<variant>/           the variant's environments: .venv, then the loaders --extra-loaders added (vllm/, diffusers/)
  builds/<variant>/         llama.cpp, stable-diffusion.cpp and espeak-ng builds, one per pinned release; bootstrap removes earlier ones
  bin/uv                    only if the uv on PATH is missing or older than the one mship pins
  secrets.yaml              tokens for configured MCP servers, if you write one (MSHIP_SECRETS_FILE)
```

`~/.modelship/env` is written read-only by `bootstrap` and holds a single
`MSHIP_VARIANT=` line. Being an ordinary env file, it drops straight into a systemd
unit:

```ini
[Service]
EnvironmentFile=/home/youruser/.modelship/env
ExecStart=/home/youruser/.local/bin/mship start --config /etc/modelship/models.yaml
```

Change it with `mship bootstrap`, not by hand.

`MSHIP_CACHE_DIR` may point at shared storage — model weights are identical on every
node. `MSHIP_HOME` (default `~/.modelship`; `mship` passes it to the engine resolved) must stay node-local: environments and
binaries are platform- and variant-specific, and the kernels in `node-cache/` are
compiled for this node's GPUs. `MSHIP_NODE_CACHE_DIR` can move them, but never onto
shared storage. To reset a variant, delete
`~/.modelship/envs/<variant>/` and bootstrap it again; your models are untouched.

## Scaling beyond one node

To join multiple hosts into one Ray cluster, see
[Multi-node without Kubernetes](multi-node-docker.md) — `mship join --gcs-address` with `MSHIP_RAY_AUTH_TOKEN`
work the same for a native node as for a container.
