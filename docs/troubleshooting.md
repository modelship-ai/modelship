# Troubleshooting

Common issues hit during first-run and deployment.

## `HF_TOKEN` not set / 401 on gated models

Some HuggingFace models (Llama 3, Gemma, Mistral variants) require accepting a license and authenticating. Get a token from [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens), accept the model license on its HF page, then pass the token in:

```bash
docker run ... -e HF_TOKEN=hf_xxx ghcr.io/modelship-ai/modelship:latest-cpu start
```

Ungated models (e.g. `lmstudio-community/Qwen2.5-7B-Instruct-GGUF`) don't need a token.

## Permission denied on `/data`

The container starts as root and drops to the owner of `/data/cache` (of `/data` while that doesn't exist yet). A root-owned one — including a missing `-v` source Docker created for you — is chowned to UID/GID 1000 on first start instead. Rootless Podman or Docker (or `userns-remap`) runs as the container's root, which is your own user on the host.

Under `--user` or a Kubernetes `runAsUser` the container can't change ownership, so the mount must already be writable by that UID.

Images up to 0.13.0 kept weights in `/.cache`. To keep them, mount the same volume or directory at `/data/cache`; the container no longer looks at the old location.

## `shm-size` too small / deployment is slow

Ray's object store (up to 256 MiB per node) and vLLM/NCCL need shared memory. Pass `--shm-size=8g` (or larger for big models) — Docker's 64MB default falls well short. If it's too small, Ray doesn't error, it silently falls back to slower disk-backed Plasma storage.

## arm64 vs amd64 image selection

`ghcr.io/modelship-ai/modelship:latest` (thin), `:latest-cpu`, `:latest-cuda` and `:latest-vulkan` are multi-arch (amd64 + arm64). Docker picks the right one automatically for your host. If you need to force an arch (e.g. cross-building), use `--platform linux/arm64` or `linux/amd64`.

`:latest-cuda`'s arm64 image uses NVIDIA's `sbsa` CUDA packages: it is for arm64 servers with a CUDA 13 driver, such as DGX Spark and GH200. Jetson Orin's JetPack 6 ships CUDA 12, below the `cuda` variant's floor. Apple Silicon should always use `:latest-cpu` (no CUDA path applies).

## Port 8000 already in use

Another service is bound to `8000`. Either free it up or remap:

```bash
docker run ... -p 8001:8000 ...   # exposed on host:8001
```

## Model download is slow / stalls

Weights are cached to `/data/cache/huggingface` inside the container. Mount a volume at `/data` (`-v modelship:/data`) so subsequent runs reuse them. For large models, set a longer `docker run` timeout or pre-pull with `huggingface-cli download`.

## `Could not find nvcc` on a native CUDA install

flashinfer JIT-compiles its kernels when vLLM loads a model, so `mship bootstrap --cuda` requires the CUDA toolkit beyond the driver and refuses to run without it; install it per [Native install](install-native.md#platform-prerequisites). `nvcc` need not be on `PATH` — the apt packages create the `/usr/local/cuda` symlink that torch resolves against, and the check looks there too. `mship info` reports the same check on an already-bootstrapped host.

## `CUDA out of memory` with vLLM

vLLM reserves VRAM based on `num_gpus` — a whole number of GPUs, or a fraction of one when sharing a card — capped by the memory free when it loads ([memory budget](model-configuration.md#the-memory-budget)), and fits the context to what's left. If a single model uses more than its budget, lower `num_gpus` for other deployments, or set `vllm_engine_kwargs.max_model_len` to cap KV cache size; an explicit value replaces the auto-fit.

## A model's backend is killed for low memory on a DGX Spark

By default modelship turns Ray's memory monitor off, so Ray kills no workers for low memory; a non-zero `RAY_memory_monitor_refresh_ms` in a node's environment turns it back on there. With the monitor off, when a node runs out of memory, the kernel kills the process using the most memory, normally a model's backend (`llama-server`, vLLM's engine), and the model's replica is restarted. `dmesg` on the node shows the kill.

On a DGX Spark the GPU's memory is the node's memory. Preflight keeps a reserve free when it sizes a deploy, but explicit settings can exceed it: fractional `num_gpus` that sum past about 0.85, or a large `n_ctx` or `max_model_len`. Lower them until the models fit.

Two things on a Spark do not limit model memory:

- `docker run --memory` caps the container's memory, but CUDA allocations are charged to no container, so a model can use more than the limit. llama.cpp's managed memory (`GGML_CUDA_ENABLE_UNIFIED_MEMORY=1`) is the exception: it counts against the limit.
- In an LXC container whose `/proc/meminfo` comes from LXCFS, `MemAvailable` leaves out GPU allocations, so llama.cpp, vLLM and preflight all count memory a loaded model already holds as free. vLLM then fails with `Error in memory profiling`. Run on the host or in Docker instead.

## `could not be sized for this node`

A `llama_server` model on `num_gpus: 0` is sized against the RAM its node has free. When preflight cannot fit it into that RAM, at its smallest context or at the `n_ctx` you set, the model is not loaded and its deploy fails. The message gives the RAM that was available and `fit-params`' own reason; `failed to fit CLI arguments to free memory` means the model needs more than that. Free memory on the node, use a smaller model or quantization, or set a smaller `llama_server_config.n_ctx` on the models already loaded there: a model without one takes its full context when it loads first. Set `preflight: false` on the model to load it without the check; it then loads with the context you give it, and running out of memory is yours to prevent ([Preflight off](model-configuration.md#preflight-off)). A replica that fails this on a restart or a scale-up is retried until it fits, and the model answers 503 while none of its replicas is up.

## A model was stopped: its replicas kept dying while loading

The deploy coordinator logs `Stopping <app> on gateway <gateway>: N of its replicas died before running …` at ERROR, and the model answers 503 `model not ready`. Serve restarts a replica that dies while loading forever, so once 3 replicas per replica of the model (its `num_replicas`, or `autoscaling_config.max_replicas`) have died before running, the deploy coordinator deletes its deployment. A pipeline is stopped the same way. The `ModelshipStopped` alert fires on it.

The log line ends with the last replica's reported error, or says it exited without one. To find the cause, read the replica's own log, `ray_modelship_model_load_failures_total`, and look for out-of-memory kills: `dmesg` on the node, or the raylet log if you turned Ray's memory monitor on.

Not counted: replicas that refused to load because the model [could not be sized](#could-not-be-sized-for-this-node) (retried as before), replicas Serve stopped itself (a scale-down, a delete, a drained node), and deaths while a deploy request runs on the model. A replica that crashed, was killed or was lost with its node while loading counts, since a load that takes its node down is the model's fault. The count restarts once all the model's replicas run.

The model stays in the gateway's configuration. Once the cause is fixed, a bare deploy brings it back:

- native: `mship deploy`
- Docker: `docker exec <head container> mship deploy`
- Kubernetes: `kubectl exec <head pod> -- mship deploy`

## `Resource temporarily unavailable` when a model starts

A model's deploy fails because `llama-server` or `sd-server` exits during startup with `std::system_error: Resource temporarily unavailable`. The node has hit its process limit, and every thread counts against it. A node runs many threads: Ray's processes, the gateway and each model's server. A head and a joined node on one 20-core machine need more than 1,200. Common limits:

- A systemd unit's `TasksMax`. Unset, it is 15% of the system's limit (`DefaultTasksMax`), so 1228 in an LXC container capped at 8192. `systemctl show <unit> -p TasksMax` shows it. Set `TasksMax=infinity`, or a number, in the unit that runs `mship`.
- A container's PID limit: Docker's `--pids-limit`, or a platform default such as Unraid's 2048.

To see the limit that applies to a running node, and how close it came, on cgroup v2 (the default on current distributions), read `pids.max` and `pids.peak` in its cgroup directory: `/sys/fs/cgroup$(cut -d: -f3 /proc/<pid>/cgroup)/`, where `<pid>` is the `mship` process.

## Deploy stuck pending, never schedules

Every deploy carries a Ray label selector: the `modelship/variant` values that run its loader on its device, plus its own `node_selector`. A deploy no node matches (e.g. `loader: vllm` with `num_gpus: 1` on `-cpu` nodes only, with `num_gpus: 0` on `-cuda` nodes only, on nodes none of which installed vLLM through `MSHIP_EXTRA_LOADERS`, or a `node_selector` label no node has) pends instead of failing. Ray Serve's slow-start warning lists only the replica's resources, so it can say a replica waits although the cluster has them. Compare the model's loader, `num_gpus` and `node_selector` with the nodes' labels, which `mship info` lists with the variant flag: `mship info --cuda` on a native install, `docker exec <container> mship info --cuda`, or `kubectl exec <head pod> -- mship info --thin`. A cluster started with `--enable-ray-auth` needs `MSHIP_RAY_AUTH_TOKEN` set for it. A pending deploy has no timeout and holds its gateway's deploy queue, so later deploys to that gateway wait behind it; `mship deploy --cancel ID` cancels it and rolls back what it submitted.

## Can't reach the server from another host

The API binds to `0.0.0.0:8000` by default, but if you're on a remote machine, make sure the port is reachable through your firewall and you're using the host's IP, not `localhost`.

## Getting more diagnostic detail

- Set `MSHIP_LOG_LEVEL=DEBUG` for verbose logs. Each request then logs how it ended (`request finished: ... status=... duration=...`, with the exception that cut it short, if one did, and, for a stream, how many chunks went out and whether the last was the final one; a client that leaves after the final one is recorded as `ok`), and each `llama_server` or `vllm` request logs its prompt tokens, how many came from the prompt cache, and how long reading and generating took. Neither line carries prompt or response text.
- Set `MSHIP_LOG_LEVEL=TRACE` to log full request/response payloads (and enable llama.cpp `verbose` mode).
- The Ray dashboard is **always on**, publish port `8265` to reach it. It binds to `127.0.0.1` inside the container by default — pass `--ray-dashboard-host 0.0.0.0` (or a specific interface) to `mship start` to expose it beyond the container. This is the exposure vector behind ShadowRay/CVE-2023-48022, so only do this on a trusted/private network, with `--enable-ray-auth`; `start` warns without it. Prometheus metrics on `8079` are exported regardless.
- Ray cluster authentication is **off by default**. Pass `--enable-ray-auth` to `mship start` to require a bearer token for the dashboard and cluster-internal RPC — the dashboard UI will then ask for one on first load; retrieve it with `docker exec <container> cat /home/modelship/.ray/auth_token` and paste it in once. The OpenAI API on `8000` and Prometheus metrics on `8079` are never gated by this either way.
