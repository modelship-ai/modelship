# Helm / Kubernetes install

The chart brings up a **RayCluster** whose head runs `mship start` and whose
worker groups run `mship join`, and, for every install, upgrade and rollback, a
**Job** that runs `mship deploy --ray-dashboard-url` against the head, deploying the
models declared in your `models.yaml`.

The [chart README](https://github.com/modelship-ai/modelship/tree/main/helm/modelship)
is the full values reference; this page covers getting one installed.

## Prerequisites

- A Kubernetes cluster. A local [kind](https://kind.sigs.k8s.io/) cluster works for
  the CPU image; GPU models need real GPU nodes with the GPU's device plugin
  (NVIDIA's for the cuda image, AMD's or Intel's for the vulkan image).
- **The KubeRay operator + CRDs, 1.6 or newer** (tested on 1.7.1) — cluster-scoped
  and install-once. Either install it yourself:

  ```bash
  helm repo add kuberay https://ray-project.github.io/kuberay-helm/
  helm install kuberay-operator kuberay/kuberay-operator --version 1.7.1
  ```

  …or, on a single-tenant cluster, let the chart bootstrap it with
  `--set kuberay-operator.enabled=true`. Upgrading an existing operator needs its
  new CRDs applied first; see the chart README.
- A **Redis** instance. The chart backs the head's GCS with it for fault tolerance
  and uses it as the state store, so the gateway self-heals after a head restart.
- For GPU models: a node pool advertising `nvidia.com/gpu` (cuda), or `amd.com/gpu`,
  `gpu.intel.com/i915` or `gpu.intel.com/xe` (vulkan).

## Install

The chart version is kept in lockstep with the app and image version, so
`--version X.Y.Z` always pairs with the matching image:

```bash
helm install modelship \
  oci://ghcr.io/modelship-ai/charts/modelship \
  --version <X.Y.Z> \
  -f my-values.yaml
```

Or from a checkout (the operator subchart is vendored in `helm/modelship/charts/`):
`helm install modelship ./helm/modelship -f my-values.yaml`.

Images and model weights take time to pull, so raise Helm's timeout:
`--timeout 20m --wait --wait-for-jobs` waits for the deploy Job too. Without
`--wait-for-jobs`, watch `kubectl get jobs -l app.kubernetes.io/component=deploy` and
the gateway's `/readyz` for readiness.

## Configure your models

Set `models.config` to your `models.yaml` contents; each revision's deploy Job mounts it:

```yaml
models:
  config: |
    models:
      - name: qwen
        loader: vllm
        model: Qwen/Qwen2.5-7B-Instruct

redis:
  address: redis-master.default.svc.cluster.local:6379
```

`helm upgrade` re-applies the config additively, or reconciles the cluster to match
it exactly with `deploy.reconcile=true`.

## Deploy or cancel from your machine

`mship deploy --ray-dashboard-url` reaches the cluster through its head's Ray
dashboard, with the token KubeRay generated:

```bash
kubectl port-forward svc/<release>-head-svc 8265:8265 &
export MSHIP_RAY_AUTH_TOKEN=$(kubectl get secret <release> -o jsonpath='{.data.auth_token}' | base64 -d)
mship deploy --ray-dashboard-url=http://localhost:8265 --cancel <ID> --wait
```

The secret is `rayAuth.existingSecret` instead when you set it. A deploy sent this
way isn't in your values: the next `helm upgrade` applies `models.config` again,
and with `deploy.reconcile=true` removes what it doesn't list. See [Deploy from
another machine](multi-node-docker.md#deploy-from-another-machine) for what
travels with a deploy.

## Image variant

Each worker group runs the image variant set by its `image.variant`, falling back to
the cluster-wide `image.variant` (default `cuda`); the head and the chart's Jobs
always run `thin`. The variants are the [Docker install](install-docker.md)'s images:
`cuda` for NVIDIA GPUs, `vulkan` for AMD and Intel GPUs, `cpu` for CPU-only nodes.

No image carries vLLM or Diffusers. A worker group that runs them names them in
`extraLoaders` (`vllm`, `vllm,diffusers` or `all`), and each of its pods installs
them before it joins:

```yaml
workerGroups:
  - name: cuda
    extraLoaders: vllm
    # ...
```

The install lands in the pod's node-cache `emptyDir`, so every pod start downloads
it again (vLLM on `cuda`: about 8 GB, minutes) and `nodeCache.sizeLimit` must leave
room for it. A group that restarts often, or can't reach PyPI, runs an image built
with its loaders instead ([Building your own
image](install-docker.md#building-your-own-image)), set through the group's `image`.

An AMD or Intel GPU group also needs the host's render group in its pods'
`supplementalGroups`, since the pods run as UID 1000 and the GPU's device files are
`root:render 0660`. See
[AMD and Intel GPUs](https://github.com/modelship-ai/modelship/tree/main/helm/modelship#amd-and-intel-gpus)
in the chart README.

## Multi-node

This is the supported path for multi-node clusters. Every pod runs the same
`X.Y.Z` image tag — Ray refuses to form a cluster across mismatched versions, so
never point a chart at a floating `:latest` tag.
