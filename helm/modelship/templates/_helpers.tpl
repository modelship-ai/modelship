{{/*
Chart name, optionally overridden by nameOverride.
*/}}
{{- define "modelship.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{/*
Base name of every resource: fullnameOverride, else the release name.
*/}}
{{- define "modelship.fullname" -}}
{{- .Values.fullnameOverride | default .Release.Name | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{/*
Common labels.
*/}}
{{- define "modelship.labels" -}}
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" | trunc 63 | trimSuffix "-" }}
app.kubernetes.io/name: {{ include "modelship.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
app.kubernetes.io/part-of: modelship
{{- end -}}

{{/*
Selector labels.
*/}}
{{- define "modelship.selectorLabels" -}}
app.kubernetes.io/name: {{ include "modelship.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}

{{/*
Effective image tag, resolving the cuda/cpu/vulkan/thin variant onto the base tag. `variant:
cpu` appends "-cpu", `thin` nothing, and a variant outside those four fails rendering, as
does a cluster-wide `image.variant` outside them on every call, used or not; an
explicit `tag`/`variant` (e.g. a per-worker-group override)
wins over the cluster-wide image values. `isHead: true` defaults to `thin` (via
head.image.variant, itself defaulting to "thin") instead of the cluster-wide
`image.variant` — the head never runs models, so it doesn't need torch/vllm. Call
with a dict: (dict "root" $ "isHead" true) or
(dict "root" $ "tag" $img.tag "variant" $img.variant).
*/}}
{{- define "modelship.imageTag" -}}
{{- $tag := .tag | default .root.Values.image.tag -}}
{{- $variant := .variant -}}
{{- if not $variant -}}
{{- if .isHead -}}
{{- $variant = .root.Values.head.image.variant | default "thin" -}}
{{- else -}}
{{- $variant = .root.Values.image.variant | default "cuda" -}}
{{- end -}}
{{- end -}}
{{- $suffixes := dict "cuda" "-cuda" "cpu" "-cpu" "vulkan" "-vulkan" "thin" "" -}}
{{- range list $variant (.root.Values.image.variant | default "cuda") -}}
{{- if not (hasKey $suffixes .) -}}
{{- fail (printf "image variant %q is not one of cuda, cpu, vulkan, thin" .) -}}
{{- end -}}
{{- end -}}
{{- printf "%s%s" $tag (get $suffixes $variant) -}}
{{- end -}}

{{/*
The container image reference shared by the Ray head and the chart's Jobs — none of
them schedules a model, so all default to `thin`.
*/}}
{{- define "modelship.image" -}}
{{- printf "%s:%s" .Values.image.repository (include "modelship.imageTag" (dict "root" . "isHead" true)) -}}
{{- end -}}

{{/*
Name of the Secret holding the HF token (existing or templated).
*/}}
{{- define "modelship.secretName" -}}
{{- if .Values.secrets.existingSecret -}}
{{- .Values.secrets.existingSecret -}}
{{- else -}}
{{- printf "%s-secrets" (include "modelship.fullname" .) -}}
{{- end -}}
{{- end -}}

{{/*
Name of the cache PVC (existing or chart-templated).
*/}}
{{- define "modelship.cacheClaimName" -}}
{{- if .Values.cache.existingClaim -}}
{{- .Values.cache.existingClaim -}}
{{- else -}}
{{- printf "%s-cache" (include "modelship.fullname" .) -}}
{{- end -}}
{{- end -}}

{{/*
KubeRay names the cluster's head Service "<raycluster-name>-head-svc"; the
RayCluster object itself is named by modelship.fullname.
*/}}
{{- define "modelship.headServiceName" -}}
{{- printf "%s-head-svc" (include "modelship.fullname" .) -}}
{{- end -}}

{{/*
The path the gateway is mounted under: its name slugified as gateway_route_prefix
(modelship.deploy.serve_utils) does it.
*/}}
{{- define "modelship.gatewayPath" -}}
{{- printf "/%s" (regexReplaceAll "[^a-z0-9_-]+" (lower .Values.gateway.name) "-" | trimAll "-") -}}
{{- end -}}

{{/*
envFrom for the HF token Secret. optional:true so pods start fine when no
Secret was created (e.g. all-ungated models).
*/}}
{{- define "modelship.envFrom" -}}
- secretRef:
    name: {{ include "modelship.secretName" . }}
    optional: true
{{- end -}}

{{/*
Name of the Secret holding the Redis password (existing or the chart's own).
*/}}
{{- define "modelship.redisSecretName" -}}
{{- .Values.redis.existingSecret | default (include "modelship.secretName" .) -}}
{{- end -}}

{{/*
Name of the Secret holding the Ray auth token under key `auth_token`: an existing
one, or the one KubeRay generates, named after the RayCluster.
*/}}
{{- define "modelship.rayAuthSecretName" -}}
{{- .Values.rayAuth.existingSecret | default (include "modelship.fullname" .) -}}
{{- end -}}

{{/*
This release's namespace in Redis, for Ray's GCS keys and modelship's state keys alike.
*/}}
{{- define "modelship.storageNamespace" -}}
{{- $ns := .Values.redis.externalStorageNamespace | default (include "modelship.fullname" .) -}}
{{- if not (regexMatch "^[A-Za-z0-9._-]+$" $ns) -}}
{{- fail (printf "redis.externalStorageNamespace %q must be letters, digits, '.', '_' or '-'." $ns) -}}
{{- end -}}
{{- $ns -}}
{{- end -}}

{{/*
MSHIP_NODE_NUM_CPUS for a worker, from its container's limits (else requests) via the
downward API. Skipped when the group's own env sets it.
Call with (dict "resources" <resources> "env" <group env> "container" <container name>).
*/}}
{{- define "modelship.nodeResourceEnv" -}}
{{- $resources := .resources | default dict -}}
{{- $limits := $resources.limits | default dict -}}
{{- $requests := $resources.requests | default dict -}}
{{- $names := list -}}
{{- range .env }}{{- $names = append $names .name -}}{{- end -}}
{{- if and (or $limits.cpu $requests.cpu) (not (has "MSHIP_NODE_NUM_CPUS" $names)) }}
- name: MSHIP_NODE_NUM_CPUS
  valueFrom:
    resourceFieldRef:
      containerName: {{ .container }}
      resource: {{ ternary "limits" "requests" (hasKey $limits "cpu") }}.cpu
{{- end }}
{{- end -}}

{{/*
MSHIP_NODE_LABELS for a node, from its group's `labels` map as key=value pairs in key order.
Skipped when the group's own env sets it.
Call with (dict "labels" <labels> "env" <group env>).
*/}}
{{- define "modelship.nodeLabelsEnv" -}}
{{- $names := list -}}
{{- range .env }}{{- $names = append $names .name -}}{{- end -}}
{{- if and .labels (not (has "MSHIP_NODE_LABELS" $names)) }}
{{- $pairs := list -}}
{{- range $key, $value := .labels }}{{- $pairs = append $pairs (printf "%s=%s" $key $value) -}}{{- end }}
- name: MSHIP_NODE_LABELS
  value: {{ join "," $pairs | quote }}
{{- end }}
{{- end -}}

{{/*
MSHIP_EXTRA_LOADERS from a node's extraLoaders: the image's entrypoint installs them
before the node's `mship start` or `mship join`.
*/}}
{{- define "modelship.extraLoadersEnv" -}}
{{- with . }}
- name: MSHIP_EXTRA_LOADERS
  value: {{ . | quote }}
{{- end }}
{{- end -}}

{{/*
Explicit env for every Ray pod (head + workers): the state-store URI the head's
`mship start` reads and forwards to every actor and replica.

Always redis://<addr>/<db>?namespace=<storage namespace>, password-free: the head
forwards this URI in runtime_env, and each pod adds MSHIP_REDIS_PASSWORD from its own env
(the Secret). The same Redis also backs GCS fault tolerance. The chart wires an address
but does not deploy Redis, so redis.address is required.
*/}}
{{- define "modelship.env" -}}
{{- $addr := required "redis.address is required: modelship on k8s stores its deploy versions and /v1/responses conversations in Redis. Point redis.address at a Redis instance (see the chart README)." .Values.redis.address }}
{{- if or .Values.redis.password .Values.redis.existingSecret }}
- name: MSHIP_REDIS_PASSWORD
  valueFrom:
    secretKeyRef:
      name: {{ include "modelship.redisSecretName" . }}
      key: {{ .Values.redis.passwordKey }}
{{- end }}
- name: MSHIP_STATE_STORE
  value: "redis://{{ $addr }}/{{ .Values.redis.db }}?namespace={{ include "modelship.storageNamespace" . }}"
{{- end -}}

{{/*
Volumes shared by every Ray pod (head + workers): an in-memory /dev/shm for
vLLM/NCCL, a per-pod node-local compile cache, and the model-weight cache PVC.
*/}}
{{- define "modelship.volumes" -}}
- name: dshm
  emptyDir:
    medium: Memory
    sizeLimit: {{ .Values.shm.sizeLimit }}
- name: node-cache
{{- if .Values.nodeCache.sizeLimit }}
  emptyDir:
    sizeLimit: {{ .Values.nodeCache.sizeLimit }}
{{- else }}
  emptyDir: {}
{{- end }}
{{- if .Values.cache.enabled }}
- name: cache
  persistentVolumeClaim:
    claimName: {{ include "modelship.cacheClaimName" . }}
{{- end }}
{{- end -}}

{{/*
Matching volumeMounts for the volumes above. node-cache's mountPath must match
the image's MSHIP_NODE_CACHE_DIR.
*/}}
{{- define "modelship.volumeMounts" -}}
- name: dshm
  mountPath: /dev/shm
- name: node-cache
  mountPath: /data/node-cache
{{- if .Values.cache.enabled }}
- name: cache
  mountPath: {{ .Values.cache.mountPath }}
{{- end }}
{{- end -}}
