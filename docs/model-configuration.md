# Model Configuration

Reference for `models.yaml`, the file `--config` takes. Each entry under `models:` defines one deployment; an optional [`pipelines:`](#pipelines-experimental) list and an optional [`mcp:`](#the-responses-app) block sit beside it, and any other top-level key is an error. Unknown keys are rejected: a typo like `n_ctxx` is a validation error, not a silently ignored setting — in the file and in the [CLI flags](#deploying-from-the-command-line-no-config-file) alike.

## CLI Options

For a one-page summary of every command, see the [CLI reference](cli.md).

`mship start` starts a cluster on this machine — its head node, the API gateway and any models
given — and stays running. `mship join` adds this machine to a running cluster as a worker node
and stays running. `mship deploy` changes the models of the cluster running on this machine, or with
`--ray-dashboard-url` of a cluster elsewhere: it sends a deploy request and exits; with `--wait` it waits for
the request to succeed or fail and exits with the outcome; `mship deploy --cancel ID` cancels a deploy request
instead, rolling back what it submitted, and with `--wait` waits for the rollback. `mship stop` stops the nodes
`start` and `join` run on this machine. Each takes the arguments
marked for it (env vars work as fallbacks; CLI wins over env):

| Argument | Commands | Env Var | Default | Description |
|---|---|---|---|---|
| `--config` | start, deploy | — | — | Path to a models.yaml; one that doesn't exist is a hard error. `start` makes its gateway serve exactly these models; `deploy` adds them. Without it (or `--model`), both redeploy the gateway's committed models that are missing |
| `--gateway-name` | start, deploy | `MSHIP_GATEWAY_NAME` | `modelship` | Name for the API gateway app. Multiple gateways can coexist on one cluster, each mounted at `/<slugified-name>` (e.g. `modelship` → `/modelship/v1/...`) |
| `--gateway-min-replicas` | start | `MSHIP_GATEWAY_MIN_REPLICAS` | `1` | Fewest replicas each API gateway autoscales down to; 2 or more gives routing/ingress HA |
| `--gateway-max-replicas` | start | `MSHIP_GATEWAY_MAX_REPLICAS` | `4` | Most replicas each API gateway autoscales up to |
| `--gateway-target-ongoing-requests` | start | `MSHIP_GATEWAY_TARGET_ONGOING_REQUESTS` | `64` | Ongoing requests per gateway replica that autoscaling aims for; a streamed response counts until it ends |
| `--gateway-max-ongoing-requests` | start | `MSHIP_GATEWAY_MAX_ONGOING_REQUESTS` | `1024` | Most requests one gateway replica handles at once; more wait in the proxy |
| `--openai-api-port` | start, deploy | `MSHIP_OPENAI_API_PORT` | `8000` | Port for the OpenAI-compatible API |
| `--gcs-address` | join | `MSHIP_GCS_ADDRESS` | — | The head's GCS address as `host[:port]` (e.g. `mship-head:6380`) — its `--gcs-port`, `6380` when omitted. Reachable only from inside the cluster's private network. See [Multi-node without Kubernetes](multi-node-docker.md) |
| `--enable-ray-auth` | start | `MSHIP_RAY_AUTH` | `false` | Require Ray's token auth for the dashboard and cluster-internal RPC. The token is `MSHIP_RAY_AUTH_TOKEN` when set; otherwise Ray generates it at `~/.ray/auth_token` |
| `--gcs-port` | start | `MSHIP_GCS_PORT` | `6380` | Ray GCS server port — what `mship join --gcs-address` points at |
| `--ray-dashboard-host` | start | `MSHIP_RAY_DASHBOARD_HOST` | `127.0.0.1` | Ray dashboard bind address. The dashboard's job API runs arbitrary code, so bind beyond loopback only on a private network and with `--enable-ray-auth`; `start` warns without it |
| `--ray-dashboard-port` | start | `MSHIP_RAY_DASHBOARD_PORT` | `8265` | Ray dashboard port. Only needed to run multiple modelship heads on one host under `--network=host` |
| `--node-num-cpus` | start, join | `MSHIP_NODE_NUM_CPUS` | auto-detect | CPUs this node reserves |
| `--node-num-gpus` | start, join | `MSHIP_NODE_NUM_GPUS` | auto-detect | GPUs this node reserves. Refused at startup if it exceeds what the container can actually see |
| `--node-labels` | start, join | `MSHIP_NODE_LABELS` | — | Ray labels for this node as `KEY=VALUE[,KEY=VALUE...]`, which a model's `node_selector` matches. The `modelship/` prefix is reserved |
| `--prune-ray-sessions` | start, join | `MSHIP_PRUNE_RAY_SESSIONS` | `true` | At node startup, delete stale `session_*` dirs left under the Ray temp root by previous, no-longer-running nodes. A live node's session is always kept |
| `--reconcile` | deploy | — | `false` | Make the cluster match the config: add new models, remove dropped ones, replace changed ones (vs. the default additive union). With no `--config`, redeploys this gateway's committed models that are missing (self-heal) |
| `--replace-strategy` | deploy | — | `blue_green` | How to replace a changed model: `blue_green` (deploy new before dropping old, no request loss) or `stop_start` (drop old first, brief unavailability) |
| `--wait` | deploy | — | `false` | Wait for the deploy request's outcome and exit with it. `deploy` waits for the request to succeed or fail (`0` succeeded, `1` failed or cancelled); without it, `deploy` exits once the request is queued, and the outcome shows in the head's log. With `--cancel`, it waits for the rollback (`0` once cancelled, `1` if the request ends otherwise). A signal only stops the wait; `mship deploy --cancel` cancels |
| `--cancel` | deploy | — | — | Cancel the deploy request with this id, as `mship deploy` printed it, instead of sending one; takes no model options. A queued request is dropped; a running one is rolled back, models already up included. A request that has committed, or that failed and is already rolling back, can't be cancelled |
| `--ray-dashboard-url` | deploy | `MSHIP_RAY_DASHBOARD_URL` | — | Send the deploy (or `--cancel`) to the cluster whose Ray dashboard answers at this URL, e.g. `http://head:8265`, instead of the one on this machine. It runs as a Ray job on that cluster's head, with the head's env. Needs `MSHIP_RAY_AUTH_TOKEN` when the cluster runs with `--enable-ray-auth`. See [Deploy from another machine](multi-node-docker.md#deploy-from-another-machine) |
| `--timeout` | stop | — | `90` | Seconds a node may take to shut down before `mship stop` kills it and every process it started |
| `--cache-dir` | start, join | `MSHIP_CACHE_DIR` | `$MSHIP_HOME/cache` (`/data/cache` in the images) | Base cache directory for model weights; may be shared storage |
| `--node-cache-dir` | start, join | `MSHIP_NODE_CACHE_DIR` | `$MSHIP_HOME/node-cache` (`/data/node-cache` in the images) | Node-local compile/JIT cache directory (vLLM, Triton, FlashInfer). Must not be shared storage |
| `--state-store` | start | `MSHIP_STATE_STORE` | `memory://` | Connection URI for the gateways' deploy versions + `/v1/responses` state (see [State store](#state-store-mship_state_store)) |
| `--secrets-file` | start | `MSHIP_SECRETS_FILE` | `$MSHIP_HOME/secrets.yaml` | The head's secrets file, which `{secret: name}` in a config refers to (see [Secrets](#secrets)) |
| `--log-level` | start, join | `MSHIP_LOG_LEVEL` | `INFO` | Log level of this node's actors: `TRACE`, `DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL`; library levels follow it |
| `--log-format` | start | `MSHIP_LOG_FORMAT` | `text` | `text` or `json`, for the whole cluster |
| `--log-target` | start, join | `MSHIP_LOG_TARGET` | `console` | `console` or syslog URI (e.g. `syslog://host:514`, `syslog+tcp://host:514`) for this node's actors |
| `--otel-endpoint` | start, join | `OTEL_EXPORTER_OTLP_ENDPOINT` | — | OpenTelemetry OTLP endpoint (e.g. `http://collector:4317`) for this node's actors |
| `--no-metrics` | start | `MSHIP_METRICS` | enabled | Disable modelship's own Prometheus metrics on the whole cluster. Ray's node exporter has no off switch and falls back to a random port |
| `--metrics-port` | start, join | `MSHIP_METRICS_PORT` | `8079` on start, random on join | This node's Prometheus metrics port. A joiner's random port is listed in the head's service-discovery file; pin it where the scraper targets a fixed port, e.g. a Kubernetes PodMonitor |
| `--trusted-identity-header` | start, deploy | `MSHIP_TRUSTED_IDENTITY_HEADER` | — | Header name (e.g. `X-Consumer-Id`) a fronting credentials layer sets with a caller identity it already resolved and authorized. See [Trusted identity header](#trusted-identity-header) |
| `--max-request-body-bytes` | start, deploy | `MSHIP_MAX_REQUEST_BODY_BYTES` | `52428800` | Max request body size in bytes |
| `--responses-ttl-s` | start, deploy | `MSHIP_RESPONSES_TTL_S` | `2592000` | TTL in seconds for stored `/v1/responses` conversation state, at least `86400` (24 hours); `<=0` disables expiry |
| `--state-sweep-interval-s` | start | `MSHIP_STATE_SWEEP_INTERVAL_S` | `300` | Interval in seconds between expired-key sweeps in the in-memory state store |

`mship deploy` waits up to 5 minutes for the head: a Ray node on this machine (or the dashboard at
`--ray-dashboard-url`) and the deploy coordinator `mship start` creates. It exits `0` on success, `1` when the
deploy fails or is cancelled or the cluster refuses the Ray auth token, `2` on a usage error, `3` when no Ray
dashboard answered at `--ray-dashboard-url` within the wait (or it stopped answering mid-deploy), `4` when the
cluster still had no deploy coordinator, and `130` when a signal stops the wait.

### Deploying from the command line (no config file)

`--model` deploys models straight from the command line, no `models.yaml` needed. Each `--model REF` opens a model, and the `--model.<key>` flags after it, up to the next `--model`, set keys of that model's entry:

```bash
mship start --model lmstudio-community/Qwen3-8B-GGUF:'*Q4_K_M.gguf' \
              --model.loader llama_server --model.usecase generate --model.num-cpus 4 \
            --model kokoro-multi-lang-v1_0 \
              --model.loader sherpa_onnx --model.usecase tts
```

Every key of a `models:` entry has a flag, at any depth, named for its config path, hyphenated: `--model.num-gpus` is `num_gpus`, `--model.llama-server-config.n-ctx` is `llama_server_config: {n_ctx: …}`, and `--model.vllm-engine-kwargs.reasoning-config.reasoning-end-str` is three levels down. The `model` key itself is the `--model REF` that opens the entry. Other flags (`--wait`, `--gateway-name`, …) can go anywhere on the line. The entries are validated by the same schema as the file, so anything rejected in the file is rejected here, with the same message, naming the flag. `mship deploy --help` lists every flag with its type and default.

Values are read as YAML: the same text you would write after the colon in the file.

| Flag | Value |
|---|---|
| `--model.llama-server-config.n-ctx 8192` | `8192` |
| `--model.vllm-engine-kwargs.trust-remote-code true` | `true` |
| `--model.vllm-engine-kwargs.limit-mm-per-prompt '{image: 2}'` | a map |
| `--model.llama-server-config.tensor-split '[3, 1]'` | a list |
| `--model.llama-server-config.threads null` | `null` — an explicit value, not "left unset" |
| `--model.node-selector '{modelship/variant: vulkan}'` | a map |

That includes YAML's own quirks: bare `on`, `off`, `yes` and `no` are booleans, so quote them — `--model.llama-server-config.chat-template '"on"'` — when the string is what you mean.

A block's own flag sets the whole block as a YAML mapping, and deeper flags then set keys inside it, whatever their order on the line:

```bash
mship deploy --model lmstudio-community/Qwen3-8B-GGUF:'*Q4_K_M.gguf' \
               --model.loader llama_server --model.usecase generate \
               --model.llama-server-config '{n_ctx: 8192, parallel: 4}' \
               --model.llama-server-config.n-ctx 16384
```

deploys `llama_server_config: {n_ctx: 16384, parallel: 4}`.

Limits:

- **`--model` and `--config` are mutually exclusive.** A `--model.<key>` flag before the first `--model` is an error, and so is the same flag twice for one model.
- **A flag can set a key, not unset one.** Omitting it leaves the schema default; pass `null` for the fields that accept it.
- **`mship start` deploys exactly the models given,** as with a file. A later `mship deploy --model …` adds to the running cluster (the default additive merge).

#### Inferred names

With no `--model.name`, the name clients call the model by comes from the `model` reference — its basename (or the filename stem for a local weight file), minus GGUF and quantization decoration. The selector is ignored: it picks a quant, it doesn't identify the model.

| `--model` | Inferred `name` |
|---|---|
| `lmstudio-community/Qwen3-8B-GGUF:*Q4_K_M.gguf` | `qwen3-8b` |
| `bartowski/Llama-3.3-70B-Instruct-GGUF:*Q8_0*-of-*.gguf` | `llama-3.3-70b-instruct` |
| `Qwen/Qwen3-8B` | `qwen3-8b` |
| `/models/qwen3-8b-instruct.Q4_K_M.gguf` | `qwen3-8b-instruct` |
| `~/models/Qwen3-8B/` | `qwen3-8b` |
| `base.en` | `base.en` |

Inference is deterministic, so re-running the same command is idempotent. It also means two different references can infer the same name — deploying `Qwen/Qwen3-8B` on `vllm` and then a `Qwen3-8B` GGUF on `llama_server` both resolve to `qwen3-8b`, and the second **replaces** the first, since a name maps to exactly one deployment. That is what you want when swapping a model's loader; pass `--model.name` to run both side by side.

### Cache directory structure

Under `MSHIP_CACHE_DIR` (default `$MSHIP_HOME/cache`, `/data/cache` in the images; may be shared storage):

| Subdir | Contents | Env var |
|---|---|---|
| `huggingface` | HF models and tokenizers | `HF_HOME`, `HF_HUB_CACHE` (take precedence over a node's own `HF_HOME`, `HF_HUB_CACHE` and `HUGGINGFACE_HUB_CACHE`) |
| `sherpa_onnx/<name>-<sha256 prefix>` | sherpa-onnx registry tarballs | — |
| `vad/<file>-<sha256 prefix>` | the Silero voice activity model, from `model-bundles` | — |
| `.mship-cache-id` | Identifies this cache, so nodes sharing it take turns downloading | — |

Under `MSHIP_NODE_CACHE_DIR` (default `$MSHIP_HOME/node-cache` — `/data/node-cache` in the images). Never put this on storage shared between nodes: vLLM keys its GPU peer-access cache by device index alone, so nodes would read each other's results.

| Subdir | Contents | Env var |
|---|---|---|
| `vllm` | vLLM compiled artifacts | `VLLM_CACHE_ROOT` |
| `vllm-config` | vLLM usage-stats config | `VLLM_CONFIG_ROOT` |
| `triton` | Triton JIT kernels | `TRITON_CACHE_DIR` |
| `flashinfer` | FlashInfer JIT kernels | `FLASHINFER_WORKSPACE_BASE` |

### Additive vs. reconcile deploys

By default, deploys add models to a running cluster without touching existing deployments — run repeatedly against different config files to compose a cluster incrementally. `--reconcile` instead makes the cluster match the config exactly (add/remove/replace, draining in-flight requests on replace); it never tears the cluster down.

```bash
mship start --config config/llm.yaml             # start the cluster with the LLMs
mship deploy --config config/tts.yaml             # add, doesn't touch the LLMs
mship deploy --config config/all.yaml --reconcile      # make the cluster match exactly
```

`mship start` always makes its gateway match the models it is given, and removes any others its state store still holds. A model added later with `mship deploy` lasts until the head's next start; start the head with no `--config` to bring back what the store holds instead.

### What a deploy changes

A deploy request is compared, model by model, with the gateway's committed version and with what Ray Serve holds. Each model gets one action:

| Action | When |
|--------|------|
| `add` | The gateway doesn't have the model |
| `replace` | A field other than `num_replicas` or `autoscaling_config` changed, so the model gets a new deployment |
| `rescale` | Only `num_replicas` or `autoscaling_config` differ from what Serve holds; the running deployment is changed in place |
| `redeploy` | The config is unchanged, but Serve has no such deployment or a failed one |
| `remove` | `deploy --reconcile` or `start`, and the config leaves the model out |
| `keep` | Nothing differs |

The actions run in a fixed order, so that what frees room runs before what needs it:

1. Deployments left behind by an earlier failed deploy are deleted.
2. Rescales that raise no replica limit. Under `blue_green`, a replaced model whose replica count drops has its old deployment scaled down here.
3. `stop_start` only: the old deployments of replaced and removed models are deleted.
4. New deployments come up (`add`, `replace`, `redeploy`).
5. Rescales that raise a replica limit.
6. The [Responses app](#the-responses-app) and the [pipelines](#pipelines-experimental): their deployments come up, update or rescale, after every model.
7. The gateway switches to the new models and pipelines, and the version is committed.
8. `blue_green` only: the old deployments of replaced and removed models and pipelines are deleted.

The head's log lists the request's actions by step, and `--wait` prints them with the outcome:

```
Deploy 3f2a9c1d04be's diff:
  2. rescale whisper: num_replicas: 2 -> 1
  4. replace qwen: llama_server_config.n_ctx: 4096 -> 8192
  7. switch the gateway and commit
  keep: kokoro
  kokoro: unchanged
  qwen: up
  whisper: rescaled
Deploy 3f2a9c1d04be succeeded; the gateway is on version 8.
```

Replica counts are compared with Serve, not with the committed version, so sending the same config again puts back a count that no longer matches it. A deploy with no config does that for every committed model, and redeploys the ones Serve no longer has.

A request that fails or is cancelled after step 2 gets its scale-downs undone too, which loads the stopped replicas again.

## Pipelines (experimental)

> **Experimental.** Pipelines deploy, and a `/v1/realtime` session on one holds a conversation of text and of the client's spoken turns, which the pipeline's `stt` transcribes (as they are spoken, with a streaming model) and its `llm` answers, in text or spoken by its `tts`, calling the client's functions. Server VAD or semantic VAD finds each turn in the client's audio, optionally only after a wake word, or the client commits it itself, and the user can talk over a spoken answer.

[`config/examples/realtime.yaml`](https://github.com/modelship-ai/modelship/blob/main/config/examples/realtime.yaml) is a voice assistant that runs on CPU.

A pipeline is its own deployment that chains models the gateway already serves. Its `type` decides what it does and which endpoint serves it. Every pipeline has a `name` and a `num_replicas`, and keeps its type's own settings in a `<type>_config` block, the way a model keeps its loader's in `<loader>_config`. Pipelines sit beside `models:` in the same file:

```yaml
models:
  - name: "qwen"
    model: "lmstudio-community/Qwen3-8B-GGUF:*Q4_K_M.gguf"
    usecase: "generate"
    loader: "llama_server"

pipelines:
  - name: "assistant"
    type: "realtime"
    realtime_config:
      llm: "qwen"
      session_defaults:
        instructions: "You are a helpful home assistant."
```

| Field | Type | Description |
|---|---|---|
| `name` | string | Name clients pass to the pipeline's endpoint. No `#` |
| `type` | string | Required. `realtime`: an OpenAI Realtime session (usecase `realtime`, served on `/v1/realtime?model=<name>`) |
| `num_replicas` | int | Replicas of the pipeline's deployment. Default `1`. It reserves no CPU or GPU |
| `node_selector` | map | Ray node labels the pipeline's replicas must match, as a model's [`node_selector`](#multi-node-clusters): merged over the variants that run it, its keys replacing theirs. Default `{}`: any node whose variant runs sherpa-onnx. Pin it near its models, e.g. `{modelship/hostname: head}`, so a session's audio doesn't cross the network to reach it |
| `realtime_config` | object | Required for `type: realtime`: the fields below |

A `realtime` pipeline runs an OpenAI Realtime session over speech to text, a chat model, and text to speech. Its `realtime_config`:

| Field | Type | Description |
|---|---|---|
| `stt` | string | Name of the speech-to-text model it transcribes with |
| `llm` | string | Name of the chat model that answers |
| `tts` | string | Name of the text-to-speech model that speaks the answer |
| `session_defaults` | object | Defaults for OpenAI's Realtime session fields; a client's `session.update` overrides any of them |
| `duplex` | string | `full` (default): the user can talk over an answer, for devices that cancel their own echo. `half`: the audio a session gets while its answer plays is dropped, so a speaker's echo is never heard as the user |
| `min_interruption_ms` | int | While an answer plays, how long speech lasts before it starts a turn and cuts the answer off. Default `500`, at most `5000` |
| `wake` | object | Wake words: a server VAD turn starts only after one. Unset, every turn does. Needs an `stt`. See below |

A realtime pipeline needs at least one of `stt` and `llm`. `session_defaults` holds `instructions` (the system prompt), `output_modalities` (`[audio]`, the default for a pipeline with `tts`, or `[text]`, the default without one; `[audio]` needs a `tts`), `max_output_tokens` (an integer or `inf`), `truncation` (what is dropped from a long conversation, below), `reasoning` (`{effort: low}`: `off`, `none`, `minimal`, `low`, `medium`, `high`, `xhigh` or `max`; the model's chat template decides which it takes, and a value it doesn't fails the response) and `audio.input.turn_detection` (`server_vad` or `semantic_vad` with its settings, or `null` for turns the client commits; it needs an `stt`; a field of one kind given to the other, such as `silence_duration_ms` under `semantic_vad`, is an error); more of OpenAI's session fields arrive as the pipeline learns to use them.

A session on a pipeline with an `llm`:

- Keeps its conversation in the memory of the pipeline replica that took it; the gateway relays the client's WebSocket to that replica, and every frame of the session goes to it. The conversation ends when the socket closes or the replica stops, and nothing of it is stored. When the replica stops, the gateway closes its sessions' sockets with 1011; the old replica of a pipeline a deploy replaced or removed keeps its open sessions until Serve stops it, up to 20 seconds after the deploy. A session lasts at most 60 minutes, OpenAI's limit: `session.created` gives its `expires_at`, and once it is reached the session sends an `error` with code `session_expired` and closes the socket (1000). A client adds, reads and deletes items with `conversation.item.create`, `conversation.item.retrieve` and `conversation.item.delete`; an item is a text message from the user, the assistant or the system.
- Answers a `response.create` with the LLM, given the conversation, the session's `instructions`, `max_output_tokens` and `reasoning`. A `response.create` can set each of these for its own answer, give its own `input` items instead of the conversation (an `item_reference` names an item of the conversation), and keep its answer out of the conversation with `conversation: "none"`.
- Runs one response at a time; `response.cancel` stops it, and what it said so far stays in the conversation.
- Calls the client's functions: `tools` (function tools only), `tool_choice` and `parallel_tool_calls`, set with `session.update` or for one response with `response.create`, reach the LLM as they are. A call streams as `response.function_call_arguments.delta` events and stays in the conversation as a `function_call` item; the client runs the function, adds its result as a `function_call_output` item with the call's `call_id`, and sends `response.create` for the answer.
- Calls MCP tools: an `mcp` entry in the session's `tools` (`server_label`, `server_url`, `authorization`, `headers`, `allowed_tools`, `require_approval`) is listed by the Responses app on every `session.update`, with `mcp_list_tools.in_progress`, `.completed` or `.failed` events and an `mcp_list_tools` item in the conversation; an entry by its `server_label` alone reuses the last listing. The `mcp_servers` the pipeline's `llm` selects are listed once when the session opens and are not in `tools`. A response offers the model the tools of every listed server as functions named `mcp_<label>__<tool>`; a call streams as `response.mcp_call_arguments.delta` events and runs in the Responses app once the response is done, one call at a time in the order the model wrote them, ending with `response.mcp_call.completed` or `.failed` and an `mcp_call` item holding its `output` or `error` (a failed call stops no later one). The `output` is the result's text. An image in the result is shown to an `llm` that takes images (`mmproj` on `llama_server`, a multimodal model on `vllm`), in the next answer and every later one, and never sent to the client. An image is a PNG, JPEG, WebP or GIF file; in place of any other file the `llm` reads `{"error": "file_not_supported", "type": "application/pdf"}`. When the `llm` refuses an answer's input, as it does over a damaged image, or WebP on `llama_server`, which can't decode it, later answers read `{"error": "image_dropped"}` in place of every image the tools returned so far. The results of all the calls one response made hold at most 10 MB, text and images together; an image past it reads `{"error": "tool_results_too_large", "max_bytes": 10485760}`, and a call whose text is past it fails. The next response reads each call with its output, the error's message, or, while it waits or runs, `{"status": "in_progress"}`. Arguments that aren't a complete JSON object fail the call without sending it, and a response that failed runs none. A call the model starts without a name is dropped. A forced `tool_choice` of `{"type": "mcp", "server_label", "name"}` must name an offered tool. A tool whose `require_approval` says it needs approval (unset means `always`; `{always|never: {tool_names}}` picks tools, and a filter without `tool_names` is refused) is asked about after the response: the session sends an `mcp_approval_request` item for each such call at once, and the client answers each with `conversation.item.create` of an `mcp_approval_response` (`approval_request_id`, `approve`, optional `reason`). The calls still run in order, an approved one when its turn comes, and one waiting holds those behind it; a rejected call ends with no more events and the model reads `{"error": "tool_call_rejected", "reason": …}` (`reason` only when the client gave one); an answer to an unknown or already answered request is `mcp_approval_request_not_found`. A request waits as long as the session lives, and the client can answer after other responses; deleting its item changes nothing, deleting the call's item cancels the call. A response outside the conversation (`conversation: "none"`) can't ask: its call that needs approval ends `failed`.
- Streams the answer as `response.output_text.delta` events and ends it with `response.done`, which carries the token usage. The model's reasoning is neither sent nor kept.
- Sends every response of the session to the same LLM replica while that replica isn't overloaded, so its prompt cache holds the conversation.
- Answers an event it can't take with an `error` event, as OpenAI does: its `code` is the one OpenAI sends for the same case (`invalid_value`, `missing_required_parameter`, `model_not_found`, ...), or `null` where OpenAI has none, with `type` `invalid_request_error` or `server_error`. An event type the session doesn't take is an `invalid_value` on `type` that lists the ones it does.

A session on a pipeline with `stt` takes the client's audio:

- The client sends `input_audio_buffer.append` events of base64 audio in the session's `audio.input.format`: `audio/pcm` (16-bit mono, at its `rate`, 24000 by default; any rate from 8000 to 48000, beyond OpenAI's spec), `audio/pcmu` or `audio/pcma` (G.711 at 8 kHz). The buffer holds at most 172.8 MB of 16-bit PCM not committed yet (an hour at 24 kHz; G.711 counts as decoded); an append past that is refused. A WebSocket frame over 16 MiB, the HTTP proxy's limit, closes the socket, so one append carries at most about 12 MiB of audio.
- `input_audio_buffer.commit` ends the turn (at least 100 ms of audio) and adds it to the conversation as a user message, and `input_audio_buffer.clear` drops it. The `stt` model transcribes one committed turn at a time, in order, and the session sends `conversation.item.input_audio_transcription.completed` with the transcript, or `.failed`. The audio itself isn't kept.
- With `audio.input.turn_detection: {type: server_vad}`, the default, or `{type: semantic_vad}`, the session finds the turns itself, as described below. With `null`, the client commits each one.
- `audio.input.transcription` takes `language` and `prompt` for the `stt` model; its `model` is ignored, since the pipeline names it. A model that detects the spoken language gets the language it found on the first turn for every later one.
- A `response.create` waits for the turns committed before it to be transcribed, and the LLM sees each turn as its transcript. A turn that failed isn't sent.
- A transcription session (a pipeline without `llm`) takes the same audio and sends the same transcripts, and has no responses.
- With a streaming `stt` model (Nemotron on `sherpa_onnx`), the audio goes to the model as it arrives, at least one of the model's chunks (160 ms) at a time, so the transcript is ready right after the commit. With server VAD, the turn's text so far streams as `conversation.item.input_audio_transcription.delta` events carrying the item id of its `speech_started`, before the item is committed; the model gets only audio server VAD has heard while the turn goes on, so a turn sent much faster than real time can end before any delta; a client commit sends no deltas, only `.completed`. A call that fails, or a stream that lost audio (the model's replica went away), fails the turn with `.failed`: a streaming model never gets the turn again as a whole. A session's calls to the model go one at a time.

Server VAD finds each turn in the audio the client streams:

- The pipeline's replica runs [Silero VAD](https://github.com/snakers4/silero-vad) on the audio as it arrives, 32 ms at a time: one model for all of its sessions, each session keeping only Silero's state. A turn starts at the first speech found, less `prefix_padding_ms` (300 by default), and the session sends `input_audio_buffer.speech_started` with its `audio_start_ms` and item id. It ends once the silence after the speech lasts `silence_duration_ms` (500 by default): the session sends `input_audio_buffer.speech_stopped` with its `audio_end_ms`, which includes that silence, and commits the turn as if the client had. `threshold` (0.5 by default) is how sure the detector must be that it hears speech; once speech started, it goes on until the detector is less sure than `threshold` − 0.15. A `session.update` changes all three from the next audio on. Times count the audio sent since the session opened.
- With `create_response` (on by default), the turn is answered once it is transcribed, unless its transcript is empty or a response is already in progress.
- With `interrupt_response` (on by default), a turn that starts cancels the response in progress, with a `response.done` of status `cancelled` and reason `turn_detected`, and the turn is answered once it ends; a response kept out of the conversation (`conversation: "none"`) goes on. A turn ending while the user talks again isn't answered on its own: the next turn's answer covers it. Without `interrupt_response`, a turn ending during a response joins the conversation and gets no answer of its own.
- While an answer plays, speech must last `min_interruption_ms` (500 by default) before it starts a turn, so a cough or a short noise doesn't cut the answer off; at other times a turn starts after 250 ms of speech. The session tells when the answer plays from the audio it sent, each piece playing for its length after the one before it, plus 300 ms of echo; `speech_started` and `response.cancel` end it, since the client stops playing then.
- With a batch `stt` model, a turn that runs 30 s without a pause is committed there, and the speech after it starts a new turn; with a streaming one, a turn ends only at a pause. A commit during a turn ends it, and a clear drops it.
- With `semantic_vad`, a turn starts the same way (Silero at OpenAI's default `threshold` of 0.5, with 300 ms of padding), but its end is decided by [Smart Turn v3.2](https://github.com/pipecat-ai/smart-turn) (BSD 2-Clause, 8 MB, CPU), which hears whether the speaker sounds finished. Once the speech pauses for 200 ms, the replica runs it on the turn's last 8 s of audio. If it hears the turn finished (probability above 0.5), the turn ends there: `speech_stopped`'s `audio_end_ms` is 200 ms after the speech. If not, the turn waits: speech that follows is part of it, and the next pause is classified again; without speech, it ends at the longest wait `eagerness` allows after the speech: 8 s for `low`, 4 s for `medium` and `auto` (the default), 2 s for `high`. The replica fetches the model at start, beside Silero, and builds it once for all of its sessions when the first asks for `semantic_vad` (about 50 MiB of RAM, none for a replica whose sessions never do); a check takes about 20–30 ms on one CPU thread. If the model can't be built, the `session.update` asking for it is refused, as is a session whose `session_defaults` ask for it, with a `server_error` of code `turn_classifier_unavailable`. `create_response` and `interrupt_response` work as with `server_vad`. Smart Turn listens to how the speech sounds, not to the words: a fragment read with a falling, finished intonation is heard finished. When the classifier fails, the session sends a `server_error` error with code `turn_classifier_failed` and the turn ends after that longest wait, unless speech follows.
- `semantic_vad` takes `eagerness`, `create_response` and `interrupt_response`; `server_vad`'s `threshold`, `prefix_padding_ms`, `silence_duration_ms` and `idle_timeout_ms` are refused under it with code `unknown_parameter`, as `eagerness` is under `server_vad`. `idle_timeout_ms` is refused as not supported yet.
- When speech detection fails, the session sends one `server_error` error and keeps the audio, up to the buffer's cap; it tries again with each 300 ms of new audio, and once it works, the audio it missed is detected too. `input_audio_buffer.commit` still works meanwhile.
- With `duplex: half`, the audio appended while the answer plays is replaced by silence, for server VAD and commits alike, so the user can't talk over the answer: cancel it with `response.cancel` instead.
- `scripts/realtime_mic.py` talks to a pipeline from a terminal: `uv run scripts/realtime_mic.py --pipeline <name>` streams the microphone and plays the answers, and prints what it hears as it streams in. Talking over an answer stops it, and the script truncates it to what was played. It cancels no echo, so use headphones, or a pipeline with `duplex: half`. `--log FILE` writes every server event, without its audio, as a JSON line.

With `wake`, a realtime session's server VAD turns start only after a wake word, for devices that stream their microphone all the time:

```yaml
    realtime_config:
      stt: "parakeet"
      llm: "qwen"
      tts: "kokoro"
      wake:
        words: ["okay_nabu", {model: "hey_jarvis", cutoff: 0.9}]
        listen_s: 10
        follow_up: {mode: "question", listen_s: 8}
```

| Field | Type | Description |
|---|---|---|
| `words` | list | The words it wakes on: a built-in word (`okay_nabu`, `hey_jarvis`, `hey_mycroft`, `alexa`), or the path of a word's microWakeWord v2 manifest (`.json`, its `.tflite` beside it, on every node the pipeline runs on). `{model, cutoff}` sets the score a word fires above; unset, its manifest's |
| `listen_s` | float | How long after the wake word the user has to start talking. Default `10` |
| `follow_up.mode` | string | After an answer, whether the user talks again without the wake word: `off` (default), `question` (when the answer ends in `?`, `;` or `？`, as Home Assistant's `continue_conversation`), or `always` |
| `follow_up.listen_s` | float | How long after the answer ends a turn may start without the wake word. Default `10` |

- The pipeline's replica runs [microWakeWord](https://github.com/OHF-Voice/micro-wake-word) through `pymicro-wakeword`, on the same 16 kHz audio as Silero, one detector per session. The built-in words are the ones Home Assistant's Voice PE runs, Apache-2.0. A custom word trained with microWakeWord's notebook carries its training data's terms: that data includes sets licensed for non-commercial use only. A word that doesn't load fails the pipeline's deploy.
- A wake word opens a turn where it ends: the session sends `speech_started` with that `audio_start_ms` at once, so a client playing an answer stops, and the wake word itself isn't transcribed. The speech that follows within `listen_s` holds the turn, which ends at its pause as any other. When nobody speaks, the turn ends after `listen_s` with `speech_stopped`, is committed with an empty transcript without calling the `stt`, and gets no answer.
- A wake word opens one turn. A turn starts without one only in a follow-up's window, which opens when an answer finishes playing, as `follow_up` says, and closes once a turn starts or `listen_s` passes. A wake word heard during a turn is part of it.
- While an answer plays, only the wake word cuts it off, as with `interrupt_response`, and the answer isn't given again; `min_interruption_ms` doesn't apply. With `follow_up.mode: always`, the user can also talk over it as without wake words. In `duplex: half`, the wake word is heard in the audio the client sent while VAD hears silence in its place.
- Only server VAD turns of a realtime session are gated: turns the client commits, and a transcription session's turns, need no wake word. Speech heard asleep is never transcribed, and the buffer doesn't keep it.
- On macOS, `mship bootstrap` supplies the TFLite library `pymicro-wakeword` runs on, since the package installed below macOS 15 ships only Linux's.

A session keeps its whole conversation, and `truncation` says what its `llm` stops getting once that is too long:

- `auto` (default) drops the oldest messages until about 80% of the limit is used: the same as `{type: retention_ratio, retention_ratio: 0.8}`. The limit is the model's context less the room for the answer: `max_output_tokens` when set, else an eighth of the context, at most 4096 tokens. OpenAI's `auto` drops just enough to fit, and so drops again on almost every turn; ours drops more at once, and the turns in between reuse the model's prompt cache.
- `{type: retention_ratio, retention_ratio: 0.8, token_limits: {post_instructions: 8000}}` sets that share (0.0 to 1.0) and, with `post_instructions`, a lower limit in tokens, instructions and tools not counted.
- `disabled` drops nothing: a response past the context fails with the model's own error, and the session stays open.

```yaml
      session_defaults:
        truncation:
          type: retention_ratio
          retention_ratio: 0.7
          token_limits:
            post_instructions: 8000
```

The limit is checked before each response against the model's own token count of its last answer. A prompt the model still refuses as longer than its context, after a large tool result or a long history added at once, is sent again with the same share of it dropped, until it fits. How much to drop goes by the length of the messages' text, so what is left can be some way off the share: about 70% to 90% for 80% in our tests, with English, Romanian and Chinese text and JSON tool results.

Messages are dropped up to a user message, so whole exchanges go, a tool call always with its output. System messages at the start of the conversation, and everything from the last user message on, always stay; when those alone are too long, the response fails with the model's own error. What was dropped stays out for the rest of the session, whatever `truncation` is set to later; the client is sent no event, and can still retrieve the items. A response with an `input` of its own is shortened only when the model refuses it, for that response alone.

A session on a pipeline with `tts` speaks its answers:

- A response whose `output_modalities` is `[audio]` sends the LLM's text as `response.output_audio_transcript.delta` events as it is written, and the `tts` model's speech as `response.output_audio.delta` events of base64 audio, up to half a second each. `response.done` comes after the last of the audio.
- The `tts` model speaks the text a piece at a time while the LLM writes it. The first piece ends at the first sentence end or clause mark (`,` `;` `:` or a dash), even after one word such as "Sure,", so audio starts soon. The pieces after it are whole sentences, of at least 20 characters unless the answer ends first. A piece that would pass 200 characters, the first included, is cut at its last clause or word, and the sentences waiting when the model is free go in one call. What can't be spoken is left out of what the `tts` model is given, not of the transcript: Markdown, links (a Markdown link keeps its text), HTML tags (their text stays), hashtags such as `#tag` (not `#1` or `C#`), dividers, emoji, and arrows.
- `audio.output` sets the `format` (`audio/pcm` at its `rate`, 24000 by default and any rate from 8000 to 48000, or G.711 `audio/pcmu` or `audio/pcma`), the `voice` (a name or `{id: ...}`, passed to the `tts` model; unset, the model's default) and the `speed` (0.25 to 1.5). A `response.create` can set its own `audio.output.format` and `voice`. The pipeline's replica resamples the model's speech and encodes G.711.
- The answer stays in the conversation as an assistant message with an `output_audio` part that holds the transcript, which the LLM sees as text on the next response. The audio itself isn't kept.
- A piece the `tts` model fails to speak fails the response with an `error` event; what was written so far stays in the transcript. `response.cancel` stops both the LLM and the speech, and no audio follows it.
- An answer cut off keeps all the text the LLM wrote, since the session can't know how much the client played. `conversation.item.truncate` (the item, `content_index: 0`, and the `audio_end_ms` played) cuts its transcript to what was heard: each piece played in full, then the words of the piece it cuts in the share of its audio played, rounded down. The session answers `conversation.item.truncated`; an `audio_end_ms` past the audio, an item that isn't an assistant message, or a part without audio is an error. Truncating an answer still being spoken doesn't stop it, as on OpenAI: the response goes on and its events carry all the text the LLM writes, while the conversation keeps only the transcript up to `audio_end_ms`. `response.cancel` stops it.

From the command line, `--pipeline NAME` opens a pipeline the way `--model REF` opens a model, on `mship start` and `mship deploy` alike, and its keys are `--pipeline.<key>` flags right after it:

```bash
mship deploy --model lmstudio-community/Qwen3-8B-GGUF:'*Q4_K_M.gguf' \
               --model.name qwen --model.loader llama_server --model.usecase generate \
             --pipeline assistant --pipeline.type realtime --pipeline.realtime-config.llm qwen \
               --pipeline.realtime-config.session-defaults '{instructions: "You are a helpful home assistant."}'
```

A `--model.*` flag must follow its own `--model`, and a `--pipeline.*` flag its own `--pipeline`: one placed after the other kind is an error.

A pipeline deploys with the models, through the same request:

- Every pipeline gets a deployment, named `<gateway>.<pipeline>-p<fingerprint>`, which runs its type: a realtime pipeline's holds its sessions, runs their server VAD and calls their models. It takes no CPU or GPU and runs on any node whose variant isn't `thin`. It comes up after every model of the request. A change to `num_replicas` rescales it in place; any other change replaces it, and the sessions on the old one end once it stops.
- `mship deploy` adds or replaces pipelines by name and leaves the others. `deploy --reconcile` and `mship start` remove the pipelines the request doesn't name.
- A deploy switches to its new models once the pipelines' replicas, like the gateway's, hold the new model table.
- A deploy never checks the models a pipeline names. A session on a pipeline whose model the gateway doesn't have, or doesn't serve yet, is refused with an error naming that model.
- A session on a pipeline with `stt` asks that model once, as it opens, what it can do as speech to text (whether it detects the spoken language), and keeps the answer for the session. A model that doesn't transcribe, or doesn't answer, refuses the session with an error naming it.
- A pipeline can't take a model's name: `/v1/models` lists both, and a pipeline's card has `owned_by: "modelship-pipeline"`. A pipeline is listed once its deployment is up.
- No model takes the `realtime` usecase: it's a realtime pipeline's.

## The Responses app

Every gateway has one Responses app, a deployment named `<gateway>.responses`, and it runs every `/v1/responses` request that has `mcp` tools: it lists and calls the MCP servers and calls the request's model, and the gateway relays its events to the client (see [Server-side MCP](architecture.md#server-side-mcp-tools-type-mcp-)). It also runs every `background: true` response, with `mcp` tools or without (see [Background mode](architecture.md#background-mode-background-true)). The deploy path brings it up with the gateway's first deploy and never removes it. It reserves no CPU or GPU, and by default it autoscales as the gateway does, between 1 and 4 replicas with 64 requests in flight per replica as its target, so a deploy waits for its first replica. The `mcp:` block sets it; every key is optional:

```yaml
mcp:
  autoscaling_config:    # default: min_replicas 1, max_replicas 4, target_ongoing_requests 64
    min_replicas: 1
    max_replicas: 2
  max_ongoing_requests: 500
  node_selector:         # Ray labels a node needs to run it; default any node
    modelship/hostname: "head"
  allowed_hosts:         # the only MCP server hosts a request may name; default any
    - ha.lan
```

| Field | Default | Description |
|---|---|---|
| `num_replicas` | — | A fixed number of replicas, in place of autoscaling. Set it or `autoscaling_config`, not both |
| `autoscaling_config` | `{min_replicas: 1, max_replicas: 4, target_ongoing_requests: 64}` | Serve's autoscaling, as a model's `autoscaling_config`; the gateway's defaults. `min_replicas: 0` lets it stop its last replica when idle |
| `max_ongoing_requests` | `1024` | Responses one replica runs at once |
| `node_selector` | — | Ray labels a node must carry to run it, as a model's `node_selector`. Unset, it runs on any node, a `thin` one included |
| `allowed_hosts` | — | The hosts a request's `server_url` may name, compared without case. Unset, any host. Cloud metadata endpoints are refused either way, and a request's server must be `https` |
| `servers` | `[]` | The [configured MCP servers](#configured-mcp-servers) models select by name |

How a request reaches it:

- A request with `mcp` tools, or with `background: true`, gets a 503, `responses not ready`, while the gateway has no Responses app or Serve can't hand it one, and when the app doesn't answer within 30 s: a cluster with no node that can run a replica, or a cold start under `min_replicas: 0`.
- A client that leaves stops the response: the app's MCP calls and its model call stop. When the app's replica dies mid-response, the response fails and its model call stops.
- A background response keeps running when its client leaves or its gateway replica stops. Autoscaling doesn't count it as load, so Serve may stop the replica running it, under `min_replicas: 0` the last one too; that replica waits up to 10 minutes for its runs to finish, and a run cut off then ends `failed`.

How a deploy treats it:

- A request with an `mcp:` block replaces the committed block whole, in any mode: keys it leaves out go back to their defaults. Without one, `mship deploy` keeps the committed block, and `deploy --reconcile` and `mship start` with models reset it to the defaults. A request with nothing in it, a bare `mship deploy` or `mship start`, keeps the block, as it keeps the committed models. So `mship deploy --mcp.node-selector '{modelship/hostname: head}'` sets the node selector and resets any other key sent before.
- A change updates the running app in place: only a `node_selector` change restarts its replicas. A replica that stops, on a restart or a scale-down, finishes the responses it runs first, background ones included, for up to 10 minutes. A deploy that changes the `node_selector` ends only once the replicas it stops are gone, so it can wait that long.
- The app comes up or updates in step 6, with the pipelines, after the models. A switch doesn't wait for its replicas. A request that fails or is cancelled puts the committed block back.

From the command line, `--mcp MAP` sets the whole block and `--mcp.<key>` flags set its keys, anywhere on the line, on `mship start` and `mship deploy` alike; they and `--config` are mutually exclusive. The flags describe the whole block, which replaces the committed one:

```bash
mship deploy --mcp.num-replicas 2 --mcp.allowed-hosts '[ha.lan, tools.lan]'
```

| Flag | Sets |
|---|---|
| `--mcp MAP` | the whole block, as a YAML mapping (`--mcp '{}'` for the defaults) |
| `--mcp.num-replicas N` | `num_replicas` |
| `--mcp.autoscaling-config MAP` | `autoscaling_config`; `--mcp.autoscaling-config.<key>` sets one of its keys |
| `--mcp.max-ongoing-requests N` | `max_ongoing_requests` |
| `--mcp.node-selector MAP` | `node_selector` |
| `--mcp.allowed-hosts LIST` | `allowed_hosts`, as a YAML list |
| `--mcp.servers LIST` | `servers`, as a YAML list of servers |

### Configured MCP servers

`mcp.servers` lists MCP servers the operator runs, and a `generate` model's `mcp_servers` picks some of them by name. Every `/v1/responses` request to that model then gets their tools, as if it had sent an `mcp` tool for each, under the server's `name` as its `server_label`, and runs in the Responses app. The client never sees their URL or token, and they aren't in the response's echoed `tools`.

> Anyone who may call the model may use its configured servers' tools, with the operator's token. Select a server only for models whose callers may use it, and keep `require_approval` on for tools that change anything.

```yaml
mcp:
  servers:
    - name: home
      url: http://ha.lan:8123/api/mcp
      authorization: {secret: ha_mcp_token}
      allowed_tools: [HassTurnOn, HassTurnOff, GetLiveContext]
      declined_tools: [HassBroadcast]
      require_approval:
        never: {tool_names: [GetLiveContext]}
models:
  - name: assistant
    model: unsloth/Qwen3-8B-GGUF
    usecase: generate
    loader: llama_server
    mcp_servers: [home]
```

| Field | Default | Description |
|---|---|---|
| `name` | — | Letters, digits, `_` and `-`; unique. A request's `mcp` tool may not use it as its `server_label` (400) |
| `url` | — | The server's streamable-HTTP URL, `http` or `https`, with no user or password in it. `allowed_hosts` doesn't apply; cloud metadata endpoints are refused |
| `authorization` | — | `{secret: <name>}`: sent as `Authorization: Bearer <value>`, the value read from the [secrets file](#secrets). A plain string is refused. Unset, no `Authorization` header |
| `allowed_tools` | all | As a request's `mcp` tool's: a list of names, or `{tool_names, read_only}` |
| `declined_tools` | `[]` | Tools never offered, whatever `allowed_tools` says. A name that is also in `allowed_tools` or `require_approval` is a config error; a name the server doesn't offer is logged as a warning when it is listed |
| `require_approval` | `always` | As a request's `mcp` tool's: `always`, `never`, or `{never: {...}, always: {...}}`. A call that needs approval ends the response with an `mcp_approval_request`, as a request's own server's would |
| `description` | — | Tells the model when to use the server. Appended after the response's instructions, once per response that offers one of the server's tools (see below). Changing it updates the Responses app and never re-lists the server |

How a response treats them:

- What a server says about itself is appended to the response's `instructions` as `[<label>] tools named mcp_<label>__*` and the text, one block per server that offers a tool, in the order the servers were added and after the instructions. The text is the server's own `instructions` from its handshake (any server, a client's included, trimmed and uncapped), then its description, so the start of the prompt doesn't change between requests. A conversation continued with `previous_response_id` keeps the instructions the stored listing came with, so a reused listing brings them back and nothing is listed again. A configured server's description is its `description`; a server a client names takes the `server_description` of its `mcp` entry, on `/v1/responses` and in a Realtime session's `tools`. A Realtime entry by its `server_label` alone sets the description of the kept listing, as it sets `allowed_tools` and `require_approval`. No client entry can name a configured server, so a configured server's description is the operator's alone.

- Their tools follow the client's own: client `function` tools, then the request's `mcp` servers', then the configured ones, in the model's `mcp_servers` order.
- A client tool never replaces a configured one: a client `function` tool, or a tool of a request's `mcp` server, with the name of a configured server's tool fails the response, naming both. Two configured servers offering one name fail it too: decline the name on one of them with `declined_tools`.
- A configured server that can't be listed gets a failed `mcp_list_tools` item, and the response goes on without its tools; a request's own server that can't be listed fails the response.
- A continued conversation reuses a configured server's stored listing while the server's `url`, `authorization`, `allowed_tools` and `declined_tools` are unchanged, and a tool the server no longer offers fails its call as "not available".
- An approval resumes only on the kind of server that asked: one a configured server asked for doesn't run on a request's own server of the same label.

How a deploy treats them:

- A model may select only servers the deployed `mcp:` block configures, and a server may name only secrets the secrets file holds: a deploy that breaks either fails before anything changes, naming the model and server, or the secret and the file, e.g. `unknown secret 'ha_mcp_token' (secrets file: /opt/mship/secrets.yaml, not found)`.
- A change to `mcp.servers` or to a model's `mcp_servers` updates the running Responses app in place, as any change to the block does; no model restarts.

### Secrets

A secret's value never goes in a config: a config travels in the deploy request, Serve's settings, the logs and the Ray dashboard. It goes in the head's secrets file, a YAML mapping of names to strings, and a config names it as `{secret: <name>}`:

```yaml
# $MSHIP_HOME/secrets.yaml (/opt/mship/secrets.yaml in the images)
ha_mcp_token: "eyJhbGciOi..."
```

- The file is read by the deploy coordinator on the head and nowhere else. `mship start --secrets-file PATH` or `MSHIP_SECRETS_FILE` sets its path; the default is `$MSHIP_HOME/secrets.yaml` (`~/.modelship/secrets.yaml` natively, `/opt/mship/secrets.yaml` in the images).
- modelship never creates or writes it. A missing file holds no secrets, and the file is read again whenever it changes, so a deploy can name a secret added after `mship start` with no restart. A file that isn't a mapping of names to strings, or can't be read, is logged (without its contents) and its last good contents are kept; quote a value YAML would read as a number.
- The Responses app's replicas ask the deploy coordinator for a secret by name the first time a server needs it, and keep it. When the server answers 401 or 403, the replica asks again, and repeats the request once if the value changed; so rotating a token is editing the file. A replica that can't reach the deploy coordinator keeps the value it has.
- No value is logged, put in an error, sent to a client or stored in Ray. On Kubernetes, mount a Secret on the head pod at the file's path, without `subPath`, so its updates reach the file.

## Trusted Identity Header

modelship never authenticates callers. There is no login, API keys, permissions, or per-model access control, and none is planned; that belongs to whatever sits in front (nginx, Kong, LiteLLM, a custom credentials layer). `MSHIP_TRUSTED_IDENTITY_HEADER` lets that layer forward a caller identity it already resolved (a consumer/tenant id), used for log correlation and for scoping server-side state (see [Stateful responses](#stateful-responses)) — never for authorization.

The header's value is trusted **unconditionally** — no signature check. Safe only if both hold:

1. **The fronting layer unconditionally overwrites the header**, stripping any client-supplied copy. A layer that only sets it when absent lets a client send `X-Consumer-Id: someone-elses-id` and impersonate them.
2. **modelship is reachable only from that fronting layer** (network policy, private subnet, or same pod) — never directly from any client, who could otherwise set the header themselves.

For stronger guarantees than network isolation, add mTLS on that internal hop (service-mesh sidecar, Kong, a local proxy) so the peer's certificate — not just placement — proves the request's origin. modelship does not implement or verify certificates itself.

If it's unset (the default), or a request doesn't carry the header, the caller lands in a single shared identity bucket.

## Fields

| Field | Type | Description |
|---|---|---|
| `name` | string | Model identifier used in API requests. Maps to exactly one deployment — a repeated name with different settings is a validation error |
| `model` | string | HuggingFace repo ID, local path, or `repo:filename` (see [Model source](#model-source)) |
| `usecase` | string | `generate`, `embed`, `transcription`, `translation`, `tts`, or `image`. Defaults to `image` and is otherwise rejected for `diffusers`/`stable_diffusion_cpp`; for `sherpa_onnx`, the one its registry name gives (`tts` or `transcription`) |
| `loader` | string | `vllm`, `diffusers`, `llama_server`, `stable_diffusion_cpp`, `whispercpp`, `sherpa_onnx` |
| `num_gpus` | float \| int | Default `0`: the model gets no GPU, and the node's GPUs are hidden from it. Fractional `< 1` shares one GPU — supported by `vllm`, `diffusers`, `llama_server`, `stable_diffusion_cpp`, and (Metal-only) `whispercpp`; forced to `0` for `sherpa_onnx`. `whispercpp` with `num_gpus > 0` schedules only onto a `metal` node. Integer `≥ 1` requests that many whole GPUs (for `vllm`, auto-sets `tensor_parallel_size = num_gpus` unless tp/pp is already specified; left unset with tp × pp above 1, it defaults to tp × pp). `llama_server`/`whispercpp` reject a non-integer `≥ 1`; `stable_diffusion_cpp` takes at most `1`. See [Sharing one GPU](#sharing-one-gpu) |
| `num_cpus` | float | CPU units to allocate. Default `0.1` |
| `num_replicas` | int | Fixed Ray Serve replica count. Default `1`. Mutually exclusive with `autoscaling_config`. Above `1`, a `vllm` or `llama_server` model must [set its context length](#scaling-a-deployment) |
| `autoscaling_config` | object | Autoscale replicas with load instead of a fixed `num_replicas` (see [Autoscaling](#autoscaling)). A `vllm` or `llama_server` model with it must [set its context length](#scaling-a-deployment) |
| `max_ongoing_requests` | int | Per-replica Ray Serve concurrency cap (default: Ray Serve's own default). Streaming requests hold a slot for the whole generation, so a low cap throttles upstream of the engine |
| `mcp_servers` | list | The [configured MCP servers](#configured-mcp-servers) whose tools every `/v1/responses` request to this model gets, by name. `generate` models only. Default `[]`. A change reconfigures the Responses app and never restarts the model |
| `node_selector` | map | Ray node labels the model's nodes must match, as `{key: value}`; a value can also be `!value`, `in(a,b)` or `!in(a,b)`. Every node has `modelship/variant`, `modelship/os` and `modelship/hostname`, `modelship/loader-vllm` / `modelship/loader-diffusers` for the ones installed, its `--node-labels`, and on Kubernetes `ray.io/node-group` (the worker group's name); `mship info --<variant>` lists each node's. A `modelship/variant` key replaces the variants modelship picks for the loader. Default `{}`. See [Multi-node clusters](#multi-node-clusters) |
| `preflight` | bool | Default `true`. Preflight sizes the model for its node before the engine starts, and refuses a model it can't fit. `false` skips it: the model runs on its explicit config plus the engine's own defaults, and the engine still gets the deploy's [memory budget](#the-memory-budget). Nothing then checks that the model fits, which is the operator's to get right ([Preflight off](#preflight-off)). Loaders without a preflight (`diffusers`, `whispercpp`, `sherpa_onnx`) ignore it. Required to be `false` with `llama_server_config.spec`, or with `llama_server_config.lazy_mode` `on` or `off` |
| `vllm_engine_kwargs` | object | vLLM engine options (see [vLLM Loader](#vllm-loader)) |
| `diffusers_config` | object | Diffusers pipeline options (see [Diffusers Loader](#diffusers-loader)) |
| `llama_server_config` | object | llama-server loader options (see [llama_server Loader](#llama_server-loader)) |
| `stable_diffusion_cpp_config` | object | stable-diffusion.cpp loader options (see [stable-diffusion.cpp Loader](#stable-diffusioncpp-loader)) |
| `whispercpp_config` | object | whisper.cpp loader options (see [whispercpp Loader](#whispercpp-loader)) |
| `sherpa_onnx_config` | object | sherpa-onnx loader options (see [sherpa_onnx Loader](#sherpa_onnx-loader)) |

For `sherpa_onnx`, `provider` is always `cpu` and the thread count is derived from `num_cpus`; neither is user-supplied.

## The memory budget

Every replica of a loader with a memory setting works out how much memory it may use when it loads, and passes it to its engine, with preflight on or off:

- A fractional `num_gpus`: the smaller of its share of the GPU's total and the memory free at load. Loads on a node run one at a time, so the free figure is current; the share caps it because Ray has promised the rest of the GPU to other deploys.
- A whole GPU: the memory free on each of its GPUs, less 1 GiB.
- `num_gpus: 0`: the node's free RAM (a container memory limit counts) less a reserve of 5% of its RAM, a further 5% kept for the out-of-memory killer (`1 − RAY_memory_usage_threshold` instead if you turn Ray's memory monitor on) and 1 GiB.

| Loader | Setting |
|---|---|
| `vllm` | `gpu_memory_utilization`: the budget over the GPU's total (host RAM on CPU), at most the share or `0.9` |
| `llama_server` | `-fitt`, the memory llama.cpp leaves free on each device when it fits a context or offload you left unset |
| `stable_diffusion_cpp` | `max_vram` on a fractional `num_gpus`; a whole GPU and the CPU keep sd.cpp's own fit against free memory |
| `diffusers` | `torch.cuda.set_per_process_memory_fraction` on a fractional `num_gpus` |

A value you set in the model's config wins. When the GPU probe reads no GPU, the engine keeps its own defaults and the replica logs a warning. Each replica logs its budget once, with the figures it came from and the setting it became. So a whole-GPU `vllm` deploy next to other memory users loads with a smaller KV cache instead of failing at startup, and a fractional deploy can come out below its share when the GPU has less free.

### Preflight off

With `preflight: false`, a replica starts its engine without preflight's sizing, and nothing checks first that the model fits. Each engine still gets the [memory budget](#the-memory-budget), and fits what it can inside it on its own:

| Loader | Left to the engine | When the model doesn't fit |
|---|---|---|
| `llama_server` | llama.cpp's own fit places an unset `n_ctx` and `n_gpu_layers` inside the budget on a GPU. It doesn't check RAM: a CPU deploy without `n_ctx` takes the model's full training context (per slot with `kv_unified: false`), and on a GPU nothing checks what stays in RAM. A speculative-decoding drafter (`spec`) may be left out of its fit. | llama.cpp logs that its fit failed and loads anyway. The node then runs out of memory (below). |
| `vllm` | vLLM measures the model and puts its KV cache into `gpu_memory_utilization`, still derived from the budget. Preflight's fixes are skipped: room for an MLA model's workspace, `max_num_seqs` for hybrid models, `max_num_batched_tokens` for multimodal ones, and the CPU KV-cache sizing. | vLLM refuses to start, and the replica's load fails. |
| `stable_diffusion_cpp` | A fractional deploy still gets `max_vram`. Preflight's `auto_fit: false` and CPU `vae_tiling` aren't set. | sd.cpp's auto-fit moves what doesn't fit into RAM, then reads the rest from disk as it runs, much slower. |
| `diffusers` | No preflight, so the same with it on or off: a fractional deploy gets `torch.cuda.set_per_process_memory_fraction`, a whole GPU or the CPU nothing. | PyTorch fails with an out-of-memory error when the pipeline loads or when a request allocates past the limit. |

`whispercpp` and `sherpa_onnx` have neither a preflight nor a memory setting.

When a node runs out of memory, the kernel kills the process using the most memory: normally a model's backend, though not always the model that ran out ([Troubleshooting](troubleshooting.md#a-models-backend-is-killed-for-low-memory-on-a-dgx-spark)). llama.cpp and vLLM allocate their context while they load, so a model too big for its node fails while loading, and once its replicas have failed often enough it is [stopped](troubleshooting.md#a-model-was-stopped-its-replicas-kept-dying-while-loading).

## Sharing one GPU

A fractional `num_gpus` (`0 < n < 1`) lets two or more deploys share one physical GPU via Ray's own fractional scheduling — e.g. a `vllm` model at `0.7` and a `llama_server` model at `0.3` on the same card. Keep fractions on one GPU summing to **at most 0.9**: the remaining headroom covers each engine's fixed pre-allocation overhead (CUDA context, etc.) outside the declared share.

Each GPU-capable loader sizes and enforces its share differently:

| Loader | Enforcement |
|---|---|
| `vllm` | Hard — allocates `total VRAM × gpu_memory_utilization`, from the [memory budget](#the-memory-budget), and fails at startup if it doesn't fit |
| `diffusers` | Hard — `torch.cuda.set_per_process_memory_fraction` caps the process at the budget; allocating past it OOMs |
| `llama_server` | Static — llama.cpp fits unset `n_ctx`/`n_gpu_layers` inside the budget, and preflight checks the fit up front; it allocates upfront and never grows |
| `whispercpp` | None (Metal only) — `num_gpus > 0` is a plain on/off switch, no VRAM knob to size |
| `stable_diffusion_cpp` | Soft — sd.cpp's `--max-vram` is the budget less the CUDA context and driver allocations, which sit outside it |
| `sherpa_onnx` | N/A — never touches a GPU; `num_gpus` is ignored (forced to `0`) |

A fractional deploy is sized to the smaller of its **declared share of the GPU's total capacity** and the memory free when it loads; when free memory falls short of the share, it logs a warning naming both numbers and comes out below its share.

On a `cuda` node whose GPU is integrated (an NVIDIA DGX Spark's GB10), the GPU's memory is also system RAM, and NVIDIA's monitoring library can't report it. Preflight asks CUDA whether the GPU is integrated, the same check llama.cpp and vLLM make, and sizes deploys from `/proc/meminfo`: the GPU's total is the node's RAM, and what's free is `MemAvailable` less a reserve of 5% of RAM, a further 5% kept for the out-of-memory killer (`1 − RAY_memory_usage_threshold` instead if you turn Ray's memory monitor on) and 1 GiB. A whole-GPU `vllm` deploy gets `gpu_memory_utilization` from that free memory less 1 GiB, at most 0.9, as on any GPU. Fractions are of the node's RAM: keep them summing to **at most 0.85** there, so the OS and Ray keep their headroom.

On a `vulkan` node whose GPU is integrated (an AMD APU such as Strix Halo), the GPU's memory is system RAM. Preflight sizes a `llama_server` deploy, whole or fractional, against what is really free: on AMD, the free part of the BIOS carve-out plus the free GTT, capped by `MemAvailable` less the same reserve as on a DGX Spark. It reads `/proc/meminfo`, not the container's memory limit, because GTT allocations don't count against `docker run --memory`. llama.cpp's own free figure ignores RAM that other processes hold, so without this a model loaded next to a `vllm` CPU deploy would be sized as if that RAM were still free.

Sharp edges:
- No SM/compute isolation between co-tenants — they time-slice like any two CUDA processes sharing a device (fine for one large + one small model; not a MIG/MPS substitute if both are large).
- On a multi-GPU node you can't pin which physical GPU a fractional deploy lands on — Ray picks.
- If a co-tenant *frees* VRAM while vLLM is mid-startup (profiling its own footprint), vLLM's internal consistency check can abort; Ray Serve's replica restart recovers automatically.

## Model source

The `model:` field accepts three forms. For built-in loaders, modelship **validates** the source on the driver before any Ray actor spins up — auth failures, missing repos, bad selectors, and (on `vllm`) GGUF files all surface at startup, not inside a stuck deployment. Weight **download** happens per-replica, on whichever node hosts it (see [Multi-node clusters](#multi-node-clusters)) — the driver only resolves metadata and pins the revision every node fetches.

| Form | Example | Notes |
|---|---|---|
| HF repo ID | `Qwen/Qwen3-7B` | Downloaded with a universal filter (prefers `*.safetensors`, skips `*.bin` when both exist) |
| Local path | `/mnt/nfs/models/qwen-7b` | A directory of HF-format files, or a single file for llama.cpp/vllm GGUF |
| `repo:filename` | `lmstudio-community/Qwen2.5-7B-Instruct-GGUF:*Q4_K_M.gguf` | Glob selector; must match exactly one file (or a sharded set, e.g. `*-of-*.gguf`) |

The `:filename` selector also works against a **local directory**: if `model:` is a directory path containing `:`, the selector matches files inside it; the loader gets the resolved file's full path.

### Multi-node clusters

Each node downloads its own copy of whatever gets scheduled onto it — **not** the driver's `HF_HOME` shared out to workers. A thin/control-only node that never hosts a replica downloads nothing; a node that does host one pulls exactly that model, pinned to the revision the driver validated (byte-identical weights across nodes even if the upstream repo changes between deploys).

- **Shared storage (NFS/EFS) for `MSHIP_CACHE_DIR` is optional**, not required — mount it to dedupe across nodes; without it, each node downloads its own, correctly.
- Cache paths resolve on each node from its own `MSHIP_CACHE_DIR` and `MSHIP_NODE_CACHE_DIR`, so they may differ between nodes. `mship` and the images set both; if you start a node's Ray yourself (`ray start`), export them there, or replicas on that node refuse to start.
- Replicas downloading the same model into the same cache take turns: one fetches while the rest wait (logging `waiting for download lease …`), then find it cached. Nodes with separate caches download in parallel. A replica killed mid-download has its partial files removed before the next attempt. The first download after a minute without any waits about 30s before it starts.
- Every node that can host a model needs its own disk and egress (HF rate limits apply per node).
- Every node that can host a gated model needs `HF_TOKEN` in its own environment; replicas read it from the node, not the driver.
- A local-path `model:` is resolved on whichever node hosts the replica — the path must exist on every node that could host it; there's no cross-node copying.

A model also only schedules onto a node whose variant runs its loader on the device it asks for (`cpu` has no `diffusers`, and `cuda` runs `vllm` only on a GPU, for instance): every node labels itself with its variant (`modelship/variant`), and every deploy selects the variants that run its loader on its device. `node_selector` narrows that further, e.g. `{modelship/variant: vulkan}` when both a cuda and a vulkan node could run the model, or a label you gave a node with `--node-labels`. See [Architecture: Capability-aware scheduling](architecture.md#capability-aware-scheduling).

See [Multi-node without Kubernetes](multi-node-docker.md) for the full non-k8s cluster setup (auth, ports, co-location).

### Multi-variant GGUF repos

If `model:` points at an HF repo with more than one `.gguf` file and no `:filename` selector, modelship raises at startup listing the variants:

```
HF repo 'lmstudio-community/Qwen2.5-7B-Instruct-GGUF' contains 5 GGUF variants — pick one with the `:filename` syntax (glob supported, must match exactly one file):
  - Qwen2.5-7B-Instruct-Q2_K.gguf
  - Qwen2.5-7B-Instruct-Q4_K_M.gguf
  - Qwen2.5-7B-Instruct-Q5_K_M.gguf
  - Qwen2.5-7B-Instruct-Q8_0.gguf
  - Qwen2.5-7B-Instruct-fp16.gguf
Example: model: lmstudio-community/Qwen2.5-7B-Instruct-GGUF:*Q4_K_M.gguf
```

## vLLM Loader

Chat/generation, embeddings, transcription, and translation. Configured via `vllm_engine_kwargs`.

Three vLLM settings are **not** keys here, because modelship derives them and setting them is a config error: `model` (the engine always loads the resolved top-level `model:`), `enable_extensible_kv_cache` (always off, so the KV cache is sized from the budget below rather than from the memory free after warmup) and `gpu_memory_utilization` (preflight's recommendation when it makes one, else the [memory budget](#the-memory-budget) over the GPU's total, at most the share or `0.9`; on CPU, where vLLM reads it as a *host RAM* fraction instead of VRAM, the RAM budget over the node's RAM; the share or `0.9` when the GPU probe reads no GPU). A tensor- or pipeline-parallel deploy keeps `0.9`.

| Field | Type | Default | Description |
|---|---|---|---|
| `tensor_parallel_size` | int | `1` | GPUs for tensor parallelism |
| `pipeline_parallel_size` | int | `1` | GPUs for pipeline parallelism |
| `max_model_len` | int | auto | Max sequence length; must be positive if set. Left unset on GPU, vLLM fits the largest context its own post-profiling memory allows (the min across workers, so TP/PP are covered). On `num_gpus: 0`, preflight sizes it from host RAM instead, falling back to that same auto-fit when it declines (missing `config.json`, unreadable KV-cache geometry, etc.). Setting it explicitly overrides both, and is required with `num_replicas` above `1` or `autoscaling_config` ([Scaling a Deployment](#scaling-a-deployment)) |
| `dtype` | string | `auto` | `auto`, `float16`, `bfloat16` |
| `tokenizer` | string | model default | Custom tokenizer path |
| `trust_remote_code` | bool | `false` | Allow remote code execution |
| `quantization` | string | — | e.g. `awq`, `gptq` |
| `enable_auto_tool_choice` | bool | — | Enable automatic tool/function calling |
| `tool_call_parser` | string | — | e.g. `llama3_json`, `hermes` |
| `enable_reasoning` | bool | — | `false` turns reasoning parsing off |
| `reasoning_parser` | string | — | e.g. `qwen3`, `deepseek_r1` |
| `default_chat_template_kwargs` | dict | — | Default variables for the chat template, e.g. `{"enable_thinking": false}` for Qwen3. Only the keys the template reads have an effect |
| `thinking_token_budget` | int | — | Most tokens a model may spend thinking; `0` skips thinking. See [Limiting thinking](#limiting-thinking) |
| `reasoning_config` | dict | — | `reasoning_start_str` and `reasoning_end_str` for the budget. See [Limiting thinking](#limiting-thinking) |
| `enforce_eager` | bool | — | Disable CUDA graph capture |
| `kv_cache_dtype` | string | — | e.g. `fp8` |
| `enable_prefix_caching` | bool | vLLM default: on | Disable to turn off vLLM's automatic prefix caching entirely. Not usually needed — every request is already cache-salted per caller identity (see [Identity-scoped prefix caching](architecture.md#identity-scoped-vllm-prefix-caching)); this is for an operator who wants caching off regardless of identity |
| `max_num_batched_tokens` | int | — | vLLM scheduler batch cap |
| `max_num_seqs` | int | — | Max concurrent sequences |
| `limit_mm_per_prompt` | dict | — | Per-modality multimodal item cap, e.g. `{"image": 4}` |
| `mm_processor_kwargs` | dict | — | Forwarded to the HF processor (e.g. `min_pixels`/`max_pixels` for Qwen2.5-VL) |

> **GGUF is not supported on the `vllm` loader** — vLLM 0.24 dropped in-tree GGUF, so a `.gguf` source is rejected at driver preflight, unconditionally regardless of GPU vs. CPU. Use `loader: llama_server` for GGUF; `vllm` takes safetensors, or AWQ/GPTQ/FP8 quants.

### Tool calling and reasoning

The tool parser is the vLLM parser that reads a tool call as the model's chat template writes it. The reasoning parser is the vLLM parser that reads the reasoning the chat template writes, alongside the tool parser. A template that writes no reasoning gets the parser named in the model's `config.json` when the template shows it thinks, or else `deepseek_r1`, vLLM's plain `<think>` parser, when the template uses `<think>`. The startup log names the parser picked. `tool_call_parser` and `reasoning_parser` name one instead; `enable_auto_tool_choice: false` and `enable_reasoning: false` switch one off.

On a model that reasons, `response_format` and a forced `tool_choice` (`required` or a named function) take effect once the reasoning ends: the answer arrives in `content` or `tool_calls` with the reasoning beside it, and `max_tokens` covers both.

On a template with an `enable_thinking` variable, a request's `reasoning_effort` (`reasoning.effort` on `/v1/responses`) sets it: `off` and `none` turn thinking off, any other value turns it on. That overrides `default_chat_template_kwargs`, and a request's own `chat_template_kwargs` overrides both.

### Limiting thinking

`thinking_token_budget` caps how long a model thinks: at the budget, vLLM writes `reasoning_end_str` and the model answers. It is the default and the ceiling for a request's own `thinking_token_budget` on `/v1/chat/completions`; `/v1/responses` has no such field.

`reasoning_end_str` is the parser's closing marker (`</think>` for `qwen3`) unless set. A sentence ahead of the marker gives cleaner answers:

```yaml
vllm_engine_kwargs:
  thinking_token_budget: 1024
  reasoning_config:
    reasoning_end_str: "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n"
```

`reasoning_start_str` is for a parser that declares no marker of its own. A model with no reasoning parser, or without both strings, has no budget, and the startup log says so.

### CPU (no GPU required)

Installable via the `vllm-cpu` extra (paired with `num_gpus: 0`) for quantized chat with no GPU — safetensors, or AWQ/GPTQ/compressed-tensors quants (CPU backend supports AWQ/GPTQ on x86 plus INT8 W8A8); GGUF is rejected here too.

`gpu_memory_utilization` means *host RAM* fraction on CPU, not VRAM (vLLM's own `0.9` would try to reserve 90% of node RAM and fail at worker init). Since it isn't a settable key, preflight's recommendation (the model's weights plus about four full-length sequences of KV cache, inside the RAM budget) applies when it can compute one; otherwise the RAM [budget](#the-memory-budget) over the node's RAM does. Set `max_model_len` explicitly for finer control. vLLM also reads `VLLM_CPU_KVCACHE_SPACE` (fixed GiB budget) and `VLLM_CPU_OMP_THREADS_BIND` (thread pinning) directly from the environment — vLLM-native, not modelship config.

Minimum config — preflight fills in the rest:

```yaml
models:
  - name: qwen-cpu
    model: Qwen/Qwen3-8B-AWQ
    usecase: generate
    loader: vllm
    num_gpus: 0
```

See `config/examples/vllm-cpu.yaml` for a complete example with tool calling.

### Examples

```yaml
models:
  - name: qwen                              # chat
    model: Qwen/Qwen3-0.6B
    usecase: generate
    loader: vllm
    num_gpus: 0.30
    vllm_engine_kwargs:
      max_model_len: 8192

  - name: llama                             # tool calling
    model: meta-llama/Llama-3.1-8B-Instruct
    usecase: generate
    loader: vllm
    num_gpus: 0.70
    vllm_engine_kwargs:
      enable_auto_tool_choice: true
      tool_call_parser: llama3_json

  - name: nomic-embed                       # embeddings
    model: nomic-ai/nomic-embed-text-v1.5
    usecase: embed
    loader: vllm
    num_gpus: 0.15
    vllm_engine_kwargs:
      trust_remote_code: true

  - name: whisper                           # transcription
    model: openai/whisper-large-v3-turbo
    usecase: transcription
    loader: vllm
    num_gpus: 0.15
    vllm_engine_kwargs:
      trust_remote_code: true
```

### Multi-GPU with tensor parallelism

`num_gpus: 2` is shorthand for "2 whole GPUs" — `tensor_parallel_size` is auto-derived. Setting both is redundant (a warning is logged); setting only `tensor_parallel_size`/`pipeline_parallel_size` is fine too. Each slot always owns one whole GPU.

```yaml
models:
  - name: llama-70b
    model: meta-llama/Llama-3.1-70B-Instruct
    usecase: generate
    loader: vllm
    num_gpus: 2
```

Multi-slot deploys always use vLLM's ray distributed executor: each TP/PP slot is its own Ray worker actor inside a Ray Serve placement group (`STRICT_PACK`, one whole-GPU bundle per slot, all on one node for NVLink).

> Fractional `num_gpus` (`< 1`) is **single-GPU only**. Combining it with `tensor_parallel_size > 1` or `pipeline_parallel_size > 1` is rejected at config time — Ray packs fractional placement-group bundles onto the same physical GPU, which breaks tensor parallelism. Share a GPU with `num_gpus: 0.x` and `tp: 1`; use whole-GPU integer `num_gpus` for TP.

## Diffusers Loader

HuggingFace Diffusers for image generation; any `AutoPipelineForText2Image`-compatible model works out of the box. Configured via `diffusers_config`:

| Field | Type | Default | Description |
|---|---|---|---|
| `dtype` | string | `float16` | `float16`, `bfloat16`, `float32` |
| `num_inference_steps` | int | `30` | Default denoising steps (overridable per request) |
| `guidance_scale` | float | `7.5` | Default classifier-free guidance scale (overridable per request) |

```yaml
models:
  - name: sd-turbo
    model: stabilityai/sd-turbo
    usecase: image
    loader: diffusers
    num_gpus: 0.35
    diffusers_config:
      dtype: "float16"
      num_inference_steps: 4
      guidance_scale: 0.0
```

## llama_server Loader

Runs GGUF models by launching a [`llama-server`](https://github.com/ggml-org/llama.cpp) subprocess and proxying its native OpenAI-compatible HTTP API. Chat templating, tool-call parsing, and reasoning parsing are all llama-server's own (`--jinja --reasoning-format auto`), not modelship's. `--parallel` request slots let concurrent requests actually overlap instead of serializing behind a single lock. It always runs modelship's own pinned build, which `mship bootstrap` installs and the Docker images ship (see [development.md](development.md#llama-server-binary-llama_server-loader)). llama-server runs with exactly the flags modelship passes: the `LLAMA_ARG_*`, `LLAMA_API_KEY` and `MTMD_BACKEND_DEVICE` environment variables llama.cpp would read as settings are dropped from its environment, and from `llama-fit-params`'s.

`num_gpus` accepts `0` (CPU-only), a fraction `< 1` (shares one physical GPU), or a whole integer — see [Sharing one GPU](#sharing-one-gpu). Configured via `llama_server_config`:

| Field | Type | Default | Description |
|---|---|---|---|
| `n_ctx` | int | unset | The most context one request can use. The slots share one context of this length, so llama-server's `-c` is `n_ctx`; with `kv_unified: false` each slot has its own, and `-c` is `n_ctx` × `parallel`. Unset, preflight gives the shared context, or each slot's, as much of the model's own context length as fits; when preflight is off or can't size a GPU deploy, llama-server's own fit does the same against the GPU's free memory. Without preflight, a CPU deploy takes the model's full training context (per slot with `kv_unified: false`), because llama.cpp fits only GPU memory. Preflight shells out to `llama fit-params`, which builds the real KV cache and compute buffers to solve `n_ctx`/`n_gpu_layers`/`tensor_split` together. On `num_gpus: 0` it fits against the node's free RAM (a container memory limit counts), less a reserve of 5% of the node's RAM plus 1 GiB, so each model is sized against what the ones loaded before it left. A model that preflight cannot fit into that, at its smallest context or at a set `n_ctx`, is not loaded and its deploy fails ([Troubleshooting](troubleshooting.md#could-not-be-sized-for-this-node)). A value is required with `num_replicas` above `1` or `autoscaling_config` ([Scaling a Deployment](#scaling-a-deployment)) |
| `n_batch` | int | unset | Logical batch size for prompt processing (`-b`). Unset, llama-server's default applies (2048), except on an encoder, where preflight sizes it: see [Embeddings](#embeddings-gguf). |
| `n_gpu_layers` | int | auto (preflight); `-1` when preflight declines or answers negatively | Layers offloaded to GPU when `num_gpus > 0`; forced to `0` when `num_gpus` is `0`. Preflight records a count only when `fit-params` returns a non-negative one, so a `-ngl -1` answer leaves this default in place while its `-c` answer still applies. `-1` hits llama-server's own auto-fit-to-free-memory path — verified for any negative value on b11699 (`--help`'s documented `'auto'`/`'all'` string tokens aren't reachable through this int field) |
| `threads` | int | `None` (llama-server's own: normally one per physical core of the machine) | Compute thread count (`--threads`); each keeps about one CPU busy while the model answers. `num_cpus` doesn't change it: it only reserves CPUs for scheduling, so set `threads` to limit what the model uses |
| `parallel` | int | `4` | Concurrent request slots (`--parallel`). Also becomes `max_ongoing_requests`'s default when that's unset, so overflow queues in Ray Serve rather than inside llama-server |
| `kv_unified` | bool | `true` | Share one context of `n_ctx` between the slots (`--kv-unified`); `false` gives each slot its own (`--no-kv-unified`) — see [Sharing the context between slots](#sharing-the-context-between-slots) |
| `chat_template` | string | — | Built-in template name (e.g. `chatml`) or a Jinja file path. Omit to use the GGUF's embedded template |
| `mmproj` | string | — | Multimodal projector file/repo ref for vision models — see [Vision](#vision-gguf) |
| `cache_reuse` | int | `0` | Min chunk size (tokens) for fuzzy KV-cache reuse via position-shifting (`--cache-reuse`). `0` means exact-prefix reuse only; raise it to also reuse chunks after a mid-prompt divergence (changed system prompt, swapped RAG doc) |
| `context_shift` | bool | `false` | Evict oldest tokens and keep generating when a slot's context fills, instead of erroring (`--context-shift`) |
| `cache_ram_mib` | int | `0` | Cap in MiB on llama-server's host-RAM cache of saved conversations (`--cache-ram`). `0` disables it, `-1` removes the cap |
| `ubatch_size` | int | unset | Physical max batch size (`-ub`) — the largest single memory lever after context itself. Unset, llama-server's default applies (512), except on an encoder, where preflight sizes it: see [Embeddings](#embeddings-gguf) |
| `flash_attn` | `on`/`off`/`auto` | `auto` | Flash Attention use (`-fa`) |
| `lazy_mode` | `on`/`off`/`auto` | `auto` | Where the engram table is read from (`--lazy-mode`) — see [Engram models](#engram-models). `on` and `off` need `preflight: false` |
| `cache_type_k` / `cache_type_v` | string | `f16` | KV cache quantization (`-ctk`/`-ctv`); also `f32`, `bf16`, `f8_e4m3` (not on a `vulkan` node: llama.cpp aborts), `q8_0`, `q4_0`, `q4_1`, `iq4_nl`, `q5_0`, `q5_1` |
| `tensor_split` | list[float] | `None` | Proportional offload split across GPUs (`-ts`). Preflight recommends an uneven split on heterogeneous cards |
| `override_tensor` | list[string] | `None` | Where to keep matching weights (`-ot`), as `pattern=buffer` entries such as `exps=CPU`; used only with a GPU. When a MoE model doesn't fit on its GPU, preflight moves some layers' experts to the CPU with it. It shrinks the context to llama.cpp's floor of 4096, per slot with `kv_unified: false` (or the model's training context, if smaller), before it moves any, so set `n_ctx` to keep more context at the cost of more experts on the CPU |
| `reasoning` | `on`/`off`/`auto` | `None` (llama-server default: `auto`, from the chat template) | Whether the model thinks (`--reasoning`) |
| `reasoning_budget` | int | `None` (llama-server default: unlimited) | Most tokens a model may spend thinking (`--reasoning-budget`); `0` skips thinking. The default and the ceiling for a request's own `thinking_budget_tokens` or `reasoning_budget_tokens` |
| `reasoning_budget_message` | string | — | Text written before the end-of-thinking marker when the budget runs out (`--reasoning-budget-message`). A sentence there gives cleaner answers, as on [vLLM](#limiting-thinking) |
| `reasoning_preserve` | bool | `None` (the chat template's own default) | `true` keeps the reasoning of past turns in the prompt (`--reasoning-preserve`), `false` drops it (`--no-reasoning-preserve`), on templates that support it |
| `media_allow_private_urls` | bool | `false` | Let llama-server fetch `image_url`/`audio_url` media from localhost and private (LAN) addresses (`--media-allow-private-urls`). Off, such a URL is refused; `data:` URIs and public URLs work either way |
| `spec` | map | — | Speculative decoding with an MTP head; off when absent. Needs `preflight: false` — see [Speculative decoding (MTP)](#speculative-decoding-mtp) |

On a GPU deploy, whatever doesn't fit on the GPU (layers, or a MoE model's experts) stays in RAM. `llama fit-params` sizes only the GPU, so preflight then asks it what the fitted launch keeps in RAM and refuses the deploy when that is more than the node has free, after the same reserve a CPU deploy keeps. Weights count even though llama.cpp maps them from the file: a model that pages its weights from disk is too slow to use. On a GPU that uses system RAM (a DGX Spark's GB10, an AMD iGPU), the GPU's part, a vision model's `mmproj` included, and the RAM part come out of the same free memory and are checked together.

Each slot keeps the prompt it last processed (`--cache-prompt`, always on), so a follow-up turn, or another chat with the same system prompt, only processes the new tokens. llama-server can also save a conversation to host RAM when an unrelated one takes its slot and restore it when it returns; `cache_ram_mib` caps that cache and defaults to `0` (off), because it grows after load, outside the memory `n_ctx` was sized against. Saved conversations take about as much RAM per token as the context itself. There is no persistent **on-disk** prompt cache; caching is in-memory only and doesn't survive a process restart, unlike modelship's disk cache for other loaders.

#### Sharing the context between slots

By default the slots share one context of `n_ctx`: it takes the memory of a single one whatever `parallel` is, and any request can use all of it. With `kv_unified: false` every slot has a context of its own, so four slots take four times the context memory at the same `n_ctx`, and no request ever waits for another's context:

```yaml
llama_server_config:
  parallel: 4
  kv_unified: false
  n_ctx: 16384
```

When the requests running at once fill the shared context, llama-server drops the prompts that idle slots keep, then pauses the newest request and continues it once another one finishes, so its answer stops for a while. It can't pause a request with images or audio, or one that asks for several answers (`n`): when only those are running, all of them fail with a server error, and the log says `Context size has been exceeded.` Set `n_ctx` for the requests you expect at the same time, not for the longest one, or `parallel: 1` to answer one request at a time.

Some models (Qwen3.5, for example) keep extra state per slot, which preflight doesn't count for a shared context: about 130 MiB for Qwen3.5-4B with 4 slots.

#### MLA models (DeepSeek, MiniCPM3)

llama.cpp caches the compressed latent for MLA architectures only when the GGUF ships split `attn_k_b`/`attn_v_b` projections. Conversions predating that support carry a fused `attn_kv_b` and fall back to full per-head K/V — for DeepSeek-V2-Lite that is 276,480 B/token instead of 31,104, so the same VRAM buys ~8.9x less context. `llama fit-params` builds the real KV cache either way, so `n_ctx` is sized correctly for whichever layout the file has — but the only way to recover the missing context is to use a newer conversion. Nothing in the model's metadata reveals this, so check the tensor names if a GGUF sizes far smaller than expected.

Minimum config — preflight fills in `n_ctx` and `n_gpu_layers`:

```yaml
models:
  - name: "qwen-llama-server"
    model: "lmstudio-community/Qwen3-8B-GGUF:*Q4_K_M.gguf"
    usecase: "generate"
    loader: "llama_server"
    num_gpus: 1
```

### Tool calling and reasoning vs. the OpenAI spec

Both parsers are auto-detected from the model's chat template — no modelship-level override. Behaviour is per model family, not per loader, so test against the specific model in use:

- **Named-function forcing.** `tool_choice: {"type": "function", "function": {"name": "X"}}` forces a call to `X`, and `{"type": "allowed_tools", …}` limits the calls to the tools it names. A name that matches none of the request's `tools` is refused with a 400.

`response_format`/`json_schema` can combine with reasoning in the same request; `logprobs`/`top_logprobs` are forwarded and returned.

### Vision (GGUF)

Set `mmproj` to a multimodal projector file (local path or `repo:filename`) to enable image input. Requests with `image_url`/`input_image` content parts are rejected at the gateway when `mmproj` isn't configured; an image in a tool's result isn't, the model reads a short notice in its place.

```yaml
models:
  - name: "qwen-vl-llama-server"
    model: "lmstudio-community/Qwen3-VL-8B-Instruct-GGUF:*Q4_K_M.gguf"
    usecase: "generate"
    loader: "llama_server"
    llama_server_config:
      mmproj: "lmstudio-community/Qwen3-VL-8B-Instruct-GGUF:mmproj-Qwen3-VL-8B-Instruct-F16.gguf"
```

### Speculative decoding (MTP)

Set `spec` to draft tokens with a model's multi-token-prediction head (llama.cpp's `--spec-type draft-mtp`). The head is either in the model's own GGUF, or a separate file named by `draft_model`.

```yaml
models:
  - name: gemma
    model: "unsloth/gemma-4-26B-A4B-it-GGUF:*UD-Q4_K_XL.gguf"
    loader: llama_server
    usecase: generate
    num_gpus: 1
    preflight: false
    llama_server_config:
      spec:
        type: draft-mtp
        draft_model: "unsloth/gemma-4-26B-A4B-it-GGUF:mtp-*.gguf"
        draft_n_max: 2
```

Every field of `spec` but `type` is optional. An unset one passes no flag, so llama-server's own default applies.

| Field | Type | Flag | Description |
|---|---|---|---|
| `type` | `draft-mtp` | `--spec-type` | Required |
| `draft_model` | string | `-md` | The MTP head's GGUF, written like `mmproj`: `repo:file`, `repo:glob` (subfolders match), a local file or a local `dir:glob`. It is downloaded like the model, and llama-server gets its local path. Leave it out when the MTP layers are in the model's own GGUF |
| `draft_n_max` | int ≥ 1 | `--spec-draft-n-max` | Number of tokens to draft |
| `draft_n_min` | int ≥ 0 | `--spec-draft-n-min` | Minimum number of drafted tokens to use |
| `draft_p_min` | float, 0–1 | `--spec-draft-p-min` | Minimum speculative decoding probability |
| `draft_cache_type_k` / `draft_cache_type_v` | string | `-ctkd` / `-ctvd` | The drafter's KV cache types, from the same list as `cache_type_k` |
| `draft_n_gpu_layers` | int, `auto` or `all` | `-ngld` | The drafter's layers on the GPU. Not passed when `num_gpus` is `0` |
| `draft_n_ubatch` | int ≥ 1 | `--spec-draft-n-ubatch` | The drafter's physical batch size |

- `spec` needs `preflight: false`: `llama fit-params` can't size a drafter. See [Preflight off](#preflight-off).
- Leave room for the drafter: llama.cpp's own fit may not count it.

### Engram models

Some models carry a large per-layer embedding table, which Qwen calls the engram (`per_layer_token_embd`; Qwen4, Gemma 4 and others). llama.cpp can read it from disk on demand instead of holding it in memory, and `lazy_mode` is its `--lazy-mode`:

- `auto` (default) — llama.cpp decides. It reads a table over 4 GiB from disk, except on an integrated GPU (for example Strix Halo or DGX Spark), where under the default load mode it keeps the table in memory.
- `on` — always read the table from disk. Use it to get the memory back on an integrated GPU; reading from disk can cost speed.
- `off` — always keep the table in memory.

```yaml
models:
  - name: qwen4
    model: "unsloth/Qwen4-35B-A3B-GGUF:*UD-Q4_K_M*.gguf"
    usecase: generate
    loader: llama_server
    num_gpus: 1
    preflight: false
    llama_server_config:
      lazy_mode: on
      n_ctx: 32768
```

- `on` and `off` need `preflight: false`: preflight doesn't account for where the table is kept. See [Preflight off](#preflight-off).
- Under `auto` with preflight on, preflight counts the table as memory even where llama.cpp reads it from disk, so it can ask for more RAM than the model uses.
- On a CPU deploy, set `n_ctx`: unset, llama-server's own fit counts the table as memory and picks a smaller context.
- A model with no such table is unaffected.
- Keep the model on a local SSD when the table is read from disk.

### Embeddings (GGUF)

```yaml
models:
  - name: nomic-embed-server
    model: "nomic-ai/nomic-embed-text-v1.5-GGUF:nomic-embed-text-v1.5.Q4_K_M.gguf"
    usecase: embed
    loader: llama_server
```

llama-server refuses an input larger than one batch when the model is an encoder (nomic-embed, BGE, EmbeddingGemma and other BERT-style models). For those, preflight sets an unset `n_batch` and `ubatch_size` to the longest input the model takes: `n_ctx`, or the model's own context length when that is smaller or `n_ctx` is unset. A longer context needs a larger compute buffer, so lower `n_ctx` to save memory. A causal embedding model, such as Qwen3-Embedding, has its input split and gets no recommendation.

With `preflight: false` llama-server's own default applies, 512 tokens per batch, so an encoder needs both fields set to take longer inputs.

## stable-diffusion.cpp Loader

Runs [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)'s `sd-server` as a subprocess (the pinned build `mship bootstrap` installs, see [development.md](development.md#sd-server-binary-stable_diffusion_cpp-loader)), for GGUF-quantized diffusion checkpoints (SD1.5, SDXL, SD-Turbo, Flux). It runs on the GPU on `cuda`, `vulkan` and `metal` nodes, and on the CPU everywhere. `usecase` defaults to `image`; serves `/v1/images/generations`, `/v1/images/edits`, `/v1/images/variations`.

`num_gpus` is `0` (CPU), a fraction below `1` (shares one GPU), or `1`. sd-server queues requests and generates one at a time. A client that disconnects cancels its request, queued or running; a running one stops at the end of its current sampling step.

On a fractional `num_gpus`, the loader passes sd.cpp a GPU budget (`max_vram`), with preflight on or off: the [memory budget](#the-memory-budget) (the smaller of the share and the memory free at load), less what sd.cpp doesn't count (1 GiB on `cuda`, 0.25 GiB on `vulkan` and `metal`). When the model's files plus 0.5 GiB fit that budget, preflight sets `auto_fit: false` and the weights stay on the GPU, with sd.cpp splitting a large image's compute to stay inside the budget. When they don't, it leaves sd.cpp's auto-fit on and logs a warning. Auto-fit puts what doesn't fit on the GPU in RAM, up to the free RAM less 2 GiB or 10%, and reads the rest from disk as it runs. It reads the node's free RAM, not a container's memory limit. A whole GPU keeps sd.cpp's own fitting.

Configured via `stable_diffusion_cpp_config`:

| Field | Type | Default | Description |
|---|---|---|---|
| `sample_steps` | int | `20` | Denoising steps (`--steps`) |
| `cfg_scale` | float | `7.0` | Classifier-free guidance scale (`--cfg-scale`) |
| `guidance` | float | sd.cpp's (`3.5`) | Distilled guidance, for models with a guidance input such as Flux (`--guidance`) |
| `sample_method` | string | `default` | Sampler (`--sampling-method`); `default` lets sd.cpp pick per architecture |
| `scheduler` | string | `default` | Denoiser sigma scheduler (`--scheduler`) |
| `wtype` | string | `default` | On-the-fly weight quantization (`--type`, e.g. `q4_0`, `q8_0`, `f16`); `default` keeps the file's |
| `n_threads` | int | `-1` | CPU threads (`--threads`); `-1` lets sd.cpp pick |
| `vae_tiling` | bool | `false` | Tile the VAE decode to cut peak memory (`--vae-tiling`; recommended by preflight on a CPU deploy with little free RAM) |
| `flash_attn` | string | sd.cpp's (`auto`) | `on`, `off`, `auto`, or module assignments such as `auto,vae=off` (`--flash-attn`) |
| `clip_on_cpu` / `vae_on_cpu` | bool | `false` | Run the text encoder / VAE on the CPU on a GPU deploy (`--backend te=cpu,vae=cpu,<gpu>`) |
| `offload_to_cpu` | bool | `false` | Keep weights in RAM and move them to the GPU when needed (`--offload-to-cpu`) |
| `max_vram` | float | the memory budget on a fractional `num_gpus` | GPU budget in GiB (`--max-vram`) |
| `auto_fit` | bool | set by preflight | sd.cpp's placement of weights by free memory (`--auto-fit`) |
| `diffusion_model_path` / `clip_l_path` / `clip_g_path` / `t5xxl_path` / `vae_path` | string | — | Standalone component paths for split checkpoints (pre-placed local paths) |

`MSHIP_LOG_LEVEL=TRACE` makes sd-server verbose. GGUF variants in an HF repo use the same `:filename` syntax as the llama_server loader (see [Model source](#model-source)). The first launch of a `metal` deploy on a machine compiles Metal's shaders, about 20 s.

```yaml
models:
  - name: sd21-turbo
    model: "gpustack/stable-diffusion-v2-1-turbo-GGUF:*Q4_1.gguf"
    usecase: image
    loader: stable_diffusion_cpp
    num_gpus: 0.25
    stable_diffusion_cpp_config:
      sample_steps: 4
      cfg_scale: 1.0
```

## whispercpp Loader

Runs [whisper.cpp](https://github.com/ggml-org/whisper.cpp) speech-to-text in-process via [`pywhispercpp`](https://github.com/absadiki/pywhispercpp) bindings — no subprocess, unlike `llama_server`. CPU-only on Linux, so a `num_gpus > 0` deploy schedules only onto a `metal` node. There, `num_gpus > 0` (including a fraction, to share the GPU) enables Metal offload — no separate VRAM knob, just a plain on/off switch, so the model's own footprint determines whether it fits its share.

Configured via `whispercpp_config`:

| Field | Type | Default | Description |
|---|---|---|---|
| `n_threads` | int | `num_cpus`, at most one per physical core; whisper.cpp's `min(4, cores)` when `num_cpus` is below 1 | Compute thread count |
| `flash_attn` | bool | `true` (whisper.cpp's default) | ggml flash attention |

A request with no `language` is decoded in the language whisper.cpp detects (English on a `.en` model), and `verbose_json` reports that language.

`model:` accepts:
- A whisper.cpp model name (e.g. `base.en`, `large-v3-turbo`), shorthand for `ggerganov/whisper.cpp:ggml-<name>.bin` — pinned, validated at deploy time, and cached under `huggingface/` like any HF ref. The [repo's file list](https://huggingface.co/ggerganov/whisper.cpp/tree/main) shows every name.
- A local path or HF `repo:filename` pointing at a `ggml-*.bin` file, resolved like every other loader. Both GGUF and safetensors are rejected with a pointer at the right form.

```yaml
models:
  - name: "whisper-cpp-base"
    model: "base.en"
    usecase: "transcription"
    loader: "whispercpp"
    num_cpus: 2
```

See `config/examples/whispercpp.yaml` for every `model:` form and a Metal example.

## sherpa_onnx Loader

Runs [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) in-process via its Python bindings: text to speech with Kokoro, offline speech to text with Parakeet, and streaming speech to text with Nemotron. CPU only — never touches CUDA or CoreML, so `num_gpus` is ignored entirely (any value accepted at config time, forced to `0` at deploy with a warning if nonzero) and reserves no GPU capacity another deploy could use.

`model:` is not an HF repo or path — it's a name from a curated built-in registry (or a local directory whose basename matches one). Each name maps to a tarball with a pinned sha256 in modelship's own [`model-bundles`](https://github.com/modelship-ai/model-bundles) releases (unmodified copies of the sherpa-onnx project's files), downloaded and cached under `<cache_root>/sherpa_onnx/<name>-<sha256 prefix>/` on first use.

| Name | `usecase` | Notes |
|---|---|---|
| `kokoro-en-v0_19` | `tts` | 11 speakers. English only. Includes `af_bella` |
| `kokoro-multi-lang-v1_0` | `tts` | 54 speakers. English, Mandarin, Japanese, and more. Includes `af_bella` and `af_heart` |
| `sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8` | `transcription` | NVIDIA's Parakeet TDT 0.6b v3 (CC-BY-4.0): 25 European languages, punctuated, with word timestamps. About 30× faster than real time on 2 threads |
| `sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-160ms-int8-2026-06-11` | `transcription` | NVIDIA's Nemotron 3.5 ASR streaming 0.6b, 160 ms chunks (OpenMDW-1.1): streaming, 35 languages, punctuated, with word timestamps. About 3.5× faster than real time on 2 threads, so 2 CPUs keep up with about 7 streams at once; ~0.9 GiB loaded, ~21 MiB per open stream |

`usecase` must be the one the name's row gives.

```yaml
models:
  - name: "kokoro"
    model: "kokoro-en-v0_19"
    usecase: "tts"
    loader: "sherpa_onnx"
    num_cpus: 2
```

| `sherpa_onnx_config` key | Default | Description |
|---|---|---|
| `default_voice` | the bundle's first voice | `tts` models only. The voice for a `/v1/audio/speech` request that names no voice, or one the bundle doesn't have (for example OpenAI's `alloy`). Must be one of the bundle's voices. A voice the bundle has, or a numeric speaker id within range, is always used as given |

```yaml
models:
  - name: "kokoro"
    model: "kokoro-multi-lang-v1_0"
    usecase: "tts"
    loader: "sherpa_onnx"
    sherpa_onnx_config:
      default_voice: "af_heart"
```

A `tts` model serves `/v1/audio/speech` in the request's `response_format`:

| `response_format` | Content type | |
|---|---|---|
| `mp3` | `audio/mpeg` | The default; constant bitrate |
| `opus` | `audio/opus` | In an Ogg file |
| `flac` | `audio/flac` | 16-bit; sent once the whole speech is generated |
| `wav` | `audio/wav` | 16-bit PCM; its header gives the length as unknown (`0xFFFFFFFF`), so count the samples for the duration |
| `pcm` | `audio/pcm` | The samples of `wav` without its header: 16-bit signed little-endian, mono, at the model's rate (24 kHz for Kokoro) |

Except for `flac`, the audio is sent as it is generated, a sentence or so at a time, so a player can start before the speech is finished. If generation fails after the first audio went out, the connection closes before the end of the reply, and an HTTP client reports an incomplete body.

`aac` is refused with a 400. With `stream_format: "sse"`, every `speech.audio.delta` carries `pcm` as the audio is generated, and naming another format is a 400.

A speech-to-text model serves `/v1/audio/transcriptions` in every `response_format` and with `stream`. `verbose_json` has a segment per sentence, and word timestamps when `timestamp_granularities` includes `word`; it reports `language` as the request's, or `unknown`. A request's `prompt` is accepted and ignored.

Parakeet, offline:

- It finds the language itself and takes none: a request's `language` is accepted and ignored.
- Audio longer than 30 s is cut at its pauses into pieces of at most 30 s, found with [Silero VAD](https://github.com/snakers4/silero-vad), which the model downloads beside its bundle. With `stream`, each piece is a `transcript.text.delta`.
- Every piece is transcribed with half a second of silence before it, or Parakeet adds words to the end of some short recordings. Word and segment times leave the silence out. Digital silence comes back empty; noise without speech may be heard as a short word such as "Uh".

Nemotron, streaming:

- A request's `language` (`en`, `de`, …) is passed to the model; without one it detects the language, punctuating less. It reports none.
- The whole file goes through one stream, however long. With `stream`, a `transcript.text.delta` follows each second of audio whose text grew.

```yaml
models:
  - name: "parakeet"
    model: "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"
    usecase: "transcription"
    loader: "sherpa_onnx"
    num_cpus: 2

  - name: "nemotron"
    model: "sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-160ms-int8-2026-06-11"
    usecase: "transcription"
    loader: "sherpa_onnx"
    num_cpus: 2
```

See `config/examples/sherpa-onnx.yaml` for the local-directory form.

## Scaling a Deployment

Use `num_replicas` to run several identical copies. The gateway sends a conversation's turns to the same replica while it isn't much busier than the others ([Conversation-affinity routing](architecture.md#conversation-affinity-routing)).

```yaml
models:
  - name: "kokoro"
    model: "kokoro-en-v0_19"
    usecase: "tts"
    loader: "sherpa_onnx"
    num_cpus: 2
    num_replicas: 2
```

A `vllm` or `llama_server` model with `num_replicas` above `1` or an `autoscaling_config` must set its context length: `vllm_engine_kwargs.max_model_len`, or `llama_server_config.n_ctx`. The config is rejected without it. Left unset, each replica would fit its own context to the node it lands on, so the same request could succeed on one replica and overflow the context on another. To pick a value, deploy the model with one replica and read the context from its `deployed` log line.

```yaml
models:
  - name: "qwen"
    model: "lmstudio-community/Qwen3-0.6B-GGUF:*Q4_K_M.gguf"
    usecase: "generate"
    loader: "llama_server"
    num_cpus: 2
    num_replicas: 2
    llama_server_config:
      n_ctx: 8192
```

Changing `num_replicas` on a deployed model changes the running deployment: its replicas keep serving while Ray Serve starts or stops the others, and `--replace-strategy` plays no part. A scale-down runs before the request's new deployments come up and a scale-up after them ([What a deploy changes](#what-a-deploy-changes)). The deploy waits for the new count, so a scale-up the cluster has no room for holds the gateway's deploy queue like any pending deploy; `mship deploy --cancel` puts the committed count back. Any other change to the model replaces its deployment. Setting the context length on a model deployed without one is such a change, so set it from the first deploy when you plan to scale.

## Autoscaling

Set `autoscaling_config` instead of a fixed `num_replicas` to let Ray Serve grow/shrink replica count with load. The two are mutually exclusive — setting both is a config error.

```yaml
models:
  - name: "bursty-llm"
    model: "Qwen/Qwen3-0.6B"
    usecase: "generate"
    loader: "vllm"
    num_gpus: 0.3
    vllm_engine_kwargs:
      max_model_len: 8192        # required with autoscaling_config
    autoscaling_config:
      min_replicas: 1            # floor; 0 enables scale-to-zero (cold-start on first request)
      max_replicas: 4            # ceiling
      target_ongoing_requests: 8 # autoscaler setpoint: in-flight requests per replica (lower = scales out sooner)
      initial_replicas: 1        # seed count on first deploy, before load signal (default: min_replicas)
      upscale_delay_s: 10        # debounce before scaling out
      downscale_delay_s: 300     # debounce before scaling in (longer avoids thrashing GPU warm-up)
```

| Field | Type | Description |
|---|---|---|
| `min_replicas` | int | Lower bound. Default `1`. `0` enables scale-to-zero |
| `max_replicas` | int | Upper bound. Default `1`. Must be `≥ min_replicas` |
| `initial_replicas` | int | Seed count before the autoscaler has a load signal. Default: `min_replicas` |
| `target_ongoing_requests` | float | Desired in-flight requests per replica — the autoscaler's setpoint. Lower scales out sooner. Default: Ray Serve's own |
| `upscale_delay_s` | float | Seconds of sustained over-load before adding replicas. Default: Ray Serve's own |
| `downscale_delay_s` | float | Seconds of sustained under-load before removing replicas. Default: Ray Serve's own. Raise it to avoid thrashing on models with slow GPU warm-up |

Changing `autoscaling_config` on a deployed model is applied to the running deployment like a `num_replicas` change ([Scaling a Deployment](#scaling-a-deployment)): its replicas keep serving, and the current count is kept within the new bounds.

## Environment Variables

| Variable | Description | Default |
|---|---|---|
| `HF_TOKEN` | HuggingFace access token. Read from each node's own environment, never forwarded by the driver | — |
| `MSHIP_CACHE_DIR` | Model cache directory (HuggingFace, sherpa_onnx, etc.); may be shared storage | `$MSHIP_HOME/cache` (`/data/cache` in the images) |
| `MSHIP_NODE_CACHE_DIR` | Node-local compile/JIT cache directory (vLLM, Triton, FlashInfer); must not be shared storage | `$MSHIP_HOME/node-cache` (`/data/node-cache` in the images) |
| `MSHIP_STATE_STORE` | State-store connection URI for the gateways' deploy versions + `/v1/responses` conversations (see [State store](#state-store-mship_state_store)) | `memory://` |
| `MSHIP_SECRETS_FILE` | The head's secrets file (see [Secrets](#secrets)) | `$MSHIP_HOME/secrets.yaml` |
| `MSHIP_DEPLOY_SWITCH_TIMEOUT_S` | Seconds a deploy waits, once its new models are running, for every gateway replica to switch to them before it rolls back. Read by the deploy coordinator, set on the process that creates it (`start`) | `60` |
| `MSHIP_DEPLOY_CANCEL_GRACE_S` | Seconds a cancelled deploy's worker gets to start its rollback before it is killed and a new worker rolls back instead. Read by the deploy coordinator, set on the process that creates it (`start`) | `30` |
| `MSHIP_REDIS_PASSWORD` | Password for a `redis://`/`rediss://` state store. Read from each node's own environment, never forwarded by the driver | — |
| `MSHIP_GATEWAY_NAME` | Name for the API gateway app | `modelship` |
| `MSHIP_GATEWAY_MIN_REPLICAS` / `MSHIP_GATEWAY_MAX_REPLICAS` | Range each API gateway autoscales in, set on `start`; a gateway `deploy` creates uses the head's | `1` / `4` |
| `MSHIP_GATEWAY_TARGET_ONGOING_REQUESTS` | Ongoing requests per gateway replica that autoscaling aims for | `64` |
| `MSHIP_GATEWAY_MAX_ONGOING_REQUESTS` | Most requests one gateway replica handles at once | `1024` |
| `MSHIP_OPENAI_API_PORT` | Port for the OpenAI-compatible API | `8000` |
| `MSHIP_MAX_REQUEST_BODY_BYTES` | Maximum allowed request body size in bytes | `52428800` (50 MB) |
| `MSHIP_LOG_TARGET` | Log target: `console` or syslog URI | `console` |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | OpenTelemetry OTLP endpoint for log export. Requires `uv sync --extra otel` | — |
| `CUDA_DEVICE_ORDER` | GPU enumeration order; set to `PCI_BUS_ID` for deterministic ordering in multi-GPU systems | `PCI_BUS_ID` |
| `MSHIP_RAY_DASHBOARD_HOST` | Ray dashboard bind host (`--ray-dashboard-host`), `start` only. Dashboard always starts; this sets *where* it binds — `0.0.0.0` exposes it beyond the container (the ShadowRay/CVE-2023-48022 exposure vector), so only do this on a trusted network | `127.0.0.1` |
| `MSHIP_RAY_AUTH` | Ray cluster authentication (`--enable-ray-auth`), `start` only. `true` makes `start` require a bearer token for the dashboard and all cluster-internal RPC: `MSHIP_RAY_AUTH_TOKEN`, or one Ray generates at `~/.ray/auth_token`. The OpenAI API and Prometheus metrics are never gated either way | `false` |
| `MSHIP_GCS_PORT` | Ray GCS server port, `start` only. Pinned so `mship join --gcs-address` has a stable target; not `6379` since that collides with the recommended same-host Redis state store under `--network=host` | `6380` |
| `MSHIP_RAY_DASHBOARD_PORT` | Ray dashboard port, `start` only. Needed only when running multiple modelship heads on one host under `--network=host` | `8265` |
| `MSHIP_GCS_ADDRESS` | The head's GCS address as `host[:port]` (port `6380` by default) that `mship join` joins (`--gcs-address`) | — |
| `MSHIP_RAY_AUTH_TOKEN` | The Ray auth token, never a flag. `join`/`deploy` send it to a cluster started with `--enable-ray-auth`; `start --enable-ray-auth` uses it instead of generating one, and refuses it without the flag | — |
| `MSHIP_NODE_NUM_CPUS` | Override: CPUs this node reserves | auto-detect |
| `MSHIP_NODE_NUM_GPUS` | Override: GPUs this node reserves. Refused at startup if it exceeds what the container can actually see | auto-detect |
| `MSHIP_NODE_LABELS` | Ray labels for this node as `KEY=VALUE[,KEY=VALUE...]` (`--node-labels`), matched by a model's `node_selector`. The `modelship/` prefix is reserved | — |
| `RAY_OBJECT_STORE_SHM_SIZE` | Shared memory for Ray object store | `8g` |
| `VLLM_USE_V1` | Use vLLM v1 API | `1` |
| `ONNX_PROVIDER` | ONNX Runtime execution provider | `CUDAExecutionProvider` |
| `NVIDIA_CUDA_VERSION` | CUDA toolkit version | `12.8.1` |

### State store (`MSHIP_STATE_STORE`)

One pluggable store holds each gateway's **deploy versions** (the model set its last successful deploy committed, and the one before it; a deploy with no models redeploys what's missing from it to self-heal after cluster loss) and **`/v1/responses` conversations** (see [Stateful responses](#stateful-responses)). A single connection URI picks the backend and carries its connection:

| URI | Backend | Durability |
|---|---|---|
| `memory://` (default) | dict shared cluster-wide by a detached Ray actor on the head node | survives a deploy re-run, a deploy or gateway coordinator restart, a gateway-replica restart — **not** cluster death |
| `redis://host:6379/0` (`rediss://` = TLS) | one JSON value per key in Redis | survives head, deploy or gateway coordinator death **and** cluster loss; password comes from `MSHIP_REDIS_PASSWORD`, not the URI |

Redis keys live under `modelship/state/`. Add `?namespace=<name>` (letters, digits, `.`, `_`, `-`) to put them under `modelship/state/<name>/`, so clusters sharing one Redis db keep separate state. The Helm chart sets it per release.

`memory://` is cluster-scoped, not process-local — every gateway replica and model actor shares one detached Ray actor on the head node, so it's correct at any replica count and outlives any worker node. Sized for small-traffic single-node deployments: every operation is a Ray RPC through that one actor, and large values spill to the object store.

`mship start` sets the store for the whole cluster; `mship deploy` takes none and uses the head's.

A password belongs in `MSHIP_REDIS_PASSWORD` on every node, not in the URI: the head forwards the URI to gateway and model replicas in `runtime_env`, which is plain-text cluster metadata, so the URI travels password-free and each node adds its own before connecting (percent-encoded, so `/`, `#`, `%` and friends in a password are safe). A password inside `--state-store`/`MSHIP_STATE_STORE` is rejected at startup.

The Helm chart always sets `redis://…` in Kubernetes (with the password from its Secret as `MSHIP_REDIS_PASSWORD` on every pod); the same Redis also backs Ray GCS fault tolerance (chart's **Head-node HA** section) and keeps each gateway's committed version across a head restart, so routing carries on without a redeploy.

> A `file://` backend existed before v0.7.0 and was removed: a poor fit for per-turn conversation snapshots (one JSON file each, no native TTL, last-writer-wins across replicas). Migrate `--state-store file://…`/`MSHIP_STATE_DIR` to `redis://`, or drop to `memory://` if you don't need to survive cluster loss.

### Stateful responses

`/v1/responses` keeps conversations server-side, so a follow-up turn sends only the new input instead of replaying the whole history:

```bash
curl localhost:8000/modelship/v1/responses -H 'Content-Type: application/json' \
  -d '{"model": "qwen", "input": "my name is Alex"}'
# response id comes back in `id`

curl localhost:8000/modelship/v1/responses -H 'Content-Type: application/json' \
  -d '{"model": "qwen", "input": "what is my name?", "previous_response_id": "resp_…"}'
```

| Route | Purpose |
|---|---|
| `POST /v1/responses` | `store` (default **true**) persists the response; `previous_response_id` continues from one; `background: true` queues instead of blocking |
| `GET /v1/responses/{id}` | Fetch a stored response — for a background response, poll until `status` is terminal |
| `DELETE /v1/responses/{id}` | Drop a stored response; on an in-flight background response this implies cancel |
| `POST /v1/responses/{id}/cancel` | Cancel an in-flight background response |
| `GET /v1/responses/{id}/input_items` | The input a stored response was produced from |

Send `"store": false` to opt out of storage — no id to continue from. An unknown, expired, or already-deleted `previous_response_id` is `400` (`previous_response_not_found`), as on OpenAI; an unreachable state store is `503` (never a silent stateless fallback).

`"background": true` returns `status: "queued"` immediately instead of blocking; poll `GET` until `status` reaches a terminal value (`completed`/`incomplete`/`failed`/`cancelled`). Requires `store`. Combined with `"stream": true`, the initial call instead streams live, and a disconnected client can resume with `GET /v1/responses/{id}?stream=true&starting_after=<last sequence_number seen>` — the replay buffer is short-lived (`MSHIP_RESPONSES_STREAM_BUFFER_TTL_S`, default 600s). Use `redis://` for production background use, since a background response must outlive the request that created it.

Conversations are scoped to the caller's identity, so one caller can never read or continue another's. **Without a trusted identity header, every caller shares the single `unscoped` identity** — one conversation pool. Set `MSHIP_TRUSTED_IDENTITY_HEADER` (see [Trusted identity header](#trusted-identity-header)) before serving more than one user.

| Variable | Description | Default |
|---|---|---|
| `MSHIP_RESPONSES_TTL_S` | How long a stored response can be fetched or continued from. A conversation's history lives until this long after its last turn. Values under `86400` (24 hours) are raised to it; `0` disables expiry | `2592000` (30 days) |
| `MSHIP_STATE_SWEEP_INTERVAL_S` | How often the `memory://` store reclaims expired keys. `0` disables sweeping | `300` |

Sizing: each turn stores only its own input and output, so an *n*-turn conversation costs O(n) storage. A client that sends its whole history in `input` on every call, with no `previous_response_id`, stores it again each time; send `"store": false` if it doesn't need the stored copy. On the default `memory://` that all sits in one Ray actor's RAM for up to the TTL, so for sustained multi-user traffic lower `MSHIP_RESPONSES_TTL_S` or move to `redis://`.
