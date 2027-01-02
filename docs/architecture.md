# Architecture

## Overview

Modelship is a **FastAPI gateway** exposing an OpenAI-compatible API, built on [Ray Serve](https://docs.ray.io/en/latest/serve/) for deployment orchestration. Inference backends:

- **[vLLM](https://github.com/vllm-project/vllm)** — continuous batching + PagedAttention, GPU or CPU
- **llama-server** — proxied `llama-server` subprocess for quantized GGUF chat/embeddings/vision, CPU or GPU
- **[HuggingFace Diffusers](https://github.com/huggingface/diffusers)** — image generation via `AutoPipelineForText2Image`
- **stable-diffusion.cpp** — `sd-server` subprocess for GGUF SD/Flux image generation, CPU or GPU (CUDA, Vulkan, Metal)
- **sherpa-onnx** — TTS (Kokoro) and STT (Parakeet, or Nemotron for streaming), CPU
- **whisper.cpp** — STT via `pywhispercpp`, CPU everywhere plus Metal on Apple Silicon

## Request Lifecycle

1. Client sends a request to the FastAPI gateway (e.g. `POST /v1/chat/completions`)
2. The gateway identifies the target model from the request body and looks up the deployment serving it — `404` for a model the gateway doesn't have, `503` for a configured model with nothing serving yet
3. The request is forwarded to the model's Ray Serve deployment via a `RawRequestProxy` (serializable headers)
4. The deployment runs inference and streams the response back as JSON or SSE
5. A client that leaves cancels the call through Serve. A gateway replica that dies can't, so each call carries the replicas it came through (`CallContext.callers`) and the model replica stops it once one of them dies: one caller watch per process pings each caller with calls in flight once a second (`modelship/infer/caller_watch.py`), and the call's guard stops it (`modelship/infer/caller_guard.py`)

## Model Deployments

Each model in `models.yaml` becomes an isolated Ray Serve deployment (`ModelDeployment` actor):

- **Independent lifecycle** — one model crashing doesn't affect others. Serve restarts a crashed replica; if a model's replicas keep dying before they run, 3 per replica since it last had all its replicas running, the deploy coordinator deletes its deployment. The model stays configured and answers 503, and `mship deploy` brings it back
- **Per-model GPU budgeting** — `num_gpus` controls VRAM allocation (e.g. `0.7` for 70%)
- **One load per node** — a replica loading its model holds its node's lease from the deploy coordinator (`DeployCoordinator`, pinned to the head node), so loads on the same node run one at a time and their memory spikes don't overlap; different nodes load in parallel. Downloading happens before the lease is taken, and the replica gives the lease back as soon as its model has loaded
- **Additive by default** — `mship deploy` adds models to a running cluster without disrupting existing deployments. `--reconcile` instead makes the cluster match the config exactly (add/remove/replace); it never tears the cluster down
- **One deployment per model name** — a model name maps to exactly one deployment; scale it with `num_replicas` (or `autoscaling_config`), and the gateway spreads requests over the replicas ([Conversation-affinity routing](#conversation-affinity-routing)). Changing a model's config replaces its deployment (`--replace-strategy`, default `blue_green`) rather than adding a second one alongside it; a change to only `num_replicas` or `autoscaling_config` is applied to the running deployment, whose replicas keep serving
- **Deploys are requests** — `mship deploy` sends a request to `DeployCoordinator`, which queues it on its gateway and runs the gateway's requests one at a time, each in its own worker actor; different gateways deploy in parallel. `mship deploy` exits once the request is queued, and `--wait` waits for the outcome (stopping it only stops the wait); `mship deploy --cancel` cancels a request, and with `--wait` waits for the rollback. `--ray-dashboard-url` runs either one on another cluster's head instead, as a Ray job submitted through its dashboard
- **One diff per request** — when a request starts running, `DeployCoordinator` compares it with the gateway's committed version and with the replica counts Ray Serve holds, and gives each model one action: add, replace, rescale, redeploy, remove or keep. The worker runs them in a fixed order, scale-downs before new deployments and scale-ups after ([What a deploy changes](model-configuration.md#what-a-deploy-changes)). A rollback is the same comparison against the committed version alone
- **All or nothing** — a request succeeds only once its new deployments are running **and** every gateway replica has switched to them (within `MSHIP_DEPLOY_SWITCH_TIMEOUT_S`, 60 s by default). Only then is the gateway's version committed to the state store (which keeps it and the one before it) and the replaced deployments deleted. A failure, a cancel or a dead worker rolls the request back: the gateway routes by its committed version again and every deployment of it that version doesn't name is deleted. A model waiting for capacity has no timeout; it holds its gateway's queue until the nodes arrive or the request is cancelled
- **Routing derived from Serve** — a head-node actor (`GatewayCoordinator`) computes each gateway's model → deployment table once a second from Ray Serve's application statuses and the routing version `DeployCoordinator` gives it: the committed version, or a request's new one while it switches. A model is routed while its deployment has a running replica or is running autoscaled to zero, and answers 503 otherwise. It deletes nothing. Nothing is stored, so a restarted gateway coordinator recomputes the tables
- **One download per source** — a replica fetching weights holds a cluster-wide lease (`DownloadLeases`, pinned to the head node) on that HF repo or archive in its cache; replicas needing the same source wait their turn, and an already-cached source skips the lease. A lease that stops being renewed (its replica died mid-download) has that download's unfinished files removed on its node before anyone else gets the source
- **Multi-gateway support** — independent gateways can share a cluster via `--gateway-name`, each managing its own models and reachable under its own route (`/<slugified-gateway-name>/v1/...`), since every gateway shares the cluster's one HTTP proxy/port

### Inference Loaders

| Loader | Backend | Use cases | GPU required |
|--------|---------|-----------|--------------|
| `vllm` | vLLM engine | Chat/generation, embeddings, transcription, translation | No — GPU or CPU |
| `llama_server` | llama-server subprocess | Chat/generation, embeddings, vision (GGUF) | No — CPU or GPU (`n_gpu_layers` offload, fractional or whole) |
| `diffusers` | HuggingFace Diffusers | Image generation | No — GPU or CPU, `cuda` variant only |
| `stable_diffusion_cpp` | sd-server subprocess (stable-diffusion.cpp) | Image generation (GGUF SD1.5/SDXL/SD-Turbo, Flux) | No — CPU or GPU (CUDA, Vulkan, Metal; fractional or one whole GPU) |
| `whispercpp` | `pywhispercpp` | STT | No — CPU everywhere, Metal on Apple Silicon |
| `sherpa_onnx` | sherpa-onnx | TTS (Kokoro), STT (Parakeet, Nemotron) | No — never touches CUDA |

Every deployment also carries a Ray label selector for the nodes that can run it (see [Capability-aware scheduling](#capability-aware-scheduling)) alongside `num_gpus`/`GPU`.

A chat or Responses request with `tool_choice: none` reaches every loader without its tools (`BaseInfer.create_chat_completion`, `responses_request_to_chat`), so they are never rendered into the prompt.

### Identity-scoped vLLM prefix caching

vLLM's automatic prefix caching shares KV-cache blocks across every request on an engine by default — two callers sending the same prefix (e.g. a shared system prompt) get observably different time-to-first-token depending on cache state, leaking one caller's recent activity to another via timing. Every vLLM chat/Responses request is cache-salted with the caller's `identity_key()` (`modelship/openai/auth.py`) before it reaches the engine, so cache reuse is confined to one identity; a different identity always misses. This only isolates as well as identity resolution does — with no `MSHIP_TRUSTED_IDENTITY_HEADER` configured, every caller shares one identity bucket. Salting trades cache hit rate, not memory, for isolation. Set `enable_prefix_caching: false` in `vllm_engine_kwargs` to disable prefix caching entirely.

### Conversation-affinity routing

Every model deployment but a `transcription` one routes with `AffinityRouter` (`modelship/deploy/request_router.py`), which runs in each gateway replica. A chat or Responses request carries a key: a hash of the caller's identity, the request's `prompt_cache_key` and the conversation's start, every message up to and including the first user message (after `instructions` on Responses). A conversation's turns share it, and so do a response's MCP rounds and a stored conversation's continuations, so they go to the replica whose prefix cache most likely still holds the earlier turns.

The router ranks a model's replicas by a hash of the key and each replica's id, so every gateway replica ranks a key alike, and a replica added or removed moves only its own share of keys. It takes the first replica in that order that has at most 1.25 × the replicas' mean in-flight requests + 2, and Ray Serve still skips a replica at `max_ongoing_requests`. A request with no key (embeddings, audio, images) goes to the less busy of two random replicas, like Ray Serve's default router.

A `transcription` model routes with `StickyRouter` instead: a streamed transcription keeps its decoder state in the replica that opened it, so `transcribe_push` pins its key to that replica, `transcribe_finish` and `transcribe_close` go there and unpin it, and every other call, a whole-file `transcribe` included, goes to any replica.

## Pipelines and the Realtime API (experimental)

A [pipeline](model-configuration.md#pipelines-experimental) chains models the gateway already serves, as a deployment of its own that reserves no CPU or GPU. Its one type, `realtime`, serves `WS /v1/realtime`.

- **The gateway relays** — it opens a stream on the pipeline's deployment for the session's life and forwards the client's WebSocket frames. The session itself lives in the pipeline replica, in memory: its conversation, turn detection and responses
- **One replica per session** — the pipeline's deployment routes with `StickyRouter`, so every call of a session reaches the replica that holds it
- **Audio in the replica** — Silero VAD, Smart Turn (semantic VAD) and microWakeWord run on CPU inside the pipeline replica
- **Models through the gateway's table** — the session calls its `stt`, `llm` and `tts` models by their deployment handles. Each pipeline replica holds the gateway's model table, and a deploy's switch waits for it as it waits for the gateway's replicas
- **MCP tools in a session** — the session keeps each server's listing (`McpListings`) and asks the gateway's Responses app to list and call (`list_tools`, `call_tool`), passing the gateway and pipeline replicas the session came through, so the app stops a listing or call once one dies; a response offers the listed tools through `McpOffer`, shared with `/v1/responses`, and the calls its model makes run in the app after `response.done` (`McpCallRunner`), so the session's models and the MCP servers are never called at once; a call that needs the client's approval waits for its `mcp_approval_response` first (`McpApprovals`)

## Responses API (`/v1/responses`)

Shaped natively per loader, not via a chat-completions round trip. `BaseInfer.create_response(request, raw_request)` is a hookable method (default: unsupported); `VllmInfer` and `LlamaServerInfer` implement it directly from their parsed `(reasoning, content, tool_calls)` output — the same `ParsedChatOutput` seam `/v1/chat/completions` uses.

- **Non-streaming** — `utils.responses.build_responses_items_from_parsed` maps the parsed tuple into `output[]` items; `protocol/responses/adapter.build_response_object` builds the envelope.
- **Streaming** — `ResponsesStreamTranslator` consumes loader-native typed chunks and emits the Responses event protocol (`response.created` → `output_item.added` → `output_text.delta`/`reasoning_summary_text.delta`/`function_call_arguments.delta` → `output_item.done` → `response.completed`). Output items open lazily on first delta and close at stream end.

**Supported** (on `vllm` and `llama_server` only): text, reasoning (`reasoning` output item), client-driven tool calling, server-side MCP tool execution, conversation state (`store`/`previous_response_id`, `GET`/`DELETE /v1/responses/{id}`, `/input_items`), `background` mode. **404s** on `diffusers` — no generic fallback. **Rejected with 400**: hosted built-in tools (`web_search`), OpenAI-hosted MCP connectors, `tool_choice` forcing a specific `mcp` tool, `background: true` + `store: false`. Encrypted reasoning (`reasoning.encrypted_content`) isn't implemented — server-side state covers the same need.

### Server-side MCP (`tools: [{"type": "mcp", ...}]`)

Run by the gateway's Responses app (`<gateway>.responses`, `modelship/infer/responses_deployment.py`; its deployment is in [model-configuration.md](model-configuration.md#the-responses-app)), never by a loader. The gateway sees the `mcp` tools (`mcp.spec.wants_mcp`), builds the request's context from its stored chain, and hands the request, the model's app name and the call's context (its request id and the replicas it came through) to the app's `respond` (`mcp.relay.run_on_responses_app`); the app runs the loop (`mcp.loop.stream_mcp_response`), calling the MCP servers and the request's model itself, and streams the response's events back. The gateway relays them as a model's stream (collapsed into one response object for a non-streamed request), persists the response, and takes the approval the response left pending from the `McpOutcome` item the app sends before its terminal event. Works uniformly across loaders with zero loader changes, and composes with background mode and the WebSocket transport. A model that refuses a turn fails a streamed, WebSocket or background response with `response.failed`, which keeps the output made so far and, as OpenAI sends it, follows an `error` event with the same code and message (added at each transport's edge, `with_error_event`, never stored); a request that isn't streamed gets the model's HTTP error.

The gateway answers 503 (`responses not ready`) when it has no Responses app ready, or when the app sends nothing within 30 s (`FIRST_ITEM_TIMEOUT_S`). A client that leaves cancels the app's stream, which closes the loop: its MCP connection and its model call stop. The app's model calls carry the gateway replica and the app's own as their callers, so a model call stops when either dies. A [background](#background-mode-background-true) response isn't relayed: the app runs and stores it.

Loop: list the server's tools over streamable HTTP (official `mcp` SDK), expose them to the model as plain `function` tools, run turns, execute resulting `tools/call` calls itself, append results and loop until the model answers, then return a completed response. A model turn's calls are handled in the model's order, each as soon as the model has finished it: a free call runs, and its `mcp_call` (whole arguments in one delta, then the call runs) keeps its place in the output. The turn ends at the first call that needs the client — a `require_approval` tool, which emits `mcp_approval_request`, or a client `function_call` — and the app cancels the model's turn there: nothing the model makes after that call is kept, so a response asks for one approval at most. Nothing is held for later, as on OpenAI.

Limits (`mcp.limits.CallLimits`): once the response ran `max_tool_calls` MCP calls (approved ones count, client functions don't), any further one isn't run, nor is its approval asked for. As on OpenAI, the response goes on: the model reads `{"error": "max_tool_calls_reached", "limit": N}` as that call's result and answers with what it has, and the refused call isn't in the response's output. Calls after 100 model turns (`MAX_TURNS`) are refused the same way, with `max_turns_reached`. A model that keeps calling for 3 turns past a limit (`MAX_REFUSED_TURNS`) ends the response `incomplete` with reason `max_tool_calls`. A `max_tool_calls` below 1 is a 400 (`integer_below_min_value`). The texts are JSON, not a sentence, because the model may be of any kind and answer in any language (`protocol/responses/call_notices.py`).

The client resumes with `previous_response_id` + an `mcp_approval_response` in the resuming request's `input`. Only that request's own `input` is acted on, and it must answer the approval request its parent response left pending — never one the client supplies in `input`. Approving runs the call with the stored request's name, `server_label` and arguments, then calls the model again; a denied call emits no item, and the model sees it as its tool call with the result `{"error": "tool_call_rejected", "reason": …}` (`reason` only when the client gave one). Each stored response keeps its approval state (the request it left pending, the ids its chain answered) in its record, beside the turn; a `store: false` WebSocket turn keeps it in the connection's cache. Refused with a 400 before anything runs: an answer to an unknown request, an answer repeated in the chain or within the request, a stored request item resent in `input`, an answer whose `server_label` isn't an `mcp` tool of the request, and any continued request, with or without `mcp` tools, that leaves its parent's approval request unanswered. Answering again from the asking response — a branch — runs the call again, as OpenAI does.

Each tool listing and each tool call opens its own connection to the server (`mcp.client`), so calls never queue behind one another and no MCP session outlives the request it was opened for; a listing follows `nextCursor` to the last page within its 30 s timeout. A response discovers and lists each server once; each call after that is a single `tools/call` pinned to the version the discovery agreed, with no listing after it and no check of `structuredContent` against the tool's `outputSchema`, as OpenAI's client does. A call's `output` is the text of its result; an empty one reads `Warning: MCP server 'mcp_<label>' action '<tool>' returned no result.`, OpenAI's wording. What the result holds besides text goes to the model but not to the client (`mcp.attachments`), where OpenAI drops it: each model turn reads it after the `output`, and it is stored with the turn, so a continued conversation reads it too. An image, an image file sent as a resource included, is shown to a model that takes images. An image is a PNG, JPEG, WebP or GIF file, OpenAI's list, whatever type the tool gives it. In place of any other file, and of an image on a model that takes none, the model reads `{"error": "file_not_supported", "type": "application/pdf"}`. The images in a client's own `function_call_output` are shown to the model too, as the client sent them, and replaced the same way on a model that takes none. The results of all the calls in one turn (a response, or the calls one realtime response made) hold at most 10 MB, text and images together (`mcp.result_budget`): an image that doesn't fit reads `{"error": "tool_results_too_large", "max_bytes": 10485760}`, and a call whose text doesn't fit fails, as one whose own text is over 1 MB does. What a client sends is limited by `MSHIP_MAX_REQUEST_BODY_BYTES` instead. A server on the older protocol gets the `initialize` handshake on each connection. A continued conversation (`previous_response_id`, or a `store: false` WebSocket turn on the same socket) reuses the newest tool list the conversation stored for a `server_label` while that tool's `server_url` and `allowed_tools` are unchanged: no new `mcp_list_tools` item is emitted, and the server is contacted only when the model calls one of its tools. A changed tool, a failed listing or a new conversation lists again; a list the client sends in `input` is never reused.

One logical response can span N loader turns, so the app builds one outer envelope (`mcp.loop.McpResponse`): `mcp.stitch.Stitcher` renumbers each turn's `sequence_number`/`output_index` and hands its calls to `mcp.queue.CallQueue`, which emits `mcp_call` and `mcp_approval_request` items or passes a client `function_call` through unchanged; `mcp.output.ResponseOutput` accumulates the output. Servers are reached only through an `mcp.executor.McpExecutor` (`LocalExecutor` calls them from the app's replica); `mcp.spec` parses each `mcp` tool into an `mcp.servers.McpServer` whose `mcp.policy.ToolPolicy` applies `allowed_tools` and `require_approval`. The client always sees one `response.created` and one terminal event.

A request's own `mcp` servers must be `https` (400 otherwise); localhost and private IPs are allowed, cloud metadata endpoints are blocked unconditionally, and `mcp.allowed_hosts` limits the hosts a request may name (`mcp.egress.EgressPolicy`); it reaches the app's running replicas as Serve's `user_config`, without a restart.

**The `mcp` entry.** A client's entry is validated as OpenAI validates it, with OpenAI's codes, params and messages: no coercion, `null` as unset, an unknown key refused at any depth, an `authorization` beside an `Authorization` header (any letter case) refused, and `connector_id`, `tunnel_id`, `defer_loading` and `allowed_callers` refused as unsupported. The echoed `tools` keep each header's key and redact its value and `authorization`.

**Configured servers.** The operator's `mcp.servers` (`McpServerConfig`) and each model's `mcp_servers` selection reach the app's replicas the same way, as `McpAppConfig.user_config` (`ModelshipConfig.mcp_app`), and the routing version carries each model's selection (`mcp: {"app", "servers"}`), so the gateway sends a request to the app when its model selects any, with or without `mcp` tools. `ResponsesDeployment.reconfigure` turns each into an `McpServer` with a `Configured` part (its secret's name, `declined_tools`, a fingerprint); the loop adds the model's ones after the client's, refuses (400) a client `server_label` equal to one's name, and lists them like a client's, except that a failed listing leaves the server out of the response instead of failing it. The model calls each tool as `mcp_<label>__<tool>`, so two servers may offer a tool of one name; `McpOffer.collision` (`mcp.offer`) refuses only a function name two tools end up with (a client function named like one, or labels and tool names that run together), naming both: a client never shadows a configured tool. A server's own `instructions` (its handshake's, read with its tool listing into `ListOutcome.instructions`) and its `description` (the configured one, or a client entry's `server_description`) are appended to the model's `instructions` by `McpOffer.instructions`, one block per server that offers a tool, instructions first, in the order the servers were added; a response's `McpState.instructions` stores them (label to text) so a reused listing brings them back; the Responses loop calls it in `model_turn`, a realtime response in `_request_fields`. A stored listing is reused only while its server is the same one: by `McpServer.fingerprint`, a configured server's own or, for a client's, a digest of its URL and headers (the bearer included, so a changed token lists again), which the response's `McpState.servers` records for every server it had; a client server's listing also keeps the `allowed_tools` it was filtered by, so a changed filter lists again. `McpState.configured` holds the labels of the configured ones; an approval records whether a configured server asked, and resumes only on that kind.

A configured server's bearer is never in a config: `authorization: {secret: name}` names an entry of the head's secrets file (`modelship/deploy/secrets.py`, `SecretsFile`), which only the deploy coordinator reads, again whenever it changes. `build_diff` refuses a request whose merged config selects an unconfigured server or names a secret the file lacks (`Diff.refusal`, failed by the worker before anything changes). An app replica fetches a secret by name from the deploy coordinator (`DeployCoordinator.secret`) the first time it needs it and keeps it (`mcp.credentials.Credentials`); `LocalExecutor` adds the bearer, and when the server answers 401 or 403, which `mcp.client` reads off the HTTP response with an httpx event hook since the SDK turns it into a generic error, fetches again and repeats the request once if the value changed.

### Background mode (`background: true`)

Returns a `status: "queued"` `ResponseObject` immediately; generation continues on a task in a replica of the gateway's Responses app. The gateway checks the request and resolves its conversation, stores the `queued` record and hands the turn to the app's `start_background` (`responses/background_start.py`), which starts the run and returns; a run with MCP uses the app's own loop, any other calls the model directly. A gateway that has no Responses app ready, or gets no answer from it in 30 s, answers 503; after a start that failed it deletes the record, which stops a run the app started all the same. The run's model call names only the app replica as its caller, so a gateway replica that stops or dies doesn't affect it; an app replica Serve stops waits up to 10 minutes for its runs to finish first, and one that dies takes its runs with it. Poll `GET /v1/responses/{id}` until terminal (`completed`/`incomplete`/`failed`/`cancelled`), or `POST /v1/responses/{id}/cancel`, which marks the record `cancelled`; the run's heartbeat reads its record every 5 s and stops on a cancelled one. `DELETE` on an in-flight run implies cancel: the run stops once it finds its record gone. Requires `store: true` (default) — `background: true` + `store: false` is a 400.

A detached run has no client connection to detect a dead worker, so the run writes a heartbeat key in the state store (`responses-heartbeat/<identity>/<response_id>`) before its record and every 5 s after, each write resetting its TTL (`MSHIP_RESPONSES_STALE_S`, default 60s); a poller finding no key for a non-terminal record looks again 10 s later, since a key that expired while the store was unreachable is back by then if the run is still going, and reports the run `failed` if it's still missing. The key lives in the same store as the record, so a store that restarts keeps both or loses both. `background: true` + `stream: true` tees events into a short-lived per-response replay log (`MSHIP_RESPONSES_STREAM_BUFFER_TTL_S`, default 600s) as well as the durable record; a disconnected client resumes via `GET .../{id}?stream=true&starting_after=<sequence_number>`. `redis://` (`MSHIP_STATE_STORE`) is the supported backend for production background use — `memory://` doesn't survive a restart.

### Conversation state

State lives in the gateway, not the loaders — `GET`/`DELETE` carry no model and can't be routed to a deployment. Every transport (HTTP, WebSocket, background) takes a request down one path, `ResponsesTurn` (`modelship/openai/responses/turn.py`): `prepare` prepends `previous_response_id`'s conversation into `input` before the Ray hop (a store outage is a clean 503 before any GPU work) and checks the approvals its input answers, its `TurnTarget` (`modelship/openai/responses/targets.py`: the model, or the Responses app) streams its events, and `persisted` tees output into the store on the way back. The WebSocket transport is `ResponsesSocket` (`responses/websocket.py`); background runs are handed over by `BackgroundStarter` (`responses/background_start.py`) and run by `BackgroundRuns` (`responses/background.py`) in the Responses app, their buffered events `responses/background_stream.py`, and what `GET`, `cancel`, `DELETE` and `input_items` do with a stored response `responses/stored_responses.py`. The conversation comes from a `HistorySource`: the store, or on a WebSocket the connection's own store:false turns over it. The loader only ever sees a flat `input`.

`modelship/openai/state/responses.py` stores each turn once, via the generic `modelship.state` store: its input and output are one entry of an append-only log per conversation (`responses-log/<identity>/<log>`, a Redis stream on `redis://`), and a record per response id (`responses/<identity>/<response_id>`) holds the response without its output plus the log and position of its entry. Continuing appends after the parent's entry and reads the history with one range read; continuing from a response that already has a child (a regenerate, an older turn, two requests at once) starts a log of its own that points back at the parent. The streaming write is the one asymmetry: the terminal `response.completed` event is re-parsed out of the SSE stream to recover the response object, persisted before forwarding so a store failure can downgrade the terminal event to `response.failed`.

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/modelship/v1", api_key="…")

resp = client.responses.create(model="reasoning-qwen", input="Which is larger, 9.11 or 9.9?")
print(resp.output_text)

with client.responses.stream(model="reasoning-qwen", input="Explain why, briefly.") as stream:
    for event in stream:
        if event.type == "response.output_text.delta":
            print(event.delta, end="", flush=True)
```

## GPU Allocation

Ray schedules deployments across available GPUs based on the `num_gpus` fraction each model requests — e.g. two models each requesting `num_gpus: 0.9` land on separate GPUs. Multi-slot vLLM deploys (`tp*pp > 1`) build a Ray Serve placement group instead (one whole-GPU bundle per slot, STRICT_PACK); fractional `num_gpus` combined with `tp*pp > 1` is rejected at config time.

### Capability-aware scheduling

`num_gpus`/`num_cpus` describe *how much* hardware a deployment needs, not *whether the node can run the loader at all*. That comes from Ray labels. Every node labels itself `modelship/variant` (`cuda`, `cpu`, `vulkan`, `metal`, `thin`), `modelship/os` (`linux`, `darwin`), `modelship/hostname` and `modelship/loader-vllm` / `modelship/loader-diffusers` for the ones it has installed, plus any labels its operator gives it (`--node-labels`). Which loaders each variant runs, and on which device, is one table (`modelship/deploy/capabilities.py`):

| Variant | GPU | CPU |
|---------|-----|-----|
| `cuda` | `vllm`, `diffusers`, `llama_server`, `stable_diffusion_cpp` | `diffusers`, `llama_server`, `stable_diffusion_cpp`, `whispercpp`, `sherpa_onnx` |
| `cpu` | — | `vllm` (Linux only), `llama_server`, `stable_diffusion_cpp`, `whispercpp`, `sherpa_onnx` |
| `vulkan` | `llama_server`, `stable_diffusion_cpp` | `vllm` (Linux only), `llama_server`, `stable_diffusion_cpp`, `whispercpp`, `sherpa_onnx` |
| `metal` | `llama_server`, `stable_diffusion_cpp`, `whispercpp` | `llama_server`, `stable_diffusion_cpp`, `whispercpp`, `sherpa_onnx` |
| `thin` | — | — |

Every deployment carries a Ray label selector built from that table: the variants that run its loader on its device (`gpu` when `num_gpus > 0`, `cpu` otherwise), e.g. `modelship/variant: in(cuda,vulkan,metal)` for a GPU `llama_server` model, plus `modelship/os: linux` for `vllm` and `modelship/loader-<loader>: "true"` for `vllm` and `diffusers`. It schedules only onto a node that matches, alongside `num_gpus`/`GPU`. A multi-slot vLLM deploy puts the selector on its placement group's bundles, which pick the node. `sherpa_onnx` has no GPU row, so its `num_gpus` is forced to `0`.

This is what lets a `thin` (no-torch) coordinator deploy models onto `cuda`/`cpu` worker nodes, what stops a `diffusers` model from landing on a `cpu` node, and what sends a `num_gpus: 0` `vllm` model to a `cpu` node rather than a `cuda` one.

`vllm` and `diffusers` replicas start through a launcher, `mship-python-<loader>`, as Ray's `py_executable`, which runs the loader's own environment; every other process runs the node's base environment, which has no torch. `mship bootstrap` installs the base environment, plus the environment of each loader `--extra-loaders` names, and writes the launchers; a node has a loader when its launcher is on `PATH`. A loader's environment is complete, the engine included. vLLM's has package versions of its own; only Python, Ray and `pydantic` are the same in every environment, since replicas exchange pickled objects. Every exception a model replica raises reaches its caller as `ReplicaRequestError` or `ReplicaError`, since the caller can't load a type only the replica's environment has.

A model's `node_selector` is merged over the computed selector, and its keys replace the computed ones. `node_selector: {modelship/variant: vulkan}` sends a GPU `llama_server` model to the vulkan node when a cuda node could run it too, and `{gpu: fast}` sends it to a node started with `--node-labels gpu=fast`. Values take Ray's syntax: `value`, `!value`, `in(a,b)`, `!in(a,b)`.

An unsatisfiable deploy pends. Ray Serve's slow-start warning lists only the replica's resources, not its labels; `mship info --<variant>` lists every node of the cluster with its labels (see [`mship info`](cli.md#mship-info)).

## Key Files

| File | Purpose |
|------|---------|
| `modelship/launcher.py` | Entry point behind `mship start` / `join` / `deploy` / `stop` (`python -m modelship.launcher <command>`) — resolves cache root, checks Python version and the variant, hands off to `driver.py` |
| `modelship/driver.py` | `start` / `join` / `deploy` / `stop`: bring up or attach to Ray, then send a deploy request (`start` converges on its config; `deploy` is additive by default, `--reconcile` to converge exactly) or cancel one |
| `modelship/deploy/deploy_coordinator.py` | Per-gateway deploy queues, routing versions, node load leases, replica-death counts (stopping a model whose replicas keep dying while loading) and fatal errors |
| `modelship/deploy/replica_deaths.py` | Counts how often each model's and pipeline's replicas die before running, and decides which apps to stop |
| `modelship/deploy/replica_listing.py` | Serve's replicas, and its count of the ones that failed to start, as the deploy coordinator reads them every 10 s |
| `modelship/deploy/replica_reports.py` | What a replica tells the deploy coordinator about itself: loaded, failed to load |
| `modelship/deploy/diff.py` | A deploy request's diff: each model's action and the order the actions run in |
| `modelship/deploy/worker.py`, `strategy.py` | One deploy request's Serve work: the diff's steps, switch, commit or roll back |
| `modelship/deploy/request_router.py`, `openai/utils/affinity.py` | The model deployments' request router, and the conversation key the gateway sends with each request |
| `modelship/deploy/ledger.py` | Each gateway's committed and previous version in the state store, and the additive/reconcile merge |
| `modelship/deploy/gateway_coordinator.py` | Each gateway's model → deployment table, and which version each gateway replica holds |
| `modelship/openai/api.py` | FastAPI gateway with OpenAI endpoints |
| `modelship/openai/app.py` | The gateway's FastAPI app: CORS, the request body limit, how errors are rendered |
| `modelship/openai/gateway_call.py` | One gateway request on its way to a model (`GatewayCall`), refusals (`GatewayError`) and recording how it ended |
| `modelship/openai/utils/openai_errors.py` | The refusal of a client's request, `InvalidRequestError` (`message`, `param`, OpenAI's `code`), with a constructor for each kind that several checks share |
| `modelship/openai/utils/validation_errors.py` | Turns pydantic's errors about a request into an `InvalidRequestError` |
| `modelship/openai/replies.py` | A model call's stream turned into the HTTP reply: an error, a whole response or SSE frames |
| `modelship/openai/responses/` | The `/v1/responses` paths: the turn, what runs it, its storage, the WebSocket transport and stored responses, for the gateway; background runs, for the Responses app |
| `modelship/openai/responses/input_items.py` | The checks of the `input` items a client sends, before the stored conversation goes in front of them |
| `modelship/openai/protocol/responses/` | `/v1/responses` schemas, chat adapter (`adapter.py`), streaming translator (`streaming.py`) |
| `modelship/state/` | Generic pluggable KV store (`memory://` via a detached Ray actor, `redis://`). Domain layers: `openai/state/responses.py`, `deploy/ledger.py` |
| `modelship/infer/model_deployment.py` | Ray Serve deployment actor |
| `modelship/infer/infer_config.py` | Pydantic config models and protocols |
| `modelship/utils/downloads.py`, `download_leases.py` | Replica-side weight download under the cluster-wide lease; the lease actor and leftover cleanup |
| `modelship/infer/vllm/vllm_infer.py` | vLLM engine wrapper |
| `modelship/infer/llama_server/llama_server_infer.py` | llama-server subprocess proxy (GGUF chat/embed/vision) |
| `modelship/infer/diffusers/diffusers_infer.py` | Diffusers pipeline wrapper |
| `modelship/infer/stable_diffusion_cpp/stable_diffusion_cpp_infer.py` | sd-server subprocess driver (image gen over its job API) |
| `modelship/infer/whispercpp/` | whisper.cpp STT wrapper |
| `modelship/infer/sherpa_onnx/` | sherpa-onnx TTS, offline and streaming STT |
| `modelship/openai/realtime_relay.py` | The gateway's relay of a `/v1/realtime` WebSocket to its pipeline replica |
| `modelship/infer/pipeline_deployment.py`, `infer/pipelines/` | Ray Serve pipeline actor; the `realtime` pipeline's sessions, turn detection and responses |
| `modelship/infer/responses_deployment.py` | Ray Serve Responses app, `<gateway>.responses`: every gateway has one; runs every `/v1/responses` request with `mcp` tools |
| `modelship/openai/mcp/relay.py` | The gateway's relay of the Responses app's stream |
| `config/examples/` | Example model configurations, for `--config` |
