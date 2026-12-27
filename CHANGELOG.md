# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/).

## [0.17.0] - 2026-12-27

### Breaking
- a llama_server model answers four requests at once by default
- num_cpus no longer sets llama-server's threads
- mship always runs its own llama-server and sd-server

### Added
- kv_unified on llama_server, one context shared by every slot

### Fixed
- refuse a model on the wrong endpoint as OpenAI does
- a realtime session no longer sends conversation.created

### Changed
- make the unsupported action refusal a function like the others
- write the three refusals of a model the same way
- live voice calls in Open WebUI
- a full shared context pauses the newest request
- bump llama.cpp to b13710
- run llama-server instead of llama serve and restart a model whose GPU was lost

## [0.16.0] - 2026-12-26

### Added
- send /v1/audio/speech audio as it is generated
- the bootstrapper prunes uv's cache once, freeing the wheels uv 0.12 cached

### Fixed
- let a reply that breaks halfway reach the client as broken
- return speech in the requested response_format
- refuse audio with NaN or infinite samples
- name a refused field from what the client sent, not from a list of union members
- give every refused request a param and code from one error type
- count a replica's failed starts with Serve's own counter
- answer every gateway refusal in OpenAI's error shape
- kill the backend of a worker that exits before its joined node's raylet
- tell the model of a rejected or running MCP call in JSON, not in English
- refuse MCP calls past max_tool_calls and let the model answer, as OpenAI does
- size the batch of llama_server embedding models that are encoders
- count a background request once and keep its run out of the latency and disconnect alerts
- store a background run's queued record in the gateway, so giving up on its start can't race with it
- stop a background run the Responses app started after the gateway gave up on it
- look for a missing heartbeat key again before failing a background run

### Changed
- expect a 400 for a turn after a response the store doesn't have
- encode every speech format through soundfile
- resample uploads with soxr and drop librosa
- raise every refusal as InvalidRequestError, with a constructor per shared kind
- make InvalidRequestError the only type a refused request has
- wait for the replacement Responses replica before the next request
- download models in the environment a replica downloads in
- download an integration test's models before mship runs
- leave llama_server's batch defaults to llama-server
- drop the load-deaths integration test
- keep the PID file of a run that starts while the previous one is stopping
- don't pin a deploy's wait for the replica it stops
- name the gateway's side of a background start BackgroundStarter, and test what ends a run
- keep the session cluster's start-up from racing the first test or killing another cluster
- skip what the box can't run and detect vLLM parsers in the bootstrapped env
- run background responses in the Responses app
- keep a background run's heartbeat as an expiring state-store key
- rename the MCP app to the Responses app and size it like the gateway
- split the gateway's /v1/responses paths out of api.py
- make the interfaces we implement ABCs their implementations inherit
- split the gateway's request plumbing out of api.py
- keep the mcp SDK out of gateway and pipeline replicas
- drop ray[data], which pulls pandas and pyarrow into every env
- bump uv to 0.14.0, whose uv_build writes pax sdists

## [0.15.0] - 2026-12-19

### Added
- a call stops when a replica it came through dies
- send an error event before response.failed, as OpenAI does
- leave links, HTML, hashtags, emoji and arrows out of what tts speaks
- mship info reports every provisioned component and the stale environment

### Fixed
- a realtime session's MCP listings and tool calls stop when a replica it came through dies
- a tail that began without a cursor always gets the error event of a failure
- a fresh tail of a failed background response gets the error event
- a resumed background stream never repeats the error event
- count each frame of a failed WebSocket turn
- answer every request FastAPI refuses as OpenAI does
- answer a tagged union's bad or missing type in OpenAI's words
- take a link's whole address, parentheses included, as its text's tail

### Changed
- reconcile MCP test documents with stop_start and sample the json_schema checks greedily
- fit the shared llama_server model to the 2-CPU joiners and kill its Qwen3.5 backend
- CallerWatch and CallerGuard replace Monitor and Scope, and a death calls back each guard
- a client whose gateway replica died sees its connection dropped without a close frame
- integration coverage for stopped calls: dropped, cancelled and dead-caller cases
- build the error event with create_error_response and name the failure codes once
- check the gateway answers a refused request as OpenAI does, on a real cluster
- share a few models across the integration suites
- sample the llama_server capital-of-France checks greedily
- cover the extensible KV cache switch and the otel handler setup
- take the cpu vllm env's torchcodec from the cpu index
- bump vllm to 0.35.0
- move the cuda variant to CUDA 13.2

## [0.14.0] - 2026-12-14

### Breaking
- install vllm and diffusers only when asked for
- give vllm and diffusers each an environment of their own
- keep the images' model and compile caches in one /data volume

### Added
- run the pinned uv unless the host's is as new, and name the cuda runtime libraries on the variant
- delete downloaded archives and earlier builds, and retry failed downloads

### Fixed
- run uv outside the checkout's project, and name the uv archive by version
- retry a truncated download, and keep the archive when its build isn't installed
- refuse an unknown loader named beside all
- leave a built llama.cpp or sd.cpp binary's mode alone when it is already executable
- remove the launcher of a loader that make launchers no longer finds
- a model's refusal fails a streamed MCP response instead of cutting it off

### Changed
- provision llama.cpp, sd.cpp, espeak-ng and TFLite as components
- every model replica request method raises only replica errors
- raise two error types from a model replica
- start vllm and diffusers replicas through per-loader launchers
- a model's refusal through the WebSocket and background paths
- show the realtime diagram in a Talk to it section
- add a diagram of realtime sessions
- add a page on connecting realtime clients
- bring the README and docs index up to date with realtime and MCP

## [0.13.0] - 2026-12-11

### Breaking
- rename the assistant pipeline to realtime
- check a client's mcp entry as OpenAI does
- the model calls an MCP tool as mcp_<label>__<tool>
- configured MCP servers with tokens from the head's secrets file
- run MCP responses in the MCP app; the gateway relays

### Added
- MCP servers' own instructions reach the model
- MCP servers carry a description the model is told
- Kokoro phonemizes with modelship's own espeak-ng build
- approvals for a session's MCP calls
- the model calls MCP tools in a realtime session
- list the servers of a session's mcp tools
- a stored tool listing is reused only while its server is the same one
- an MCP app on every gateway, which nothing calls yet (#410)
- let a pipeline's reasoning effort be any chat effort, and off

### Fixed
- the model list is 503 while the replica has no routing table
- a single result's duration is recorded before it is sent
- a Redis batch refreshes its log's expiry only when it appends
- the relay leaves the app's stream to run out once the client has the response's end
- compaction leaves the reasoning effort to the model and doesn't retry a 400
- the streamed usage chunk reports cached prompt tokens
- a call deleted before its approval request goes out asks nothing
- approve takes only a boolean, an approved call deleted before its turn never runs
- a label-only mcp entry sets the kept listing's filter, deleting a listing in progress drops the tools it kept
- refuse tool name collisions and http servers, run a call on the server it was offered from
- drop a call the model starts without a name
- defer_loading is a strict boolean and the shared mapper doesn't assume lists of strings
- an approved call runs only on the server that asked
- block a metadata host written with a trailing root dot
- block IPv4-mapped metadata addresses and replace a coordinator reading another secrets file
- request errors come before the MCP app's readiness, and a first-item timeout cancels at once
- a closed WebSocket cancels its turn, and a cancel stays a cancel
- check max_tool_calls before an approved call and give an unavailable one the usual events
- handle approvals as OpenAI does
- act only on a request's own new approval responses
- leave malformed chat_template_kwargs to validation when the effort is off
- send an off reasoning effort as the template's thinking switch

### Changed
- loaders share one chat and Responses preparation
- espeak-ng's real library puts every clause's punctuation back
- build workflows keep the engine-builds README current; llama.cpp moves there
- the input that crashed espeak-ng 1.52.0 is spoken
- bump espeak-ng to 8b05a27f0a
- allow the dynamic loader in espeak-ng's Linux linkage check
- drop the unused espeak-ng apt package from the images
- refuse an espeak-ng build from a branch without the pin file before building
- build espeak-ng from an upstream commit into engine-builds
- one routing follower for gateway and pipeline replicas
- every model handle method takes a CallContext
- the MCP and affinity integration tests run on llama_server, on every variant
- one request path for HTTP, WebSocket and background
- background stream events go to the state store in batches
- one set of stream ends, RemoteStream for Serve calls, shared realtime errors
- a call that needs approval runs once approved, a rejected one is told to the model
- a session's model calls a configured MCP server's tool end to end
- MCP tools in a realtime session
- name the realtime pipeline where the tests still said assistant
- inline the one-line problem wrapper
- the stored-listing integration tests serve their MCP server over https
- one McpOffer for the tools a response offers and what a call of one becomes
- the MCP app answers single listings and calls
- the bootstrapper passes MSHIP_HOME and the engine roots its defaults there
- type the tool policy as strict pydantic models, refusing unknown keys as OpenAI does
- count discovers, listings and calls apart in the stored-listing integration test
- discover and list once per response, then send bare tools/call
- open a connection per MCP request; tool policy, servers and executor as their own types

## [0.12.2] - 2026-12-04

### Added
- lazy_mode, to keep a model's engram table on disk

### Fixed
- keep the first piece's turn through a long run of Markdown
- don't take Markdown alone for an answer's first piece
- transcribe again with silence around when a piece gives no text

### Changed
- bump llama.cpp to b12981
- put the retry's silence before the piece only
- speak an answer's first clause however short it is

## [0.12.1] - 2026-12-03

### Fixed
- give a slow client 120 seconds to answer a ping
- keep a slow client that pings connected
- don't cut an answer's first sentence at 80 characters

## [0.12.0] - 2026-12-02

### Breaking
- preflight is a setting on each model
- an assistant's settings move into assistant_config
- pipelines are typed deployments, and an assistant holds its realtime sessions
- deploy several models from the CLI, ffmpeg style
- schedule models by Ray node labels; node_selector picks the node

### Added
- speculative decoding with an MTP head on llama_server
- a named tool_choice forces that function on llama_server
- a replica reports its load and its stop to the deploy coordinator
- always pass the memory budget to the engine
- log how each request ends and pass llama-server's cached tokens through
- semantic_vad turn detection with Smart Turn
- node_selector pins a pipeline's replicas to matching nodes
- accept a reasoning effort of none to turn the llm's thinking off
- wake words gate a realtime session's server VAD turns
- the mic script prints what it hears as it streams in, and can log the session's events
- a streaming stt model gets each turn's audio as it arrives
- a session lasts at most 60 minutes, and the input audio buffer is capped in bytes
- streaming speech to text with Nemotron 3.5 ASR
- streamed transcription calls, pinned to the replica holding the stream
- server VAD on onnxruntime, one Silero model per replica
- cut a spoken answer off when the user talks over it
- find turns with server VAD
- speak answers with the pipeline's tts model
- transcribe the client's committed audio turns
- call the client's functions
- ask a pipeline's stt model what it can do when a session opens
- answer a text conversation with the pipeline's LLM
- offline speech to text on sherpa_onnx with Parakeet TDT v3
- deploy realtime pipelines and open /v1/realtime sessions
- pipelines config section (experimental)
- Silero voice activity detection library
- default voice for sherpa_onnx TTS models

### Fixed
- stop the session's stream even when telling its replica fails
- close the client before ending its session at the replica
- refuse an empty spec.draft_model
- turn Ray's memory monitor off so an out-of-memory node keeps its control plane
- run llama-server without llama.cpp settings from the node's environment
- recreate an engine environment built on another Python
- run the engine on Python 3.12.15
- set preflight: false on the models list only, and say the memory budget stays
- count a replica lost with its node while loading
- a deploy coordinator check that finds no Serve controller changes nothing
- stop a model whose replicas keep dying while loading
- scaled llama_server replicas refuse an explicit null n_ctx
- launch without a default context
- a streamed request llama-server refuses returns its HTTP error
- a client leaving after a stream's final chunk is recorded as ok
- count a stream's error frames and the Responses WebSocket's events in the request log
- truncating an answer still spoken doesn't stop it
- take only the reasoning efforts OpenAI's realtime spec allows
- a paused turn ends where the turn detection in force says
- name the function on response.function_call_arguments.done
- no request setting reaches the next request, detect an unset language, honour flash_attn and num_cpus
- a turn start the session answers with a commit or clear stops the feed quietly
- a wake word's turn streams to the stt model only once it hears speech
- a turn's stream gets no audio past its end, and a stream a closing session was finishing is closed
- nemotron's stream ends with 640 ms of quiet, so a word cut off at the end isn't lost
- a closed session drops its buffered audio at once, not when the cyclic GC runs
- an event type the session doesn't take is the error even when the event is malformed
- error codes follow OpenAI's, and the transcription backlog cap goes
- a close or a stop fails the jobs waiting, and a last word lasts a frame
- --metal needs macOS 14, the oldest onnxruntime's wheels install on
- a session that fails closes the client's WebSocket as an error
- an answer a silent turn cut off is given again
- the mic script says the session closed instead of failing when the socket drops
- a piece that said nothing is heard only with audio after it, and an open segment's speech ends at its speech end
- join a transcript's segments with a space
- let a scan in flight finish when server VAD is turned off
- take a turn's audio before the session awaits, and scan what an outage missed
- keep a turn the transcription queue can't take and scan on one set of settings
- take one output modality and join CJK speech without spaces
- bound the audio a session holds and stop a cancelled transcription
- keep a call's full arguments once they're done
- refuse an empty output_modalities
- refuse max_output_tokens below 1 in session.update
- report mixed-type top-level keys; group --model and --pipeline in the usage
- verify a cached FileSource's sha256 before reusing it
- log the default voice when a speech request names none

### Changed
- what preflight off leaves to each engine, and llama_server's spec block
- check and download llama_server companion GGUFs through one helper
- say Ray's memory monitor is off by default, not always
- describe out-of-memory behaviour with Ray's memory monitor off
- bump Ray to 2.60.1
- bump llama.cpp to b12904
- install the NVML header for the llama.cpp CUDA backend
- suppress a vanished process in the load-death killer with contextlib
- a model whose replicas keep dying while loading is stopped until a bare deploy
- how a replica's reports decide whether its death counts
- restart a model's death count when Serve reports it healthy
- models stopped after repeated load deaths
- read Serve's replicas once per deploy coordinator check
- drop the fallbacks for an unreadable RAM probe
- move the hardware probes out of preflight into modelship.hardware
- turn thinking off in the realtime example's pipeline, not on its model
- add a realtime example config and bring the pipeline docs up to date
- carry Pipecat's BSD-2 license text in whisper_features.py
- build Smart Turn on the first semantic_vad session, without onnxruntime's arena
- the output side as its own parts, and Session down to dispatch
- turn detection as an explicit state machine, with its rules and events
- one commit path and one transcription path for a session's turns
- split the assistant package into input/ and output/, with shared helpers
- the deltas test streams in real time, as a microphone does
- the stream decoder moves to its own module
- streaming words go through nemo_transducer.words
- each deployment class names its app's request router
- sherpa's detector ends a turn 2-4 windows after the stream
- validate client events and items as pydantic models
- the gateway makes the model call; a session gets a respond function
- run the early-cancel test on pytest-asyncio's loop
- measure the long audio instead of guessing its length
- split the sherpa_onnx loader into a shared base, TTS and STT, and families
- format config_schema
- keep a comment to its mechanical fact
- keep a comment to its mechanical fact
- open the model with --model before its --model.* flags
- assert a word the transcription can't split
- drop the unused scipy resampler
- CPU last in the README quick start
- CPU before Apple Silicon in the README quick start
- CPU last in the README quick start
- reorder README sections
- variant lists on the install pages match the loader table
- skip only the vLLM modules that import it
- harness fixes for macOS, the killed head's port, and the concurrency check
- loader-by-variant table, Grafana dashboard captures, README audit
- the process-limit check is for cgroup v2
- process-limit troubleshooting entry and f8_e4m3 on vulkan

## [0.11.0] - 2026-11-19

### Breaking
- run stable_diffusion_cpp as an sd-server subprocess

### Added
- add media_allow_private_urls and the f8_e4m3 KV cache type to llama_server
- publish an arm64 cuda Docker image
- run llama_server on the GPU on arm64 CUDA nodes
- add the vulkan variant to the Helm chart
- publish a vulkan Docker image
- move cuda's GPU checks into the engine
- add the vulkan variant to the bootstrapper
- refuse native installs below glibc 2.39
- add the vulkan node variant to the engine
- honor truncation=auto by trimming oldest input items
- honor output_format (png/jpeg/webp)

### Fixed
- list breaking commits in the generated changelog
- put the engine env's bin dir first on the engine's PATH
- run the image's mship as the image's user under docker exec
- launch the llama-server baseline with the loader's own flags
- count only shared-memory GPUs and the mmproj against shared RAM
- refuse a llama_server GPU deploy whose part left in RAM doesn't fit
- pass no request logger to vllm's serving classes
- cancel an sd-server job accepted while its request was being cancelled
- split stable_diffusion_cpp requests for more than eight images into several jobs
- parse each non-streamed vllm choice with its own prompt-aware parser and honor parallel_tool_calls
- leave completed_at unset on failed MCP and cancelled background responses
- leave completed_at unset on an incomplete MCP tool loop response
- report length for a vLLM tool call cut off by the token limit
- make max_output_tokens a limit on the whole MCP tool loop response
- end an MCP tool loop incomplete when a model turn ends incomplete
- mark the Responses item cut off by the token limit incomplete
- pass fit-params' tensor overrides to llama-server
- keep Vulkan discovery working when /proc/meminfo can't be read
- size integrated Vulkan GPUs from MemAvailable less the reserve
- fall back to Ray's default for an invalid memory threshold
- size deploys on GPUs that share the node's memory
- reject an unknown cluster-wide image variant when no group uses it
- report fit-params' argument error, not the usage text after it
- point a llama_server deploy with no binary at the bootstrapper
- log only the GPUs a node advertises
- count no GPU on a cuda node started with an empty CUDA_VISIBLE_DEVICES
- a vLLM model with tp x pp above 1 and no num_gpus takes whole GPUs
- honor a CUDA_VISIBLE_DEVICES mask that hides every GPU
- treat a malformed llama-server count response as truncation skipped
- restrict truncation search to non-tool drop boundaries
- make truncation counting faithful and efficient
- composite transparent pixels onto white for jpeg

### Changed
- show where in builds/ each server binary sits
- give the images' real llama-server path
- cover prompt-closed thinking, parallel_tool_calls false and cut-off tool calls on vllm
- wait for the affinity head's API port to close before the next head starts
- keep a set MSHIP_SD_SERVER_BIN out of make integration
- cover stable_diffusion_cpp cancel, queueing, GPU edits and a failed load end to end
- move llama_server's subprocess lifecycle into a shared ServerProcess
- provision sd-server in the bootstrapper and the Dev Container
- bump stable-diffusion.cpp to master-1106-532d2c1
- note the vllm 0.33.0 pin
- add step5 to the vllm reasoning parsers that read the probe reply
- bump vllm to 0.33.0
- add sd-server provisioning with stable-diffusion.cpp master-1106-532d2c1 pin lines
- validate sd-cpp-build inputs and accept upstream's macOS executable rpath
- build stable-diffusion.cpp's sd-server into engine-builds releases
- bump llama.cpp to b12465
- accept any libggml-base soname major in the Vulkan backend's ABI check
- drop a comment the tests already cover
- rewrite the GB10 preflight comments in plain sentences
- bump llama.cpp to b11769-r3
- open llama.cpp pin PRs against the branch the build ran from
- continue a streamed response that ends incomplete
- drop requests to a llama model that keeps generating
- read the vulkan probe test's llama-server from mship info --vulkan
- put RAY_AUTH_MODE back after the router suite's ray.init
- skip the diffusers image tests without torch
- mark integration tests by variant, drop the per-feature marks
- name the CPU-only dev sync that make lint passes on
- bound the llama_server json_object test's answer
- add the cuda extra's type-check imports to dev
- reword the MSHIP_NODE_NUM_GPUS=0 sentence in install-native
- count each variant's GPUs once and give Ray the count
- name llama_cpp.py's server build and ggml backend tables
- branch the llama.cpp pin PR from the current default branch
- bump llama.cpp to b11769-r2
- build release images on native arm64 runners, drop the Docker layer cache
- allow glibc's dynamic loader in the Vulkan backend's dependencies
- let shaderc generate its install rules when building glslc
- build the Metal llama.cpp on macos-15
- build llama.cpp on Ubuntu 24.04 and add a Vulkan backend
- trim the vulkan probe
- drop the stale sd.cpp num_gpus warning
- let the variant decide what a node runs and how it reads GPUs
- cap Ray's object store at 256 MiB and drop --node-memory
- vendor the kuberay-operator chart instead of downloading it from GitHub releases
- cache and retry the kuberay chart download
- retry uv downloads and cap concurrency to survive GitHub asset throttling
- assert non-png output_format on edit and variation

## [0.10.0] - 2026-11-07

### Added
- render text/srt/vtt transcription and translation formats
- route a conversation's requests to one model replica
- accept prompt_cache_key on chat and Responses requests
- cap speech input at 4096 characters
- run the sherpa_onnx loader on sherpa-onnx 2.x
- kokoro text frontend for sherpa-onnx 2.x
- engine token counters for llama_server and vLLM
- time to first token for every loader that streams
- vLLM metrics carry the modelship model name
- model_up reports whether each model's routed deployment can serve
- model availability alerts come from Serve's app status
- model loads record download and engine-load time
- PodMonitor names its scrape job after the chart

### Fixed
- transcription usage seconds is a float, as in OpenAI's API
- verbose transcription duration keeps fractional seconds
- drop vLLM's None audio fields before validating verbose responses
- back off unkeyed requests once every replica is tried
- keep one routing key across a request's MCP rounds
- reap the crashed espeak helper before restarting it
- pass the resolved voice name to the kokoro frontend
- vLLM IPC sockets in /tmp/mship-<uid>/<ray session>/
- start refuses two port flags set to the same port
- start checks its ports before Ray starts; a failed start stops cleanly
- llama-server sockets in /tmp/mship-<uid>/<ray session>/
- llama-server listens on a UNIX socket in the Ray session folder
- a background request's ValueError is stored as the client's error
- a dropped request's thread keeps the replica's turn until it exits
- gateway-built Responses failures carry a code and no raw exception text
- vLLM request validation errors are 400s
- server errors reach clients as a fixed message with the request id
- dashboard and alerts read generic metrics for generic signals
- ModelshipHighQueueDepth reads Serve's queued requests
- gateway handlers record any exception that escapes them
- a background run that fails to dispatch is recorded and marked failed
- gateway records a WebSocket frame rejected before validation
- a request that failed before its client left is recorded as an error
- gateway records each request once, with its outcome
- model_up is not set while a model's routed deployment is missing or deploying
- deploy coordinator counters carry their series' creation time
- Models Loaded shows 0 for a gateway with no running model
- Models Changed counts a deploy coordinator's first changes
- Model Load Time quantiles come from Serve's cumulative buckets
- deploy lifecycle metrics come from the deploy coordinator
- /readyz drops its load-time and time-to-ready fields
- the gateway coordinator no longer sets replicas behind for a gateway missing from Serve
- a deploy's switch check counts only the gateway replicas Serve lists RUNNING
- the gateway coordinator reads Serve once per pass
- replicas behind counts only the gateway replicas Serve lists RUNNING
- the gateway coordinator sets replicas behind to zero for a gateway missing from Serve
- drop the in-flight requests gauge
- gateway replicas behind the routing generation come from the gateway coordinator
- PodMonitor keeps the scrape job modelship under nameOverride

### Changed
- note the vllm 0.31 -> 0.32 bump
- update vllm parser picks and readers for 0.32
- adopt vLLM 0.32 reasoning/chat-template methods
- bump vllm to 0.32.0
- drop _from_vllm docstring
- factor vLLM audio response conversion into _from_vllm
- run the router integration suites alone, via the bootstrapped engine
- strip RAY_AUTH_MODE from the affinity fixture's start env
- conversation-affinity routing
- Serve and vLLM integration tests for conversation routing
- bump Ray to 2.60.0
- sherpa-onnx 2.0.1 and phoneme dependencies
- infer/ holds the loaders only
- diffusers 0.42.1
- bump llama.cpp to b11769
- remove RequestWatcher (modelship)
- dropped and cancelled requests stop the vllm and llama_server engines
- parser detection tests resolve through _resolve_chat_parsers (modelship)
- transformers 5.17.0
- chat-capable, chat-reasoning and chat-vlm run with CUDA graphs
- the session cluster prints its dashboard URL and token once up
- chat-capable detects its tool parser like a default deploy
- integration tests run the mship that make bootstrap installs
- make wheel and make bootstrap
- make test becomes make unit-test
- sherpa_onnx fake returns the generated audio in callback mode
- whispercpp and sherpa_onnx streams run through stream_blocking (modelship)
- image loaders name their blocking function run
- sherpa_onnx speech runs a lambda through run_blocking (modelship)
- rename run_exclusive (modelship) to run_blocking
- drop section comments from the engine token metrics
- dashboard panels say whose requests they count
- drop the load-phase and deploy duration histograms
- load-failure tests patch serve.get_replica_context on the module
- drop the gateway coordinator's report-shape comment
- the gateway coordinator builds the app table from Serve's raw details
- make the deploy coordinator's replica states read public
- drop a docstring from the gateway coordinator's report helper
- the 5xx alert's probe exclusion matches the route labels Ray gives the gateway
- monitoring assets reference only defined metrics and documented alerts
- drop monitoring references to an auth panel and a logger that don't exist
- dashboard panels for model app status, gateway reconciles and Serve requests
- alerts on scrape targets, Serve app status, HTTP 5xx and per-model errors
- a timed-out MCP call leaves the next call a new connection
- reuse a conversation's stored MCP tool list, one connection per server
- include the PR or issue description in Discord posts

## [0.9.1] - 2026-10-19

### Added
- mship stop
- Responses reasoning.context

### Fixed
- mship stop reports what the group cleanup could not kill
- keep the Ray session session_latest points to

### Changed
- post PR, issue and release events to Discord
- drop RAY_GCS_RPC_TIMEOUT_S, which Ray no longer reads
- mship stop and Ray's process cleanup
- Ray cleans up a replica's processes
- correct mship info and --help guidance in the CLI reference
- add a CLI reference page listing every mship command
- describe LiteLLM's Responses routes neutrally
- LiteLLM integration

## [0.9.0] - 2026-10-17

### Added
- llama_server reasoning
- llama_server reasoning_preserve
- operators limit how long a llama_server model thinks
- operators limit how long a vllm model thinks

### Fixed
- read a YAML boolean flash_attn as on/off
- require llama_server n_ctx above 0
- pick the vllm reasoning parser by trying vllm's parsers
- /v1/responses conversation TTL is at least 24 hours
- /v1/responses keeps every log a turn depends on alive as long as the turn
- /v1/responses terminal writes skip a deleted record; memory:// expire drops expired keys
- /v1/responses stores a turn's record and log entry in one atomic step
- vllm learns the prompt ending for each request's template kwargs
- vllm reads the prompt's ending when a message carries reasoning
- /v1/responses gives the model its reasoning back
- llama_server reports reasoning tokens in usage
- /v1/responses/compact summarizes without thinking
- a request's reasoning effort switches thinking on the vllm loader
- vllm reasoning tokens are counted on the parser itself

### Changed
- bare json_object returns an object on llama_server
- drop the fit-params -c 0 answer
- drop the llama_server required tool_choice note
- llama.cpp device check needs the serve subcommand
- drop the llama_server required tool_choice test, raise the chat test's token cap
- bump llama.cpp to b11699
- move the triton-cpu url into tool.uv.sources
- drop the glibc 2.39 note
- vllm 0.31.0 pin, reasoning parser tie-break, glibc 2.39 for native cpu
- bump vllm to 0.31.0
- describe how the vllm reasoning parser is picked
- trim the vllm thinking budget's docstrings and docs
- /v1/responses no longer renews base logs after a turn is stored
- /v1/responses on memory:// and redis:// with a real model
- /v1/responses stores each turn once
- remove the real-Redis store test
- run the redis:// store against a real redis-server
- drop the unused drop_reserved_kwargs helper
- the cancel-seen deploy test waits for its worker
- the bench results drop the host-RAM row

## [0.8.1] - 2026-10-11

### Fixed
- start and join hold fewer idle Ray threads
- start and join hide gRPC's info lines
- a stopping model no longer reaps its own watchdog
- stopping the head prints no traceback

### Changed
- Ray's idle threads are cut at start
- the gRPC thread count and the prestart switch
- the head's stop, the watchdog and the gRPC default

## [0.8.0] - 2026-10-10

### Added
- a deploy request runs from one diff built by the deploy coordinator
- deploy through a Job running mship deploy --ray-dashboard-url
- mship deploy waits up to 5 min for the head
- name resources after the release alone
- the head turns Ready only once mship start is done
- drop the default config/models.yaml
- mship deploy --ray-dashboard-url deploys to a remote cluster
- the Ray token comes only from env; start warns about an exposed dashboard
- start --enable-ray-auth; the chart always enables it
- remove MSHIP_API_KEYS gateway auth
- mship deploy --cancel replaces mship stop
- the chart sets the gateway's autoscaling range instead of a replica count
- every gateway autoscales, sized by mship start's --gateway-* flags
- mship stop --wait waits for the cancelled deploy's rollback
- mship deploy sends the request and exits; --wait waits for the outcome
- the deploy worker logs when a rollback finishes
- mship deploy sends a request and waits for it; mship stop --deploy-id cancels one
- the gateway coordinator routes by the deploy coordinator's routing version and reports switches
- the deploy coordinator queues requests per gateway and runs their workers
- a deploy worker actor plans, submits, switches, commits and rolls back one request
- keep each gateway's committed and previous deploy version in the state store
- deploy waits for the replica coordinator to remove retired apps
- the gateway answers 503 for a configured model with nothing serving
- the replica coordinator derives routing instead of keeping a registry
- routing rules as a pure function
- deploy hands models to Serve instead of gating on free capacity
- serialise model loads per node with a deploy-lease actor
- pre-delete hook deletes the RayCluster before its Secrets, then the release's state
- python -m modelship.uninstall deletes a release's RayCluster, then its state
- namespace modelship's Redis keys per release
- namespace Redis state keys with ?namespace= on the URI
- run mship start and join as the Ray nodes
- add --ray-dashboard-host and --metrics-port to the node commands
- split mship deploy into start, join and deploy
- forward cluster settings to the actors that read them
- hold a cluster-wide lease while downloading model sources
- add per-source cached check and leftover removal

### Fixed
- a model that reserves no GPU sees none
- start serves exactly the models it is given
- the vLLM reasoning fallback is deepseek_r1 only
- a vLLM request without tools parses no tool calls
- a vLLM reasoning parser without is_reasoning_end is not picked
- the vLLM parsers are not picked from models.yaml names
- the vLLM tool parser is picked by trying vLLM's parsers
- the vLLM benchmark resolves the reasoning parser with the new arguments
- the vLLM reasoning parser is picked from vLLM's registry
- tool_choice none drops the tools for every loader
- the vLLM engine gets the reasoning parser before it starts
- a num_replicas or autoscaling_config change rescales the live deployment
- a num_replicas or autoscaling_config change replaces the deployment
- a CPU llama_server model with n_ctx, n_gpu_layers and tensor_split set is still checked
- the not-sized message names memory and n_ctx before --no-preflight
- a CPU llama_server model that preflight cannot size fails its deploy
- llama_server prompt cache is off by default
- llama_server CPU preflight fits against free RAM
- a model with replicas or autoscaling must set its context length
- kokoro bundles download from modelship's model-bundles release
- kokoro-multi-lang-v1_0 pin matches the re-uploaded bundle
- start refuses a malformed Redis state-store URL before starting its head
- start refuses a bad state store or gateway sizing without a traceback
- the disconnect and heartbeat registries restart in place
- pin the disconnect and heartbeat registries to the head
- accept every reasoning_effort value OpenAI defines
- model and gateway names reject '#'
- Ray auth stays off without --enable-ray-auth on Ray 2.59
- a remote deploy waits for a dashboard that's down at connect or submit
- the gateway Service routes only to pods whose Serve proxy answers
- cap a remote deploy's config by its JSON-escaped size
- a local deploy with no Ray token exits with the token hint
- a gateway replica being stopped waits for its background responses
- drop the unread RAY_LOG_LEVEL and correct the documented library log levels
- log level, target and OTLP endpoint are set per node on mship start and join
- an empty cluster setting stays empty instead of taking its default
- the bench's modelship arm runs mship start
- logging and metrics are set once on mship start for the whole cluster
- the head forwards the default state store explicitly
- mship deploy uses the head's state store
- a deploy that is already rolling back refuses a cancel
- llama_server rejects an mmproj that isn't a GGUF file at driver preflight
- a repeat SIGINT/SIGTERM no longer re-enters the stop handler mid-teardown
- llama_server rejects a source that isn't a GGUF file at driver preflight
- a dead worker's late switch or commit is refused during its rollback
- a rollback deletes against the version the deploy coordinator holds
- a gateway without a committed version routes nothing
- the gateway coordinator never creates the deploy coordinator
- a deploy stops waiting on a model whose app was deleted elsewhere
- models autoscaled to zero stay routed
- every configured model with nothing serving answers 503, not 404
- every delete of a gateway's app runs under its deploy lease, re-checked first
- an interrupted or failed deploy no longer deletes the apps it submitted
- a gateway's deploys take turns under its deploy lease
- the gateway takes expected models from a snapshot even when its routes fail to apply
- the deploy loop reports Serve's deployment message as the pending reason
- a new deploy-lease actor grants at once when only the gateway exists
- the deploy loop leaves an UNHEALTHY app pending
- the deploy "add" count covers only models that came up
- a failed app is redeployed and a live unrouted app is routed
- deploy-lease renewal retries a failed call until the lease would have expired
- blue_green keeps the old app serving until its replacement is ready
- deploy loop never blocks on removal and fails models still waiting to retry at the deadline
- model replicas register their own deployment once loaded
- a replacement deploy-lease actor waits out a lease period before granting
- a lost deploy lease no longer kills the loading replica
- omit workerGroupSpecs when there are no worker groups
- always declare the metrics port, require metrics for the PodMonitor
- create the RayCluster with KubeRay's Redis cleanup finalizer
- run the image entrypoint under tini
- keep worker groups as KubeRay writes them back, size memory from requests
- pin the deploy RayJob to the head by resource
- keep apps and pass Redis credentials when the GCS is Redis-backed
- create the operator probe only when a deploy has models to add
- carry models.yaml in the chart's deploy RayJob
- run the chart on KubeRay 1.7.1
- relay the state-store URI through model replicas
- carry the state-store URI through the deploy coordinator
- expand the state-store URI before checking it for a password
- keep the redis password out of the forwarded state-store URI
- pin the cluster-wide actors to the head node
- configure logging in vLLM's engine and worker processes
- bound the lease release call
- pin HF_HUB_CACHE under MSHIP_CACHE_DIR for replicas
- time out stalled archive downloads
- create the lease actor outside the caller's placement group
- keep the download lease until the held work ends, even when cancelled
- report unrecoverable on-disk source state as fatal, not a download retry
- check a local model path exists on the replica's node
- stop double-counting snapshot download progress
- remove the downloaded archive when extraction fails
- give each sherpa_onnx bundle download its own archive path
- reject a llama-server binary this user can't execute
- reject a llama-server wrapper this user can't execute
- run the container as the owner of the mounted cache
- stop mship deploy rewriting the llama-server wrapper
- stop forwarding the driver's HF settings to replicas
- resolve whispercpp built-in names through the HF cache
- expand cache placeholders in the bench's raw entrypoints
- resolve replica cache paths on each node, not the driver
- apply cache-dir flags before the driver sets its cache env
- chown only the image's fixed cache paths in the entrypoint
- keep vLLM/Triton/FlashInfer caches node-local under MSHIP_NODE_CACHE_DIR

### Changed
- num_gpus 0 hides the node's GPUs from the model
- start and join set Ray's zero-GPU override
- seed the two llama_server tool_choice fallback requests
- start serves exactly its config
- start sends a reconcile and takes no --reconcile
- the diffusers integration tests use sd-turbo
- the diffusers example uses sd-turbo
- uv is pinned by required-version
- the Dockerfile's uv tag matches required-version
- the release wheels job installs the pinned uv
- pin uv to 0.12.23
- the tool_choice comment states vLLM's default for an absent key
- the vLLM reasoning fallback is deepseek_r1
- one reasoning fallback
- inline the shared-run threshold
- reasoning parsers must implement is_reasoning_end
- reasoning parsers without is_reasoning_end, tool_choice defaults
- the vLLM parsers are picked from config.json
- parser detection ignores the names in models.yaml
- how the vLLM tool parser is picked
- tool parser detection by trying vLLM's parsers
- shorter reasoning parser comments and notes
- how the vLLM reasoning parser is picked
- reasoning parser detection from vLLM's registry, thinking switched off
- the vLLM reasoning parser and tool_choice none
- constrained output on a reasoning model, tool_choice none on both loaders
- what a deploy changes and in what order
- a scale-down makes room for the same request's new apps
- a replica-count change is applied to the running deployment
- a rescale keeps the running replicas under traffic
- test_cancel_on_completed_is_idempotent sends temperature=0
- README states loader parity in one sentence
- the examples README says what the per-loader files are for
- restore the example config entries
- correct the token path, port table, stop timeout and example configs
- the quick start quotes the real ready log line; multi-node pins use X.Y.Z
- cap the autoscale test model's n_ctx
- CLAUDE.md notes resolve_ray_auth_env's disabled default
- guard every private ray.init kwarg start_head passes
- bump Ray to 2.59
- install notes watch the pods, not the RayCluster
- clarify the deploy Job's retry comment
- drop API-key leftovers from chart comments and docs
- a remote deploy retries nothing
- trim the identity comments
- live remote deploy and cancel with token auth
- join --gcs-address, start --gcs-port
- MSHIP_API_KEYS removed
- mship deploy --cancel replaces mship stop
- trim the gateway autoscaling test's module docstring
- load past its target scales the gateway out and the new replica serves the model
- gateway autoscaling settings replace --gateway-replicas
- a replica on a joined node follows that node's logging and the head's format and metrics
- Serve's HTTP proxy and a replica's first startup lines log at the head's level
- clarify /readyz stays 503 with no models configured
- the gateway coordinator is created without the state store
- the broken deploy fixture fails in its replica via a text model's GGUF as mmproj
- only mship start creates the deploy coordinator
- drop the deploy lease startup window
- the deploy coordinator releases a deploy lease once its replica is RUNNING or gone
- a committed deployment whose backend keeps dying is kept
- silence Ray's own deprecation warning when the deploy coordinator checks for a restart
- integration tests for the deploy ledger
- the deploy ledger
- remove the gateway deploy lease and the code only it needed
- integration tests for concurrent, pending and multi-gateway deploys, gateway coordinator restart and replica retirement
- name both coordinators in the driver's actor comment
- describe the gateway's deploy lease, and drop the registry and deploy-lock mentions
- say which coordinator wherever a comment, doc or message said only "coordinator"
- the deploy coordinator grants the per-node deploy leases
- name the GatewayCoordinator in the architecture doc
- rename the replica coordinator to the gateway coordinator
- routing is derived by the replica coordinator, not kept in a registry
- app names carry the gateway as a prefix
- the replica-coordinator and logging tests stop leaking a non-propagating modelship logger
- trim the run_deploy_loop docstring
- cover what _apply deploys, routes and removes
- sync the chart dashboard and document --deploy-timeout
- retry backoff uses None when unset, and the first poll logs what is outstanding
- drop the GPU-footprint deploy ordering
- trim comments and stale retry wording
- correct what --no-metrics disables
- note worker-group removal and Redis keys left by a disabled cleanup
- validate the rendered chart with a server-side dry-run apply
- run the chart on Helm 4 and test a server-side upgrade
- rename --dashboard-port to --ray-dashboard-port
- correct the chart's Serve-proxy readiness claims
- document start, join and deploy
- install the locked kuberay-operator tarball for the server dry-run
- raise max_tokens on the response-format tool_choice=none test
- raise max_tokens on the llama_server tool-call tests to fit the reasoning preamble
- remove the init_serving_* startup logs
- name the HF cache settings replicas override
- skip the download lease once the source is cached while waiting
- trim lease comments
- log the request body limit in MiB
- stub configure_logging when constructing the lease actor
- describe download leases
- route sherpa_onnx bundles through a shared model-sources package
- add Discord community links across README, docs, and package metadata
- raise the huggingface-hub floor to 1.18.0
- record the 2026-09-13 llama_server GPU bench results on Qwen3.5-9B
- disable llama.cpp's prompt cache in the llama bench configs

## [0.7.15] - 2026-09-13

### Added
- fail fast on AMD and Intel GPUs when num_gpus > 0
- let vLLM auto-fit the GPU context length
- report what the vllm engine actually deployed

### Fixed
- reuse the llama-server connection across streaming chat requests
- detect the raw vllm parsers from the configured tokenizer
- tolerate a missing -ts when pinning the llama baseline
- probe the bench gpu device with a valid nvidia-smi query
- match the vllm tool and reasoning parsers across both bench arms
- match the vllm executor backend across both bench arms
- replay the llama tensor split in the bench baseline
- pin the raw vllm arm to every GPU the deploy reserves
- compare the vllm engine args a vision config actually changes
- sample VRAM on the GPUs the bench is pinned to
- quote the bench --gpus device list for docker's CSV parser
- honour MSHIP_GATEWAY_NAME in the bench harness
- pair llama flags with negative numeric values
- stop bench cleanup masking the run's exit status
- log the vllm engine args the actor actually passes
- stop the test suite from silently booting a real Ray head
- let vllm auto-fit the context on cpu instead of dictating it
- reject a max_model_len that is neither a length nor the sentinel
- stop reading the auto-fit sentinel as a context length
- submit the death report instead of awaiting it
- drop a model from the readiness set when it never registered at all
- name the reason when the vllm output handler exits without raising
- count replica deaths for the deployment's life, not in a window
- retire a deployment whose backend keeps dying
- drop a model from the readiness set when its last deployment goes
- stop retrying a failing deploy forever
- deploy a model with no chat template instead of crashing
- install torchaudio from the accelerator indexes
- size the MLA gmu haircut against device total
- stop the driver reserving a CUDA context on every GPU
- divide the CPU gmu by the cgroup-clamped RAM total
- reserve process RSS in the CPU gpu_memory_utilization
- stop subtracting a cudagraph estimate from the preflight budget
- correct three misreadings in the deployment summary
- tighten llama_server preflight guards and config validation
- delegate llama_server preflight sizing to llama fit-params
- normalize every image content-part shape to the nested chat form

### Changed
- drop review-flagged comments in bench/run.sh and bench/README.md
- record the 2026-09-12 vllm GPU bench results on Qwen3.5-9B
- trim the bench config comments
- move the GPU bench configs to Qwen3.5-9B
- explain the baseline-only OMP_NUM_THREADS, and floor it
- correct the llama preflight -c 0 claim
- record the 2026-09-10 loader-parity audit
- correct the llama preflight n_gpu_layers claim
- strip the commentary from the example configs
- run preflight in both bench arms
- drop ms-python.python from the dev container
- bump vllm to 0.28.0
- make the auto-fit sentinel derived instead of user input
- pin that the Serve replica context crosses threads
- cut the commentary explaining Ray rather than this code
- move deployment teardown out of serve_utils
- consolidate the comments in strategy.py
- allow torchaudio to differ across bootstrap variants
- regenerate the pins for the torchaudio index move
- drop the unread cpu_count and unified_memory
- trim the comments in preflight/base.py
- read free VRAM from NVML instead of a CUDA context
- force both fractional tenants onto one GPU
- describe num_gpus as a GPU count or a share of one
- trim the comments added in the auto-fit rewrite
- fix an inaccurate docstring in the deployment summary
- correct a misleading comment in bench/rawllama_entrypoint.py
- add a canary test for llama.cpp's own CLI flags
- regenerate pins after removing the gguf dependency
- trim oversized comments across bench/
- drop the backend-rejection comments on image url nesting
- name both backends' rejection of a bare-string image url

## [0.7.14] - 2026-08-27

### Added
- set the nested loader-config blocks from mship deploy flags
- aggregate HF model download progress and add a heartbeat
- provision llama-server in the dev container

### Fixed
- derive gpu_memory_utilization in the bench harness too
- reject out-of-range resource values, and name the flags in the tuning-flag error
- use explicit None checks for total_bytes instead of truthiness
- move HF_HUB_DISABLE_XET default out of model_resolver's import side effect
- drop private filter_repo_objects dep, don't log success on a failed download
- disable hf_xet by default to avoid its intermittent download stalls
- derive the mid-stream response.failed event from the frames already sent
- emit an SSE error chunk on mid-stream failures instead of aborting
- log structured fields instead of raw inference error messages
- log silent ErrorResponse paths and validate tool_choice at the source
- read tensor names from every shard of a sharded GGUF
- fall back safely when a GGUF's tensor list is incomplete
- count only attention blocks when sizing GGUF KV cache
- size hybrid models correctly in vLLM preflight
- mirror vLLM's max_num_seqs floors in the MLA workspace estimate
- shard the MLA prefill workspace estimate by tensor_parallel_size
- account for MLA attention in llama_server preflight sizing
- account for MLA attention in vllm preflight sizing
- account for sliding-window attention in llama_server GGUF preflight
- clamp _fit_len_with_sliding to ctx_cap on every return path
- regenerate bootstrap pins for the transformers 5.14.1 bump
- pin transformers to 5.14.1, newest version Gemma 4 works with
- account for sliding-window attention in vLLM KV-cache preflight

### Changed
- cover the preflight shapes that recommend a derived gpu_memory_utilization
- drop the vllm engine kwargs modelship sets or ignores itself
- bump devcontainer node feature to 22
- skip oversized arrays when reading GGUF metadata
- make the unreadable-tensor-list fallback actually unreadable
- consolidate comments in llama_cpp.py to house length
- trim comments in the sliding-window preflight fix to house length
- cover llama_server GGUF sliding-window preflight
- extract sliding-window KV math into a shared preflight module
- cover the CPU sliding-window preflight path
- update Open Responses conformance result to Gemma 4

## [0.7.13] - 2026-08-19

### Added
- deploy a single model from CLI flags instead of models.yaml
- gate bootstrap --cuda on the CUDA toolchain, not the GPU
- split provisioning into `mship bootstrap`

### Fixed
- reject --model with --config at parse time, not after Ray starts
- point integration test base URLs at the /modelship route prefix
- pass the missing match count to the sharded-GGUF log call

### Changed
- lead the README with an agentic hero and a real quickstart
- trim the comments added with the model flags
- trim verbose comments across the test suite
- trim the comments added by the config_schema split
- split the models.yaml schemas out of infer_config
- require MSHIP_VERSION explicitly in the image build
- drop the stale docker entry-point note from AGENTS.md
- make the bootstrap hardware gate a flag, not an env var
- split installation by method and drop stale entry points
- install the release wheel in the images
- audit and trim docs for accuracy and brevity

## [0.7.12] - 2026-08-15

### Added
- two-stage bootstrapper with pinned Python and hash-pinned deps
- warn when llama-server lists no CUDA device
- offload llama_server to CUDA on a native Linux install
- make mship[cpu] torch-free, split vLLM into mship[vllm-cpu]
- auto-provision llama-server on native Linux, not just Metal

### Fixed
- apply the data filter's checks by hand where the interpreter lacks it
- let a zero-capacity coordinator hold a config it can't run itself
- resolve torch from the index the lock pinned it to
- extract archives on Pythons without tarfile filters
- bound the bootstrapper's downloads with a socket timeout
- unbreak the chart job — version-agnostic image assertion and missing capabilities
- keep pins diffable so a ray or torch bump is reviewable
- pin vllm-cpu extra to +cpu local versions, not bare 0.26.0

### Changed
- skip the filter branch where the interpreter has no filter
- ignore coverage artifacts
- trim bootstrapper comments and READMEs to the mechanical facts
- fail fast when the cuda variant is built for arm64
- drop the CUDA device check from provisioning
- native CUDA hosts now offload GGUF too
- cut the Dockerfile comments back to mechanical facts
- reopen the pin-bump PR after a llama.cpp build
- source every llama.cpp binary from our own b10375 release
- document the native Linux CUDA install
- build llama.cpp arm64 with gcc-14
- point make llama-cpp-bump at the unified build workflow
- build the CUDA backend with the stock jammy toolchain
- trim comments in the llama.cpp build workflow
- build llama.cpp for every platform from one tag
- raise the CUDA build's ccache limit to 2G
- fail fast on a bad publish token, keep the built artifact
- add Linux CUDA llama.cpp backend build workflow
- fix development.md's stale macOS-only llama-server claim
- trim comments and install prose to mechanical facts
- fix native Linux vllm-cpu install recipe

## [0.7.11] - 2026-08-11

### Fixed
- route whispercpp download progress through the pywhispercpp logger
- stop whispercpp loader's native/download logs bleeding into console
- trim comment verbosity in download-progress throttling change
- throttle HF download progress logging instead of spamming a line per tick
- drop CoreML support from sherpa_onnx loader, CPU only

## [0.7.10] - 2026-08-11

### Added
- reject explicit vllm gpu_memory_utilization, derive it always
- support fractional GPU sharing on llama_server and whispercpp

### Fixed
- update stale hosted-tool-rejection integration test to match drop behavior
- compute real GPU demand/ordering from deployment options, not raw num_gpus

### Changed
- split test_integration.py into per-loader/per-concern files
- pin temperature=0 and case-insensitive match in GPU-sharing test
- trim over-long comment in _gpu_footprint sort key
- strip chat-register justification from GPU-sharing comments/docs
- add integration coverage for cross-loader fractional GPU sharing
- document GPU-sharing semantics, drop stale fractional-GPU claims

## [0.7.9] - 2026-08-10

### Added
- add sherpa_onnx TTS loader (kokoro, CPU/CoreML, streaming)
- promote whispercpp to a first-class in-process loader

### Fixed
- clear a stale extract_dir before re-fetching llama-server
- single-flight sherpa_onnx bundle fetches with an flock
- give each sherpa_onnx bundle fetch a unique archive path
- clear a stale cached bundle before re-fetching
- recognize whispercpp built-in model names on a pywhispercpp-less driver
- correct whispercpp ggml magic and English-only language detection
- forward the source-language hint on whispercpp translations
- raise onnxruntime-gpu floor to 1.28.0 for CUDA 13 compatibility
- type the vllm output_handler callback correctly and tighten the process match
- crash the replica actor when a loader's backend dies unexpectedly
- refresh stale and broken model references in example configs
- close vLLM cross-identity prefix-cache timing side channel
- correct compute_lib_level docstring to match its DEBUG floor
- cut library log noise, prefix and de-duplicate startup log lines

### Changed
- remove the plugin system
- validate sherpa_onnx speech output via real STT transcription
- add end-to-end integration coverage for the sherpa_onnx loader
- promote is_pathy to a shared utility
- shorten fetch_and_extract_archive's docstring
- derive the sherpa OfflineTtsConfig sub-config from entry.family
- trim rationale out of two sherpa_onnx docstrings
- drop per-file size/sha256 pins from the sherpa_onnx registry
- unify tarball fetch/verify/extract into modelship.utils.fetch_and_extract_archive
- drop the CUDA-wheel aside from sherpa_onnx scope notes
- remove the whispercpp plugin, superseded by loader: whispercpp
- remove unnecessary comment
- clarify enable_prefix_caching None passthrough is intentional
- trim comments to 1-2 lines

## [0.7.8] - 2026-08-03

### Added
- capability-aware Ray scheduling for loaders and accelerators

### Fixed
- match unquoted exec target in llama-server wrapper detection
- numeric card ordering + full loader coverage in capability parity check

### Changed
- make effective_config.merge() O(n) instead of O(n^2)
- avoid mutable default argument in _hammer
- enforce unique model names in ModelshipConfig, not effective_config
- add sharded GGUF example to llama-server.yaml
- replace gateway round-robin with atomic per-name deployment cutover

## [0.7.7] - 2026-08-01

### Changed
- point repository references at the modelship-ai org

## [0.7.6] - 2026-07-31

### Fixed
- parse MSHIP_NODE_MEMORY with unit suffixes, not bare int()
- auto-detect free host RAM for Ray node memory sizing
- adapt vllm loader to 0.26's OnlineRenderer replacing OpenAIServingRender
- reject malformed mcp policy shapes hidden behind truthiness
- reject malformed mcp policy shapes before the stream opens

### Changed
- re-verify llama.cpp sharp edges against b10200
- bump llama.cpp to b10200
- bump vllm to 0.26.0
- trim comments on the mcp policy-shape validation
- assert launcher env guard inside its patch.dict scope
- add CLA, CODEOWNERS, and governance docs for contributors

## [0.7.5] - 2026-07-30

### Added
- server-side MCP tool execution on /v1/responses
- add background+stream live tailing and resume (Phase E2) to /v1/responses
- add background mode (Phase E1) to /v1/responses

### Fixed
- turn McpToolSpec validation errors into a clean 400
- declare httpx2 as a direct dependency
- drop unsupported hosted Responses tools and merge system-level messages
- require previous_response_id to resume an mcp approval
- validate allowed_tools plain-list form as list[str] too
- synthesized response.created for a fresh tail must be an opening envelope
- validate approval-resume tool name against real discovery, not client input
- normalize mcp_call output/error through _text_of like function_call_output
- reject non-list tool_names in mcp spec instead of matching as a string
- synthesize response.created for a fresh background stream tail
- move background-run liveness into a dedicated HeartbeatRegistry actor
- close touch()'s race against a concurrent terminal write
- return 503 instead of an unhandled 500 when the store fails during staleness reconciliation
- return 503 instead of an unhandled 500 when the store fails during cancel
- preserve original output-item order for executed mcp_call in the turn loop
- emit mcp_call_arguments.delta/.done for approved approval-resume calls
- emit response.mcp_call.in_progress/.failed for rejected approval resumes
- validate mcp_call input items before translating to chat messages
- reject mcp server_url with no hostname
- set output_index for approval-bound mcp_call buffers in _flush()
- reject malformed require_approval bucket shapes instead of crashing
- serialize background+stream buffer appends and flush before discard
- don't let unhandled errors escape background-stream buffering/tailing
- background terminal persistence must let cancel/delete win races
- touch() must not regress a terminal snapshot's status

### Changed
- cover background mode + cancel for server-side MCP tool execution
- consolidate long comments back to 1-2 lines in E2 background-streaming work
- consolidate comments in background-mode PR to 1-2 lines

## [0.7.4] - 2026-07-27

### Fixed
- pin numba, ray, fastapi, and protobuf to unbreak fresh mship installs

## [0.7.3] - 2026-07-27

### Added
- trigger llama.cpp Metal builds on demand via make llama-cpp-bump
- native mship CLI with Metal support for Apple Silicon

### Fixed
- bump Dockerfile llama.cpp Docker image pins in the Metal bump workflow
- publish under PyPI project name mship, not modelship

### Changed
- bump llama.cpp to b9859
- publish llama.cpp Metal builds to a dedicated releases repo
- publish to PyPI without waiting on Docker builds
- fold llama.cpp Metal provisioning into launcher, drop _pins.py

## [0.7.2] - 2026-07-24

### Added
- add WebSocket transport for /v1/responses
- add /v1/responses/compact endpoint

### Fixed
- share the compaction key across processes via the state store
- wire compact instructions through, drop unused prompt_cache_key
- harden compaction_crypto against misconfigured keys and non-ASCII blobs
- reject nested compaction items instead of recursing unbounded
- correct dark-mode diagram switching and drop redundant nav tabs
- use theme-adaptive favicon instead of near-white logo variant
- reject non-list/non-string content instead of silently stringifying it
- close Open Responses conformance gaps in schema, vision input, and SSE termination

### Changed
- trim oversized comments/docstrings and fix WS error-message leaks
- update Open Responses conformance results to 17/17
- avoid re-normalizing already-resolved input on HTTP too
- unify HTTP/WS error handling behind ResponsesApiError
- make the streaming translator transport-neutral
- add Open Responses conformance results to README
- consolidate verbose comments in the responses adapter

## [0.7.1] - 2026-07-23

### Changed
- scope GHA build cache per image variant and make export failures non-fatal

## [0.7.0] - 2026-07-22

### Added
- log a ready-to-paste join command at own-head startup
- wire Ray cluster token auth across head, workers, and RayJob submitter
- make co-located Ray nodes easy and verifiable instead of refusing them
- add --node-memory flag to fence per-container RAM under host co-location
- let docker run pass mship_deploy.py flags directly
- bootstrap an empty coordinator when no --config is present on own-head
- join a Ray cluster as a compute node via --address/--token
- add --ray-port to pin the own-head GCS server port
- download model weights actor-side instead of on the deploy driver
- split Docker images into thin/cuda/cpu variants, fix CI's drifted CUDA pin
- always-on Ray dashboard, opt-in cluster auth, node-scoped resource flags

### Fixed
- fix unreadable tabs/links/buttons in dark mode
- render Material icon shortcodes instead of literal text
- pin docs workflow to exact Python 3.12.10
- don't claim durable state when the default store is in-memory
- diagram caption undersold gateway scaling, oversold state durability
- expand ~ in parse_model_ref so local tilde paths resolve
- never pin a joining node's Ray metrics export port
- treat a pathy model ref as local even when it doesn't exist yet
- stop permanently evicting fatally-failed models from effective config
- bail loudly when --ray-auth=token can't be honored safely

### Changed
- link the hosted docs site from the README
- fix installation.md Python version and CPU image contents
- move docs site to docs.model-ship.ai, not the apex
- build MkDocs Material site for GitHub Pages / model-ship.ai
- reposition README around the self-hosted agent backend
- trim mship_deploy.py comments to at most 2 lines
- reframe production-readiness's Compose item as non-K8s docker run
- add multi-node-without-Kubernetes guide, fix stale cross-node download docs
- drop dead ray_auth_is_safe() guard, resolve auth env unconditionally
- resolve HF repo listing and revision via a single model_info call

## [0.6.5] - 2026-07-16

### Added
- add CLI args for responses TTL and state sweep interval
- add server-side conversation state to /v1/responses

### Fixed
- stop the request watcher on any history-resolution failure
- guard against null response payloads in Responses state handling
- reclaim expired keys in the memory state store
- reject memory:// URIs with a path, not just a host
- make memory:// state store cluster-scoped via a detached Ray actor

### Changed
- cache the sweep interval once per MemoryStoreActor instance
- cover responses state gaps found by ad-hoc endpoint probing
- split openai chat_utils into utils/{chat,responses}; extract Responses gateway helpers from api.py
- move /v1/responses state domain module into openai/state package

## [0.6.4] - 2026-07-15

### Fixed
- tolerate uninspectable apply_chat_template in toggle detection
- harden reasoning-trap reconcile against parse failures and malformed templates
- stop vLLM reasoning models trapping their answer in the reasoning field

## [0.6.3] - 2026-07-14

### Fixed
- catch OSError, not just FileNotFoundError, in weight-footprint listdir
- drop dead itemsize fallback in mamba state-size calc
- account for mamba/SSM recurrent-state cache in vllm preflight

## [0.6.2] - 2026-07-13

### Added
- harden state store for async, TTL, listing, and availability errors
- add identity_key() caller-identity primitive for log correlation

### Fixed
- redirect vLLM usage-stats config dir to MSHIP_CACHE_DIR
- redirect Triton JIT cache to MSHIP_CACHE_DIR
- normalize list() prefix so a trailing slash doesn't break segment matching
- clean up leaked tmp file when FileStateStore.set() fails mid-write
- enforce segment boundaries in StateStore prefix listing, avoid tmp filename collisions
- reject exact "." and ".." trusted-header identity values
- guard resolve_identity() against request-like objects with no state attribute
- use theme-specific SVG variants for README logo

### Changed
- cache identity resolution to avoid redundant env parsing and header lookups
- add project logo to README

## [0.6.1] - 2026-07-10

### Added
- expose llama-server prompt-cache tuning flags

### Fixed
- rename init_serving_embeding to init_serving_embedding
- correct docstring reference to vllm.parser.Parser after alias rename
- validate registry/expected shape when loading replica coordinator state
- degrade _poll_disconnected_ids on any exception, not just RayActorError
- cancel work in run_cancellable when the caller itself is cancelled
- drop stale EmbeddingRequest re-validation workaround
- close chunks generator on every exit path of _stream_responses

### Changed
- unify infer stream/no-stream seams and error handling
- prefix all third-party vLLM imports with Vllm/vllm_
- split deploy coordinator into mutex and replica-routing actors
- batch client-disconnect polling per replica instead of per request
- consolidate the /v1/responses streaming and non-stream lifecycle

## [0.6.0] - 2026-07-07

### Added
- pin greedy load client and make bench result-parity gate relative
- extend bench to llama_server/CPU and add --no-preflight for fair A/B
- fool-proof preflight sizing for vllm CPU deploys and llama_server GPU offload
- make vllm loader installable on the cpu extra
- add native streaming support to /v1/responses for vllm and llama_server
- shape /v1/responses natively from ParsedChatOutput for vllm and llama_server
- rewire vLLM streaming chat onto engine_ops
- abort llama_server non-stream requests on client disconnect
- rewire vLLM non-stream chat onto engine_ops
- quarantine vLLM-internal touchpoints behind engine_ops
- implement embeddings, vision, logprobs, and concurrency coupling for llama_server loader (Stage B4)
- extract 3-field DTO and rewire llama_server non-stream projection (Stage B3)
- ship llama-server in Docker images and wire GPU offload (Stage B2)
- add llama_server loader (Stage B1 of the parser-migration roadmap)

### Fixed
- harden bench A/B harness for fair modelship-vs-raw comparisons
- cancel the in-flight next_item before closing work on teardown
- close stream generators and cancel embeddings on disconnect
- guard vllm CPU preflight against an undiscoverable host RAM probe
- count the output layer's weight in llama_server CPU-resident RAM sizing
- don't let thread-alignment preflight starve declared parallel slots
- vllm embed init, transcription/translation request construction, and Responses streaming usage
- wire llama_server streaming chat onto client disconnect and stamp chunk ids
- guard against out-of-bounds top_logprobs index in vLLM logprobs projection
- replace assert with a defensive check for vLLM prompt_token_ids
- resolve mmproj once on the driver instead of again in the actor
- guard against malformed and non-object JSON responses from llama-server
- derive finish_reason for out-of-range list entries instead of hardcoding stop
- use explicit None check for created timestamp fallback in embeddings projection
- suppress interpreter teardown exceptions inside __del__
- secure pending_client_closes against python interpreter teardown
- intercept and handle mid-stream JSON error payloads from llama-server
- intercept and parse inline JSON error payloads on 2xx responses in llama_server loader
- call self.shutdown() on any exception during llama-server startup
- address concurrency, early-crash thread leaks, and closed-loop shutdown issues in llama_server loader
- assert self._proc is not None to resolve pyright type-checking error
- optimize llama_server loader concurrency, timeouts, and protocol alignment
- reject non-positive parallel and close httpx client on shutdown
- harden llama_server loader streaming and subprocess log draining

### Changed
- remove Home Assistant/Wyoming integration doc
- resolve vllm gpu_memory_utilization default lazily instead of auto-flagging it
- remove one-click profiles system
- repoint driver preflight and the vllm actor at the new parser module
- move vLLM parser detection out of driver preflight into the actor
- delete dead raw-text parser engine from openai/parsers/
- delete vLLM OpenAIServingChat monolith usage
- repoint llama_cpp non-stream chat onto build_from_parsed
- add missing llama_server integration coverage
- document the llama_server loader
- reposition Modelship around its agentic + GPU-sharing wedge

## [0.5.8] - 2026-07-01

### Added
- add GPU offload support to the llama_cpp loader

### Fixed
- gate llama_cpp GPU warning correctly and unbreak CI import of cu130 wheel
- match .GGUF extension case-insensitively in vllm loader guard

### Changed
- bump vllm to 0.24.0

## [0.5.7] - 2026-06-30

### Added
- drive tool calling from per-request tool_choice and infer reasoning state

### Fixed
- harden reasoning probe and auto-path reasoning check
- guard get_parser in reasoning probe against startup crash

## [0.5.6] - 2026-06-29

### Added
- enforce required arguments in Gemma tool-call GBNF grammar
- allow optional leading/trailing whitespace in Gemma GBNF tool call grammar
- enforce schema order and uniqueness in Gemma tool call GBNF grammar
- back require_tool_call with LlamaCppConfig, imply constraining
- constrain FunctionGemma/Gemma4 tool calls with a GBNF grammar
- add llama.cpp native prompt cache support

### Fixed
- robustly filter required schema property elements
- guard empty type list in Gemma value emitter
- emit generic recursive value rules for free-form Gemma tool args
- scope disk-cache replica guard to the llama_cpp loader
- key llama.cpp disk cache by deployment name, not model name
- reject llama.cpp disk cache with multiple replicas
- isolate llama.cpp disk cache per-model under MSHIP_CACHE_DIR
- drop stale registry entries for resurrected deployments on reconcile

### Changed
- simplify Gemma GBNF grammar generator and add defensive schema handling
- set _require_tool_call on __new__-built serving chat in trace test
- simplify multi-replica check for disk cache guard

## [0.5.5] - 2026-06-24

### Added
- add generic chat_template_kwargs for text loaders

### Fixed
- reserve "conversation" key on transformers chat_template_kwargs
- reserve "messages" key in chat_template_kwargs
- honor chat_template_kwargs on transformers streaming path
- drop reserved keys from chat_template_kwargs
- skip tool-call grammar on reasoning deployments
- tolerate null assistant content in prompt rendering

### Changed
- merge chat_template_kwargs before building vllm request

## [0.5.4] - 2026-06-24

### Added
- grammar-constrained tool calling (constrain_tool_calls)
- TRACE-log parsed tool calls handed to client

### Fixed
- allow conversational text around grammar-constrained tool calls
- finalize tool calls in ChatOutputStreamer.finalize()
- fall back to default voice for unknown voice names
- require string call_id and name when building tool-name map
- guard tool-name backfill against malformed messages
- backfill tool-message name for strict chat templates

### Changed
- skip tool-call summary build when TRACE disabled

## [0.5.3] - 2026-06-23

### Added
- log chat request/response payloads at TRACE

### Fixed
- forward passthrough env vars and configure logging in gateway replica

### Changed
- cover streaming TRACE response logging

## [0.5.2] - 2026-06-22

### Fixed
- recover disconnect registry from actor death
- TTL-evict disconnect entries instead of clearing on teardown
- stop request watcher on cancellation during initial response
- time streaming generation/request duration after the stream drains
- count GPU models' host RAM against the RAM budget
- avoid double-counting reclaimable cache on cgroup v1
- refuse cleanly when a capability has no catalog models
- size stacks against free RAM with a weighted knapsack selector

### Changed
- keep gateway route tests off a real Ray cluster
- build and push CPU image before GPU
- add integration tests deploying profiles at cpu/gpu stages

## [0.5.1] - 2026-06-20

### Fixed
- make download atomic to avoid corrupt cached files

### Changed
- only run the chart job when the Helm chart changes

## [0.5.0] - 2026-06-19

### Added
- HA control-plane metrics, per-gateway dimension, chart-shipped alerts/dashboard
- reclaim Ray temp disk on restart and drop --redeploy

### Fixed
- warn when backed by a non-durable memory state store
- retry routing reconcile when a deployment handle isn't ready yet
- wire the Model dropdown into per-model panels
- never let metric emission mask a state-store error
- forward MSHIP_METRICS to replicas so --no-metrics is cluster-wide
- export Ray metrics on the declared port

### Changed
- correct gateway-tagged HA metric count (six, not three)
- make metric/state-store proxies transparent via __getattr__

## [0.4.0] - 2026-06-18

### Added
- image.variant selector (gpu default) for cpu/gpu image tags
- redis-backed GCS fault tolerance, retire reassert cron
- durable coordinator state for head-restart self-heal
- URI-selectable state stores (memory/file/redis)
- multi-node ingress — proxy on every node, Service spans all pods
- coordinator-driven watch model for multi-replica routing
- per-model autoscaling + --state-dir flag
- self-heal CronJob reconciling to the effective config
- durable per-gateway effective config for self-heal
- per-group image/runtimeClassName override; empty workerGroups default
- deploy via RayJob on the cluster, not an off-cluster Job
- KubeRay chart — RayCluster + deploy Job, /readyz gating
- k8s/KubeRay readiness — gateway self-heal, ownership registry, /readyz

### Fixed
- reject file:// URIs with a non-empty host
- opt out of vLLM dictConfig so head-restart recovery doesn't crash GPU replicas
- resolve coordinator off the event loop in the watch loop
- drop stale coordinator handle so the watch loop recovers
- address code-review feedback
- declare head dashboard port (8265) for RayJob submission
- RayJob clusterSelector rejects backoffLimit; drop head /readyz probe
- exit instead of blocking/teardown on an external cluster
- compare MSHIP_RAY_DASHBOARD case-insensitively

### Changed
- chart OCI install + image.variant
- validate Helm chart (lint, kubeconform, kind server dry-run)
- publish Helm chart as OCI artifact to GHCR
- stamp Helm chart version/appVersion + image tag from release tag
- head-node HA, state-store URI, reassert cron removal
- per-model autoscaling, gateway HA, state-dir/self-heal
- mship_deploy owns its Ray head; --use-existing connects
- disable Ray dashboard by default to cut host RAM

## [0.3.0] - 2026-06-14

### Added
- one-click model stacks via MSHIP_MODEL_STACK
- add stable_diffusion_cpp CPU image-generation loader
- streaming event protocol for /v1/responses (Phase A2)
- stateless /v1/responses endpoint (Phase A)

### Fixed
- treat cgroup v1 unlimited sentinel as no-limit at the source
- give CPU leftover to a single anchor, not every generate
- exit cleanly when the stack file can't be written
- keep scaled-down CPU allocation within the budget
- check per-model VRAM, not the sum, on multi-GPU boxes
- create parent dir before writing generated stack yaml
- guard _is_moe against non-dict config sections
- fall back to cgroup limit when psutil RAM probe fails
- validate MSHIP_MODEL_STACK before any filesystem op
- allocate whole-integer num_gpus on multi-GPU boxes
- parse all bundled SSE messages per chat chunk
- guard None tool_calls in streaming delta loop
- validate tool-call association ids on input items
- robust error mapping and full usage-detail propagation
- robust status_code handling and list default_factory
- drop logprobs/top_logprobs defaults from completion kwargs
- reject logprobs explicitly instead of silently dropping

### Changed
- use asyncio.get_running_loop() in async paths
- rebind handle to None instead of del on shutdown
- warm up + repeat sweeps for stable A/B numbers
- update _parse_chat_sse tests for multi-message parsing
- document /v1/responses endpoint and streaming
- split protocol.py into a protocol package

## [0.2.0] - 2026-06-06

### Added
- make Ray Serve concurrency caps configurable
- default usecase to image and reject non-image
- /v1/images/edits and /v1/images/variations
- vision / image_url input support
- structured outputs + tools/response_format compat gate
- enforce tools-supersede-response_format precedence
- extend hardware-aware preflight to llama_cpp loader
- qwen3-coder tool parser and custom-loader preflight

### Fixed
- robust memory-unit parsing for docker stats output
- tolerate single/unquoted yaml values when parsing bench.yaml
- guard nvidia-smi/docker stats against pipefail+set -e
- validate gateway concurrency env vars are positive ints
- accept Open WebUI image[] edit uploads and log 422s
- guard getextrema and soften alpha mask edges
- serialize GPU inference with an asyncio lock
- force image decode so truncated uploads error cleanly
- tolerate from_pipe failures for img2img/inpaint
- decode images in executor and honor alpha masks
- release all shared pipelines on teardown
- swap edit/variation default strengths
- close audio upload files after reading
- close image upload files after reading
- use input image alpha as mask on edits
- emit task field on verbose transcription/translation responses
- drop max_completion_tokens after mapping to max_tokens
- unwrap numpy arrays from gguf ReaderField.contents()
- cap llama_cpp n_ctx when GGUF omits context_length
- accept `call <name>` (whitespace) in addition to `call:<name>`
- account for PG bundle CPUs in coordinator reservation
- strip only structural JSON suffix in streamed args

### Changed
- add modelship vs raw vLLM A/B benchmark harness
- record push ownership and no-amend commit policy
- compute _world_size once in build_deployment_options
- declare image[] as an explicit aliased field
- move teardown into shutdown(), delegate from __del__
- decode edit input image only once
- load uploaded edit mask as grayscale
- run image PNG/base64 encoding in the executor
- tighten protocol shapes to OpenAI spec
- cache the json_object LlamaGrammar
- drop tools/response_format precedence validator
- always use ray placement groups for multi-slot deploys

## [0.1.36] - 2026-05-14

### Added
- include PyTorch .bin/.pt weights in footprint estimate
- preflight estimator, pipeline parallelism, and runtime hardening
- add Gemma 4 and FunctionGemma tool/reasoning parsers
- llama3_json tool-call parser
- mistral tool-call parser
- transformers reasoning content
- llama_cpp reasoning content + parser unification
- vllm reasoning content + auto-detect
- llama_cpp tool calling + cross-loader auto-detection
- auto-detect tool-call parser for transformers loader
- incremental streaming for tool-call parsing
- cross-loader tool-calling toolkit + transformers wiring
- add integration testing suite for OpenAI endpoints

### Fixed
- decouple multimodal max_num_batched_tokens from max_model_len
- restore envelope-} strip and harden Gemma parsers
- consider reasoning parsers when resolving skip_special_tokens
- preserve preamble whitespace next to tool_calls
- case-insensitive .gguf suffix check in chat-template reader
- maintain consistent created timestamp in chat streaming
- make tool-call finalization robust to skipped blocks
- integration tests

### Changed
- add bitsandbytes to gpu extra
- narrow exception scope in Gemma args parser
- optimize noise stripping using delta processing and regex
- improve noise-stripping robustness and reasoning support
- update testing target score to 9/10
- remove python sdk example from quick start
- optimize README for user adoption and clarify production readiness
- refresh roadmap and production readiness state
- tighten agent notes wording
- bump transformers to 5.8.0 and llama-cpp-python to 0.3.22
- unify openai parsers under modelship.openai.parsers
- per-model deploy/reconcile in integration tests
- bump vllm to 0.20.1
- simplify tool-parser detection warning and file open
- optimize transformers stream complexity
- remove unused `_content_parts_len` attribute from ToolCallStreamer

## [0.1.35] - 2026-05-01

### Added
- centralize model source resolution on the driver
- add reconciliation logic for deployments based on models.yaml
- add max_num_batched_tokens to VllmEngineConfig
- add flatten_message_content utility and integrate into llama_cpp
- upgrade vLLM to 0.20.0 and harden inference loaders

### Fixed
- resolver returns file paths for GGUF and sets HF_HOME pre-import
- defer ray cluster env var checks to avoid key error in auto mode
- handle direct Response chunks and improve vLLM embedding error conversion
- remove non-existent io_processor argument from OpenAIServingRender
- type llama_cpp stream iterator so pyright accepts run_in_executor
- tag REQUEST_TOTAL by outcome instead of marking every request processed

### Changed
- simplify LlamaCpp plugin by delegating resolution to the driver
- extract deployment components into modelship.deploy
- fix unused import in mship_deploy.py
- simplify mship_deploy.py by extracting logic
- detect capabilities and emit OpenAI-compliant chat responses for transformers loader
- split llama_cpp into per-surface OpenAI serving handlers

## [0.1.34] - 2026-04-27

### Added
- upgrade vllm to 0.19.1

### Fixed
- propagate log levels before ray import and add pip for runtime_env
- reap orphan vLLM workers on actor death and quiet shutdown noise
- use async fatal error reporting and unique deployment keys
- handle fatal deployment initialization errors to prevent infinite retries
- harden orphan reaping and vllm audio response handling
- vllm 0.19.1 response types, tp>1 init, orphan workers

## [0.1.33] - 2026-04-25

### Fixed
- propagate UID/GID ARGs to all Dockerfile stages

## [0.1.32] - 2026-04-25

### Added
- make Ray CPU/GPU allocation auto-detect by default
- implement dynamic wheel-based plugin deployment

### Fixed
- restrict plugin discovery to directories in Makefile
- normalize plugin wheel names to match PEP 427

### Changed
- refresh roadmap and remove stale MSHIP_PLUGINS references
- use Bash arrays for safe argument handling in scripts
- unify GPU/CPU Dockerfiles and update docs for dynamic extras
- dynamically load plugin extras in dev docker stage

## [0.1.31] - 2026-04-24

### Changed
- drop --compile-bytecode from uv sync in Docker builds

## [0.1.30] - 2026-04-23

### Added
- cluster-wide deploy coordinator and retry-pass deploy loop
- /status readiness endpoint with per-model load timings

### Changed
- slim CUDA runtime, MSHIP_SKIP_SYNC fast-path, misc

## [0.1.29] - 2026-04-20

### Added
- make kokoroonnx plugin engine-agnostic
- add whispercpp STT plugin, expand custom plugin system to all usecases

### Changed
- relicense from MIT to Apache-2.0

## [0.1.28] - 2026-04-19

## [0.1.27] - 2026-04-19

### Changed
- consolidated documentation

## [0.1.26] - 2026-04-19

### Fixed
- incorrect syntax on github release

## [0.1.25] - 2026-04-19

### Fixed
- resolve UnboundLocalError and enable arm64 builds

### Changed
- fix cache volume mounts and update llama_cpp example
- clean up env var building and enable arm64 builds

## [0.1.24] - 2026-04-18

### Added
- add llama_cpp loader for cpu-only gguf inference

## [0.1.23] - 2026-04-17

### Added
- migrate cache to /.cache, fix CUDA 12 mismatch, and logging typos
- add --openai-api-port flag and run container as non-root user

### Fixed
- update for ci
- update for ci
- update for ci

### Changed
- decouple OpenAI protocol models from vLLM
- improve quick start with correct docker env vars and CPU-first example
- add public roadmap
- add badges and "Why Modelship?" section to README

## [0.1.22] - 2026-04-15

### Added
- add transformers CPU inference, TRACE logging, and fix audio resampling

### Fixed
- resolve pyright type errors across serving modules

## [0.1.21] - 2026-04-13

### Fixed
- remove dockerfile old config folder setup

## [0.1.20] - 2026-04-13

### Added
- auto-generate changelog from conventional commits during release
- add Prometheus alerting rules, Grafana alerts row, and monitoring docs
- add syslog and OpenTelemetry log export
- additive deploys with --redeploy flag and multi-gateway support

### Fixed
- makefile fix for multi-line changelog

## [0.1.11] - 2025-06-20

### Fixed
- Makefile release process

### Changed
- Consolidated environment variables

## [0.1.10] - 2025-06-19

### Added
- Security policy and vulnerability reporting guidelines

## [0.1.8] - 2025-06-18

### Fixed
- Production Docker build

## [0.1.7] - 2025-06-17

### Changed
- Upgraded plugin system
- Migrated Orpheus to new plugin architecture

## [0.1.6] - 2025-06-16

### Fixed
- GitHub Actions release workflow

## [0.1.5] - 2025-06-15

### Added
- Multi-GPU fractional model support
- Sequential Ray deployment to prevent model load memory spikes
- Kokoro plugin configuration
- Fine-tuned example configs for various GPU sizes

### Fixed
- Tool calling bugfix

## [0.1.4] - 2025-06-14

### Added
- Per-actor cache environment variables
- Dedicated Ray actor for each model
- Cache folder for downloaded models

### Fixed
- Type fix and stability improvement

## [0.1.3] - 2025-06-13

### Fixed
- uv lock file

## [0.1.2] - 2025-06-12

### Added
- Lock file for reproducible builds

## [0.1.1] - 2025-06-11

### Added
- Initial release with GitHub Actions CI/CD
