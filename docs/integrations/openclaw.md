# OpenClaw

[OpenClaw](https://github.com/openclaw/openclaw) is a personal AI assistant that
runs on your own machine. Modelship can serve every model it uses: chat with
tools, memory search, voice note transcription, spoken replies and live voice
calls. Tested with OpenClaw 2026.12.21 against Modelship 0.17.0.

## Models

This `models.yaml` has a model for each of those. Leave out the ones you don't
need.

```yaml
models:
  # chat: any model that is good at calling tools
  - name: "qwen"
    model: "unsloth/Qwen3.6-35B-A3B-GGUF:*Q4_K_M.gguf"
    usecase: "generate"
    loader: "llama_server"
    num_gpus: 2

  # memory search
  - name: "nomic"
    model: "nomic-ai/nomic-embed-text-v1.5-GGUF:nomic-embed-text-v1.5.Q4_K_M.gguf"
    usecase: "embed"
    loader: "llama_server"
    num_cpus: 1

  # voice notes
  - name: "parakeet"
    model: "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"
    usecase: "transcription"
    loader: "sherpa_onnx"
    num_cpus: 2

  # spoken replies
  - name: "kokoro"
    model: "kokoro-en-v0_19"
    usecase: "tts"
    loader: "sherpa_onnx"
    num_cpus: 2

# live voice calls
pipelines:
  - name: "assistant"
    type: "realtime"
    realtime_config:
      stt: "parakeet"
      llm: "qwen"
      tts: "kokoro"
      session_defaults:
        # answers a call without thinking first
        reasoning:
          effort: "none"
```

The chat model above ran on two 16 GB GPUs with its full context of 262,144
tokens. OpenClaw's instructions and tools take about 10,000 tokens of every
request, so a small context fills up quickly. OpenClaw's own docs ask for at
least 16,384 tokens.

```bash
docker run --rm --gpus all --shm-size=8g -p 8000:8000 -v modelship:/data \
  -v ./models.yaml:/models.yaml \
  ghcr.io/modelship-ai/modelship:latest-cuda start --config /models.yaml
```

## Connect OpenClaw

On a new install, run `openclaw onboard`, choose **Custom provider**, enter
`http://<modelship-host>:8000/modelship/v1` as the base URL and pick `qwen`.
That is enough to chat.

The file below adds the rest, and corrects what OpenClaw assumes about the chat
model. Save it as `modelship.json5`, replace `<modelship-host>`, and leave out
the parts whose model you don't serve. Modelship doesn't check the API key, so
`none` works; if an auth layer in front of it does, use that layer's key.

```json5
{
  agents: { defaults: { model: { primary: "modelship/qwen" } } },
  models: {
    providers: {
      // chat
      modelship: {
        baseUrl: "http://<modelship-host>:8000/modelship/v1",
        api: "openai-completions",
        apiKey: "none",
        timeoutSeconds: 600,
        models: [
          {
            id: "qwen",
            name: "qwen",
            reasoning: true,
            input: ["text"],
            contextWindow: 262144,
            maxTokens: 32768,
            compat: {
              supportsUsageInStreaming: true,
              reasoningEffortMap: { off: "none" },
            },
          },
        ],
      },
      // voice notes, with tools.media below
      openai: {
        baseUrl: "http://<modelship-host>:8000/modelship/v1",
        apiKey: "none",
        models: [],
        request: { allowPrivateNetwork: true },
      },
    },
  },
  tools: {
    media: {
      audio: { enabled: true },
      models: [
        {
          type: "provider",
          provider: "openai",
          model: "parakeet",
          capabilities: ["audio"],
          baseUrl: "http://<modelship-host>:8000/modelship/v1",
        },
      ],
    },
  },
  // memory search
  memory: {
    search: {
      provider: "openai-compatible",
      model: "nomic",
      remote: { baseUrl: "http://<modelship-host>:8000/modelship/v1", apiKey: "none" },
    },
  },
  // spoken replies
  tts: {
    provider: "openai",
    providers: {
      openai: {
        baseUrl: "http://<modelship-host>:8000/modelship/v1",
        apiKey: "none",
        model: "kokoro",
        speakerVoice: "af_bella",
      },
    },
  },
  // live voice calls
  talk: {
    realtime: {
      provider: "openai",
      mode: "realtime",
      transport: "gateway-relay",
      brain: "agent-consult",
      model: "assistant",
      providers: {
        openai: {
          baseUrl: "ws://<modelship-host>:8000/modelship/v1/realtime",
          apiKey: "none",
          speakerVoice: "af_bella",
        },
      },
    },
  },
}
```

Stop the OpenClaw gateway, apply the file, build the memory index with the new
embedding model, then start the gateway again:

```bash
openclaw gateway stop
openclaw config patch --file ./modelship.json5
openclaw memory index --force
openclaw gateway start
```

Check chat and transcription from the command line:

```bash
openclaw agent --agent main -m "What is 17 times 24?"
openclaw infer audio transcribe --file ./note.wav
```

## Settings to get right

- **`contextWindow`** is the context the model runs with in Modelship. Setup
  writes 128,000 whatever the model has.
- **`reasoning: true`** is for a model that thinks before it answers, and
  `reasoningEffortMap` lets `/think off` turn its thinking off: OpenClaw
  otherwise sends nothing and the model keeps thinking. Leave both out for a
  model that doesn't think.
- **`supportsUsageInStreaming: true`** makes OpenClaw ask for token counts.
  Without it, it only estimates them.
- **`models.providers.openai`** is what lets voice notes reach Modelship:
  without `allowPrivateNetwork`, OpenClaw refuses to send them to a private
  address (`SsrFBlockedError`). It points OpenClaw's whole `openai` provider at
  Modelship, so leave voice notes out if you also use OpenAI's own models there.
- **`talk.realtime`** needs the full WebSocket address, `/realtime` included,
  and `transport: "gateway-relay"`. The voice model answers simple questions
  itself and hands the rest to the agent.
