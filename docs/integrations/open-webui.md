# Open WebUI

[Open WebUI](https://github.com/open-webui/open-webui) connects to any
OpenAI-compatible backend through its **Connections** settings — Modelship
qualifies without any special support on either side.

1. In Open WebUI, go to **Settings → Admin Settings → Connections → OpenAI
   API**.
2. Set the **API Base URL** to `http://<modelship-host>:8000/modelship/v1`.
3. Set the **API Key** to any non-empty placeholder, or to a key your auth layer
   in front of Modelship accepts.
4. Save — Open WebUI queries `GET /v1/models` to populate the model picker
   with whatever is in your `models.yaml`.

Or via environment variables if you're running Open WebUI in Docker:

```bash
docker run -d \
  -e OPENAI_API_BASE_URL=http://<modelship-host>:8000/modelship/v1 \
  -e OPENAI_API_KEY=your-key-or-placeholder \
  -p 3000:8080 \
  ghcr.io/open-webui/open-webui:main
```

Chat, streaming, and image generation all work through the standard
`/v1/chat/completions` and `/v1/images/generations` endpoints. Which
higher-level Open WebUI features (e.g. its own tool-calling UI) light up
depends on Open WebUI's own client-side detection of what the connected
backend supports — that behavior is Open WebUI's, not something Modelship
controls or has specifically verified feature-by-feature.

## Live voice calls

In its **Realtime** call mode, Open WebUI holds a voice call with a Modelship
[realtime pipeline](../model-configuration.md#pipelines-experimental)
(experimental). The caller can interrupt, and the voice model can hand a
question to the chat model and speak its answer. Tested with Open WebUI 0.14.3;
it needs a Modelship release newer than 0.16.0.

[`config/examples/realtime.yaml`](https://github.com/modelship-ai/modelship/blob/main/config/examples/realtime.yaml)
has everything a call needs: the pipeline `assistant` and its models `qwen`
(also the chat model), `parakeet` and `kokoro`. Start it as shown in
[Realtime clients](realtime-clients.md#a-server-to-try-them-on).

In **Settings → Audio** (admin section), under **Voice calls**:

| Setting | Value |
|---|---|
| Call mode | Realtime |
| Provider | OpenAI / compatible |
| API Base URL | `http://<modelship-host>:8000/modelship/v1` |
| API Key | any non-empty placeholder, or a key your auth layer accepts |
| Voice Model | the pipeline's name: `assistant` |
| Voice | a voice of the pipeline's `tts` model, such as `af_bella`; it speaks with its default voice when it doesn't have the one named |
| Input Transcription Model | any name, such as `parakeet`: the pipeline's `stt` model transcribes whatever is set here |

Or in Docker, added to the command above:

```bash
  -e AUDIO_REALTIME_ENABLED=true \
  -e AUDIO_REALTIME_OPENAI_API_BASE_URL=http://<modelship-host>:8000/modelship/v1 \
  -e AUDIO_REALTIME_OPENAI_API_KEY=your-key-or-placeholder \
  -e AUDIO_REALTIME_MODEL=assistant \
  -e AUDIO_REALTIME_VOICE=af_bella \
  -e AUDIO_REALTIME_TRANSCRIPTION_MODEL=parakeet \
```

Pick `qwen` in a chat and start the call with **Voice mode**. The browser gives
the microphone only to `localhost` or an HTTPS address.

- **The voice model answers everything itself.** A small one often ignores Open
  WebUI's built-in instructions to hand questions over. Shorter ones in
  **Prompt Template** (`REALTIME_CALL_PROMPT_TEMPLATE`) work better:

  > You are the voice of a chat assistant. For every question or task, do not
  > answer it yourself: call the function generate_chat_completion with the
  > request, then say its answer in one or two sentences. Only greetings are
  > answered without the function.

- **The first answer from the chat model is slow on a CPU.** Open WebUI sends
  its built-in tools, about 11,000 tokens, with every chat message. If you don't
  use them, turn off **Builtin Tools** for the model in **Settings → Models**
  (admin section).
- **"Provider rejected voice configuration".** The pipeline's `llm` has
  `mcp_servers`: listing them sends events that Open WebUI doesn't expect while
  the call opens. Give the pipeline a model without them; the chat model can
  keep its own.
