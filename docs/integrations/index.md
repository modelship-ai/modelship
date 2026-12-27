# Integrations

Modelship speaks the OpenAI API (`/v1/chat/completions`, `/v1/responses`,
`/v1/embeddings`, `/v1/audio/*`, `/v1/images/generations`, `/v1/realtime`), so
anything that already talks to OpenAI — an SDK, a chat UI, a low-code agent builder — can
point at Modelship instead by changing its base URL.

All of these guides assume a running Modelship gateway reachable at
`http://<host>:8000` (see [Quick start](../index.md#quick-start) if you don't
have one yet). Modelship doesn't check the API key, so any non-empty string
works, unless an auth layer in front of it expects a real one; most
OpenAI-compatible clients require *some* value in that field.

- [OpenAI SDK](openai-sdk.md) — Python and JS/TS, the direct integration path
- [Realtime clients](realtime-clients.md) — voice over `/v1/realtime`: the
  OpenAI SDK and Agents SDK, Pipecat, LiveKit Agents
- [Open WebUI](open-webui.md) — a self-hosted chat UI, with live voice calls
- [OpenClaw](openclaw.md) — a personal AI assistant, with memory search, voice
  notes and live voice calls
- [Dify](dify.md) — a low-code agent/app builder
- [n8n](n8n.md) — workflow automation
- [LiteLLM](litellm.md) — an API-key, budget and rate-limit layer in front of
  Modelship
- [Responses-speaking agents](responses-agents.md) — agent frameworks and
  custom loops built on `/v1/responses` specifically
