# Realtime clients

Clients of OpenAI's Realtime API work against a Modelship
[realtime pipeline](../model-configuration.md#pipelines-experimental)
(experimental) over WebSocket. Change where the client connects, and use the
pipeline's name as the model.

## A server to try them on

[`config/examples/realtime.yaml`](https://github.com/modelship-ai/modelship/blob/main/config/examples/realtime.yaml)
is a voice assistant called `assistant` that runs on CPU. It reserves eight CPU
cores, so lower each model's `num_cpus`, and the LLM's `threads`, on a smaller
machine.

```bash
curl -LO https://raw.githubusercontent.com/modelship-ai/modelship/main/config/examples/realtime.yaml
docker run --rm --shm-size=8g -p 8000:8000 -v modelship:/data \
  -v ./realtime.yaml:/realtime.yaml \
  ghcr.io/modelship-ai/modelship:latest-cpu start --config /realtime.yaml
```

## Tested clients

Each client below took a spoken question, called a client function and spoke
the answer (Modelship 0.13.0, 2026-12-12).

| Client | Version | Where it connects |
|---|---|---|
| [OpenAI SDK, Python](#openai-sdk-python) | 3.68.0 | `websocket_base_url="ws://<host>:8000/modelship/v1"` |
| [OpenAI SDK, Node](#openai-sdk-node) | 7.74.0 | `baseURL: "ws://<host>:8000/modelship/v1"` |
| [OpenAI Agents SDK, Python](#openai-agents-sdk-python) | 0.27.0 | `url: "ws://<host>:8000/modelship/v1/realtime?model=assistant"` |
| [OpenAI Agents SDK, JS](#openai-agents-sdk-js) | 0.23.2 | `url: "ws://<host>:8000/modelship/v1/realtime?model=assistant"` |
| [Pipecat](#pipecat) | 1.18.0 | `base_url="ws://<host>:8000/modelship/v1/realtime"` |
| [LiveKit Agents](#livekit-agents) | 1.9.2 | `base_url="http://<host>:8000/modelship/v1/realtime"` |

Modelship doesn't check the API key, but the clients require one, so any
non-empty string works, unless an auth layer in front of it expects a real one.

The snippets send a line of text and print what the assistant says, so they run
without a microphone. To talk to it, send the microphone's audio (the default is
24 kHz 16-bit mono PCM): server turn detection ends each turn and the answer
starts by itself.

## OpenAI SDK, Python

`pip install "openai[realtime]"`

```python
import asyncio

from openai import AsyncOpenAI

client = AsyncOpenAI(api_key="not-needed", websocket_base_url="ws://localhost:8000/modelship/v1")


async def main():
    async with client.realtime.connect(model="assistant") as connection:
        await connection.conversation.item.create(
            item={"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Say hello."}]}
        )
        await connection.response.create()
        async for event in connection:
            if event.type == "response.output_audio_transcript.done":
                print(event.transcript)
            elif event.type == "response.done":
                break


asyncio.run(main())
```

## OpenAI SDK, Node

`npm install openai ws`

Give the base URL as `ws://` or `wss://`: the SDK turns an `http://` one into
`wss://`.

```js
import OpenAI from "openai";
import { OpenAIRealtimeWS } from "openai/realtime/ws";

const client = new OpenAI({ apiKey: "not-needed", baseURL: "ws://localhost:8000/modelship/v1" });
const realtime = new OpenAIRealtimeWS({ model: "assistant" }, client);

realtime.socket.on("open", () => {
  realtime.send({
    type: "conversation.item.create",
    item: { type: "message", role: "user", content: [{ type: "input_text", text: "Say hello." }] },
  });
  realtime.send({ type: "response.create" });
});
realtime.on("response.output_audio_transcript.done", (event) => console.log(event.transcript));
realtime.on("response.done", () => realtime.close());
```

## OpenAI Agents SDK, Python

`pip install openai-agents`

```python
import asyncio

from agents import set_tracing_disabled
from agents.realtime import RealtimeAgent, RealtimeRunner

set_tracing_disabled(True)  # traces would go to OpenAI


async def main():
    agent = RealtimeAgent(name="assistant", instructions="Answer in one short sentence.")
    config = {"url": "ws://localhost:8000/modelship/v1/realtime?model=assistant", "api_key": "not-needed"}
    async with await RealtimeRunner(agent).run(model_config=config) as session:
        await session.send_message("Say hello.")
        async for event in session:
            if event.type == "raw_model_event" and event.data.type == "raw_server_event":
                if event.data.data["type"] == "response.output_audio_transcript.done":
                    print(event.data.data["transcript"])
                    break


asyncio.run(main())
```

## OpenAI Agents SDK, JS

`npm install @openai/agents zod`

```js
import { setTracingDisabled } from "@openai/agents";
import { RealtimeAgent, RealtimeSession } from "@openai/agents/realtime";

setTracingDisabled(true); // traces would go to OpenAI

const agent = new RealtimeAgent({ name: "assistant", instructions: "Answer in one short sentence." });
const session = new RealtimeSession(agent, { transport: "websocket" });

session.on("transport_event", (event) => {
  if (event.type === "response.output_audio_transcript.done") {
    console.log(event.transcript);
    session.close();
  }
});
await session.connect({
  apiKey: "not-needed",
  url: "ws://localhost:8000/modelship/v1/realtime?model=assistant",
});
session.sendMessage("Say hello.");
```

## Pipecat

`pip install "pipecat-ai[openai]"`

In [Pipecat's OpenAI Realtime example](https://github.com/pipecat-ai/pipecat/blob/main/examples/realtime/realtime-openai.py),
point the service at Modelship. The rest of the pipeline stays as it is.

```python
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService

llm = OpenAIRealtimeLLMService(
    api_key="not-needed",
    base_url="ws://localhost:8000/modelship/v1/realtime",  # Pipecat adds ?model=
    settings=OpenAIRealtimeLLMService.Settings(model="assistant"),
)
```

## LiveKit Agents

`pip install livekit-agents livekit-plugins-openai`

Give `base_url` with `/realtime` on the end: after a gateway's path the plugin
doesn't add it, and the connection is refused with a 403.

```python
from livekit.agents import AgentSession
from livekit.plugins import openai

session = AgentSession(
    llm=openai.realtime.RealtimeModel(
        base_url="http://localhost:8000/modelship/v1/realtime",
        api_key="not-needed",
        model="assistant",
    )
)
```
