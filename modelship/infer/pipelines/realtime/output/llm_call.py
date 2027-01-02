"""`LlmCall`: the LLM call a response answers with."""

import asyncio
import contextlib
from dataclasses import dataclass
from typing import Any

from modelship.infer.pipelines.realtime.calls import Answer, PipelineCalls
from modelship.infer.pipelines.realtime.conversation import as_input
from modelship.infer.pipelines.realtime.output.truncation import InputTruncation
from modelship.logging import get_logger
from modelship.openai.protocol import ErrorResponse
from modelship.openai.protocol.realtime import Item, RealtimeError
from modelship.openai.protocol.responses.schemas import ResponsesRequest
from modelship.openai.protocol.responses.streaming import ending

logger = get_logger("realtime")


@dataclass
class LlmCall:
    """Sends *model* the request *fields* with what *truncation* leaves of *items* as its input, once *pending*, the
    transcription of the turns committed before the response, is done, so the turns' transcripts are in it. A prompt
    the LLM refuses as too long is sent again, shorter, while *truncation* finds something to drop."""

    calls: PipelineCalls
    model: str
    session_id: str
    items: list[Item]
    fields: dict[str, Any]
    pending: asyncio.Task | None
    truncation: InputTruncation
    # whether the answer joins the session's conversation
    joins_conversation: bool

    async def start_once_transcribed(self) -> Answer | RealtimeError:
        if self.pending is not None:
            await asyncio.wait([self.pending])
        items = self.truncation.drop_exchanges_over_limit(self.items, self.fields)
        while True:
            request = ResponsesRequest(model=self.model, input=as_input(items), **self.fields)
            answer = self.calls.respond(self.model, request, self.session_id)
            if answer is None:
                return RealtimeError(message=f"Pipeline model {self.model!r} isn't ready.", type="server_error")
            first = await anext(answer, None)
            too_long = isinstance(first, ErrorResponse) and first._prompt_too_long
            shorter = self.truncation.drop_exchanges_after_refusal(items) if too_long else None
            if shorter is None:
                return self._relay_and_record_total(first, answer)
            logger.debug("Realtime session %s: the prompt was too long, sending it again shorter", self.session_id)
            # the refusal is the answer's last item: reading on ends the call
            await anext(answer, None)
            items = shorter

    async def _relay_and_record_total(self, first: Any, rest: Answer) -> Answer:
        """The answer's events: *first*, then *rest*'s."""
        async with contextlib.aclosing(rest):
            event = first
            while event is not None:
                if self.joins_conversation and ending(event) is not None and (usage := event["response"].get("usage")):
                    self.truncation.record_total(usage)
                yield event
                event = await anext(rest, None)
