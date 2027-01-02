"""OpenAI Realtime (GA) events, as modelship sends and reads them. Our own models, so the engine doesn't depend
on `openai`; field names and shapes follow openai-python's `types.realtime`. Experimental."""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, TypeAdapter

from modelship.openai.mcp.entry import McpEntry
from modelship.openai.protocol.chat import ReasoningEffort
from modelship.openai.protocol.error import ErrorResponse
from modelship.openai.protocol.realtime_truncation import DEFAULT_TRUNCATION, Truncation
from modelship.openai.utils.openai_errors import InvalidRequestError
from modelship.utils import random_uuid

SessionType = Literal["realtime", "transcription"]
Modality = Literal["text", "audio"]
# ["text"] or ["audio"]: not both, which OpenAI's spec refuses
Modalities = Annotated[list[Modality], Field(min_length=1, max_length=1)]
MaxOutputTokens = Annotated[int, Field(ge=1)] | Literal["inf"]
ResponseStatus = Literal["in_progress", "completed", "cancelled", "incomplete", "failed"]
ItemStatus = Literal["completed", "incomplete", "in_progress"]

SESSION_OBJECTS: dict[str, str] = {
    "realtime": "realtime.session",
    "transcription": "realtime.transcription_session",
}


def event_id() -> str:
    return f"event_{random_uuid()[:20]}"


def item_id() -> str:
    return f"item_{random_uuid()[:20]}"


def approval_request_id() -> str:
    return f"mcpr_{random_uuid()[:20]}"


# Conversation items. A message has the shape of a Responses input item, so the LLM call takes it as it is.


class InputText(BaseModel):
    type: Literal["input_text"]
    text: str


class InputAudio(BaseModel):
    """A committed turn of the client's audio; the session keeps only its transcript."""

    type: Literal["input_audio"]
    # None until the turn is transcribed
    transcript: str | None = None


class OutputText(BaseModel):
    type: Literal["output_text"]
    text: str


class OutputAudio(BaseModel):
    """The assistant's spoken answer; the session keeps only its transcript."""

    type: Literal["output_audio"]
    transcript: str = ""


class _Message(BaseModel):
    id: str = Field(default_factory=item_id)
    type: Literal["message"]
    object: Literal["realtime.item"] = "realtime.item"
    status: ItemStatus = "completed"


class UserMessage(_Message):
    role: Literal["user"]
    content: list[Annotated[InputText | InputAudio, Field(discriminator="type")]]


class SystemMessage(_Message):
    role: Literal["system"]
    content: list[InputText]


class AssistantMessage(_Message):
    role: Literal["assistant"]
    content: list[Annotated[OutputText | OutputAudio, Field(discriminator="type")]]


Message = Annotated[UserMessage | SystemMessage | AssistantMessage, Field(discriminator="role")]


def call_id() -> str:
    return f"call_{random_uuid()[:20]}"


class FunctionCall(BaseModel):
    """The model calling one of the session's functions; the client runs it."""

    id: str = Field(default_factory=item_id)
    type: Literal["function_call"]
    object: Literal["realtime.item"] = "realtime.item"
    status: ItemStatus = "completed"
    call_id: str = Field(default_factory=call_id)
    name: str
    arguments: str


class FunctionCallOutput(BaseModel):
    """What a function the model called returned, from the client."""

    id: str = Field(default_factory=item_id)
    type: Literal["function_call_output"]
    object: Literal["realtime.item"] = "realtime.item"
    status: ItemStatus = "completed"
    call_id: str
    output: str


class ListedTool(BaseModel):
    """One tool an MCP server offers, as an `mcp_list_tools` item lists it."""

    name: str
    description: str | None = None
    input_schema: dict[str, Any] = Field(default_factory=dict)
    annotations: dict[str, Any] | None = None


class McpListTools(BaseModel):
    """The tools of one MCP server the session listed. Only the session makes one; the client can't create it."""

    id: str = Field(default_factory=item_id)
    type: Literal["mcp_list_tools"]
    server_label: str
    tools: list[ListedTool] = Field(default_factory=list)


class McpCall(BaseModel):
    """The model calling a tool of an MCP server; the session runs it, after the response that holds it is done."""

    id: str = Field(default_factory=item_id)
    type: Literal["mcp_call"]
    # OpenAI leaves it null on the call item, even once the call was approved
    approval_request_id: str | None = None
    server_label: str
    # the server's own name for the tool
    name: str
    arguments: str = ""
    # a call that hasn't ended has neither
    output: str | None = None
    error: dict[str, Any] | None = None
    # where the call is, which the client never sees
    status: ItemStatus = Field(default="in_progress", exclude=True)
    # the client's reason for rejecting the call ("" for none); None unless it was rejected
    rejection: str | None = Field(default=None, exclude=True)
    # what the tool returned besides text (`mcp/attachments.py`), which the client never sees
    attachments: list[dict[str, Any]] = Field(default_factory=list, exclude=True)


class McpApprovalRequest(BaseModel):
    """The session asking the client whether the model's call of an MCP tool may run. Only the session makes one; the
    client answers with an `McpApprovalResponse`."""

    id: str = Field(default_factory=approval_request_id)
    type: Literal["mcp_approval_request"] = "mcp_approval_request"
    server_label: str
    name: str
    arguments: str


class McpApprovalResponse(BaseModel):
    """The client's answer to an `McpApprovalRequest`: *approve* lets the call run; otherwise the model is told it was
    rejected, with *reason* when given."""

    id: str = Field(default_factory=item_id)
    type: Literal["mcp_approval_response"]
    approval_request_id: str
    approve: StrictBool
    reason: str | None = None


Item = (
    UserMessage
    | SystemMessage
    | AssistantMessage
    | FunctionCall
    | FunctionCallOutput
    | McpListTools
    | McpCall
    | McpApprovalRequest
    | McpApprovalResponse
)
ConversationItem = Annotated[
    Message | FunctionCall | FunctionCallOutput | McpApprovalResponse, Field(discriminator="type")
]


class ItemReference(BaseModel):
    """An item of the conversation, by id."""

    type: Literal["item_reference"]
    id: str


InputItem = Annotated[Message | FunctionCall | FunctionCallOutput | ItemReference, Field(discriminator="type")]


# Tools


class FunctionTool(BaseModel):
    type: Literal["function"]
    name: str
    description: str | None = None
    parameters: dict[str, Any] | None = None


class ToolChoiceFunction(BaseModel):
    type: Literal["function"]
    name: str


class ToolChoiceMcp(BaseModel):
    """Forces the model to call one tool of an MCP server."""

    type: Literal["mcp"]
    server_label: str
    name: str


class McpTool(McpEntry):
    """An `mcp` entry of a session's `tools`: the entry every API takes, with the label of a Realtime server. Without
    a `server_url` it names a server whose listing the session already holds. The session keeps it with its
    credentials redacted."""

    server_label: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")


Tool = Annotated[FunctionTool | McpTool, Field(discriminator="type")]
ToolChoice = Literal["auto", "none", "required"] | ToolChoiceFunction | ToolChoiceMcp


# Session and response settings


class RealtimeReasoning(BaseModel):
    effort: ReasoningEffort | None = None


class AudioPcm(BaseModel):
    type: Literal["audio/pcm"]
    # OpenAI's spec allows 24000 only
    rate: int = Field(default=24000, ge=8000, le=48000)


class AudioG711(BaseModel):
    """G.711 at 8 kHz: mu-law (`audio/pcmu`) or A-law (`audio/pcma`)."""

    type: Literal["audio/pcmu", "audio/pcma"]


AudioFormat = Annotated[AudioPcm | AudioG711, Field(discriminator="type")]


def _pcm24k() -> AudioPcm:
    return AudioPcm(type="audio/pcm")


class AudioTranscription(BaseModel):
    """How the session transcribes the client's audio. `model` is the pipeline's; other fields are ignored."""

    model_config = ConfigDict(extra="allow")

    model: str | None = None
    language: str | None = None
    prompt: str | None = None


class VoiceTurnDetection(BaseModel):
    """What both kinds of server turn detection share: what a turn they find does to the answers."""

    model_config = ConfigDict(extra="allow")

    create_response: bool = True
    interrupt_response: bool = True


class ServerVad(VoiceTurnDetection):
    """Turns that end after a silence, with OpenAI's defaults."""

    type: Literal["server_vad"]
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    prefix_padding_ms: int = Field(default=300, ge=0, le=5000)
    silence_duration_ms: int = Field(default=500, ge=0, le=10000)
    idle_timeout_ms: int | None = None


Eagerness = Literal["low", "medium", "high", "auto"]


class SemanticVad(VoiceTurnDetection):
    """Turns that end when a classifier hears the speech finished, or after the longest wait *eagerness* allows."""

    type: Literal["semantic_vad"]
    eagerness: Eagerness = "auto"


TurnDetection = Annotated[ServerVad | SemanticVad, Field(discriminator="type")]
TURN_DETECTION: TypeAdapter[ServerVad | SemanticVad] = TypeAdapter(TurnDetection)


def server_vad() -> ServerVad:
    return ServerVad(type="server_vad")


class AudioInput(BaseModel):
    model_config = ConfigDict(extra="allow")

    format: AudioFormat = Field(default_factory=_pcm24k)
    transcription: AudioTranscription | None = None
    # null: the client commits each turn
    turn_detection: TurnDetection | None = None


class VoiceId(BaseModel):
    id: str


Voice = str | VoiceId
# OpenAI's range
Speed = Annotated[float, Field(ge=0.25, le=1.5)]


class AudioOutput(BaseModel):
    model_config = ConfigDict(extra="allow")

    format: AudioFormat = Field(default_factory=_pcm24k)
    # None: the tts model's default voice
    voice: Voice | None = None
    speed: Speed = 1.0


class SessionAudio(BaseModel):
    model_config = ConfigDict(extra="allow")

    input: AudioInput = Field(default_factory=AudioInput)
    # None in a transcription session
    output: AudioOutput | None = None


class ResponseAudioOutput(BaseModel):
    model_config = ConfigDict(extra="allow")

    format: AudioFormat | None = None
    voice: Voice | None = None


class ResponseAudio(BaseModel):
    model_config = ConfigDict(extra="allow")

    output: ResponseAudioOutput | None = None


class RealtimeSession(BaseModel):
    """The session fields a pipeline answers with so far; more arrive as the pipeline uses them."""

    type: SessionType
    object: str
    id: str
    model: str
    # when the session reaches its maximum duration, in seconds since the epoch
    expires_at: int | None = None
    instructions: str | None = None
    output_modalities: Modalities | None = None
    max_output_tokens: MaxOutputTokens | None = None
    reasoning: RealtimeReasoning | None = None
    tools: list[Tool] | None = None
    tool_choice: ToolChoice | None = None
    parallel_tool_calls: bool | None = None
    # None in a transcription session
    truncation: Truncation | None = None
    audio: SessionAudio = Field(default_factory=SessionAudio)


class SessionFields(BaseModel):
    """What a client's `session.update` may set. Fields the pipeline doesn't use yet are accepted and ignored."""

    model_config = ConfigDict(extra="allow")

    type: SessionType | None = None
    instructions: str | None = None
    output_modalities: Modalities | None = None
    max_output_tokens: MaxOutputTokens | None = None
    reasoning: RealtimeReasoning | None = None
    tools: list[Tool] | None = None
    tool_choice: ToolChoice | None = None
    parallel_tool_calls: bool | None = None
    # OpenAI refuses null here
    truncation: Truncation = DEFAULT_TRUNCATION
    audio: SessionAudio | None = None


class ResponseParams(BaseModel):
    """What a client's `response.create` may set for that response. Fields the pipeline doesn't use yet are
    accepted and ignored."""

    model_config = ConfigDict(extra="allow")

    conversation: Literal["auto", "none"] | None = None
    audio: ResponseAudio | None = None
    input: list[InputItem] | None = None
    instructions: str | None = None
    max_output_tokens: MaxOutputTokens | None = None
    metadata: dict[str, str] | None = None
    output_modalities: Modalities | None = None
    reasoning: RealtimeReasoning | None = None
    tools: list[FunctionTool] | None = None
    tool_choice: ToolChoice | None = None
    parallel_tool_calls: bool | None = None


# Client events


class _ClientEvent(BaseModel):
    event_id: str | None = None


class SessionUpdate(_ClientEvent):
    type: Literal["session.update"]
    session: SessionFields


class ItemCreate(_ClientEvent):
    type: Literal["conversation.item.create"]
    item: ConversationItem
    previous_item_id: str | None = None


class ItemRetrieve(_ClientEvent):
    type: Literal["conversation.item.retrieve"]
    item_id: str


class ItemDelete(_ClientEvent):
    type: Literal["conversation.item.delete"]
    item_id: str


class ItemTruncate(_ClientEvent):
    type: Literal["conversation.item.truncate"]
    item_id: str
    content_index: int = Field(ge=0)
    # how much of the part's audio the client played
    audio_end_ms: int = Field(ge=0)


class ResponseCreate(_ClientEvent):
    type: Literal["response.create"]
    response: ResponseParams = Field(default_factory=ResponseParams)


class ResponseCancel(_ClientEvent):
    type: Literal["response.cancel"]
    response_id: str | None = None


class AudioAppend(_ClientEvent):
    type: Literal["input_audio_buffer.append"]
    # base64, in the session's input format
    audio: str


class AudioCommit(_ClientEvent):
    type: Literal["input_audio_buffer.commit"]


class AudioClear(_ClientEvent):
    type: Literal["input_audio_buffer.clear"]


ClientEvent = (
    SessionUpdate
    | ItemCreate
    | ItemRetrieve
    | ItemDelete
    | ItemTruncate
    | ResponseCreate
    | ResponseCancel
    | AudioAppend
    | AudioCommit
    | AudioClear
)
CLIENT_EVENTS: TypeAdapter[ClientEvent] = TypeAdapter(Annotated[ClientEvent, Field(discriminator="type")])


# Server events


class StatusDetails(BaseModel):
    type: Literal["completed", "cancelled", "incomplete", "failed"]
    reason: Literal["turn_detected", "client_cancelled", "max_output_tokens", "content_filter"] | None = None
    error: dict[str, str | None] | None = None


class RealtimeResponse(BaseModel):
    id: str
    object: Literal["realtime.response"] = "realtime.response"
    status: ResponseStatus = "in_progress"
    status_details: StatusDetails | None = None
    output: list[AssistantMessage | FunctionCall | McpCall] = Field(default_factory=list)
    # None for a response kept out of the conversation
    conversation_id: str | None = None
    output_modalities: list[Modality]
    # the format and voice of a spoken response
    audio: ResponseAudio | None = None
    max_output_tokens: MaxOutputTokens
    metadata: dict[str, str] | None = None
    usage: dict[str, Any] | None = None


class RealtimeError(BaseModel):
    message: str
    type: str = "invalid_request_error"
    code: str | None = None
    param: str | None = None
    # the client event this error answers
    event_id: str | None = None

    @classmethod
    def of(cls, response: ErrorResponse) -> "RealtimeError":
        """The error a model's *response* carries."""
        error = response.error
        return cls(message=error.message, type=error.type, code=error.code, param=error.param)

    @classmethod
    def refusal(cls, error: InvalidRequestError) -> "RealtimeError":
        """The error for what is wrong with a client's event."""
        return cls(message=error.message, code=error.code, param=error.param)

    @classmethod
    def server(cls, message: str) -> "RealtimeError":
        """A ``server_error`` saying *message*."""
        return cls(message=message, type="server_error", code="server_error")


def server_event(kind: str, **fields: Any) -> dict:
    """A server event; model fields are sent in their JSON shape."""
    dumped = {
        name: value.model_dump(mode="json") if isinstance(value, BaseModel) else value for name, value in fields.items()
    }
    return {"type": kind, "event_id": event_id(), **dumped}


def session_event(kind: Literal["session.created", "session.updated"], session: RealtimeSession) -> dict:
    return server_event(kind, session=session.model_dump(mode="json"))


def response_event(kind: Literal["response.created", "response.done"], response: RealtimeResponse) -> dict:
    return server_event(kind, response=response)


def error_event(error: RealtimeError) -> dict:
    return server_event("error", error=error)
