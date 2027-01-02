"""The `truncation` a Realtime session takes, from a client's `session.update` or a pipeline's `session_defaults`."""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Discriminator, Field, StrictFloat, StrictInt, Tag


class TokenLimits(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # the most tokens the conversation takes, the instructions and tools not counted
    post_instructions: Annotated[StrictInt, Field(ge=0)] | None = None


class RetentionRatio(BaseModel):
    """Once the conversation is over its limit, the oldest exchanges are dropped until this share of it is used."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["retention_ratio"]
    retention_ratio: Annotated[StrictFloat, Field(ge=0.0, le=1.0)]
    token_limits: TokenLimits | None = None


# what `auto` does
AUTO_RETENTION = RetentionRatio(type="retention_ratio", retention_ratio=0.8)


def _shape(value: Any) -> str:
    return "object" if isinstance(value, dict | BaseModel) else "mode"


# auto is `AUTO_RETENTION`; disabled drops nothing
Truncation = Annotated[
    Annotated[Literal["auto", "disabled"], Tag("mode")] | Annotated[RetentionRatio, Tag("object")],
    Discriminator(_shape),
]
DEFAULT_TRUNCATION: Truncation = "auto"
