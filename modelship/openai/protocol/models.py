"""``/v1/models``: the cards the gateway lists for its models and pipelines."""

import time

from pydantic import BaseModel, Field


class OpenAiModelCard(BaseModel):
    id: str
    object: str = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "modelship"


class OpenaiModelList(BaseModel):
    object: str = "list"
    data: list[OpenAiModelCard] = []
