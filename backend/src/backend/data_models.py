from typing import Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(
        description="recent conversation, last message is the new user question",
        min_length=1,
    )
    model_config = {
        "json_schema_extra": {
            "example": {
                "messages": [
                    {"role": "user", "content": "Arsenal v Chelsea, who wins?"}
                ]
            }
        }
    }


class ChatResponse(BaseModel):
    answer: str = Field(
        description="the agent's answer in English, max about 5 sentences"
    )
    tools_used: list[str] = Field(
        default_factory=list,
        description="names of the tools the answer is based on, filled in by the code, not the LLM",
    )
