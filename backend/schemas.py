
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(
        min_length=1,
        description="The student's question"
    )

    course: str = Field(
        min_length=1,
        description="The selected university course"
    )

    lecture: str | None = None

    history: list[dict] = Field(
        default_factory=list
    )

    n_results: int = Field(
        default=3,
        ge=1,
        le=10
    )


class ChatResponse(BaseModel):
    answer: str
