from typing import Any

from pydantic import BaseModel, Field, field_validator


class JudgmentInput(BaseModel):
    text: str = Field(min_length=1, max_length=1_000_000)
    title: str | None = Field(default=None, max_length=300)

    @field_validator("text")
    @classmethod
    def non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must contain non-whitespace characters")
        return value


class AnalysisResponse(BaseModel):
    title: str | None = None
    source: str
    original_text: str
    annotations: list[dict[str, Any]]
    summary: Any | None = None
    entities: list[dict[str, Any]] = Field(default_factory=list)
    model: str
    limitations: list[str] = Field(default_factory=list)
