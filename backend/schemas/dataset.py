from typing import Any, Literal

from pydantic import BaseModel, Field


DatasetSplit = Literal["train", "dev", "test"]


class DatasetSplitStatus(BaseModel):
    name: DatasetSplit
    available: bool
    record_count: int | None = None
    file_count: int = 0
    bytes: int = 0


class DatasetStatusResponse(BaseModel):
    dataset_id: str
    gated: bool
    local_available: bool
    revision: str | None = None
    splits: list[DatasetSplitStatus]
    total_bytes: int = 0
    message: str | None = None


class DatasetExample(BaseModel):
    id: str
    split: DatasetSplit
    text: str
    annotations: Any
    source: str | None = None


class DatasetExamplesResponse(BaseModel):
    split: DatasetSplit
    offset: int
    limit: int
    examples: list[DatasetExample]


class EvaluateNERRequest(BaseModel):
    split: DatasetSplit = "test"
    batch_size: int = Field(default=4, ge=1, le=32)
    force: bool = False


class EvaluationStatusResponse(BaseModel):
    split: DatasetSplit
    status: str
    cache_key: str | None = None
    dataset_revision: str | None = None
    model: str | None = None
    processed_records: int | None = None
    total_records: int | None = None
    inferred_records: int | None = None
    batch_size: int | None = None
    updated_at: str | None = None
    message: str | None = None
    error: str | None = None
    report_path: str | None = None
    report: dict[str, Any] | None = None


class EvaluationJobResponse(BaseModel):
    split: DatasetSplit
    status: str
    message: str
