from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class RerankRequest(BaseModel):
    query: str
    documents: list[str] = Field(min_length=1)
    top_k: int | None = None
    max_length: int | None = Field(default=None, ge=128, le=8192)
    normalize: bool = False
    return_documents: bool = True

    @field_validator("query")
    @classmethod
    def query_non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("query must not be empty")
        return stripped

    @field_validator("documents")
    @classmethod
    def documents_non_empty(cls, value: list[str]) -> list[str]:
        stripped = [document.strip() for document in value]
        if any(not document for document in stripped):
            raise ValueError("documents must not contain empty values")
        return stripped

    @model_validator(mode="after")
    def validate_top_k(self) -> "RerankRequest":
        if self.top_k is not None and not 1 <= self.top_k <= len(self.documents):
            raise ValueError("top_k must be between 1 and the number of documents")
        return self


class RerankResult(BaseModel):
    index: int
    score: float
    text: str | None = None


class RerankResponse(BaseModel):
    model: str
    query: str
    top_k: int
    count: int
    results: list[RerankResult]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model: str
    device: str | None = None
    loaded: bool


class MetadataResponse(BaseModel):
    model: str
    device: str | None
    max_length: int
    max_documents: int
    default_top_k: int
    use_fp16: bool
    version: str
