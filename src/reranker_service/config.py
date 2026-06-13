from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DeviceSetting = Literal["auto", "cuda:0", "cpu"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RERANKER_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    model_name: str = "BAAI/bge-reranker-v2-m3"
    device: DeviceSetting = "auto"
    use_fp16: bool = True
    default_top_k: int = Field(default=10, ge=1)
    max_length: int = Field(default=1024, ge=128, le=8192)
    max_documents: int = Field(default=200, ge=1)
    host: str = "0.0.0.0"
    port: int = Field(default=1236, ge=1, le=65535)
    log_level: str = "INFO"

    @field_validator("model_name", "host", "log_level")
    @classmethod
    def require_non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("must not be empty")
        return stripped

    def resolve_device(self) -> str:
        if self.device != "auto":
            return self.device

        try:
            import torch
        except ImportError:
            return "cpu"

        return "cuda:0" if torch.cuda.is_available() else "cpu"

    def effective_use_fp16(self, resolved_device: str | None = None) -> bool:
        device = resolved_device or self.resolve_device()
        return self.use_fp16 if device != "cpu" else False


@lru_cache
def get_settings() -> Settings:
    return Settings()
