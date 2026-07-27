"""
src/config.py — Application-wide settings via pydantic-settings.

Rationale: pydantic-settings gives us type-coerced, validated config loaded
from environment variables and .env files, with zero boilerplate and free
documentation via field descriptions. Secrets never appear in source code.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All application settings, loaded from environment / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",  # Ignore unknown env vars rather than erroring
    )

    # ── LLM ────────────────────────────────────────────────────────────────
    openai_api_key: str = Field(
        ...,
        description="OpenAI (or compatible) API key. Required.",
    )
    openai_base_url: str = Field(
        default="https://api.openai.com/v1",
        description="Base URL; override for Azure, Ollama, vLLM, etc.",
    )
    openai_model: str = Field(
        default="gpt-4o-mini",
        description="LLM model identifier used for generation and judging.",
    )

    # ── Embeddings ──────────────────────────────────────────────────────────
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="HuggingFace model ID for sentence embeddings.",
    )
    embedding_dimension: int = Field(
        default=384,
        ge=1,
        description="Output dimensionality of the chosen embedding model.",
    )

    # ── Vector Store ────────────────────────────────────────────────────────
    lancedb_uri: str = Field(
        default="./lancedb_store",
        description="Filesystem path for LanceDB; disk-backed, zero idle cost.",
    )
    lancedb_table_name: str = Field(
        default="rag_documents",
        description="LanceDB table name for document chunks.",
    )

    # ── Chunking ────────────────────────────────────────────────────────────
    chunk_size: int = Field(
        default=512,
        ge=64,
        description="Max characters per text chunk.",
    )
    chunk_overlap: int = Field(
        default=64,
        ge=0,
        description="Character overlap between adjacent chunks for context continuity.",
    )

    # ── Retrieval ────────────────────────────────────────────────────────────
    top_k: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Default number of nearest-neighbour chunks to retrieve.",
    )
    similarity_threshold: float = Field(
        default=0.30,
        ge=0.0,
        le=1.0,
        description="Min cosine similarity score; below this triggers fallback response.",
    )

    # ── API Server ───────────────────────────────────────────────────────────
    api_host: str = Field(default="0.0.0.0", description="Bind host for uvicorn.")
    api_port: int = Field(default=8000, ge=1, le=65535, description="Bind port.")
    log_level: str = Field(default="INFO", description="Logging level.")

    # ── Cost Tracking ────────────────────────────────────────────────────────
    openai_prompt_cost_per_1k: float = Field(
        default=0.00015,
        ge=0.0,
        description="USD per 1K prompt tokens (default: gpt-4o-mini input price).",
    )
    openai_completion_cost_per_1k: float = Field(
        default=0.00060,
        ge=0.0,
        description="USD per 1K completion tokens (default: gpt-4o-mini output price).",
    )

    @field_validator("chunk_overlap")
    @classmethod
    def overlap_lt_size(cls, v: int, info) -> int:
        """Ensure overlap is strictly less than chunk_size to avoid infinite loops."""
        chunk_size = info.data.get("chunk_size", 512)
        if v >= chunk_size:
            raise ValueError(
                f"chunk_overlap ({v}) must be < chunk_size ({chunk_size})."
            )
        return v

    @field_validator("log_level")
    @classmethod
    def valid_log_level(cls, v: str) -> str:
        """Validate the log level is a recognised loguru/stdlib level."""
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in allowed:
            raise ValueError(f"log_level must be one of {allowed}, got '{v}'.")
        return upper

    def estimated_cost_usd(
        self,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> float:
        """Calculate estimated USD cost for a single LLM call.

        Args:
            prompt_tokens: Number of tokens in the prompt.
            completion_tokens: Number of tokens in the completion.

        Returns:
            Estimated cost in USD.
        """
        prompt_cost = (prompt_tokens / 1000) * self.openai_prompt_cost_per_1k
        completion_cost = (completion_tokens / 1000) * self.openai_completion_cost_per_1k
        return round(prompt_cost + completion_cost, 8)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached singleton Settings instance.

    Rationale: Reading from disk/env on every request is wasteful;
    lru_cache gives us a free singleton without a global variable.
    """
    return Settings()
