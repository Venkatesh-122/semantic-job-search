"""Every tunable in one place.

Values come from (highest priority first): constructor arguments, JOBSEARCH_* environment
variables, the .env file, then the defaults below. Nested values use a double underscore,
e.g. JOBSEARCH_RERANK__SKILLS=0.3.
"""

from functools import lru_cache

from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class RerankWeights(BaseModel):
    """Weights of the personalized re-ranker. They need not sum to 1; scores are relative."""

    relevance: float = Field(0.50, ge=0)
    skills: float = Field(0.25, ge=0)
    location: float = Field(0.10, ge=0)
    recency: float = Field(0.10, ge=0)
    experience: float = Field(0.05, ge=0)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="JOBSEARCH_",
        env_file=".env",
        env_nested_delimiter="__",
        extra="ignore",
    )

    # --- Database -------------------------------------------------------------------------
    # 127.0.0.1, not localhost: on Windows "localhost" tries IPv6 ::1 first, which adds
    # latency and doubles the time to fail when the database is down.
    database_url: str = "postgresql+psycopg://jobsearch:jobsearch@127.0.0.1:5433/jobsearch"
    test_database_url: str = (
        "postgresql+psycopg://jobsearch:jobsearch@127.0.0.1:5433/jobsearch_test"
    )

    # --- Embeddings -----------------------------------------------------------------------
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    embedding_batch_size: int = Field(64, ge=1)
    # bge v1.5 recommends this prefix for short retrieval queries (not for passages).
    query_instruction: str = "Represent this sentence for searching relevant passages: "

    # --- Chunking (measured in model tokens) ----------------------------------------------
    chunk_tokens: int = Field(256, ge=32, le=512)  # bge-small's hard limit is 512
    chunk_overlap: int = Field(32, ge=0)

    # --- Sync -----------------------------------------------------------------------------
    # Refuse a snapshot that would expire more than this share of a source's active jobs:
    # a truncated or broken feed must not empty the index.
    sync_max_expire_fraction: float = Field(0.5, gt=0, le=1)

    # --- Retrieval ------------------------------------------------------------------------
    hnsw_ef_search: int = Field(100, ge=1, le=1000)  # pgvector caps ef_search at 1000
    candidate_k: int = Field(100, ge=10)  # candidates each retriever hands to fusion
    rrf_k: int = Field(60, ge=1)

    # --- Personalization ------------------------------------------------------------------
    rerank_top_n: int = Field(50, ge=1)
    rerank: RerankWeights = Field(default_factory=RerankWeights)
    recency_half_life_days: float = Field(14.0, gt=0)

    @field_validator("database_url", "test_database_url")
    @classmethod
    def _use_psycopg3(cls, url: str) -> str:
        """Hosted Postgres (Neon, Supabase, ...) hands out postgresql:// URLs, which SQLAlchemy
        would open with psycopg2. Accept them as they are, stray newline included."""
        scheme, sep, rest = url.strip().partition("://")
        return f"postgresql+psycopg{sep}{rest}" if scheme in ("postgres", "postgresql") else url.strip()

    @model_validator(mode="after")
    def _check_consistency(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_tokens:
            raise ValueError("chunk_overlap must be smaller than chunk_tokens")
        if self.rerank_top_n > self.candidate_k:
            raise ValueError("rerank_top_n cannot exceed candidate_k")
        return self


@lru_cache
def get_settings() -> Settings:
    """Process-wide settings, read once. Tests build Settings(...) directly instead."""
    return Settings()
