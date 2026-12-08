"""Response models: every result carries its score breakdown and a readable explanation."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class ScoreBreakdown(BaseModel):
    retrieval: float = Field(description="Raw first-stage score: RRF score, ts_rank or cosine similarity")
    relevance: float = Field(description="Retrieval score relative to the best candidate (top = 1)")
    skills: float = Field(description="Share of the job's skills found in the profile")
    location: float = Field(description="1 preferred location, 0.5 remote, 0 otherwise")
    recency: float = Field(description="0.5 ** (age_days / half_life_days)")
    experience: float = Field(description="1 inside the job's range, minus 0.25 per year outside")
    keyword_rank: int | None = None
    vector_rank: int | None = None
    vector_similarity: float | None = None


class JobResult(BaseModel):
    job_id: int
    external_id: str
    title: str
    company: str
    location: str
    work_mode: str
    experience_min: int | None
    experience_max: int | None
    salary_min: int | None
    salary_max: int | None
    currency: str | None
    posted_at: datetime
    skills: list[str]
    score: float
    scores: ScoreBreakdown
    matched_skills: list[str]
    explanation: str
    matched_passage: str | None = Field(None, description="Best-matching chunk (vector retrieval)")


class SearchResponse(BaseModel):
    query: str
    mode: Literal["keyword", "vector", "hybrid"]
    personalized: bool
    count: int
    took_ms: float
    timings_ms: dict[str, float]
    results: list[JobResult]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    database: str
    pgvector: str | None
    model: str
    embedding_dim: int
    active_jobs: int | None
