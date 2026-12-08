"""Search orchestration: embed -> retrieve -> fuse -> (re-rank) -> explain."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from time import perf_counter
from typing import Literal

from sqlalchemy import text
from sqlalchemy.orm import Session, sessionmaker

from jobsearch.config import RerankWeights, Settings
from jobsearch.embedding.base import Embedder
from jobsearch.search.filters import SearchFilters
from jobsearch.search.hybrid import reciprocal_rank_fusion
from jobsearch.search.rerank import JobFacts, Signals, UserProfile, compute_signals, explain
from jobsearch.search.retrievers import Hit, keyword_search, vector_search

Mode = Literal["keyword", "vector", "hybrid"]


@dataclass(frozen=True)
class SearchRequest:
    query: str
    mode: Mode = "hybrid"
    filters: SearchFilters = field(default_factory=SearchFilters)
    limit: int = 10
    rrf_k: int | None = None  # None: settings.rrf_k
    profile: UserProfile = field(default_factory=UserProfile)
    weights: RerankWeights | None = None  # None: settings.rerank
    personalize: bool = True  # False: pure retrieval order (what the eval measures)


@dataclass
class SearchResult:
    job: dict
    score: float
    retrieval_score: float
    signals: Signals
    keyword_rank: int | None
    vector_rank: int | None
    vector_similarity: float | None
    passage: str | None
    explanation: str


@dataclass
class SearchOutcome:
    results: list[SearchResult]
    timings_ms: dict[str, float]


_JOB_COLUMNS = (
    "id, external_id, title, company, location, location_norm, work_mode, experience_min, "
    "experience_max, salary_min, salary_max, currency, posted_at, skills"
)


class SearchService:
    def __init__(self, session_factory: sessionmaker[Session], embedder: Embedder, settings: Settings):
        self._sessions = session_factory
        self._embedder = embedder
        self._settings = settings

    def search(self, request: SearchRequest, now: datetime | None = None) -> SearchOutcome:
        settings = self._settings
        now = now or datetime.now(timezone.utc)
        timings: dict[str, float] = {}
        started = perf_counter()
        candidates_k = settings.candidate_k

        query_vector = None
        if request.mode in ("vector", "hybrid"):
            t = perf_counter()
            query_vector = self._embedder.embed_query(request.query)  # before taking a connection
            timings["embed_ms"] = (perf_counter() - t) * 1000

        with self._sessions() as session:
            keyword_hits: list[Hit] = []
            vector_hits: list[Hit] = []
            if request.mode in ("keyword", "hybrid"):
                t = perf_counter()
                keyword_hits = keyword_search(session, request.query, request.filters, candidates_k)
                timings["keyword_ms"] = (perf_counter() - t) * 1000
            if query_vector is not None:
                t = perf_counter()
                vector_hits = vector_search(
                    session, query_vector, request.filters, candidates_k, settings.hnsw_ef_search
                )
                timings["vector_ms"] = (perf_counter() - t) * 1000

            keyword_rank = {h.job_id: i for i, h in enumerate(keyword_hits, start=1)}
            vector_rank = {h.job_id: i for i, h in enumerate(vector_hits, start=1)}
            vector_by_id = {h.job_id: h for h in vector_hits}
            if request.mode == "hybrid":
                fused = reciprocal_rank_fusion(
                    {"keyword": [h.job_id for h in keyword_hits], "vector": [h.job_id for h in vector_hits]},
                    k=request.rrf_k or settings.rrf_k,
                )
                ranked = [(f.job_id, f.score) for f in fused]
            else:
                ranked = [(h.job_id, h.score) for h in (keyword_hits or vector_hits)]

            pool = ranked[: settings.rerank_top_n if request.personalize else request.limit]
            t = perf_counter()
            jobs = self._fetch_jobs(session, [job_id for job_id, _ in pool])
            timings["fetch_ms"] = (perf_counter() - t) * 1000

        t = perf_counter()
        weights = request.weights or settings.rerank
        best = max((score for _, score in pool), default=0.0) or 1.0
        results = []
        for job_id, retrieval_score in pool:
            job = jobs[job_id]
            facts = JobFacts(
                skills=tuple(job["skills"]), location=job["location"], location_norm=job["location_norm"],
                work_mode=job["work_mode"], posted_at=job["posted_at"],
                experience_min=job["experience_min"], experience_max=job["experience_max"],
            )
            signals = compute_signals(
                retrieval_score / best, request.profile, facts, now, settings.recency_half_life_days
            )
            score = signals.score(weights) if request.personalize else retrieval_score
            hit = vector_by_id.get(job_id)
            note = self._retrieval_note(request.mode, keyword_rank.get(job_id), vector_rank.get(job_id), hit)
            results.append(
                SearchResult(
                    job=job, score=score, retrieval_score=retrieval_score, signals=signals,
                    keyword_rank=keyword_rank.get(job_id), vector_rank=vector_rank.get(job_id),
                    vector_similarity=hit.score if hit else None, passage=hit.passage if hit else None,
                    explanation=explain(signals, request.profile, facts, note, score),
                )
            )
        if request.personalize:
            results.sort(key=lambda r: (-r.score, r.job["id"]))
        timings["rerank_ms"] = (perf_counter() - t) * 1000
        timings["total_ms"] = (perf_counter() - started) * 1000
        return SearchOutcome(results=results[: request.limit], timings_ms=timings)

    @staticmethod
    def _fetch_jobs(session: Session, job_ids: list[int]) -> dict[int, dict]:
        if not job_ids:
            return {}
        rows = session.execute(
            text(f"SELECT {_JOB_COLUMNS} FROM jobs WHERE id = ANY(:ids)"), {"ids": job_ids}
        ).mappings()
        return {row["id"]: dict(row) for row in rows}

    @staticmethod
    def _retrieval_note(mode: str, kw_rank: int | None, vec_rank: int | None, hit: Hit | None) -> str:
        parts = []
        if mode in ("keyword", "hybrid"):
            parts.append(f"keyword #{kw_rank}" if kw_rank else "no keyword match")
        if mode in ("vector", "hybrid"):
            parts.append(f"vector #{vec_rank} (similarity {hit.score:.2f})" if hit else "not in vector top-k")
        return " + ".join(parts)
