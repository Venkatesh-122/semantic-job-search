"""HTTP API.  Run:  uvicorn jobsearch.api.main:app --port 8000

Endpoints are plain `def`, not `async def`: query embedding is CPU-bound and SQLAlchemy is
synchronous here, so FastAPI runs them in its thread pool instead of blocking the event loop.
"""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from jobsearch import __version__
from jobsearch.api.schemas import HealthResponse, JobResult, ScoreBreakdown, SearchResponse
from jobsearch.config import Settings, get_settings
from jobsearch.db import make_engine, make_session_factory
from jobsearch.embedding.base import Embedder
from jobsearch.search.filters import SearchFilters
from jobsearch.search.rerank import UserProfile
from jobsearch.search.service import SearchRequest, SearchResult, SearchService

STATIC_DIR = Path(__file__).parent / "static"
# no-cache = keep a copy but revalidate it (ETag), so a deploy never pairs new HTML with old JS.
# The CSP allows only our own files, so markup smuggled in through a job feed can't run scripts.
PAGE_HEADERS = {"Cache-Control": "no-cache", "Content-Security-Policy": "default-src 'self'"}


class PageFiles(StaticFiles):
    """The search page's CSS and JS, sent with PAGE_HEADERS."""

    def file_response(self, *args, **kwargs) -> Response:
        response = super().file_response(*args, **kwargs)
        response.headers.update(PAGE_HEADERS)
        return response


# A re-ranker weight: infinity would make every score infinite, which JSON can't carry.
Weight = Annotated[float | None, Query(ge=0, allow_inf_nan=False)]


def _split(values: list[str] | None) -> list[str]:
    """Accept both ?skills=python&skills=sql and ?skills=python,sql."""
    return [part.strip() for value in values or [] for part in value.split(",") if part.strip()]


def _to_result(result: SearchResult) -> JobResult:
    job, signals = result.job, result.signals
    return JobResult(
        job_id=job["id"], external_id=job["external_id"], title=job["title"], company=job["company"],
        location=job["location"], work_mode=job["work_mode"],
        experience_min=job["experience_min"], experience_max=job["experience_max"],
        salary_min=job["salary_min"], salary_max=job["salary_max"], currency=job["currency"],
        posted_at=job["posted_at"], skills=list(job["skills"]),
        score=round(result.score, 6),
        scores=ScoreBreakdown(
            retrieval=round(result.retrieval_score, 6), relevance=round(signals.relevance, 4),
            skills=round(signals.skills, 4), location=signals.location,
            recency=round(signals.recency, 4), experience=round(signals.experience, 4),
            keyword_rank=result.keyword_rank, vector_rank=result.vector_rank,
            vector_similarity=None if result.vector_similarity is None else round(result.vector_similarity, 4),
        ),
        matched_skills=list(signals.matched_skills),
        explanation=result.explanation,
        matched_passage=result.passage,
    )


def create_app(
    *, settings: Settings | None = None, embedder: Embedder | None = None, engine: Engine | None = None
) -> FastAPI:
    """Tests inject a fake embedder and the test database; production builds both here."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        own_engine = engine is None
        app.state.engine = engine or make_engine(settings.database_url)
        if embedder is None:
            from jobsearch.embedding.bge import BgeEmbedder

            app.state.embedder = BgeEmbedder.from_settings(settings)  # loaded once, not per request
        else:
            app.state.embedder = embedder
        app.state.service = SearchService(
            make_session_factory(app.state.engine), app.state.embedder, settings
        )
        yield
        if own_engine:
            app.state.engine.dispose()

    app = FastAPI(title="Semantic Job Search", version=__version__, lifespan=lifespan)
    app.mount("/static", PageFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def search_page() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", headers=PAGE_HEADERS)

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request, response: Response) -> HealthResponse:
        state = request.app.state
        try:
            with state.engine.connect() as conn:
                pgvector = conn.execute(
                    text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
                ).scalar()
                active = conn.execute(text("SELECT count(*) FROM jobs WHERE status = 'active'")).scalar_one()
            database, status = "ok", "ok"
        except SQLAlchemyError as exc:
            pgvector, active = None, None
            database, status = f"error: {type(exc).__name__}", "degraded"
            response.status_code = 503
        return HealthResponse(
            status=status, database=database, pgvector=pgvector,
            model=state.embedder.model_name, embedding_dim=state.embedder.dim, active_jobs=active,
        )

    @app.get("/search", response_model=SearchResponse)
    def search(
        request: Request,
        q: Annotated[str, Query(min_length=1, max_length=500, description="What the user is looking for")],
        mode: Literal["keyword", "vector", "hybrid"] = "hybrid",
        limit: Annotated[int, Query(ge=1, le=50)] = 10,
        location: Annotated[str | None, Query(description="Hard filter, any spelling")] = None,
        work_mode: Literal["remote", "hybrid", "onsite"] | None = None,
        experience_min: Annotated[int | None, Query(ge=0, le=60)] = None,
        experience_max: Annotated[int | None, Query(ge=0, le=60)] = None,
        salary_min: Annotated[int | None, Query(ge=0)] = None,
        currency: Annotated[str, Query(pattern="^[A-Za-z]{3}$")] = "INR",
        rrf_k: Annotated[int | None, Query(ge=1, le=1000)] = None,
        skills: Annotated[list[str] | None, Query(description="Profile skills (repeat or comma-separate)")] = None,
        preferred_locations: Annotated[list[str] | None, Query()] = None,
        years_experience: Annotated[float | None, Query(ge=0, le=60)] = None,
        personalize: bool = True,
        w_relevance: Weight = None,
        w_skills: Weight = None,
        w_location: Weight = None,
        w_recency: Weight = None,
        w_experience: Weight = None,
    ) -> SearchResponse:
        q = q.replace("\x00", " ").strip()  # Postgres text can't hold NUL
        if not q:
            raise HTTPException(status_code=422, detail="q must not be blank")
        try:
            filters = SearchFilters(
                location=location, work_mode=work_mode, experience_min=experience_min,
                experience_max=experience_max, salary_min=salary_min, currency=currency,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        overrides = {
            name: value
            for name, value in {
                "relevance": w_relevance, "skills": w_skills, "location": w_location,
                "recency": w_recency, "experience": w_experience,
            }.items()
            if value is not None
        }
        weights = settings.rerank.model_copy(update=overrides) if overrides else None
        outcome = request.app.state.service.search(
            SearchRequest(
                query=q, mode=mode, filters=filters, limit=limit, rrf_k=rrf_k,
                profile=UserProfile.build(_split(skills), _split(preferred_locations), years_experience),
                weights=weights, personalize=personalize,
            )
        )
        return SearchResponse(
            query=q, mode=mode, personalized=personalize, count=len(outcome.results),
            took_ms=round(outcome.timings_ms["total_ms"], 2),
            timings_ms={k: round(v, 2) for k, v in outcome.timings_ms.items()},
            results=[_to_result(r) for r in outcome.results],
        )

    return app


app = create_app()
