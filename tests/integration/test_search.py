"""Keyword, vector and hybrid retrieval with filters and personalization, on real SQL."""

from datetime import UTC, datetime, timedelta

import pytest

from jobsearch.config import Settings
from jobsearch.db import make_session_factory
from jobsearch.embedding.fake import HashingEmbedder
from jobsearch.ingest.sync import sync_jobs
from jobsearch.search.filters import SearchFilters
from jobsearch.search.rerank import UserProfile
from jobsearch.search.service import SearchRequest, SearchService

pytestmark = pytest.mark.integration

NOW = datetime(2026, 12, 1, tzinfo=UTC)

JOBS = [
    {"external_id": "de-pune", "title": "Data Engineer", "company": "Acme", "location": "Pune", "work_mode": "hybrid",
         "description": "Build Airflow and Spark pipelines for analytics.", "skills": ("airflow", "python", "spark", "sql"),
         "experience_min": 2, "experience_max": 5, "salary_min": 1_500_000, "salary_max": 2_500_000, "currency": "INR", "days_ago": 2},
    {"external_id": "de-blr", "title": "Senior Data Engineer", "company": "Bluefin", "location": "Bengaluru, India",
         "work_mode": "onsite", "description": "Own Kafka streaming pipelines and the warehouse.",
         "skills": ("kafka", "python", "sql"), "experience_min": 5, "experience_max": 9,
         "salary_min": 3_000_000, "salary_max": 4_500_000, "currency": "INR", "days_ago": 30},
    {"external_id": "fe-hyd", "title": "Frontend Engineer", "company": "Cobalt", "location": "Hyderabad", "work_mode": "remote",
         "description": "Build React interfaces with TypeScript.", "skills": ("react", "typescript"),
         "experience_min": 1, "experience_max": 3, "salary_min": None, "salary_max": None, "currency": None, "days_ago": 1},
    {"external_id": "ml-blr", "title": "Machine Learning Engineer", "company": "Driftwood", "location": "Bangalore",
         "work_mode": "hybrid", "description": "Train PyTorch models and ship them with Docker.",
         "skills": ("docker", "python", "pytorch"), "experience_min": 3, "experience_max": 6,
         "salary_min": 2_500_000, "salary_max": 4_000_000, "currency": "INR", "days_ago": 10},
    {"external_id": "ops-ggn", "title": "DevOps Engineer", "company": "Ember", "location": "Gurugram", "work_mode": "onsite",
         "description": "Run Kubernetes clusters with Terraform.", "skills": ("kubernetes", "terraform"),
         "experience_min": 4, "experience_max": 8, "salary_min": 120_000, "salary_max": 160_000, "currency": "USD", "days_ago": 5},
    {"external_id": "de-old", "title": "Data Engineer", "company": "Fernway", "location": "Pune", "work_mode": "onsite",
         "description": "Airflow pipelines for freight data.", "skills": ("airflow",), "experience_min": 1, "experience_max": 4,
         "salary_min": None, "salary_max": None, "currency": None, "days_ago": 40},
]


@pytest.fixture
def service(db, migrated_engine, make_clean_job):
    embedder = HashingEmbedder()
    jobs = []
    for spec in JOBS:
        spec = dict(spec)
        jobs.append(make_clean_job(posted_at=NOW - timedelta(days=spec.pop("days_ago")), **spec))
    sync_jobs(db, jobs, embedder, chunk_tokens=256, chunk_overlap=32)
    sync_jobs(db, jobs[:-1], embedder, chunk_tokens=256, chunk_overlap=32)  # "de-old" expires
    return SearchService(make_session_factory(migrated_engine), embedder, Settings(_env_file=None))


def ids(service, **request) -> list[str]:
    outcome = service.search(SearchRequest(**request), now=NOW)
    return [r.job["external_id"] for r in outcome.results]


def test_keyword_search_ranks_title_and_text_matches_and_matches_any_term(service):
    assert ids(service, query="airflow pipelines", mode="keyword", personalize=False)[0] == "de-pune"
    either = ids(service, query="kubernetes airflow", mode="keyword", personalize=False)
    assert {"ops-ggn", "de-pune"} <= set(either)  # OR semantics: each matches one term


def test_keyword_search_finds_a_city_however_the_posting_spells_it(service):
    # de-blr says "Bengaluru, India", ml-blr says "Bangalore"; neither description names the city.
    for city in ("Bengaluru", "bangalore"):
        assert set(ids(service, query=city, mode="keyword", personalize=False)) == {"de-blr", "ml-blr"}


def test_vector_search_returns_each_job_once_with_its_best_passage(service):
    outcome = service.search(
        SearchRequest(query="Kafka streaming pipelines warehouse", mode="vector", personalize=False), now=NOW
    )
    found = [r.job["external_id"] for r in outcome.results]
    assert found[0] == "de-blr"
    assert len(found) == len(set(found))
    assert "Kafka" in outcome.results[0].passage


@pytest.mark.parametrize(
    "filters, expected",
    [
        (SearchFilters(location="Bengaluru"), {"de-blr", "ml-blr"}),
        (SearchFilters(work_mode="remote"), {"fe-hyd"}),
        (SearchFilters(experience_min=0, experience_max=2), {"de-pune", "fe-hyd"}),
        (SearchFilters(salary_min=2_000_000, currency="INR"), {"de-pune", "de-blr", "ml-blr"}),
        (SearchFilters(salary_min=100_000, currency="USD"), {"ops-ggn"}),
    ],
)
@pytest.mark.parametrize("mode", ["keyword", "vector", "hybrid"])
def test_filters_apply_in_every_mode(service, filters, expected, mode):
    found = set(ids(service, query="engineer", mode=mode, filters=filters, limit=50, personalize=False))
    assert found == expected


def test_expired_jobs_are_never_returned(service):
    for mode in ("keyword", "vector", "hybrid"):
        assert "de-old" not in ids(service, query="Fernway freight Airflow pipelines", mode=mode, limit=50)


def test_hybrid_fuses_both_retrievers_and_records_their_ranks(service):
    outcome = service.search(SearchRequest(query="airflow", mode="hybrid", personalize=False, limit=50), now=NOW)
    top = outcome.results[0]
    assert top.job["external_id"] == "de-pune"
    assert top.keyword_rank == 1 and top.vector_rank is not None
    assert any(r.keyword_rank is None for r in outcome.results)  # vector-only hits still appear
    assert "keyword #1 + vector #" in top.explanation


def test_profile_moves_a_better_fit_to_the_top_and_explains_why(service):
    plain = ids(service, query="data engineer", mode="hybrid", personalize=False)
    assert plain[0] == "de-pune"
    profile = UserProfile.build(["Kafka", "Python", "SQL"], ["Bengaluru"], 7)
    outcome = service.search(SearchRequest(query="data engineer", mode="hybrid", profile=profile), now=NOW)
    top = outcome.results[0]
    assert top.job["external_id"] == "de-blr"
    assert "skills 3/3 (kafka, python, sql)" in top.explanation
    assert "location match (Bengaluru, India)" in top.explanation
