"""The HTTP layer: parameters, validation, response shape, health."""

from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from jobsearch.api.main import create_app
from jobsearch.config import Settings
from jobsearch.db import make_engine
from jobsearch.embedding.fake import HashingEmbedder
from jobsearch.ingest.sync import sync_jobs

pytestmark = pytest.mark.integration


@pytest.fixture
def embedder():
    return HashingEmbedder()


@pytest.fixture
def client(db, migrated_engine, make_clean_job, embedder):
    now = datetime.now(UTC)
    jobs = [
        make_clean_job(external_id="de-pune", title="Data Engineer", location="Pune",
                       description="Airflow pipelines.", skills=("airflow", "python"), posted_at=now - timedelta(days=1)),
        make_clean_job(external_id="de-blr", title="Senior Data Engineer", location="Bangalore",
                       description="Kafka streaming pipelines.", skills=("kafka", "python"), posted_at=now),
        make_clean_job(external_id="fe-hyd", title="Frontend Engineer", location="Hyderabad", work_mode="remote",
                       description="React interfaces.", skills=("react",), posted_at=now),
    ]
    sync_jobs(db, jobs, embedder, chunk_tokens=256, chunk_overlap=32)
    app = create_app(settings=Settings(_env_file=None), embedder=embedder, engine=migrated_engine)
    with TestClient(app) as test_client:
        yield test_client


def test_health_reports_database_extension_model_and_job_count(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["database"] == "ok"
    assert body["pgvector"].startswith("0.8")
    assert (body["model"], body["embedding_dim"], body["active_jobs"]) == ("test/hashing-embedder", 384, 3)


def test_health_is_503_when_the_database_is_unreachable(embedder):
    dead = make_engine("postgresql+psycopg://nobody:nothing@127.0.0.1:1/none")
    app = create_app(settings=Settings(_env_file=None), embedder=embedder, engine=dead)
    with TestClient(app) as test_client:
        response = test_client.get("/health")
    assert response.status_code == 503
    assert response.json()["status"] == "degraded"


@pytest.mark.parametrize("mode", ["keyword", "vector", "hybrid"])
def test_search_returns_scored_explained_results(client, mode):
    response = client.get("/search", params={"q": "airflow pipelines", "mode": mode})
    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == mode and body["count"] == len(body["results"]) > 0
    top = body["results"][0]
    assert top["external_id"] == "de-pune"
    assert set(top["scores"]) >= {"retrieval", "relevance", "skills", "location", "recency", "experience"}
    assert "=> score" in top["explanation"]
    assert body["took_ms"] > 0


def test_profile_parameters_accept_repeated_and_comma_separated_values(client):
    response = client.get(
        "/search",
        params=[("q", "data engineer"), ("skills", "kafka,Python"), ("preferred_locations", "Bengaluru")],
    )
    top = response.json()["results"][0]
    assert top["external_id"] == "de-blr"
    assert top["matched_skills"] == ["kafka", "python"]
    assert "location match" in top["explanation"]


def test_filters_are_applied(client):
    body = client.get("/search", params={"q": "engineer", "work_mode": "remote"}).json()
    assert [r["external_id"] for r in body["results"]] == ["fe-hyd"]


@pytest.mark.parametrize(
    "params",
    [
        {"q": ""},
        {"q": "   "},
        {"q": "\x00"},
        {"q": "python", "mode": "fuzzy"},
        {"q": "python", "limit": 0},
        {"q": "python", "experience_min": 5, "experience_max": 2},
        {"q": "python", "currency": "RUPEES"},
        {"q": "python", "w_skills": -1},
        {"q": "python", "w_skills": "inf"},
    ],
)
def test_invalid_parameters_are_rejected_with_422(client, params):
    assert client.get("/search", params=params).status_code == 422


def test_a_nul_character_in_the_query_is_ignored(client):
    response = client.get("/search", params={"q": "airflow\x00 pipelines"})
    assert response.status_code == 200
    assert response.json()["results"][0]["external_id"] == "de-pune"
