"""Shared fixtures.

Unit tests need nothing. Integration tests use the jobsearch_test database, migrated to the
latest revision once per run; they skip (with the reason printed) when Postgres is down.
"""

import itertools
import os
from datetime import UTC, datetime
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

from jobsearch.config import get_settings
from jobsearch.db import make_engine, make_session_factory
from jobsearch.domain import CleanJob
from jobsearch.models import Job

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def clean_env(monkeypatch):
    """Remove JOBSEARCH_* variables so a test sees only the code defaults."""
    for name in list(os.environ):
        if name.startswith("JOBSEARCH_"):
            monkeypatch.delenv(name)
    return monkeypatch


@pytest.fixture
def make_clean_job():
    """Build a valid CleanJob; keyword arguments override any field."""

    def _make(**overrides) -> CleanJob:
        fields = {
            "source": "test",
            "external_id": "ext-1",
            "title": "Data Engineer",
            "company": "Acme",
            "location": "Bangalore",
            "work_mode": "hybrid",
            "description": "Build batch data pipelines.",
            "posted_at": datetime(2026, 12, 1, tzinfo=UTC),
            "skills": ("python", "sql"),
            "experience_min": 2,
            "experience_max": 5,
            "salary_min": 1_200_000,
            "salary_max": 2_000_000,
            "currency": "INR",
        }
        fields.update(overrides)
        return CleanJob(**fields)

    return _make


@pytest.fixture(scope="session")
def db_engine():
    engine = make_engine(get_settings().test_database_url)
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except OperationalError as exc:
        engine.dispose()
        pytest.skip(f"test database not reachable ({exc.orig}); run: docker compose up -d db")
    yield engine
    engine.dispose()


@pytest.fixture(scope="session")
def alembic_cfg(db_engine) -> Config:
    cfg = Config(str(PROJECT_ROOT / "alembic.ini"))
    url = db_engine.url.render_as_string(hide_password=False)
    cfg.set_main_option("sqlalchemy.url", url.replace("%", "%%"))  # ini-file escaping
    cfg.attributes["configure_logger"] = False
    return cfg


@pytest.fixture(scope="session")
def migrated_engine(db_engine, alembic_cfg):
    command.upgrade(alembic_cfg, "head")
    return db_engine


@pytest.fixture
def db(migrated_engine):
    """An ORM session on empty tables."""
    with migrated_engine.begin() as conn:
        conn.execute(text("TRUNCATE jobs RESTART IDENTITY CASCADE"))
    with make_session_factory(migrated_engine)() as session:
        yield session


@pytest.fixture
def make_job():
    """Build a valid, unsaved Job; keyword arguments override any field."""
    counter = itertools.count(1)

    def _make(**overrides) -> Job:
        n = next(counter)
        fields = {
            "source": "test",
            "external_id": f"ext-{n}",
            "dedup_key": f"job-{n}",
            "title": "Data Engineer",
            "company": "Acme",
            "location": "Bangalore",
            "location_norm": "bangalore",
            "work_mode": "hybrid",
            "experience_min": 2,
            "experience_max": 5,
            "salary_min": 1_200_000,
            "salary_max": 2_000_000,
            "currency": "INR",
            "description": "Build batch data pipelines.",
            "skills": ["python", "sql"],
            "posted_at": datetime(2026, 12, 1, tzinfo=UTC),
            "content_hash": "c" * 64,
            "embed_hash": "e" * 64,
        }
        fields.update(overrides)
        return Job(**fields)

    return _make
