"""Proves the database the rest of the project depends on is actually there."""

import pytest
from sqlalchemy import text

pytestmark = pytest.mark.integration


def test_connects_to_postgres_16_test_database(db_engine):
    with db_engine.connect() as conn:
        assert conn.execute(text("SELECT current_database()")).scalar_one() == "jobsearch_test"
        version_num = int(conn.execute(text("SHOW server_version_num")).scalar_one())
    assert version_num // 10000 == 16


def test_app_connections_always_plan_with_the_real_parameter_values(db_engine):
    # Otherwise a prepared search query may fall back to a generic plan (see make_engine).
    with db_engine.connect() as conn:
        assert conn.execute(text("SHOW plan_cache_mode")).scalar_one() == "force_custom_plan"


def test_pgvector_is_installable_and_at_least_0_8(db_engine):
    # 0.8 is the first release with iterative index scans, which filtered vector search needs.
    with db_engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        version = conn.execute(
            text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
        ).scalar_one()
    major, minor = (int(part) for part in version.split(".")[:2])
    assert (major, minor) >= (0, 8)


def test_cosine_distance_operator_ignores_magnitude(db_engine):
    with db_engine.connect() as conn:
        orthogonal = conn.execute(text("SELECT '[1,0,0]'::vector <=> '[0,1,0]'::vector")).scalar_one()
        parallel = conn.execute(text("SELECT '[1,2,3]'::vector <=> '[2,4,6]'::vector")).scalar_one()
    assert orthogonal == pytest.approx(1.0)  # cosine distance = 1 - cosine similarity
    assert parallel == pytest.approx(0.0, abs=1e-6)
