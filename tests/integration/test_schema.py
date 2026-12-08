"""The migration round-trips, the ORM matches it, and the indexes are the ones queries need."""

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import func, inspect, select, text
from sqlalchemy.exc import DBAPIError, IntegrityError

from jobsearch.models import EMBEDDING_DIM, Base, JobEmbedding

pytestmark = pytest.mark.integration

PROBE_VECTOR = "[" + ",".join(["0.1"] * EMBEDDING_DIM) + "]"


def _plan(conn, sql: str) -> str:
    return "\n".join(conn.execute(text(f"EXPLAIN {sql}")).scalars())


def _ids_matching(session, query: str) -> list[int]:
    return session.execute(
        text("SELECT id FROM jobs WHERE search_tsv @@ websearch_to_tsquery('english', :q)"),
        {"q": query},
    ).scalars().all()


# --- Migration ----------------------------------------------------------------------------


def test_migration_downgrades_and_upgrades_cleanly(migrated_engine, alembic_cfg):
    command.downgrade(alembic_cfg, "base")
    assert not {"jobs", "job_embeddings"} & set(inspect(migrated_engine).get_table_names())

    command.upgrade(alembic_cfg, "head")
    assert {"jobs", "job_embeddings"} <= set(inspect(migrated_engine).get_table_names())


def test_orm_models_match_the_migration(migrated_engine):
    with migrated_engine.connect() as conn:
        diffs = compare_metadata(MigrationContext.configure(conn), Base.metadata)
    assert diffs == []


# --- Indexes ------------------------------------------------------------------------------


def test_hnsw_index_has_the_documented_parameters(migrated_engine):
    with migrated_engine.connect() as conn:
        indexdef = conn.execute(
            text("SELECT indexdef FROM pg_indexes WHERE indexname = :n"),
            {"n": "ix_job_embeddings_embedding_hnsw"},
        ).scalar_one()
        options = conn.execute(
            text("SELECT reloptions FROM pg_class WHERE relname = :n"),
            {"n": "ix_job_embeddings_embedding_hnsw"},
        ).scalar_one()
    assert "USING hnsw (embedding vector_cosine_ops)" in indexdef
    assert sorted(options) == ["ef_construction=64", "m=16"]


def test_vector_search_uses_hnsw_only_with_the_cosine_operator(migrated_engine):
    query = "SELECT job_id FROM job_embeddings ORDER BY embedding {op} '{v}'::vector LIMIT 10"
    with migrated_engine.begin() as conn:
        # The table is empty, so a seq scan would always win; disable it to see what the
        # planner *can* use.
        conn.execute(text("SET LOCAL enable_seqscan = off"))
        cosine = _plan(conn, query.format(op="<=>", v=PROBE_VECTOR))
        euclidean = _plan(conn, query.format(op="<->", v=PROBE_VECTOR))
    assert "ix_job_embeddings_embedding_hnsw" in cosine
    assert "ix_job_embeddings_embedding_hnsw" not in euclidean  # wrong operator = full scan


def test_keyword_search_uses_gin_only_when_filtering_active_jobs(db):
    # Planner choices only mean something with real statistics: on an empty, unanalyzed
    # table it picked the (source, status) B-tree. So: 10k rows, 1% mention Python, ANALYZE.
    match = "search_tsv @@ websearch_to_tsquery('english', 'python')"
    active_query = f"SELECT id FROM jobs WHERE {match} AND status = 'active'"
    db.execute(
        text(
            """
            INSERT INTO jobs (source, external_id, dedup_key, title, company, location,
                              location_norm, work_mode, description, posted_at,
                              content_hash, embed_hash)
            SELECT 'test', 'ext-' || g, 'key-' || g,
                   CASE WHEN g % 100 = 0 THEN 'Python Developer' ELSE 'Java Developer' END,
                   'Acme', 'Pune', 'pune', 'onsite', 'Build backend services, team ' || g,
                   now(), 'c', 'e'
            FROM generate_series(1, 10000) AS g
            """
        )
    )
    db.commit()
    db.execute(text("ANALYZE jobs"))

    # fastupdate parked the 10k new entries in GIN's pending list, which every search scans
    # linearly. ANALYZE doesn't flush it (VACUUM and autoanalyze do), so the planner rightly
    # prefers a seq scan. This is why the ingestion pipeline flushes after a bulk load.
    assert "Seq Scan on jobs" in _plan(db, active_query)

    db.execute(text("SELECT gin_clean_pending_list('ix_jobs_search_tsv_active')"))
    assert "Bitmap Index Scan on ix_jobs_search_tsv_active" in _plan(db, active_query)
    # A partial index is only usable when the query repeats its predicate.
    assert "ix_jobs_search_tsv_active" not in _plan(db, f"SELECT id FROM jobs WHERE {match}")


# --- Full-text column ---------------------------------------------------------------------


def test_title_matches_outrank_description_matches(db, make_job):
    db.add_all(
        [
            make_job(title="Backend Engineer", description="Some Kubernetes experience helps."),
            make_job(title="Kubernetes Platform Engineer", description="Run our dev platform."),
        ]
    )
    db.commit()
    ranked = db.execute(
        text(
            "SELECT title FROM jobs, websearch_to_tsquery('english', 'kubernetes') q "
            "WHERE search_tsv @@ q ORDER BY ts_rank(search_tsv, q) DESC"
        )
    ).scalars().all()
    assert ranked == ["Kubernetes Platform Engineer", "Backend Engineer"]


def test_search_tsv_stems_and_follows_updates(db, make_job):
    job = make_job(description="Experience with Airflow pipelines required.")
    db.add(job)
    db.commit()
    assert _ids_matching(db, "pipeline") == [job.id]  # English stemming: pipelines -> pipelin

    job.description = "Experience with Dagster required."
    db.commit()
    assert _ids_matching(db, "airflow") == []
    assert _ids_matching(db, "dagster") == [job.id]


def test_search_tsv_indexes_the_raw_and_canonical_location(db, make_job):
    job = make_job(location="Bengaluru, Karnataka", location_norm="bangalore")
    other = make_job(location="Pune", location_norm="pune")
    db.add_all([job, other])
    db.commit()
    for term in ("bengaluru", "karnataka", "bangalore"):
        assert _ids_matching(db, term) == [job.id], term
    assert _ids_matching(db, "pune") == [other.id]


# --- Integrity ----------------------------------------------------------------------------


def test_deleting_a_job_deletes_its_chunks(db, make_job):
    job = make_job()
    job.chunks = [
        JobEmbedding(chunk_index=i, chunk_text=f"chunk {i}", embedding=[0.1] * EMBEDDING_DIM)
        for i in range(2)
    ]
    db.add(job)
    db.commit()
    count_chunks = select(func.count()).select_from(JobEmbedding)
    assert db.scalar(count_chunks) == 2

    # Raw SQL, so this tests the database's ON DELETE CASCADE rather than the ORM.
    db.execute(text("DELETE FROM jobs WHERE id = :id"), {"id": job.id})
    db.commit()
    assert db.scalar(count_chunks) == 0


def test_database_rejects_an_embedding_of_the_wrong_size(db, make_job):
    job = make_job()
    db.add(job)
    db.commit()
    with pytest.raises(DBAPIError, match="expected 384 dimensions, not 3"):
        db.execute(
            text(
                "INSERT INTO job_embeddings (job_id, chunk_index, chunk_text, embedding) "
                "VALUES (:id, 0, 'x', '[1,2,3]')"
            ),
            {"id": job.id},
        )
    db.rollback()


def test_dedup_key_is_unique(db, make_job):
    db.add_all([make_job(dedup_key="same"), make_job(dedup_key="same")])
    with pytest.raises(IntegrityError, match="uq_jobs_dedup_key"):
        db.commit()
    db.rollback()


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"work_mode": "office"}, id="unknown-work-mode"),
        pytest.param({"status": "deleted"}, id="unknown-status"),
        pytest.param({"status": "expired"}, id="expired-without-expired_at"),
        pytest.param({"salary_min": 200, "salary_max": 100}, id="inverted-salary-range"),
        pytest.param({"experience_min": -1}, id="negative-experience"),
    ],
)
def test_check_constraints_reject_invalid_jobs(db, make_job, overrides):
    db.add(make_job(**overrides))
    with pytest.raises(IntegrityError):
        db.commit()
    db.rollback()
