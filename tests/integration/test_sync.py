"""Incremental sync: only new or changed jobs are embedded, and unchanged rows are never written."""

import pytest
from sqlalchemy import text

from jobsearch.embedding.fake import HashingEmbedder
from jobsearch.ingest.sync import ExpiryGuardError, sync_jobs

pytestmark = pytest.mark.integration

CHUNKING = {"chunk_tokens": 256, "chunk_overlap": 32}


@pytest.fixture
def embedder():
    return HashingEmbedder()


@pytest.fixture
def batch(make_clean_job):
    specs = [
        ("Data Engineer", "Build Airflow and Spark pipelines."),
        ("Frontend Engineer", "Build React interfaces."),
        ("ML Engineer", "Train PyTorch models."),
        ("DevOps Engineer", "Run Kubernetes clusters."),
        ("QA Engineer", "Automate Selenium suites."),
    ]
    return [
        make_clean_job(external_id=f"ext-{i}", title=title, description=description)
        for i, (title, description) in enumerate(specs)
    ]


def _sync(db, jobs, embedder, **kwargs):
    return sync_jobs(db, jobs, embedder, **CHUNKING, **kwargs)


def _row_versions(db) -> dict:
    """xmin is the id of the transaction that wrote each row version: if it is unchanged,
    the row was not rewritten at all."""
    jobs = db.execute(text("SELECT id, xmin::text FROM jobs")).all()
    chunks = db.execute(text("SELECT job_id, chunk_index, xmin::text FROM job_embeddings")).all()
    db.rollback()
    return {"jobs": sorted(map(tuple, jobs)), "chunks": sorted(map(tuple, chunks))}


def _scalar(db, sql, **params):
    value = db.execute(text(sql), params).scalar()
    db.rollback()
    return value


def test_first_sync_inserts_every_job_with_its_chunks(db, batch, embedder):
    summary = _sync(db, batch, embedder)
    assert (summary.new, summary.changed, summary.expired, summary.unchanged) == (5, 0, 0, 0)
    assert _scalar(db, "SELECT count(*) FROM jobs WHERE status = 'active'") == 5
    assert _scalar(db, "SELECT count(*) FROM job_embeddings") == len(embedder.embedded_texts) == 5
    assert _scalar(db, "SELECT count(DISTINCT job_id) FROM job_embeddings") == 5


def test_unchanged_jobs_are_not_re_embedded_or_rewritten(db, batch, embedder):
    _sync(db, batch, embedder)
    before = _row_versions(db)
    embedder.embedded_texts.clear()

    summary = _sync(db, batch, embedder)

    assert (summary.new, summary.changed, summary.reembedded, summary.expired) == (0, 0, 0, 0)
    assert summary.unchanged == 5
    assert embedder.embedded_texts == []  # the model was never called
    assert _row_versions(db) == before  # not a single job or chunk row was written


def test_salary_change_updates_the_row_without_re_embedding(db, batch, embedder):
    _sync(db, batch, embedder)
    chunks_before = _row_versions(db)["chunks"]
    embedder.embedded_texts.clear()

    edited = [job if i else type(job)(**{**_fields(job), "salary_max": 9_000_000}) for i, job in enumerate(batch)]
    summary = _sync(db, edited, embedder)

    assert (summary.changed, summary.reembedded, summary.unchanged) == (1, 0, 4)
    assert embedder.embedded_texts == []
    assert _scalar(db, "SELECT salary_max FROM jobs WHERE external_id = 'ext-0'") == 9_000_000
    assert _row_versions(db)["chunks"] == chunks_before


def test_description_change_re_embeds_only_that_job(db, batch, embedder):
    _sync(db, batch, embedder)
    embedder.embedded_texts.clear()

    edited = list(batch)
    edited[1] = type(batch[1])(**{**_fields(batch[1]), "description": "Build Vue interfaces."})
    summary = _sync(db, edited, embedder)

    assert (summary.changed, summary.reembedded, summary.unchanged) == (1, 1, 4)
    assert len(embedder.embedded_texts) == 1
    assert embedder.embedded_texts[0].startswith("Frontend Engineer | Acme | Bangalore")
    stored = _scalar(
        db, "SELECT e.chunk_text FROM job_embeddings e JOIN jobs j ON j.id = e.job_id WHERE j.external_id = 'ext-1'"
    )
    assert "Vue" in stored


def test_missing_jobs_expire_and_come_back_reactivated(db, batch, embedder):
    _sync(db, batch, embedder)
    summary = _sync(db, batch[1:], embedder)  # ext-0 disappeared from the feed
    assert (summary.expired, summary.unchanged) == (1, 4)
    assert _scalar(db, "SELECT status FROM jobs WHERE external_id = 'ext-0'") == "expired"
    assert _scalar(db, "SELECT expired_at IS NOT NULL FROM jobs WHERE external_id = 'ext-0'")
    assert _scalar(
        db, "SELECT count(*) FROM job_embeddings e JOIN jobs j ON j.id = e.job_id WHERE j.external_id = 'ext-0'"
    ) == 0  # the HNSW index only holds active jobs

    summary = _sync(db, batch, embedder)  # it is posted again
    assert (summary.reactivated, summary.reembedded, summary.unchanged) == (1, 1, 4)
    assert _scalar(db, "SELECT status FROM jobs WHERE external_id = 'ext-0'") == "active"


def test_expiry_only_touches_sources_present_in_the_batch(db, batch, embedder):
    feed_a = [type(j)(**{**_fields(j), "source": "feed-a"}) for j in batch[:3]]
    feed_b = [type(j)(**{**_fields(j), "source": "feed-b"}) for j in batch[3:]]
    _sync(db, feed_a + feed_b, embedder)

    summary = _sync(db, feed_a[1:], embedder)  # a snapshot of feed-a only
    assert summary.expired == 1
    assert _scalar(db, "SELECT count(*) FROM jobs WHERE source = 'feed-b' AND status = 'active'") == 2


def test_guard_refuses_a_snapshot_that_would_empty_a_source(db, batch, embedder):
    _sync(db, batch, embedder)
    with pytest.raises(ExpiryGuardError, match="would expire 4 of 5"):
        _sync(db, batch[:1], embedder, max_expire_fraction=0.5)
    assert _scalar(db, "SELECT count(*) FROM jobs WHERE status = 'active'") == 5  # nothing written


def test_switching_models_re_embeds_everything(db, batch, embedder):
    _sync(db, batch, embedder)

    class NewModel(HashingEmbedder):
        model_name = "test/another-model"

    new_model = NewModel()
    summary = _sync(db, batch, new_model)
    assert (summary.changed, summary.reembedded) == (5, 5)  # embed_hash includes the model name
    assert len(new_model.embedded_texts) == 5


def _fields(job) -> dict:
    return {name: getattr(job, name) for name in job.__dataclass_fields__}
