from datetime import UTC, datetime, timedelta, timezone

from jobsearch.text.hashing import content_hash, embed_hash

EMBED_SETTINGS = {"model": "BAAI/bge-small-en-v1.5", "chunk_tokens": 256, "chunk_overlap": 32}


def test_salary_change_updates_the_row_but_does_not_re_embed(make_clean_job):
    before, after = make_clean_job(), make_clean_job(salary_max=2_500_000)
    assert content_hash(before) != content_hash(after)
    assert embed_hash(before, **EMBED_SETTINGS) == embed_hash(after, **EMBED_SETTINGS)


def test_description_model_or_chunking_change_forces_a_re_embed(make_clean_job):
    job = make_clean_job()
    baseline = embed_hash(job, **EMBED_SETTINGS)
    assert embed_hash(make_clean_job(description="Build streaming pipelines."), **EMBED_SETTINGS) != baseline
    assert embed_hash(job, **{**EMBED_SETTINGS, "model": "BAAI/bge-base-en-v1.5"}) != baseline
    assert embed_hash(job, **{**EMBED_SETTINGS, "chunk_tokens": 384}) != baseline


def test_hashes_ignore_skill_order_and_timezone_of_the_same_instant(make_clean_job):
    utc = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
    ist = utc.astimezone(timezone(timedelta(hours=5, minutes=30)))
    a = make_clean_job(skills=("sql", "python", "sql"), posted_at=utc)
    b = make_clean_job(skills=("python", "sql"), posted_at=ist)
    assert content_hash(a) == content_hash(b)
    assert embed_hash(a, **EMBED_SETTINGS) == embed_hash(b, **EMBED_SETTINGS)
