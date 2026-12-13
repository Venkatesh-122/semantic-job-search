"""Bring the database in line with a batch, doing the least work possible.

  new          key not in the database                    -> insert, embed
  changed      content_hash (or embed_hash) differs       -> update the row; re-embed only
                                                             if embed_hash differs
  reactivated  key was expired and is back                -> update, re-embed (its chunks
                                                             were deleted at expiry)
  unchanged    same hashes, still active                  -> nothing: no write, no embedding
  expired      active job of a batch source, not in batch -> status=expired, chunks deleted

Three phases: (1) read state, (2) chunk and embed with no transaction open, (3) write
everything in one short transaction. A crash before phase 3 changes nothing; a crash in
phase 3 rolls back. One sync per source at a time is assumed (the scheduler enforces it).
"""

from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from time import perf_counter
from typing import TypeVar

import numpy as np
from pgvector.psycopg import register_vector
from sqlalchemy import insert, text, update
from sqlalchemy.orm import Session

from jobsearch.domain import CleanJob
from jobsearch.embedding.base import Embedder
from jobsearch.models import Job
from jobsearch.text.chunking import chunk_job
from jobsearch.text.hashing import content_hash, embed_hash

T = TypeVar("T")
EMBED_BATCH = 512  # chunks per embedder call, so long loads can report progress
INSERT_BATCH = 1000  # rows per INSERT: stays far below Postgres' 65,535-parameter limit


class ExpiryGuardError(RuntimeError):
    """The batch would expire too much of a source: probably a truncated feed."""


@dataclass
class SyncSummary:
    new: int = 0
    changed: int = 0
    reactivated: int = 0
    expired: int = 0
    unchanged: int = 0
    reembedded: int = 0  # existing jobs (changed or reactivated) that needed new vectors
    chunks_embedded: int = 0
    embed_seconds: float = 0.0
    total_seconds: float = 0.0

    def report(self) -> str:
        rate = self.chunks_embedded / self.embed_seconds if self.embed_seconds else 0.0
        return "\n".join(
            [
                f"  new          {self.new:>7}",
                f"  changed      {self.changed:>7}   (re-embedded {self.reembedded})",
                f"  reactivated  {self.reactivated:>7}",
                f"  expired      {self.expired:>7}",
                f"  unchanged    {self.unchanged:>7}",
                (
                    f"  chunks embedded {self.chunks_embedded} in {self.embed_seconds:.1f}s "
                    f"({rate:.1f}/s); total {self.total_seconds:.1f}s"
                ),
            ]
        )


def _batched(items: Sequence[T], size: int) -> Iterator[Sequence[T]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _job_row(job: CleanJob, content: str, embed: str) -> dict:
    return {
        "source": job.source,
        "external_id": job.external_id,
        "dedup_key": job.dedup_key,
        "title": job.title,
        "company": job.company,
        "location": job.location,
        "location_norm": job.location_norm,
        "work_mode": job.work_mode,
        "experience_min": job.experience_min,
        "experience_max": job.experience_max,
        "salary_min": job.salary_min,
        "salary_max": job.salary_max,
        "currency": job.currency,
        "description": job.description,
        "skills": list(job.skills),
        "posted_at": job.posted_at,
        "content_hash": content,
        "embed_hash": embed,
    }


def _copy_chunks(session: Session, rows: list[tuple[int, int, str, np.ndarray]]) -> None:
    """Binary COPY: far faster than INSERT for thousands of 384-float vectors."""
    dbapi_connection = session.connection().connection.dbapi_connection
    register_vector(dbapi_connection)
    with dbapi_connection.cursor() as cursor, cursor.copy(
        "COPY job_embeddings (job_id, chunk_index, chunk_text, embedding) "
        "FROM STDIN WITH (FORMAT BINARY)"
    ) as copy:
        copy.set_types(["int8", "int2", "text", "vector"])
        for row in rows:
            copy.write_row(row)


def _refresh_indexes(session: Session) -> None:
    """Flush GIN's pending list (until then keyword search scans it linearly and the planner
    may skip the index) and refresh planner statistics after a large change."""
    with session.begin():
        session.execute(text("SELECT gin_clean_pending_list('ix_jobs_search_tsv_active')"))
        session.execute(text("ANALYZE jobs"))
        session.execute(text("ANALYZE job_embeddings"))


def sync_jobs(
    session: Session,
    jobs: Sequence[CleanJob],
    embedder: Embedder,
    *,
    chunk_tokens: int,
    chunk_overlap: int,
    expire_missing: bool = True,
    max_expire_fraction: float = 0.5,
    on_progress: Callable[[int, int], None] | None = None,
    now: datetime | None = None,
) -> SyncSummary:
    started = perf_counter()
    now = now or datetime.now(UTC)
    by_key = {job.dedup_key: job for job in jobs}
    if len(by_key) != len(jobs):
        raise ValueError("batch has duplicate dedup keys; run loader.dedup_jobs first")
    hashes = {
        key: (
            content_hash(job),
            embed_hash(job, model=embedder.model_name, chunk_tokens=chunk_tokens,
                       chunk_overlap=chunk_overlap),
        )
        for key, job in by_key.items()
    }
    summary = SyncSummary()

    # --- Phase 1: read ----------------------------------------------------------------
    existing = {}
    for keys in _batched(list(by_key), 10_000):
        rows = session.execute(
            text(
                "SELECT id, dedup_key, status, content_hash, embed_hash "
                "FROM jobs WHERE dedup_key = ANY(:keys)"
            ),
            {"keys": list(keys)},
        )
        existing.update({row.dedup_key: row for row in rows})

    expire_ids: list[int] = []
    if expire_missing and by_key:
        sources = sorted({job.source for job in by_key.values()})
        active = session.execute(
            text("SELECT id, dedup_key, source FROM jobs WHERE status = 'active' AND source = ANY(:s)"),
            {"s": sources},
        ).all()
        missing = [row for row in active if row.dedup_key not in by_key]
        active_per_source = Counter(row.source for row in active)
        for source, n_missing in Counter(row.source for row in missing).items():
            if n_missing > max_expire_fraction * active_per_source[source]:
                session.rollback()
                raise ExpiryGuardError(
                    f"source {source!r}: this batch would expire {n_missing} of "
                    f"{active_per_source[source]} active jobs (limit {max_expire_fraction:.0%}). "
                    "Is the feed truncated? Nothing was written."
                )
        expire_ids = [row.id for row in missing]
    session.rollback()  # end the read-only transaction before the slow embedding phase

    inserts: list[CleanJob] = []
    updates: list[tuple[int, CleanJob]] = []
    to_embed: list[CleanJob] = []
    for key, job in by_key.items():
        new_content, new_embed = hashes[key]
        row = existing.get(key)
        if row is None:
            summary.new += 1
            inserts.append(job)
            to_embed.append(job)
            continue
        if row.status == "active" and (row.content_hash, row.embed_hash) == (new_content, new_embed):
            summary.unchanged += 1
            continue
        if row.status == "expired":
            summary.reactivated += 1
        else:
            summary.changed += 1
        updates.append((row.id, job))
        if row.status == "expired" or row.embed_hash != new_embed:
            summary.reembedded += 1
            to_embed.append(job)
    summary.expired = len(expire_ids)

    # --- Phase 2: chunk and embed (no transaction open) --------------------------------
    embed_started = perf_counter()
    flat = [
        (job.dedup_key, chunk)
        for job in to_embed
        for chunk in chunk_job(job, embedder.tokenizer, chunk_tokens=chunk_tokens, overlap=chunk_overlap)
    ]
    parts = []
    for batch in _batched(flat, EMBED_BATCH):
        parts.append(embedder.embed_passages([chunk.text for _, chunk in batch]))
        if on_progress:
            on_progress(sum(len(p) for p in parts), len(flat))
    vectors = np.concatenate(parts) if parts else np.zeros((0, embedder.dim), dtype=np.float32)
    summary.chunks_embedded = len(flat)
    summary.embed_seconds = perf_counter() - embed_started

    # --- Phase 3: write, in one transaction ---------------------------------------------
    if inserts or updates or expire_ids:
        with session.begin():
            ids = {key: row.id for key, row in existing.items()}
            table = Job.__table__
            for batch in _batched(inserts, INSERT_BATCH):
                stmt = insert(table).values([_job_row(j, *hashes[j.dedup_key]) for j in batch])
                for row in session.execute(stmt.returning(table.c.id, table.c.dedup_key)):
                    ids[row.dedup_key] = row.id
            if updates:
                session.execute(
                    update(Job),
                    [
                        {"id": job_id, **_job_row(job, *hashes[job.dedup_key]),
                         "status": "active", "expired_at": None, "updated_at": now}
                        for job_id, job in updates
                    ],
                )
            stale = [ids[job.dedup_key] for job in to_embed if job.dedup_key in existing]
            if stale:
                session.execute(text("DELETE FROM job_embeddings WHERE job_id = ANY(:ids)"), {"ids": stale})
            if flat:
                _copy_chunks(
                    session,
                    [(ids[key], chunk.index, chunk.text, vector)
                     for (key, chunk), vector in zip(flat, vectors)],
                )
            if expire_ids:
                session.execute(
                    text(
                        "UPDATE jobs SET status = 'expired', expired_at = :now, updated_at = :now "
                        "WHERE id = ANY(:ids) AND status = 'active'"
                    ),
                    {"ids": expire_ids, "now": now},
                )
                session.execute(
                    text("DELETE FROM job_embeddings WHERE job_id = ANY(:ids)"), {"ids": expire_ids}
                )
        _refresh_indexes(session)

    summary.total_seconds = perf_counter() - started
    return summary
