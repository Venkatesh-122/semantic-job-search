"""The two first-stage retrievers. Each returns up to k (job_id, score) hits, best first."""

from dataclasses import dataclass

import numpy as np
from pgvector.sqlalchemy import Vector
from sqlalchemy import bindparam, text
from sqlalchemy.orm import Session

from jobsearch.models import EMBEDDING_DIM
from jobsearch.search.filters import SearchFilters
from jobsearch.text.normalize import expand_location_aliases


@dataclass(frozen=True)
class Hit:
    job_id: int
    score: float  # ts_rank for keyword, cosine similarity for vector
    passage: str | None = None  # vector only: the best-matching chunk


# Match ANY query term (OR), rank by ts_rank with field weights (title A > skills B >
# company and location C > description D). websearch/plainto_tsquery would AND the terms, and a
# conversational query like "someone to build ETL pipelines with Airflow" would match nothing.
# normalization 32 maps the rank to [0, 1) as rank / (rank + 1).
_KEYWORD_SQL = """
WITH q AS (
    SELECT replace(plainto_tsquery('english', :q)::text, ' & ', ' | ')::tsquery AS query
)
SELECT j.id, ts_rank(j.search_tsv, q.query, 32) AS score
FROM jobs j, q
WHERE {where} AND j.search_tsv @@ q.query
ORDER BY score DESC, j.id
LIMIT :k
"""


def keyword_search(session: Session, query: str, filters: SearchFilters, k: int) -> list[Hit]:
    where, params = filters.to_sql("j")
    query = expand_location_aliases(query)
    rows = session.execute(text(_KEYWORD_SQL.format(where=where)), {"q": query, "k": k, **params})
    return [Hit(row.id, float(row.score)) for row in rows]


# Nearest chunks first (served by the HNSW index), then the best chunk per job.
# MATERIALIZED + the outer ORDER BY re-sorts, because iterative scans in relaxed_order
# mode may return rows slightly out of order.
_VECTOR_SQL = """
WITH nearest AS MATERIALIZED (
    SELECT e.job_id, e.chunk_text, e.embedding <=> CAST(:qv AS vector) AS distance
    FROM job_embeddings e
    JOIN jobs j ON j.id = e.job_id
    WHERE {where}
    ORDER BY e.embedding <=> CAST(:qv AS vector)
    LIMIT :chunk_limit
), best AS (
    SELECT DISTINCT ON (job_id) job_id, chunk_text, distance
    FROM nearest
    ORDER BY job_id, distance
)
SELECT job_id, chunk_text, 1 - distance AS similarity
FROM best
ORDER BY distance, job_id
LIMIT :k
"""
CHUNKS_PER_JOB = 3  # fetch extra chunks: several may belong to one job


def vector_search(
    session: Session, query_vector: np.ndarray, filters: SearchFilters, k: int, ef_search: int
) -> list[Hit]:
    where, params = filters.to_sql("j")
    # Transaction-local settings. iterative_scan (pgvector >= 0.8) keeps walking the graph
    # when filters discard candidates, instead of silently returning fewer than k rows.
    session.execute(
        text(
            "SELECT set_config('hnsw.ef_search', :ef, true), "
            "set_config('hnsw.iterative_scan', 'relaxed_order', true)"
        ),
        {"ef": str(ef_search)},
    )
    stmt = text(_VECTOR_SQL.format(where=where)).bindparams(
        bindparam("qv", type_=Vector(EMBEDDING_DIM))
    )
    rows = session.execute(
        stmt, {"qv": query_vector, "k": k, "chunk_limit": k * CHUNKS_PER_JOB, **params}
    )
    return [Hit(row.job_id, float(row.similarity), row.chunk_text) for row in rows]
