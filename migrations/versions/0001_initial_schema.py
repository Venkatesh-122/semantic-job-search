"""Initial schema: jobs, job_embeddings, full-text and vector indexes.

Written by hand: autogenerate can't express the tsvector function, the generated column or
the HNSW operator class. tests/integration/test_schema.py checks the ORM models still match.

Index choices
-------------
* ix_job_embeddings_embedding_hnsw  HNSW, vector_cosine_ops, m=16, ef_construction=64.
    - HNSW over IVFFlat: IVFFlat learns cluster centroids from the rows present at build time;
      in an index that churns constantly those centroids go stale and recall drifts until a
      rebuild. HNSW inserts each vector into the graph as it arrives. It costs more memory
      and a slower build.
    - m=16: links per node. More links = better recall and a bigger, slower-to-build graph.
      16 is the usual sweet spot for a few hundred dimensions.
    - ef_construction=64: candidate list size while inserting. Every insert pays it, and this
      index takes inserts all day, so it stays at the default. Recall is tuned at query time
      with hnsw.ef_search, which costs nothing to change.
    - Cosine opclass because the spec asks for cosine distance; queries must use `<=>` or
      the planner can't use this index (a test checks that).
* ix_jobs_search_tsv_active  GIN on the generated tsvector, partial: WHERE status = 'active'.
    - GIN over GiST: GIN is an exact inverted index (lexeme -> rows) with fast lookups;
      GiST is lossy and rechecks rows. GIN writes are slower, which its fastupdate pending
      list absorbs by batching inserts.
    - Partial, because every search filters status = 'active': expired jobs cost no index
      space and no lookup work.
* ix_jobs_source_status  B-tree for the sync job, which expires a source's active jobs that
  are missing from a new snapshot.
* uq_jobs_dedup_key  the job's identity across batches, and the upsert conflict target.

No B-tree on salary, experience or location: filters run on the candidates the GIN and HNSW
indexes return, so those columns are never the access path. Each extra index would slow
every write to a table that changes constantly.
"""

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


UPGRADE = [
    "CREATE EXTENSION IF NOT EXISTS vector",
    # A generated column may only call IMMUTABLE functions. to_tsvector(regconfig, text) is,
    # but array_to_string() is only STABLE, so the expression lives in a function declared
    # IMMUTABLE (true for text[]). Weights: title A, skills B, company C, description D.
    """
    CREATE FUNCTION job_search_tsv(title text, company text, skills text[], description text)
    RETURNS tsvector
    LANGUAGE sql IMMUTABLE PARALLEL SAFE
    AS $$
        SELECT setweight(to_tsvector('english'::regconfig, coalesce(title, '')), 'A')
            || setweight(to_tsvector('english'::regconfig,
                                     coalesce(array_to_string(skills, ' '), '')), 'B')
            || setweight(to_tsvector('english'::regconfig, coalesce(company, '')), 'C')
            || setweight(to_tsvector('english'::regconfig, coalesce(description, '')), 'D')
    $$
    """,
    """
    CREATE TABLE jobs (
        id              bigint GENERATED ALWAYS AS IDENTITY,
        source          text        NOT NULL,
        external_id     text        NOT NULL,
        dedup_key       text        NOT NULL,
        title           text        NOT NULL,
        company         text        NOT NULL,
        location        text        NOT NULL,
        location_norm   text        NOT NULL,
        work_mode       text        NOT NULL,
        experience_min  smallint,
        experience_max  smallint,
        salary_min      integer,
        salary_max      integer,
        currency        text,
        description     text        NOT NULL,
        skills          text[]      NOT NULL DEFAULT '{}',
        posted_at       timestamptz NOT NULL,
        content_hash    text        NOT NULL,
        embed_hash      text        NOT NULL,
        status          text        NOT NULL DEFAULT 'active',
        created_at      timestamptz NOT NULL DEFAULT now(),
        updated_at      timestamptz NOT NULL DEFAULT now(),
        expired_at      timestamptz,
        search_tsv      tsvector GENERATED ALWAYS AS
                            (job_search_tsv(title, company, skills, description)) STORED,
        CONSTRAINT pk_jobs PRIMARY KEY (id),
        CONSTRAINT uq_jobs_dedup_key UNIQUE (dedup_key),
        CONSTRAINT ck_jobs_work_mode CHECK (work_mode IN ('remote', 'hybrid', 'onsite')),
        CONSTRAINT ck_jobs_status CHECK (status IN ('active', 'expired')),
        CONSTRAINT ck_jobs_expired_at_matches_status
            CHECK ((status = 'expired') = (expired_at IS NOT NULL)),
        CONSTRAINT ck_jobs_experience_range
            CHECK (experience_min >= 0 AND experience_max >= 0
                   AND experience_min <= experience_max),
        CONSTRAINT ck_jobs_salary_range
            CHECK (salary_min >= 0 AND salary_max >= 0 AND salary_min <= salary_max)
    )
    """,
    "CREATE INDEX ix_jobs_source_status ON jobs (source, status)",
    """
    CREATE INDEX ix_jobs_search_tsv_active ON jobs
        USING gin (search_tsv) WHERE status = 'active'
    """,
    """
    CREATE TABLE job_embeddings (
        job_id       bigint      NOT NULL,
        chunk_index  smallint    NOT NULL,
        chunk_text   text        NOT NULL,
        embedding    vector(384) NOT NULL,
        CONSTRAINT pk_job_embeddings PRIMARY KEY (job_id, chunk_index),
        CONSTRAINT fk_job_embeddings_job_id_jobs
            FOREIGN KEY (job_id) REFERENCES jobs (id) ON DELETE CASCADE,
        CONSTRAINT ck_job_embeddings_chunk_index_non_negative CHECK (chunk_index >= 0)
    )
    """,
    """
    CREATE INDEX ix_job_embeddings_embedding_hnsw ON job_embeddings
        USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)
    """,
]

# The vector extension stays: other schemas in the same database may depend on it.
DOWNGRADE = [
    "DROP TABLE job_embeddings",
    "DROP TABLE jobs",
    "DROP FUNCTION job_search_tsv(text, text, text[], text)",
]


def upgrade() -> None:
    for statement in UPGRADE:
        op.execute(statement)


def downgrade() -> None:
    for statement in DOWNGRADE:
        op.execute(statement)
