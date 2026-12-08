"""Make the job's location searchable by keyword.

Found by the retrieval eval: queries name a city ("ETL developer jobs in Pune") and every
relevant job is in that city, but search_tsv only held title, skills, company and
description, so keyword search could not tell a Pune job from a Chennai one.

search_tsv now also holds the raw location ("Bengaluru, Karnataka": city and state words)
and location_norm ("bangalore": the canonical city, which the query side expands aliases to),
both at weight C, with company.

Postgres 16 cannot change a generated column's expression (ALTER COLUMN ... SET EXPRESSION
arrives in 17), so the column is dropped and re-added. That rewrites the table under an
ACCESS EXCLUSIVE lock: fine at this size; on a big hot table you would instead use a plain
column filled by the writer, backfill it in batches, then CREATE INDEX CONCURRENTLY.
"""

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

_NEW_FUNCTION = """
CREATE FUNCTION job_search_tsv(title text, company text, location text, location_norm text,
                               skills text[], description text)
RETURNS tsvector
LANGUAGE sql IMMUTABLE PARALLEL SAFE
AS $$
    SELECT setweight(to_tsvector('english'::regconfig, coalesce(title, '')), 'A')
        || setweight(to_tsvector('english'::regconfig,
                                 coalesce(array_to_string(skills, ' '), '')), 'B')
        || setweight(to_tsvector('english'::regconfig,
                                 concat_ws(' ', company, location, location_norm)), 'C')
        || setweight(to_tsvector('english'::regconfig, coalesce(description, '')), 'D')
$$
"""

_OLD_FUNCTION = """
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
"""

_GIN_INDEX = """
CREATE INDEX ix_jobs_search_tsv_active ON jobs
    USING gin (search_tsv) WHERE status = 'active'
"""


def _swap_column(expression: str) -> list[str]:
    return [
        "ALTER TABLE jobs DROP COLUMN search_tsv",  # also drops ix_jobs_search_tsv_active
        f"ALTER TABLE jobs ADD COLUMN search_tsv tsvector GENERATED ALWAYS AS ({expression}) STORED",
        _GIN_INDEX,
    ]


UPGRADE = [
    _NEW_FUNCTION,
    *_swap_column("job_search_tsv(title, company, location, location_norm, skills, description)"),
    "DROP FUNCTION job_search_tsv(text, text, text[], text)",
]

DOWNGRADE = [
    _OLD_FUNCTION,
    *_swap_column("job_search_tsv(title, company, skills, description)"),
    "DROP FUNCTION job_search_tsv(text, text, text, text, text[], text)",
]


def upgrade() -> None:
    for statement in UPGRADE:
        op.execute(statement)


def downgrade() -> None:
    for statement in DOWNGRADE:
        op.execute(statement)
