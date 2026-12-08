"""ORM models.

The migration in migrations/versions/ is the source of truth for the DDL (it holds things
autogenerate can't express: the tsvector function, the generated column, the HNSW opclass).
These models mirror it, and tests/integration/test_schema.py fails if the two drift apart.
"""

from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Computed,
    DateTime,
    ForeignKey,
    Identity,
    Index,
    Integer,
    MetaData,
    SmallInteger,
    Text,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# Fixed by the schema. The embedder checks its output size against this at startup.
EMBEDDING_DIM = 384

JOB_STATUSES = ("active", "expired")
WORK_MODES = ("remote", "hybrid", "onsite")

# Deterministic constraint names, so the migration and the models name things identically.
NAMING_CONVENTION = {
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    source: Mapped[str] = mapped_column(Text)  # which feed; expiry is scoped per source
    external_id: Mapped[str] = mapped_column(Text)  # the feed's own id (not unique after dedup)
    dedup_key: Mapped[str] = mapped_column(Text, unique=True)  # normalized title|company|location

    title: Mapped[str] = mapped_column(Text)
    company: Mapped[str] = mapped_column(Text)
    location: Mapped[str] = mapped_column(Text)  # as displayed
    location_norm: Mapped[str] = mapped_column(Text)  # normalized once at write time, for filters
    work_mode: Mapped[str] = mapped_column(Text)
    experience_min: Mapped[int | None] = mapped_column(SmallInteger)  # years
    experience_max: Mapped[int | None] = mapped_column(SmallInteger)
    salary_min: Mapped[int | None] = mapped_column(Integer)  # annual, in `currency`
    salary_max: Mapped[int | None] = mapped_column(Integer)
    currency: Mapped[str | None] = mapped_column(Text)
    description: Mapped[str] = mapped_column(Text)  # cleaned text, no HTML
    skills: Mapped[list[str]] = mapped_column(ARRAY(Text), server_default=text("'{}'"))
    posted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))

    content_hash: Mapped[str] = mapped_column(Text)  # every field: decides "update the row"
    embed_hash: Mapped[str] = mapped_column(Text)  # embedded text only: decides "re-embed"

    status: Mapped[str] = mapped_column(Text, server_default=text("'active'"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    expired_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    # Computed by Postgres on every write; never set from Python. Weights: title A, skills B,
    # company + location C, description D (migrations 0001 and 0002).
    search_tsv: Mapped[str] = mapped_column(
        TSVECTOR,
        Computed(
            "job_search_tsv(title, company, location, location_norm, skills, description)",
            persisted=True,
        ),
        deferred=True,
    )

    chunks: Mapped[list["JobEmbedding"]] = relationship(
        back_populates="job", cascade="all, delete-orphan", passive_deletes=True
    )

    __table_args__ = (
        CheckConstraint("work_mode IN ('remote', 'hybrid', 'onsite')", name="work_mode"),
        CheckConstraint("status IN ('active', 'expired')", name="status"),
        CheckConstraint(
            "(status = 'expired') = (expired_at IS NOT NULL)", name="expired_at_matches_status"
        ),
        CheckConstraint(
            "experience_min >= 0 AND experience_max >= 0 AND experience_min <= experience_max",
            name="experience_range",
        ),
        CheckConstraint(
            "salary_min >= 0 AND salary_max >= 0 AND salary_min <= salary_max",
            name="salary_range",
        ),
        Index("ix_jobs_source_status", "source", "status"),
        Index(
            "ix_jobs_search_tsv_active",
            "search_tsv",
            postgresql_using="gin",
            postgresql_where=text("status = 'active'"),
        ),
    )


class JobEmbedding(Base):
    __tablename__ = "job_embeddings"

    job_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("jobs.id", ondelete="CASCADE"), primary_key=True
    )
    chunk_index: Mapped[int] = mapped_column(SmallInteger, primary_key=True)
    chunk_text: Mapped[str] = mapped_column(Text)  # kept so results can show the matching passage
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM))

    job: Mapped[Job] = relationship(back_populates="chunks")

    __table_args__ = (
        CheckConstraint("chunk_index >= 0", name="chunk_index_non_negative"),
        Index(
            "ix_job_embeddings_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )
