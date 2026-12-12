import pytest
from pydantic import ValidationError

from jobsearch.config import Settings


def test_defaults_match_the_design(clean_env):
    s = Settings(_env_file=None)
    assert s.embedding_model == "BAAI/bge-small-en-v1.5"
    assert s.embedding_dim == 384
    assert (s.chunk_tokens, s.chunk_overlap) == (256, 32)
    assert s.rrf_k == 60
    assert s.rerank.relevance == pytest.approx(0.50)


def test_env_vars_override_flat_and_nested_settings(clean_env):
    clean_env.setenv("JOBSEARCH_RRF_K", "10")
    clean_env.setenv("JOBSEARCH_RERANK__SKILLS", "0.4")
    s = Settings(_env_file=None)
    assert s.rrf_k == 10
    assert s.rerank.skills == pytest.approx(0.4)


@pytest.mark.parametrize(
    "overrides",
    [
        {"chunk_tokens": 64, "chunk_overlap": 64},  # overlap must be < chunk size
        {"chunk_tokens": 1024},  # beyond bge-small's 512-token limit
        {"candidate_k": 20, "rerank_top_n": 50},  # can't re-rank more than we retrieve
    ],
)
def test_inconsistent_settings_are_rejected(clean_env, overrides):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **overrides)


@pytest.mark.parametrize(
    "given",
    [
        "postgresql://u:p@host/db?sslmode=require",  # as copied from Neon
        "postgres://u:p@host/db?sslmode=require",
        "postgresql+psycopg://u:p@host/db?sslmode=require\r\n",  # a secret saved with a newline
    ],
)
def test_hosted_postgres_urls_work_as_copied(clean_env, given):
    clean_env.setenv("JOBSEARCH_DATABASE_URL", given)
    assert Settings(_env_file=None).database_url == "postgresql+psycopg://u:p@host/db?sslmode=require"
