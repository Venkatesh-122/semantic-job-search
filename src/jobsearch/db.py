"""Engine and session factories (SQLAlchemy 2, psycopg 3 driver)."""

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from jobsearch.config import get_settings


def make_engine(url: str | None = None) -> Engine:
    """Create a pooled engine.

    pool_pre_ping checks a pooled connection before handing it out, so a Postgres restart
    shows up as one reconnect instead of a failed request. connect_timeout keeps a dead
    database from hanging the API or the test suite.

    plan_cache_mode=force_custom_plan: psycopg 3 server-side-prepares a statement after 5
    executions, and Postgres may then switch it to a generic plan, which is planned without
    the parameter values. For search that is the wrong trade: a generic plan knows neither
    the query vector nor the tsquery terms nor the LIMIT, so it can pick an exact scan over
    every vector, or a seq scan where GIN should be used. Planning these queries takes well
    under a millisecond, so every execution is planned with its real values.
    """
    return create_engine(
        url or get_settings().database_url,
        pool_size=5,
        max_overflow=5,
        pool_pre_ping=True,
        connect_args={"connect_timeout": 5, "options": "-c plan_cache_mode=force_custom_plan"},
    )


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False)
