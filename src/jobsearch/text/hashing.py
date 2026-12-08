"""Change detection with two hashes.

content_hash covers every stored field: if it changes, the row is updated.
embed_hash covers only what is embedded, plus the model and the chunking settings: if it
changes, the job is re-embedded. A salary edit updates the row without paying for new
embeddings, and switching models re-embeds everything without any special migration.
"""

import dataclasses
import hashlib
import json
from datetime import datetime, timezone
from typing import Any

from jobsearch.domain import CleanJob
from jobsearch.text.chunking import embed_body, embed_header

# Bump when embed_header/embed_body change shape, to force a re-embed of every job.
EMBED_FORMAT_VERSION = 1


def _json_default(value: Any) -> str:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            raise ValueError("naive datetime: give it a timezone before hashing")
        return value.astimezone(timezone.utc).isoformat()  # same instant, same hash
    raise TypeError(f"cannot hash {type(value).__name__}")


def stable_hash(payload: dict[str, Any]) -> str:
    """SHA-256 of canonical JSON: key order and whitespace never change the result."""
    blob = json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=_json_default
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def content_hash(job: CleanJob) -> str:
    return stable_hash(dataclasses.asdict(job))


def embed_hash(job: CleanJob, *, model: str, chunk_tokens: int, chunk_overlap: int) -> str:
    return stable_hash(
        {
            "format": EMBED_FORMAT_VERSION,
            "model": model,
            "chunk_tokens": chunk_tokens,
            "chunk_overlap": chunk_overlap,
            "header": embed_header(job),
            "body": embed_body(job),
        }
    )
