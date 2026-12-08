"""Command line for scripts/ingest.py (additive load) and scripts/sync.py (snapshot sync)."""

import argparse
import sys
from pathlib import Path

from jobsearch.config import get_settings
from jobsearch.db import make_engine, make_session_factory
from jobsearch.ingest.loader import load_csv
from jobsearch.ingest.sync import ExpiryGuardError, sync_jobs


def _progress(done: int, total: int) -> None:
    print(f"\r  embedded {done}/{total} chunks", end="" if done < total else "\n", flush=True)


def main(argv: list[str] | None = None, *, expire_default: bool) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Load a jobs CSV: clean, dedup, compare by hash, embed what changed, upsert."
    )
    parser.add_argument("csv", type=Path)
    parser.add_argument("--source", default="default", help="source for rows without one")
    parser.add_argument(
        "--expire-missing",
        action=argparse.BooleanOptionalAction,
        default=expire_default,
        help="treat the CSV as a full snapshot: expire this source's jobs that are absent",
    )
    parser.add_argument("--max-expire-fraction", type=float, default=settings.sync_max_expire_fraction)
    parser.add_argument(
        "--fake-embedder", action="store_true", help="hashing embedder instead of bge (smoke tests)"
    )
    args = parser.parse_args(argv)

    loaded = load_csv(args.csv, args.source)
    print(
        f"Loaded {args.csv}: {loaded.rows_read} rows -> {len(loaded.jobs)} jobs "
        f"({len(loaded.rejected)} rejected, {loaded.duplicates_merged} duplicates merged)"
    )
    for rejected in loaded.rejected[:10]:
        print(f"  rejected line {rejected.line}: {rejected.reason}")

    if args.fake_embedder:
        from jobsearch.embedding.fake import HashingEmbedder

        embedder = HashingEmbedder()
    else:
        from jobsearch.embedding.bge import BgeEmbedder

        embedder = BgeEmbedder.from_settings(settings)

    engine = make_engine()
    with make_session_factory(engine)() as session:
        try:
            summary = sync_jobs(
                session,
                loaded.jobs,
                embedder,
                chunk_tokens=settings.chunk_tokens,
                chunk_overlap=settings.chunk_overlap,
                expire_missing=args.expire_missing,
                max_expire_fraction=args.max_expire_fraction,
                on_progress=_progress,
            )
        except ExpiryGuardError as exc:
            print(f"ABORTED: {exc}", file=sys.stderr)
            return 2
    engine.dispose()
    print(f"Sync summary (expire_missing={args.expire_missing}):")
    print(summary.report())
    return 0
