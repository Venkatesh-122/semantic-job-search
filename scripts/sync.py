"""Sync a full snapshot of a source: insert new, update changed, re-embed only what changed,
expire what disappeared, and print a new/changed/expired/unchanged summary.

    python scripts/sync.py data/jobs_v2.csv --source synthetic
"""

from jobsearch.ingest.cli import main

if __name__ == "__main__":
    raise SystemExit(main(expire_default=True))
