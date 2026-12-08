"""Load a jobs CSV additively (nothing is expired).

    python scripts/ingest.py data/jobs_v1.csv --source synthetic
"""

from jobsearch.ingest.cli import main

if __name__ == "__main__":
    raise SystemExit(main(expire_default=False))
