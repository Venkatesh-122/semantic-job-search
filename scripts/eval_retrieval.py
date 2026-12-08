"""Compare keyword vs vector vs hybrid retrieval on a labeled query set.

    python scripts/eval_retrieval.py --queries data/eval/queries_synthetic.jsonl
    python scripts/eval_retrieval.py --queries my_labels.jsonl --rrf-k 10,60,200

Query file, one JSON object per line:
  {"query": "python backend pune", "relevant": {"<job_id from the CSV>": 2, "<job_id>": 1}}
Grades: 1 = relevant, 2 = highly relevant; unlisted jobs count as 0. Optional per-query
"filters": {"location": ..., "work_mode": ..., ...} (SearchFilters fields).
Personalization is off: this measures first-stage retrieval only.
"""

import argparse
import json
import statistics
from pathlib import Path

from sqlalchemy import text

from jobsearch.config import get_settings
from jobsearch.db import make_engine, make_session_factory
from jobsearch.embedding.bge import BgeEmbedder
from jobsearch.evaluation import ndcg_at_k, oracle_recall_at_k, recall_at_k
from jobsearch.search.filters import SearchFilters
from jobsearch.search.service import SearchRequest, SearchService


def load_queries(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--modes", default="keyword,vector,hybrid")
    parser.add_argument("--rrf-k", default=None, help="comma-separated RRF k values for hybrid")
    parser.add_argument("--out", type=Path, default=Path("benchmarks/results/eval.json"))
    args = parser.parse_args()

    settings = get_settings()
    engine = make_engine()
    service = SearchService(make_session_factory(engine), BgeEmbedder.from_settings(settings), settings)
    queries = load_queries(args.queries)

    with engine.connect() as conn:
        active = set(conn.execute(text("SELECT external_id FROM jobs WHERE status = 'active'")).scalars())
    labeled = {doc for q in queries for doc in q["relevant"]}
    unknown = labeled - active
    if unknown:
        print(f"warning: {len(unknown)} labeled ids are not active jobs in the index (counted as misses)")

    runs = []
    for mode in args.modes.split(","):
        rrf_values = [int(v) for v in args.rrf_k.split(",")] if (mode == "hybrid" and args.rrf_k) else [None]
        for rrf_k in rrf_values:
            recalls, ndcgs, oracle, per_query = [], [], [], []
            for item in queries:
                request = SearchRequest(
                    query=item["query"], mode=mode, filters=SearchFilters(**item.get("filters", {})),
                    limit=args.k, rrf_k=rrf_k, personalize=False,
                )
                ranked = [r.job["external_id"] for r in service.search(request).results]
                recalls.append(recall_at_k(ranked, item["relevant"], args.k))
                ndcgs.append(ndcg_at_k(ranked, item["relevant"], args.k))
                oracle.append(oracle_recall_at_k(item["relevant"], args.k))
                per_query.append({"query": item["query"], "recall": recalls[-1], "ndcg": ndcgs[-1]})
            label = mode if rrf_k is None else f"{mode} (k={rrf_k})"
            runs.append({
                "mode": label, f"recall@{args.k}": statistics.mean(recalls),
                f"ndcg@{args.k}": statistics.mean(ndcgs), f"oracle_recall@{args.k}": statistics.mean(oracle),
                "queries": len(queries), "per_query": per_query,
            })

    k = args.k
    print(f"\n{len(queries)} queries, k={k} (oracle recall = best possible when > {k} jobs are relevant)\n")
    print(f"| mode | recall@{k} | nDCG@{k} | oracle recall@{k} |")
    print("|---|---|---|---|")
    for run in runs:
        print(f"| {run['mode']} | {run[f'recall@{k}']:.3f} | {run[f'ndcg@{k}']:.3f} | {run[f'oracle_recall@{k}']:.3f} |")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(runs, indent=2))
    print(f"\nper-query results: {args.out}")
    engine.dispose()


if __name__ == "__main__":
    main()
