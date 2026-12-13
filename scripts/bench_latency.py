"""Benchmarks: search latency (p50/p95 per mode), index and table sizes, embedding
throughput, and HNSW recall vs latency across ef_search values.

    python scripts/bench_latency.py --queries data/eval/queries_synthetic.jsonl --repeat 5
    python scripts/bench_latency.py --scale 100000 --scale-data uniform --only-scale

Run it against a loaded database (scripts/ingest.py first). Results print as markdown
tables and are saved to benchmarks/results/bench.json (scale_<data>.json for --only-scale).
--scale builds a scratch table of N synthetic vectors to show HNSW at a size where the
planner uses it; the table is dropped afterwards.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
from pgvector.psycopg import register_vector
from pgvector.sqlalchemy import Vector
from sqlalchemy import bindparam, create_engine, text

from jobsearch.config import get_settings
from jobsearch.db import make_engine, make_session_factory
from jobsearch.embedding.bge import BgeEmbedder
from jobsearch.models import EMBEDDING_DIM
from jobsearch.search.service import SearchRequest, SearchService

RELATIONS = ["jobs", "job_embeddings", "ix_job_embeddings_embedding_hnsw",
             "ix_jobs_search_tsv_active", "pk_job_embeddings", "uq_jobs_dedup_key"]


def pct(values: list[float], q: float) -> float:
    return float(np.percentile(values, q))


def sizes(conn) -> dict:
    out = {}
    for name in RELATIONS:
        out[name] = conn.execute(text("SELECT pg_relation_size(CAST(:n AS regclass))"), {"n": name}).scalar_one()
    for table in ("jobs", "job_embeddings"):
        out[f"{table} (total incl. indexes, TOAST)"] = conn.execute(
            text("SELECT pg_total_relation_size(CAST(:n AS regclass))"), {"n": table}).scalar_one()
    out["active_jobs"] = conn.execute(text("SELECT count(*) FROM jobs WHERE status = 'active'")).scalar_one()
    out["chunks"] = conn.execute(text("SELECT count(*) FROM job_embeddings")).scalar_one()
    return out


def latency(service: SearchService, queries: list[str], repeat: int) -> dict:
    results = {}
    for mode in ("keyword", "vector", "hybrid"):
        for q in queries[:3]:  # warm-up: connection pool, caches, model
            service.search(SearchRequest(query=q, mode=mode))
        samples: dict[str, list[float]] = {}
        for _ in range(repeat):
            for q in queries:
                for name, ms in service.search(SearchRequest(query=q, mode=mode)).timings_ms.items():
                    samples.setdefault(name, []).append(ms)
        results[mode] = {name: {"p50": pct(v, 50), "p95": pct(v, 95), "n": len(v)} for name, v in samples.items()}
    return results


def make_bench_engine():
    """An engine whose statements are always planned fresh. psycopg 3 server-side-prepares
    a statement after 5 executions, and Postgres then reuses that statement's plan even after
    enable_seqscan / enable_indexscan change, so "exact" runs silently used the HNSW index
    (found when recall *fell* as ef_search rose). hnsw.ef_search is read at execution time and
    is not affected; the seq-scan-or-index choice is."""
    return create_engine(get_settings().database_url, connect_args={"prepare_threshold": None})


def run_knn(engine, select_sql: str, index_name: str, q, *, exact: bool, ef: int = 40,
            check_plan: bool = False) -> tuple[set, float]:
    """One top-10 query: exact (seq scan + sort) or through the HNSW index at ef_search.
    With check_plan, EXPLAIN first and fail loudly if Postgres is not doing what we measure."""
    stmt = text(select_sql).bindparams(bindparam("qv", type_=Vector(EMBEDDING_DIM)))
    with engine.begin() as conn:
        conn.execute(text(f"SET LOCAL {'enable_indexscan' if exact else 'enable_seqscan'} = off"))
        conn.execute(text("SELECT set_config('hnsw.ef_search', :ef, true)"), {"ef": str(ef)})
        if check_plan:
            explain = text("EXPLAIN " + select_sql).bindparams(bindparam("qv", type_=Vector(EMBEDDING_DIM)))
            plan = "\n".join(conn.execute(explain, {"qv": q}).scalars())
            if (index_name in plan) == exact:
                raise RuntimeError(f"expected {'an exact scan' if exact else index_name}:\n{plan}")
        t = time.perf_counter()
        rows = {tuple(r) for r in conn.execute(stmt, {"qv": q})}
        return rows, (time.perf_counter() - t) * 1000


def server_ms(engine, select_sql: str, q, *, exact: bool, ef: int = 40) -> float:
    """Execution time inside Postgres (EXPLAIN ANALYZE): the index's own cost, without the
    client round trip, which on a Windows + Docker Desktop host adds several ms of noise."""
    stmt = text("EXPLAIN (ANALYZE, FORMAT JSON) " + select_sql).bindparams(
        bindparam("qv", type_=Vector(EMBEDDING_DIM)))
    with engine.begin() as conn:
        conn.execute(text(f"SET LOCAL {'enable_indexscan' if exact else 'enable_seqscan'} = off"))
        conn.execute(text("SELECT set_config('hnsw.ef_search', :ef, true)"), {"ef": str(ef)})
        plan = conn.execute(stmt, {"qv": q}).scalar_one()
    plan = json.loads(plan) if isinstance(plan, str) else plan
    return float(plan[0]["Execution Time"])


def ef_sweep(engine, select_sql: str, index_name: str, queries, ef_values: list[int]) -> dict:
    """Recall@10 of the HNSW index against exact search, and latency of both, per ef_search."""
    for q in queries:  # warm-up: heap and graph into shared_buffers, so timings measure search
        run_knn(engine, select_sql, index_name, q, exact=False, ef=max(ef_values))
        run_knn(engine, select_sql, index_name, q, exact=True)
    exact, exact_ms, exact_server = [], [], []
    for i, q in enumerate(queries):
        rows, ms = run_knn(engine, select_sql, index_name, q, exact=True, check_plan=i == 0)
        exact.append(rows)
        exact_ms.append(ms)
        exact_server.append(server_ms(engine, select_sql, q, exact=True))
    sweep = []
    for ef in ef_values:
        recalls, times, server = [], [], []
        for i, (q, truth) in enumerate(zip(queries, exact)):
            got, ms = run_knn(engine, select_sql, index_name, q, exact=False, ef=ef, check_plan=i == 0)
            recalls.append(len(got & truth) / len(truth))
            times.append(ms)
            server.append(server_ms(engine, select_sql, q, exact=False, ef=ef))
        sweep.append({"ef_search": ef, "recall@10": statistics.mean(recalls),
                      "p50_ms": pct(times, 50), "p95_ms": pct(times, 95),
                      "server_p50_ms": pct(server, 50), "server_p95_ms": pct(server, 95)})
    return {"exact_p50_ms": pct(exact_ms, 50), "exact_p95_ms": pct(exact_ms, 95),
            "exact_server_p50_ms": pct(exact_server, 50), "exact_server_p95_ms": pct(exact_server, 95),
            "sweep": sweep}


def ef_search_sweep(engine, embedder, queries: list[str], values: list[int]) -> dict:
    """The live job index, at chunk level, with the real query embeddings."""
    vectors = [embedder.embed_query(q) for q in queries]
    return ef_sweep(engine, "SELECT job_id, chunk_index FROM job_embeddings "
                    "ORDER BY embedding <=> CAST(:qv AS vector) LIMIT 10",
                    "ix_job_embeddings_embedding_hnsw", vectors, values)


def clustered_vectors(rng, n: int, clusters: int, spread: float = 0.5) -> np.ndarray:
    """Unit vectors in Gaussian clusters around random centres. Real embeddings are clustered
    (jobs of one family sit close together); uniformly random vectors are not, and there
    every point is almost equally far from every other, so "nearest" means little."""
    centres = rng.standard_normal((clusters, EMBEDDING_DIM)).astype(np.float32)
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    noise = rng.standard_normal((n, EMBEDDING_DIM)).astype(np.float32) * (spread / np.sqrt(EMBEDDING_DIM))
    vectors = centres[rng.integers(0, clusters, n)] + noise
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def uniform_vectors(rng, n: int) -> np.ndarray:
    """Uniform on the sphere: no structure at all, the worst case for any ANN index."""
    vectors = rng.standard_normal((n, EMBEDDING_DIM)).astype(np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def scale_test(engine, n: int, ef_values: list[int], data_kind: str = "clustered", n_queries: int = 50) -> dict:
    """HNSW vs exact search on n synthetic 384-dim vectors in a scratch table (dropped after):
    the index at production size without embedding n real postings. Recall depends on the
    data, so this brackets it: "clustered" (easy) and "uniform" (pathological). Real
    embeddings sit in between; measure them with the ef_search sweep on the live index."""
    rng = np.random.default_rng(0)
    if data_kind == "uniform":
        data = uniform_vectors(rng, n + n_queries)
    else:
        data = clustered_vectors(rng, n + n_queries, clusters=max(n // 100, 1))
    vectors, queries = data[:n], data[n:]  # queries: unseen points from the same distribution
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS bench_vectors"))
        conn.execute(text("CREATE UNLOGGED TABLE bench_vectors (id int PRIMARY KEY, embedding vector(384))"))
        dbapi = conn.connection.dbapi_connection
        register_vector(dbapi)
        t = time.perf_counter()
        with dbapi.cursor() as cursor, cursor.copy(
            "COPY bench_vectors (id, embedding) FROM STDIN WITH (FORMAT BINARY)"
        ) as copy:
            copy.set_types(["int4", "vector"])
            for i, v in enumerate(vectors):
                copy.write_row((i, v))
        load_s = time.perf_counter() - t
    with engine.begin() as conn:
        t = time.perf_counter()
        conn.execute(text("CREATE INDEX bench_vectors_hnsw ON bench_vectors USING hnsw "
                          "(embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)"))
        build_s = time.perf_counter() - t
        index_bytes = conn.execute(text("SELECT pg_relation_size('bench_vectors_hnsw')")).scalar_one()
        table_bytes = conn.execute(text("SELECT pg_relation_size('bench_vectors')")).scalar_one()
        conn.execute(text("ANALYZE bench_vectors"))
    select_sql = "SELECT id FROM bench_vectors ORDER BY embedding <=> CAST(:qv AS vector) LIMIT 10"
    explain = text("EXPLAIN " + select_sql).bindparams(bindparam("qv", type_=Vector(EMBEDDING_DIM)))
    with engine.begin() as conn:  # what the planner picks on its own at this size
        plan = "\n".join(conn.execute(explain, {"qv": queries[0]}).scalars())
    result = ef_sweep(engine, select_sql, "bench_vectors_hnsw", queries, ef_values)
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE bench_vectors"))
    return {"vectors": n, "data": data_kind, "queries": n_queries, "load_s": load_s, "build_s": build_s,
            "index_bytes": index_bytes, "table_bytes": table_bytes,
            "planner_uses_hnsw": "bench_vectors_hnsw" in plan, **result}


def throughput(engine, embedder: BgeEmbedder, sample: int) -> list[dict]:
    with engine.connect() as conn:
        texts = list(conn.execute(text("SELECT chunk_text FROM job_embeddings ORDER BY job_id, chunk_index LIMIT :n"), {"n": sample}).scalars())
    tokens = sum(len(embedder.tokenizer.offsets(t)) + embedder.tokenizer.special_tokens for t in texts)
    embedder.embed_passages(texts[:8])  # warm-up
    rows = []
    for batch_size in (16, 32, 64):
        embedder.batch_size = batch_size
        t = time.perf_counter()
        embedder.embed_passages(texts)
        seconds = time.perf_counter() - t
        rows.append({"batch_size": batch_size, "chunks_per_s": len(texts) / seconds,
                     "tokens_per_s": tokens / seconds, "avg_tokens": tokens / len(texts)})
    return rows


def print_sweep(result: dict) -> None:
    print("| search | recall@10 | server p50 | server p95 | client p50 | client p95 |")
    print("|---|---|---|---|---|---|")
    print(f"| exact | 1.000 | {result['exact_server_p50_ms']:.2f} ms | {result['exact_server_p95_ms']:.2f} ms "
          f"| {result['exact_p50_ms']:.2f} ms | {result['exact_p95_ms']:.2f} ms |")
    for row in result["sweep"]:
        print(f"| HNSW ef_search={row['ef_search']} | {row['recall@10']:.3f} | {row['server_p50_ms']:.2f} ms "
              f"| {row['server_p95_ms']:.2f} ms | {row['p50_ms']:.2f} ms | {row['p95_ms']:.2f} ms |")


def mb(n: int) -> str:
    return f"{n / 1024 / 1024:.2f} MB"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--queries", type=Path, default=Path("data/eval/queries_synthetic.jsonl"))
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--ef", default="10,20,40,100,200")
    parser.add_argument("--throughput-sample", type=int, default=64)
    parser.add_argument("--scale", type=int, default=0, help="also run HNSW vs exact on N clustered vectors")
    parser.add_argument("--scale-data", choices=["clustered", "uniform"], default="clustered")
    parser.add_argument("--only-scale", action="store_true", help="run just the --scale test")
    parser.add_argument("--out", type=Path, default=Path("benchmarks/results/bench.json"))
    args = parser.parse_args()

    settings = get_settings()
    engine = make_engine()  # the production engine, for the latency numbers
    bench_engine = make_bench_engine()  # for exact-vs-index comparisons
    ef_values = [int(v) for v in args.ef.split(",")]
    scale = scale_test(bench_engine, args.scale, ef_values, args.scale_data) if args.scale else None
    if scale:
        print(f"\n## HNSW vs exact search at {scale['vectors']:,} {scale['data']} vectors ({scale['queries']} queries)\n")
        print(f"COPY {scale['load_s']:.1f}s | HNSW build {scale['build_s']:.1f}s | index {mb(scale['index_bytes'])} "
              f"| heap {mb(scale['table_bytes'])} | planner picks HNSW unforced: {scale['planner_uses_hnsw']}\n")
        print_sweep(scale)
    if args.only_scale:
        args.out.with_name(f"scale_{args.scale_data}.json").write_text(json.dumps(scale, indent=2))
        engine.dispose()
        return
    embedder = BgeEmbedder.from_settings(settings)
    service = SearchService(make_session_factory(engine), embedder, settings)
    with open(args.queries, encoding="utf-8") as handle:
        queries = [json.loads(line)["query"] for line in handle if line.strip()]

    with engine.connect() as conn:
        size = sizes(conn)
    lat = latency(service, queries, args.repeat)
    sweep = ef_search_sweep(bench_engine, embedder, queries, ef_values)
    thr = throughput(engine, embedder, args.throughput_sample)

    print(f"\n## Index and table sizes ({size['active_jobs']} active jobs, {size['chunks']} chunks)\n")
    print("| relation | size |\n|---|---|")
    for name in RELATIONS + ["jobs (total incl. indexes, TOAST)", "job_embeddings (total incl. indexes, TOAST)"]:
        print(f"| {name} | {mb(size[name])} |")
    print(f"\n## Search latency, end to end in-process ({len(queries)} queries x {args.repeat})\n")
    print("| mode | p50 total | p95 total | p50 embed | p50 keyword SQL | p50 vector SQL |\n|---|---|---|---|---|---|")
    for mode, t in lat.items():
        def cell(name, q="p50", t=t):
            return f"{t[name][q]:.1f} ms" if name in t else "-"
        print(f"| {mode} | {cell('total_ms')} | {cell('total_ms', 'p95')} | {cell('embed_ms')} | {cell('keyword_ms')} | {cell('vector_ms')} |")
    print("\n## HNSW ef_search sweep on the job index (index forced; chunk-level recall@10 vs exact)\n")
    print_sweep(sweep)
    print(f"\n## Embedding throughput ({args.throughput_sample} stored chunks, CPU)\n")
    print("| batch size | chunks/s | tokens/s | avg tokens/chunk |\n|---|---|---|---|")
    for row in thr:
        print(f"| {row['batch_size']} | {row['chunks_per_s']:.1f} | {row['tokens_per_s']:.0f} | {row['avg_tokens']:.0f} |")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(
        {"sizes": size, "latency": lat, "ef_search": sweep, "throughput": thr, "scale": scale}, indent=2))
    print(f"\nsaved {args.out}")
    engine.dispose()


if __name__ == "__main__":
    main()
