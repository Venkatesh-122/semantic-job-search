# Semantic Job Search

**Live demo:** [semantic-job-search-production.up.railway.app](https://semantic-job-search-production.up.railway.app/) ([API docs](https://semantic-job-search-production.up.railway.app/docs)).
Every job in it is made up.

Search service for a conversational job-search agent. It combines keyword search
(Postgres full-text, `ts_rank`) and semantic search (bge-small embeddings in pgvector HNSW),
fuses them with Reciprocal Rank Fusion, and re-ranks for the user's profile, with an
explanation for every result. The job index changes constantly, so ingestion is incremental:
only new or changed jobs are embedded, and jobs missing from a feed snapshot expire.

**Stack:** Python 3.11 · FastAPI · SQLAlchemy 2 · PostgreSQL 16 + pgvector 0.8.7 (HNSW) ·
sentence-transformers `BAAI/bge-small-en-v1.5` (384 dims) · Alembic · pytest · Docker Compose.

The service also serves a small search page at `/`. The live demo runs on Railway and Neon;
[docs/DEPLOY.md](docs/DEPLOY.md) shows how to put up your own.

---

## Architecture

```mermaid
flowchart LR
    subgraph ingest["Ingest / sync (batch)"]
        csv["CSV snapshot"] --> load["load_csv<br/>clean HTML, normalize,<br/>reject bad rows, dedup"]
        load --> classify{"content_hash /<br/>embed_hash<br/>vs database"}
        classify -- "new or text changed" --> chunk["chunker<br/>256 tokens, 32 overlap"]
        chunk --> embed["bge-small<br/>batched, CPU"]
        embed --> write
        classify -- "metadata changed" --> write["one transaction:<br/>insert / update jobs,<br/>COPY chunks, expire missing"]
        classify -- "unchanged" --> skip["no writes"]
    end

    subgraph pg["PostgreSQL 16 + pgvector"]
        jobs[("jobs<br/>search_tsv + partial GIN")]
        vecs[("job_embeddings<br/>vector(384) + HNSW cosine")]
    end

    write --> jobs
    write --> vecs

    subgraph search["GET /search"]
        q["query + filters + profile"] --> qe["embed query<br/>(bge, instruction prefix)"]
        q --> kw["keyword<br/>ts_rank, OR terms"]
        qe --> vs["vector<br/>HNSW kNN, best chunk per job"]
        kw --> rrf["Reciprocal Rank Fusion<br/>k = 60"]
        vs --> rrf
        rrf --> rr["re-rank top 50<br/>relevance, skills, location,<br/>recency, experience"]
        rr --> out["JSON: scores, ranks,<br/>passage, explanation"]
    end

    jobs --> kw
    vecs --> vs
```

| Module | Role |
|---|---|
| `text/` | HTML cleaning, normalization and the dedup key, skill extraction, token-aware chunking, hashes |
| `embedding/` | `Embedder` protocol: `BgeEmbedder` and a deterministic `HashingEmbedder` used by the tests |
| `ingest/` | CSV loader with reasons for rejected rows; `sync_jobs` (classify → embed → write) |
| `search/` | filters, keyword and vector retrievers, RRF, re-ranker, `SearchService` |
| `api/` | FastAPI app, Pydantic response models |
| `migrations/` | hand-written Alembic migrations (0001 schema, 0002 location in the tsvector) |
| `scripts/` | data generator, ingest, sync, retrieval eval, benchmarks |

---

## Quickstart

### Local (Python 3.11, Docker for Postgres)

```powershell
docker compose up -d db
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -c requirements.lock -e ".[dev]"   # the tested versions
Copy-Item .env.example .env
.\.venv\Scripts\alembic.exe upgrade head

# Synthetic feed: two snapshots with known differences, plus labelled queries
.\.venv\Scripts\python.exe scripts/generate_jobs.py --jobs 1500
.\.venv\Scripts\python.exe scripts/ingest.py data/jobs_v1.csv      # first load, never expires
.\.venv\Scripts\python.exe scripts/sync.py data/jobs_v2.csv        # incremental: new/changed/expired/unchanged

.\.venv\Scripts\uvicorn.exe jobsearch.api.main:app --port 8000
```

On Linux or macOS use `.venv/bin/...`. `--fake-embedder` on ingest and sync swaps in the
hashing embedder, which is handy for trying the pipeline without the model.

### Docker (whole stack)

```powershell
docker compose up -d --build          # db -> migrate (one-shot) -> api on :8000
docker compose run --rm generate      # synthetic feed into ./data
docker compose run --rm api python scripts/ingest.py data/jobs_v1.csv
docker compose run --rm api python scripts/sync.py data/jobs_v2.csv
curl.exe "http://localhost:8000/search?q=data+engineer+airflow&location=Pune"
```

Open <http://localhost:8000> for the search page and <http://localhost:8000/docs> for the API reference.
If port 8000 is taken, set `$env:API_PORT = "8001"` before `docker compose up`.
The image has CPU-only torch and the model baked in (`HF_HUB_OFFLINE=1`), so it makes no
network call at startup. Migrations run in a one-shot `migrate` service that `api` waits for,
so several API replicas never race to run the same DDL.

### Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

There are 150 tests (about a minute on the machine below). Unit tests need nothing. Integration tests use the
`jobsearch_test` database that Compose creates, and skip themselves with a hint if Postgres
is down. One test loads the real bge model and is skipped if the model isn't cached.

---

## Data contracts

**Jobs CSV** (header names; extra columns are ignored)

| column | required | notes |
|---|---|---|
| `job_id`, `title`, `company`, `location`, `posted_at` | yes | `posted_at` is an ISO date; naive datetimes are treated as UTC |
| `description` | | HTML allowed: stripped, entities decoded (also double-escaped), block tags become line breaks |
| `source` | | feed name; expiry is scoped per source (default from `--source`) |
| `work_mode` | | remote / hybrid / onsite and common spellings; blank means remote if the location says so, otherwise onsite |
| `experience_min`, `experience_max`, `salary_min`, `salary_max`, `currency` | | `12,00,000` and `1_200_000` parse; inverted ranges are swapped |
| `skills` | | `|`, `,` or `;` separated; merged with skills extracted from title and description |

Bad rows are rejected with their line number and a reason; they never stop the batch.
Duplicates (same normalized title + company + city) are merged, and the latest `posted_at` wins.

**Labelled queries** for `scripts/eval_retrieval.py` (JSON Lines):

```json
{"query": "python backend pune", "relevant": {"<job_id from the CSV>": 2, "<job_id>": 1}}
```

Grades: 2 = highly relevant, 1 = relevant; unlisted jobs count as 0. Each line may also carry a
`"filters"` object (`location`, `work_mode`, `experience_min`, ...). To use your own set:

```powershell
.\.venv\Scripts\python.exe scripts/eval_retrieval.py --queries path\to\your_queries.jsonl --rrf-k 10,60,200
```

---

## API

`GET /` is the search page: plain HTML, CSS and JavaScript in `src/jobsearch/api/static/`, with no
build step. It calls the two endpoints below and keeps the search in the URL, so results can be shared.

`GET /search`

| parameter | default | meaning |
|---|---|---|
| `q` | required | 1–500 characters |
| `mode` | `hybrid` | `keyword`, `vector` or `hybrid` |
| `limit` | 10 | 1–50 |
| `location`, `work_mode` | | hard filters; any city spelling (`Bengaluru` = `Bangalore`) |
| `experience_min`, `experience_max` | | jobs whose experience range overlaps; jobs without one are kept |
| `salary_min`, `currency` | `INR` | `salary_max >= salary_min` in that currency; jobs without a salary are excluded |
| `rrf_k` | 60 | RRF constant for this request |
| `skills`, `preferred_locations` | | profile; repeat the parameter or comma-separate |
| `years_experience` | | profile |
| `personalize` | true | false = pure retrieval order |
| `w_relevance`, `w_skills`, `w_location`, `w_recency`, `w_experience` | settings | per-request weight overrides |

Invalid input (an empty query, an unknown mode, a negative weight, min > max, ...) returns 422.

`GET /health` reports the database, the pgvector version, the model and its dimension, and
the active job count. It returns 503 with `"status": "degraded"` if the database is unreachable.

Example (real output from the Docker stack, trimmed to one result and a shortened passage):

```
GET /search?q=data engineer airflow spark&location=Pune&skills=python,sql,airflow&preferred_locations=Pune&years_experience=4&limit=2

{
  "query": "data engineer airflow spark",
  "mode": "hybrid",
  "personalized": true,
  "count": 2,
  "took_ms": 69.83,
  "timings_ms": {
    "embed_ms": 47.7,
    "keyword_ms": 9.88,
    "vector_ms": 8.75,
    "fetch_ms": 2.13,
    "rerank_ms": 0.7,
    "total_ms": 69.83
  },
  "results": [
    {
      "job_id": 186,
      "external_id": "SYN-000196",
      "title": "Junior Data Engineer",
      "company": "Marigold Foods",
      "location": "Pune",
      "work_mode": "onsite",
      "experience_min": 0,
      "experience_max": 2,
      "salary_min": 560000,
      "salary_max": 869999,
      "currency": "INR",
      "posted_at": "2026-12-07T21:00:00Z",
      "skills": [
        "kafka",
        "machine learning",
        "python",
        "snowflake",
        "spark",
        "sql"
      ],
      "score": 0.788404,
      "scores": {
        "retrieval": 0.031754,
        "relevance": 0.9685,
        "skills": 0.3333,
        "location": 1.0,
        "recency": 0.9582,
        "experience": 0.5,
        "keyword_rank": 2,
        "vector_rank": 4,
        "vector_similarity": 0.6906
      },
      "matched_skills": [
        "python",
        "sql"
      ],
      "explanation": "keyword #2 + vector #4 (similarity 0.69) -> relevance 0.97; skills 2/6 (python, sql); location match (Pune); posted today (recency 0.96); experience fit 0.50 (4y vs 0-2y) => score 0.788",
      "matched_passage": "Junior Data Engineer | Marigold Foods | Pune\nSkills: kafka, machine learning, python, snowflake, spark, sql.\nM ..."
    }
  ]
}
```

The explanation is built from the same numbers as the score: this junior role ranks first on retrieval and location despite a weak experience fit (0.50 for a 4-year profile), and the agent can say exactly that.

---

## Design decisions and tradeoffs

### HNSW vs IVFFlat
IVFFlat learns cluster centroids from the rows that exist when the index is built. In an
index that changes all day those centroids go stale, recall drifts, and the index has to be
rebuilt. HNSW adds each vector to its graph on insert, so recall stays stable. It also gives
a better recall/latency curve. The costs are memory (at 100k vectors, the HNSW graph is 195 MB
against 157 MB of raw vectors) and slower builds. For a churning job index that is the
right trade. IVFFlat would make sense for a static corpus with tight memory and cheap
rebuilds.

**Parameters.** `m = 16`, `ef_construction = 64` are the pgvector defaults, on purpose:
every insert pays for `ef_construction`, and this index takes inserts constantly. Recall is
tuned at query time with `hnsw.ef_search` (default here 100), which costs nothing to change.
Filtered queries set `hnsw.iterative_scan = relaxed_order` (pgvector 0.8), so a selective
filter keeps walking the graph instead of silently returning fewer than k results.

### GIN on a generated tsvector, partial on active jobs
`search_tsv` is a STORED generated column built by an IMMUTABLE SQL function. The function
is needed because `array_to_string` is only STABLE. Weights: title A, skills B,
company + location C, description D. The GIN index is partial (`WHERE status = 'active'`)
because every query filters on that, so expired jobs cost no index space. GIN's
`fastupdate` pending list makes writes cheap but must be scanned by every query. After a bulk
sync the planner even fell back to a seq scan, so the sync calls `gin_clean_pending_list`
and `ANALYZE` after writing.

### Chunking: 256 tokens, 32 overlap, header on every chunk
Chunks are cut with bge's own tokenizer (special tokens counted) and snapped to word starts.
256 tokens holds one section of a posting (responsibilities, requirements). Longer passages
blur several topics into one vector, and the model's 512-token limit is the hard ceiling.
32 tokens of overlap (12.5%) keeps a sentence cut at a boundary findable from either side
without inflating the vector count. Every chunk starts with `title | company | location`,
so a requirements chunk still knows which job it belongs to. A job's vector score is its best
chunk, and the API returns that chunk as `matched_passage`.

### Two hashes: freshness vs cost
`content_hash` (every field) decides whether the row is updated. `embed_hash` covers only
what is embedded, plus the model name, the chunk settings and a format version, and decides
whether the job is re-embedded. A salary or date change is a cheap UPDATE. A model switch
re-embeds everything automatically. An unchanged job causes zero writes (a test checks the
rows' `xmin`). A no-op sync of 1,515 jobs took 0.2 s, so cost grows with the rate of change,
not with corpus size, and sync cadence can follow how fast jobs go stale (hourly is cheap)
rather than embedding cost.

The sync has three phases. Phase 1 reads the database state. Phase 2 embeds with no
transaction open, so no locks are held during slow model calls. Phase 3 writes everything
in one short transaction (bulk INSERT/UPDATE, binary `COPY` for vectors), so readers never
see half a sync. Expiry is scoped to the sources in the batch. An **expiry guard** refuses a
snapshot that would expire more than 50% of a source's active jobs, which is what a
truncated feed file looks like.

### RRF vs a weighted sum
`ts_rank` and cosine similarity live on different, query-dependent scales. A weighted sum
needs per-query normalization and weights tuned on labels, and both drift when the corpus or
the model changes. RRF uses only ranks, `score = Σ 1 / (k + rank)`, and has a single robust
parameter. The cost is that it ignores how confident each retriever is: when one retriever
is clearly weaker for a query, its ranks still get an equal vote (see the eval below).
With enough labelled or click data, a tuned or learned fusion can beat it; `k` is
configurable per request for that experiment.

### Keyword search: OR semantics
`plainto_tsquery` ANDs every term, so a conversational query ("someone to build ETL
pipelines with Airflow in Pune") would match almost nothing. The keyword retriever ORs the
terms and lets `ts_rank` (with field weights) reward jobs that match more and better fields.
City aliases in the query are expanded to the canonical name (Bengaluru → bangalore), which
`search_tsv` holds via `location_norm`. The downside, and a known Postgres FTS limit, is that
`ts_rank` has no IDF and must score every matching row. On a large corpus, common terms make
that expensive (see Limitations).

### Re-ranker: transparent weighted sum
`0.50·relevance + 0.25·skill overlap + 0.10·location + 0.10·recency + 0.05·experience fit`,
applied to the top 50 retrieved jobs only, so retrieval decides recall and personalization
only reorders.
- **Relevance** is the retrieval score divided by the best score in the list.
- **Skill overlap** is divided by the job's skill count, so long skill lists can't win on volume.
- **Recency** is `0.5^(age / 14 days)`: smooth, never a cliff.
- **Experience fit** loses 0.25 per year outside the job's range.

Weights live in settings (`JOBSEARCH_RERANK__*`) and can be overridden per request. Every
result carries an explanation built from the same numbers, for example
`keyword #2 + vector #4 (similarity 0.69) -> relevance 0.97; skills 2/6 (python, sql); location match (Pune); posted today (recency 0.96); experience fit 0.50 (4y vs 0-2y) => score 0.788`.
With click logs, these features would feed a learning-to-rank model, with the hand-set
weights as the A/B baseline.

### Smaller decisions
- **Hand-written migrations**, because autogenerate can't express the tsvector function, the
  generated column or HNSW opclasses. A test compares the migrated schema to the ORM models.
  Migration 0002 shows how to change a generated column on PG16, where `SET EXPRESSION`
  doesn't exist yet: drop and re-add it.
- **`plan_cache_mode = force_custom_plan`** on app connections. psycopg 3 prepares a
  statement after 5 executions, and Postgres may then reuse a generic plan that doesn't know
  the query vector, the tsquery terms or the LIMIT. That could mean an exact scan over every
  vector. Planning these queries costs well under a millisecond. I found this while
  benchmarking: "exact" baseline queries kept running on the HNSW index from a cached plan.
- **Sync endpoints, not async.** The query embedding is CPU-bound and would block an event
  loop. FastAPI runs sync endpoints in its thread pool, and a lock serializes the HF
  tokenizer, which isn't thread-safe. The query is embedded before a DB connection is taken
  from the pool.
- **Text + CHECK constraints instead of Postgres enums**: adding a value is a plain
  migration with no `ALTER TYPE` limitations.
- **No B-tree indexes on salary, experience or location**: filters run on the candidates
  that GIN and HNSW return, and every extra index slows the writes on a hot table.

---

## Benchmark results

**Where these numbers come from.** A Windows 11 laptop (16-core Intel Raptor Lake) with
Postgres in Docker Desktop (WSL2). The benchmark runs **inside the API container, on the
Compose network**, which is the deployment topology:

```powershell
docker compose run --rm --no-deps api python scripts/bench_latency.py --queries data/eval/queries_synthetic.jsonl --out /tmp/bench.json
```

(The container runs as a non-root user, so results go to `/tmp`. The tables are also printed.
The saved output of these runs is in [benchmarks/results/](benchmarks/results/).)

The same scripts run from the Windows host give much worse numbers for reasons unrelated
to the design. The host-side Python ran the model about 6× slower (4–5 vs 30 chunks/s; a
plain numpy matmul there managed only 55–71 GFLOPS, so the process was being throttled),
and every query crossed Docker Desktop's port forwarding (a bare `SELECT 1` took 1.7–3.8 ms,
with recurring ~45 ms stalls).

Data: 1,500 synthetic jobs (seeded generator, 24 job families, 14 cities). The synthetic
descriptions are short (about 180 tokens), so **every job is one chunk**. Real postings
would give 3–5 chunks each, so expect 3–5× more vectors and embedding work per job.

### Ingestion and incremental sync (real bge model, in the container)

| run | result | time |
|---|---|---|
| ingest `jobs_v1.csv` | 1,535 rows → 1,500 jobs (5 rejected with reasons, 30 duplicates merged); 1,500 chunks embedded | 49.2 s embedding (30.5 chunks/s), **52.3 s** total |
| sync `jobs_v2.csv` | new 75 · changed 120 (only 45 re-embedded; 75 were metadata-only) · expired 60 · unchanged 1,320 | 4.1 s embedding, **4.6 s** total |
| sync `jobs_v2.csv` again | unchanged 1,515 · 0 chunks embedded · 0 rows written | **0.2 s** |

(From the Windows host: 320 s, 28.9 s and 0.6 s, with identical counts.)

Every count matches what the generator planted (`data/expected_sync.json`). The cost of a
sync follows the number of changed jobs, not the corpus size.

### Embedding throughput (CPU, in the container)

| batch size | chunks/s | tokens/s |
|---|---|---|
| 16 | 30.3 | 5,402 |
| 32 | 29.9 | 5,315 |
| 64 | 28.8 | 5,124 |

Average chunk: 178 tokens. Batch size barely matters on CPU, where the cost is per token;
it matters on a GPU. At about 30 chunks/s one CPU container embeds roughly 100k chunks an
hour. That's plenty for incremental syncs, but a full re-embed (for example after a model
change) of a large index belongs on GPU workers.

### Index and table sizes (1,515 active jobs)

| relation | size |
|---|---|
| `jobs` heap | 2.50 MB |
| `job_embeddings` heap | 1.44 MB (+ 2.53 MB TOAST, see below) |
| `ix_job_embeddings_embedding_hnsw` | 3.17 MB |
| `ix_jobs_search_tsv_active` (GIN) | 0.33 MB |
| `uq_jobs_dedup_key` | 0.12 MB |
| `jobs` total, with indexes and TOAST | 4.52 MB |
| `job_embeddings` total, with indexes and TOAST | 7.32 MB |

- **The GIN index was 2.45 MB before migration 0002 rebuilt it, and is 0.33 MB after.**
  Maintained incrementally through `fastupdate`, the same index was about 7× larger than a
  fresh build. On a hot table that means a periodic `REINDEX CONCURRENTLY`.
- **TOAST.** A 384-dim vector is 1.5 KB. With a chunk's text the row passes the ~2 KB TOAST
  threshold, and Postgres moves the vector out of line, so every exact distance computation
  first fetches it from TOAST. `ALTER COLUMN embedding SET STORAGE PLAIN` keeps vectors in the
  row and moves the text out instead: an exact scan went from 6.0 ms to 3.3 ms in a quick
  test. HNSW search isn't affected, because the index stores its own copy of each vector.
  This is listed under next steps.

### Search latency (`SearchService`, 28 queries × 5, personalization on)

| mode | p50 total | p95 total | p50 query embedding | p50 keyword SQL | p50 vector SQL |
|---|---|---|---|---|---|
| keyword | 7.5 ms | 14.6 ms | – | 5.2 ms | – |
| vector | 27.7 ms | 32.1 ms | 14.5 ms | – | 10.3 ms |
| hybrid | **32.5 ms** | **38.6 ms** | 13.9 ms | 6.4 ms | 9.2 ms |

The query embedding is the largest single cost, so the next wins are an LRU cache of query
embeddings (agents repeat queries), running the keyword SQL while the query is being
embedded, and an ONNX/int8 model. The SQL stays cheap because GIN and HNSW only touch
candidates. The real `/search` call through HTTP in the README example took 70 ms; it
included the first query after startup.

### HNSW: recall vs ef_search

Server time is Postgres' own execution time (`EXPLAIN ANALYZE`); client time adds the round
trip. Recall@10 is measured against exact search, at chunk level.

**Live index, 1,515 vectors, real query embeddings.** The planner picks an exact scan here
on its own (a graph walk costs more than scanning a table this small), so the sweep forces
the index:

| search | recall@10 | server p50 | client p50 | client p95 |
|---|---|---|---|---|
| exact | 1.000 | 4.44 ms | 4.60 ms | 10.92 ms |
| HNSW, ef_search 10 | 0.904 | 0.23 ms | 0.95 ms | 1.45 ms |
| HNSW, ef_search 20 | 0.993 | 0.34 ms | 1.16 ms | 1.85 ms |
| HNSW, ef_search 40 | 1.000 | 0.45 ms | 1.24 ms | 3.86 ms |
| HNSW, ef_search 100 (default) | 1.000 | 1.22 ms | 3.36 ms | 4.03 ms |
| HNSW, ef_search 200 | 1.000 | 2.27 ms | 4.66 ms | 5.86 ms |

**At 100k vectors.** `--scale 100000` builds a scratch table of synthetic vectors, so HNSW
can be seen at a size where it matters (and where the planner chooses it on its own). Recall
depends on how clustered the data is, so the test brackets it. "Clustered" data is Gaussian
clusters, the easy case. "Uniform" data is random points on the sphere, the worst case for
any ANN index, because every point is almost equally far from every other. Real embeddings
fall in between.

| 100k vectors, m=16, ef_construction=64 | HNSW build | index size | heap | exact scan, server p50 |
|---|---|---|---|---|
| clustered | 13.9 s | 195 MB | 157 MB | 37.6 ms |
| uniform | 36.6 s | 195 MB | 157 MB | 29.8 ms |

| ef_search | clustered recall@10 | clustered server p50 | uniform recall@10 | uniform server p50 |
|---|---|---|---|---|
| 10 | 0.912 | 0.47 ms | 0.010 | 0.67 ms |
| 20 | 1.000 | 0.44 ms | 0.026 | 1.11 ms |
| 40 | 1.000 | 0.41 ms | 0.068 | 2.03 ms |
| 100 | 1.000 | 0.70 ms | 0.132 | 4.21 ms |
| 200 | 1.000 | 1.97 ms | 0.246 | 8.61 ms |
| 400 | 1.000 | 5.74 ms | 0.392 | 16.32 ms |

- **HNSW vs exact.** On clustered data HNSW reaches recall 1.00 in 0.4–0.7 ms, against
  37.6 ms for an exact scan of 100k vectors: about 50–90× faster. The gap grows with corpus
  size, because an exact scan is O(n).
- **ef_search.** It buys recall with latency. The default of 100 is safely past the point
  where the real-embedding and clustered curves reach 1.0, and still costs only about 1 ms
  server-side. On real data, tune it with this sweep: lower it if latency matters more than
  the last 1% of recall.
- **Uniform data.** No ef_search helps much, because with no neighbourhood structure
  "nearest" is barely nearer than average. That's why recall has to be measured on the real
  embeddings, as the live-index sweep does, not assumed.
- **Size.** The HNSW index is larger than the raw vectors (195 MB vs 157 MB): that is the
  memory cost of the graph, and `halfvec` would halve both. The build is faster on clustered
  data because each insert converges sooner.
- **A bug the benchmark caught.** An earlier version reported recall 1.000 everywhere, and
  recall that *fell* as ef_search rose. psycopg 3 had server-side-prepared the query, and
  Postgres kept reusing the cached plan after `enable_indexscan` changed, so the "exact"
  baseline was really HNSW at ef_search 40. The script now uses unprepared statements and
  `EXPLAIN`-checks every mode before timing. The app sets
  `plan_cache_mode=force_custom_plan` for the same reason.

### Retrieval quality: keyword vs vector vs hybrid

28 labelled queries generated with the data (relevance = same city and the same or a related
job family; grade 2 = also the right seniority). Many queries have more than 10 relevant
jobs, so **oracle recall@10** (the best possible) is 0.730.

| mode | recall@10 | nDCG@10 |
|---|---|---|
| keyword | **0.268** | **0.483** |
| vector | 0.238 | 0.411 |
| hybrid, RRF k = 10 | 0.263 | 0.466 |
| hybrid, RRF k = 60 (default) | 0.246 | 0.448 |
| hybrid, RRF k = 200 | 0.239 | 0.439 |

**What the eval caught.** The first run scored keyword nDCG@10 at **0.152**. Every query
names a city and every relevant job is in that city, but the location column wasn't in
`search_tsv`. Migration 0002 added the raw location and `location_norm`, plus query-side
alias expansion. Keyword nDCG@10 went from 0.152 to 0.483, and hybrid (k=60) from 0.300 to 0.448.

**Reading the numbers honestly.**
- Keyword search wins here because the synthetic postings are generated from the same
  vocabulary as the queries: exact term overlap is unusually reliable. Real conversational
  queries ("someone to own our data pipelines") are where the vector retriever earns its
  place. Hybrid is the robust default when you don't know which retriever will win for a
  given query.
- Hybrid lands between the two because RRF gives the weaker retriever an equal vote. A
  smaller k (10) does best because it rewards agreement at the top of both lists.
- 28 synthetic queries with generated labels is a smoke test, not a benchmark. The script
  takes any labelled set (`--queries`), and a set of real queries is what should drive
  decisions such as RRF k or fusion weights.

Per-query numbers: [benchmarks/results/eval.json](benchmarks/results/eval.json).

---

## Limitations and next steps

- **Eval data.** The numbers above come from synthetic data. The next step is a set of real
  queries labelled by people, then click logs.
- **Query embedding latency** (14 ms p50 here, the largest single cost). Add an LRU cache,
  use ONNX/int8 or a GPU embedding service, and embed concurrently with the keyword SQL.
- **Keyword search at scale.** OR queries over common terms match many rows, and `ts_rank`
  scores all of them (no IDF, no early termination). Options: AND first, falling back to OR
  only when there are few hits; a stop-list for job-ad boilerplate; or a BM25 engine
  (ParadeDB `pg_search`, OpenSearch).
- **Selective filters.** Iterative scans help, but a filter that keeps 0.1% of rows still
  walks a lot of graph. Next: partial HNSW indexes per hot filter value, or partitioning.
- **Bigger index.** Use `halfvec` (half the size), or binary quantization with re-scoring.
  Build indexes `CONCURRENTLY`, and add read replicas for search. Set `STORAGE PLAIN` on
  `embedding` so vectors stay out of TOAST, and schedule `REINDEX CONCURRENTLY` for the GIN
  index.
- **Sync at scale.** Stream the snapshot in batches instead of holding it in memory, embed on
  GPU workers fed by a queue, and move from snapshots to change events (CDC/webhooks) for
  near-real-time freshness.
- **Re-ranker.** Replace the hand-set weights with learning to rank from impressions and
  clicks, and A/B test against the current weights.
- **API hardening.** Add auth, rate limiting, request IDs and structured logs (per-stage
  timings are already in `timings_ms`).

---

## Project layout

```
.
├── docker-compose.yml        db (pgvector 0.8.7-pg16), migrate (one-shot), api
├── Dockerfile                CPU torch, model baked in, non-root, healthcheck
├── alembic.ini, migrations/  0001 schema + indexes, 0002 location in search_tsv
├── src/jobsearch/
│   ├── config.py, db.py, models.py, domain.py, evaluation.py
│   ├── text/                 cleaning, normalize, skills, chunking, hashing
│   ├── embedding/            base (protocol), bge, fake
│   ├── ingest/               loader, sync, cli
│   ├── search/               filters, retrievers, hybrid (RRF), rerank, service
│   └── api/                  main (FastAPI), schemas, static/ (search page)
├── scripts/                  generate_jobs, ingest, sync, eval_retrieval, bench_latency
├── tests/unit, tests/integration
├── benchmarks/results/       saved benchmark and eval output behind the tables above
└── docs/DEPLOY.md            hosting on Railway and Neon
```
