# Interview notes

For each build step: "Why this design" in three lines, then the questions an interviewer is
most likely to ask, with short answers. Measured numbers are in the README.

---

## Step 0 · Scaffold (pyproject, settings, Compose)

**Why this design**
- `pgvector/pgvector:0.8.7-pg16` is pinned, because a moving tag could change index behaviour under us; 0.8 is needed for iterative index scans.
- Every setting is a typed pydantic-settings field (`JOBSEARCH_*`), validated at startup: overlap < chunk size, top-n ≤ candidate pool.
- There is a separate `jobsearch_test` database, and integration tests skip themselves if Postgres is down.

**Q: Why Postgres + pgvector instead of a dedicated vector DB?**
A: The data is relational and filtered: salary, location, status. With pgvector, filters, full-text search, vectors and the sync all sit in one transactional store, so there's one system to run and nothing to keep consistent between two stores. A dedicated engine becomes worth it at hundreds of millions of vectors, or when we need features Postgres lacks, such as BM25 or distributed sharding.

**Q: Why host port 5433 and 127.0.0.1 in URLs?**
A: 5433 avoids clashing with a local Postgres. On Windows, `localhost` tries `::1` first and timed out before falling back to IPv4, which made the DB-down test skip take 10 s.

**Q: How do you keep tests fast without a GPU or the model?**
A: A deterministic hashing embedder implements the same `Embedder` protocol. Only one test loads the real bge model, and it skips if the model isn't cached.

---

## Step 1 · Schema and Alembic migration

**Why this design**
- The search tables carry the lifecycle: `content_hash`/`embed_hash` decide the work, and `status`/`expired_at` express removal without deleting history.
- The HNSW index (m=16, ef_construction=64, cosine) absorbs inserts all day. The GIN index sits on a stored generated tsvector, partial on `status = 'active'`.
- The migration is hand-written (autogenerate can't express the tsvector function or HNSW opclass). A drift test compares it to the ORM.

**Q: HNSW vs IVFFlat?**
A: IVFFlat clusters vectors around centroids learned at build time. In a constantly changing index those centroids go stale, recall drifts and you need periodic rebuilds. It also needs data present before you build it. HNSW inserts incrementally with stable recall and better speed/recall curves. The cost is roughly 2–3× more memory and slower builds. For a churning job index HNSW is the right default. IVFFlat wins when the data is static, memory is tight and rebuilds are cheap.

**Q: What do m and ef_construction do, and how did you pick them?**
A: `m` is the number of links per node: more links give better recall but a bigger graph and slower inserts. `ef_construction` is the candidate list size while inserting: higher gives a better graph but every insert pays for it. I kept 16/64 (the defaults) because the index takes writes constantly. Recall is tuned at query time with `hnsw.ef_search`, which costs nothing to change.

**Q: Why a partial GIN index, and what is the GIN pending list?**
A: Every search filters `status = 'active'`, so expired rows cost nothing to index or skip. `fastupdate` buffers new entries in an unsorted pending list that every query must scan. After a bulk sync the planner even chose a seq scan until I ran `gin_clean_pending_list`. The sync now flushes the list and ANALYZEs after writing.

---

## Step 2 · Text processing (cleaning, dedup key, hashes, chunking, skills)

**Why this design**
- Cleaning is defensive: it handles double-escaped HTML, NFKC, zero-width characters, and block tags turned into line breaks. The dedup key normalizes abbreviations, legal suffixes and city aliases, and keeps `C++`/`C#` distinct.
- Two hashes separate "the row changed" (`content_hash`, all fields) from "the embedded text changed" (`embed_hash`, which covers text, model name and chunk config).
- Chunks are cut by the model's own tokenizer at 256 tokens with 32 overlap, snapped to word starts, and each chunk carries a "title | company | location" header.

**Q: Why 256 tokens with 32 overlap?**
A: bge-small was trained on passages up to 512 tokens, but retrieval quality drops for long, multi-topic passages. 256 tokens covers one section of a job post (responsibilities, requirements). Overlap of 32 (12.5%) keeps a sentence cut at a boundary retrievable from either side. More overlap means more vectors to store and embed for little gain. Each chunk repeats the header, so a requirements chunk still knows which job it belongs to.

**Q: Why two hashes?**
A: Most feed updates touch metadata such as salary or dates, and they shouldn't cost a re-embed, which is the most expensive step. `content_hash` decides the cheap UPDATE. `embed_hash` decides the expensive re-embed. Because it includes the model name and chunk settings, switching models re-embeds everything automatically.

**Q: How does dedup avoid merging different jobs?**
A: The key is normalized title + company + city, and the normalization is deliberately conservative. `C++` and `C#` survive punctuation removal, "company" isn't stripped as a legal suffix, and a different city is a different job. When duplicates collide, the latest `posted_at` wins.

---

## Step 3 · Embedder

**Why this design**
- A small `Embedder` protocol (`embed_passages`, `embed_query`, `tokenizer`) has two implementations: bge-small, and a deterministic hashing fake for tests.
- The bge query instruction prefix is applied to queries only, and vectors are L2-normalized so cosine is a dot product.
- The model loads once per process. A lock serializes calls, because the HF fast tokenizer isn't thread-safe ("Already borrowed").

**Q: Why bge-small-en-v1.5?**
A: It's strong on retrieval benchmarks for its size: 33M params, 384 dims, so the vectors are small and it runs on CPU. A larger model would make vectors 2–3× bigger and CPU embedding several times slower. I'd revisit with a domain-tuned model or a bigger one once labelled data shows the gain is worth it.

**Q: Why the asymmetric query instruction?**
A: bge was trained with a prefix on short queries, but not on passages, for query→passage retrieval. Leaving it off lowers retrieval quality. Adding it to passages would be wrong.

**Q: Why a lock around the model in a threaded server?**
A: FastAPI runs sync endpoints in a thread pool, and the Rust tokenizer panics with "Already borrowed" on concurrent use. The lock costs little because torch already uses all cores for one batch. To scale, add processes or replicas rather than threads.

---

## Step 4 · Ingestion pipeline and data generator

**Why this design**
- The CSV loader rejects bad rows with a line number and reason instead of failing the batch. It merges duplicates and extracts skills from the text as well as the feed's skills column.
- A seeded generator produces a realistic messy feed (HTML, spelling variants, planted duplicates, bad rows) plus a second snapshot with known differences and labelled queries, so every number is checkable.
- Ingest and sync share one code path. Ingest is just a sync that doesn't expire anything.

**Q: Why not stop on the first bad row?**
A: Feeds are dirty, and one bad row shouldn't block 10k good ones. Each rejected row is reported with its line and reason so the feed owner can fix it. If the rejection rate spikes, that should alert.

**Q: How do you keep embedding fast?**
A: Batching (64 per forward pass), embedding only new or changed chunks, and binary COPY for the writes. On CPU the model is still the bottleneck at about 30 chunks/s (1,500 jobs ingest in 52 s). In production, embedding runs on GPU workers or an embedding service, and the CPU cost per job only matters for the re-embed budget.

**Q: Why a synthetic generator?**
A: A ground truth I control. It plants exactly 30 duplicates, 5 bad rows, and known new/changed/expired counts, so the tests and the README can state exact expected numbers. The cost is that templated text flatters keyword search, which I call out in the eval.

---

## Step 5 · Incremental sync

**Why this design**
- Three phases: read the DB state, embed with no transaction open, then write everything in one short transaction. Readers never see half a sync, and no lock is held during the slow model calls.
- Classification by hash: unchanged rows get zero writes (proven with `xmin`), metadata-only changes skip the model, and missing jobs are expired per source.
- An expiry guard refuses a snapshot that would expire more than 50% of a source's active jobs, which is what a truncated feed file looks like.

**Q: How do you prove unchanged rows aren't re-embedded?**
A: The test syncs the same batch twice. It asserts the fake embedder received zero texts, and that every job and chunk row's `xmin` (the id of the transaction that last wrote the row) is identical. So the rows weren't even rewritten, not just left logically unchanged.

**Q: Freshness vs cost: how often would you sync?**
A: A no-op sync costs one indexed SELECT and zero writes (0.2 s for 1.5k jobs here). Cost scales with changes, not with corpus size. So the cadence is set by how fast postings go stale for users (hourly is typical). Re-embedding only happens for changed text. For near-real-time, switch from snapshots to a change stream (CDC or webhooks) feeding the same classify/embed/write path.

**Q: Why expire instead of delete, and why delete the chunks?**
A: The job row is kept for history, analytics and reactivation if it's reposted. Its chunks are deleted so the HNSW graph only holds searchable vectors, and a reposted job gets re-embedded. Expiry is scoped to the sources in the batch, so a feed-A snapshot never expires feed-B jobs.

---

## Step 6 · Retrieval: keyword, vector, hybrid (RRF), filters

**Why this design**
- Keyword search uses `ts_rank` over a weighted tsvector (title A, skills B, company and location C, description D). It uses OR semantics, because conversational queries rarely contain every term.
- Vector search takes the nearest chunks via HNSW, then the best chunk per job, then the top k jobs, with `ef_search` and iterative scans so filters don't silently starve results.
- Hybrid uses Reciprocal Rank Fusion with a configurable k (default 60): it fuses ranks, not incomparable scores.

**Q: RRF vs a weighted sum of scores?**
A: `ts_rank` and cosine similarity are on different, query-dependent scales, so a weighted sum needs per-query normalization and tuned weights that drift when the corpus or model changes. RRF only uses ranks (score = Σ 1/(k + rank)), has a single robust parameter and needs no labels. The cost is that it ignores how confident each retriever is. With enough labels, a learned or weighted fusion can beat it. On my synthetic set, a smaller k (10) did best because it rewards agreement at the top.

**Q: How do filters interact with HNSW?**
A: HNSW finds nearest neighbours first, and a WHERE clause applied afterwards can throw most of them away. With selective filters you'd get fewer than k results. pgvector 0.8's `hnsw.iterative_scan = relaxed_order` keeps walking the graph until enough rows pass the filter, and the outer query re-sorts. For very selective filters (one small city), partial indexes or partitioning are the next step.

**Q: Why did keyword beat vector on your eval, and what did the eval catch?**
A: It caught a real gap: location wasn't in the tsvector, so "ETL jobs in Pune" couldn't distinguish cities. Migration 0002 added the raw and canonical location, plus query-side alias expansion (Bengaluru → bangalore), and keyword nDCG@10 went from 0.15 to 0.48. Keyword then edges out vector because synthetic postings reuse the exact vocabulary of the queries. On real conversational queries, vector usually wins, and hybrid is the safe default when you can't know per query.

---

## Step 7 · Personalized re-ranker

**Why this design**
- It's a transparent weighted sum: relevance (retrieval score / best) 0.50, skill overlap 0.25, location 0.10, recency 0.10 (14-day half-life), experience fit 0.05.
- It re-ranks only the top 50 candidates, so retrieval sets recall and personalization only reorders. Weights come from settings and can be overridden per request.
- Every result carries an explanation string with the value of each term, e.g. "skills 2/4 (python, sql); posted 14 days ago (recency 0.50)".

**Q: Why a hand-weighted linear model and not learning to rank?**
A: There are no click logs yet. A linear model is explainable, debuggable and safe to tune by hand, and the explanation string falls out of it naturally. Once we log impressions and clicks, the same features feed a LambdaMART/LTR model, and the hand weights become the baseline in an A/B test.

**Q: Why recency decay with a half-life instead of a cutoff?**
A: A cutoff makes a 13-day-old and a 15-day-old job differ wildly. Exponential decay (0.5^(age/14)) is smooth, has one interpretable parameter, and never fully removes a strong match.

**Q: How do you stop personalization from overriding relevance?**
A: Relevance carries half the weight, only retrieved candidates are re-ranked, and skill overlap is divided by the job's skill count, so long skill lists can't win on volume. The explanation string makes any bad override visible in debugging.

---

## Step 8 · API

**Why this design**
- `GET /search` takes the query, mode, filters, profile and weight overrides. Every response carries per-signal scores, ranks from each retriever, the best passage and the explanation.
- Endpoints are sync, so the thread pool runs them. The query embedding is CPU-bound, and async would only block the event loop.
- `create_app()` takes injected settings, embedder and engine. The lifespan loads the model once, and `/health` returns 503 when the database is down.

**Q: Why GET and not POST for search?**
A: Search is a safe, idempotent read: GET responses can be cached and URLs can be shared and logged. POST becomes appropriate if the profile grows too big for a URL, or carries data that shouldn't appear in access logs.

**Q: Why is the embedding done before opening a DB session?**
A: The embedding is the slowest step (14 ms p50 in the container, much more under load). Holding a pooled connection during that time would cap concurrency at the pool size for no reason.

**Q: What would you add before production?**
A: Auth and rate limiting, a query-embedding LRU cache (repeated queries are common), request IDs and structured logs with per-stage timings (already in `timings_ms`), and a timeout on the vector stage.

---

## Step 9 · Benchmarks and evaluation

**Why this design**
- Latency is measured per stage (embed, keyword SQL, vector SQL, fetch, rerank) with p50/p95, so the bottleneck is visible. Here it is the query embedding (14 of 32 ms for hybrid).
- Recall vs `ef_search` is measured against exact search on the live index and on 100k synthetic vectors, bracketed between clustered (easy) and uniform (worst case) data.
- The eval reports recall@10 and nDCG@10 (gain 2^g − 1) with an oracle recall ceiling, and compares RRF k values.

**Q: Why report oracle recall?**
A: When a query has 30 relevant jobs, recall@10 can be at most 10/30. The oracle shows the ceiling, so 0.27 against a ceiling of 0.73 reads correctly.

**Q: Why nDCG and recall together?**
A: Recall@10 asks whether we found the relevant jobs. nDCG@10 asks whether the best ones are at the top, with graded relevance. A conversational agent shows a handful of results, so nDCG matters more.

**Q: Why did the planner use a seq scan for vectors on your dataset?**
A: At 1.5k vectors an exact scan is cheaper than walking the graph, and the planner is right to choose it. The HNSW tests and the 100k benchmark show the index being chosen once the table is big enough.

**Q (bonus): Tell me about a bug your benchmarks found.**
A: The first 100k sweep showed recall *falling* as ef_search rose, which is impossible against a true exact baseline. psycopg 3 server-side-prepares a statement after 5 executions, and Postgres reuses a prepared plan even after `enable_indexscan` changes. My "exact" queries were HNSW at the default ef_search of 40. Two fixes followed. The benchmark now uses unprepared statements and asserts the plan with EXPLAIN. The app sets `plan_cache_mode=force_custom_plan`, so a search query is never served by a generic plan that knows neither the vector nor the LIMIT.

---

## Step 10 · Packaging (Docker, Compose, README)

**Why this design**
- The image uses CPU-only torch (avoiding gigabytes of CUDA) and bakes the model in with `HF_HUB_OFFLINE=1`: no network at startup, and every replica runs the same weights.
- Migrations run in a one-shot `migrate` service that `api` waits on (`service_completed_successfully`), so replicas never race to migrate.
- Dependencies are installed against `requirements.lock` as constraints, in a cached layer separate from the code. The container runs as a non-root user with a healthcheck.

**Q: Why not run `alembic upgrade` in the API's entrypoint?**
A: With N replicas, N processes would race to run the same DDL, and a failed migration would crash-loop every replica. A single migration job gates the rollout, and in Kubernetes that becomes a Job or init step.

**Q: One uvicorn worker per container?**
A: Each worker loads its own copy of the model (about 130 MB) and uses all cores for inference. Scaling by container replicas keeps memory predictable and lets the orchestrator handle health and restarts.

**Q: How would this scale to 10M jobs?**
A:
- Use `halfvec` (half the index size) or binary quantization with re-scoring.
- Move embedding onto GPU workers fed by a queue, and stream syncs in batches.
- Partition by region or status for selective filters.
- Add read replicas for search.
- Build HNSW `CONCURRENTLY`.
- Past that, evaluate a dedicated engine (OpenSearch/Vespa) for BM25 and sharding.

---

## Step 11 · Search page and hosting (Cloud Run, Neon)

**Why this design**
- The page is plain HTML, CSS and JavaScript served by the API container. One thing to deploy, no build step, and no CORS because the page and the API share an origin.
- Cloud Run and Neon both shut down when idle, so a demo costs nothing at rest. They sit in the same area because a search makes several sequential database round trips.
- The database password lives in Secret Manager, readable only by the service account the app runs as. It is never in the image or the repository.

**Q: Why not React?**
A: The page is one form and one list. A framework would add a build, a second deployment or a bundling step, and dependencies to maintain. I'd switch when the page needs shared state across several views.

**Q: Job descriptions come from outside feeds. How do you stop script injection?**
A: Two layers. The page writes feed text only with `textContent`, never as HTML, and a test enforces that. The Content-Security-Policy header allows scripts only from our own origin, so injected markup would not run either.

**Q: What surprised you when deploying?**
A: I limited the container to Cloud Run's size (1 CPU) before deploying, and search went from 32 ms to about 600 ms. PyTorch had started 8 threads for one CPU. Setting `OMP_NUM_THREADS=1` brought it to 51 ms. I set it in the deploy command and not in the image, because ingestion uses the same image and wants every core.

**Q (bonus): Why does the app refuse Neon's pooled connection string?**
A: The app sends `plan_cache_mode` as a startup parameter, and Neon's PgBouncer pooler rejects parameters it doesn't know. The app already keeps its own pool of 10 connections, so it connects directly.
