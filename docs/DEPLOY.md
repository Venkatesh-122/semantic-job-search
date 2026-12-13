# Putting the service online

The database runs on **Neon** (managed Postgres with pgvector) and the app runs on **Railway**
(one container that serves both the search page and the API). Neither asks for a payment card.

```
Browser ──HTTPS──► Railway, US East (Virginia) ──► Neon Postgres, AWS us-east-1 (Virginia)
                   page + API + bge model           jobs + vectors
                                                          ▲
                your computer: migrations and data load ──┘  (once)
```

Keep both in Virginia. A hybrid search makes about ten database round trips one after another, so
the distance between app and database is paid ten times per search. From a laptop 300 ms away from
Neon, one search took about 3 seconds, and 37 ms of that was the model.

You need: this repository with Docker running, the same repository on GitHub, a Neon account and a
Railway account.

## 1. Create the database

1. Sign up at [neon.com](https://neon.com) and click **New Project**. Choose the region
   **AWS US East 1 (N. Virginia)**. Postgres 16 and 18 both work: the test suite was run on both,
   and on 18 only the test that checks for version 16 fails.
2. Open **Connect** and turn **Connection pooling off**. Copy the connection string. Its host
   name must not contain `-pooler`: the app sets `plan_cache_mode` as it connects, and Neon's
   pooler rejects that.
3. In the repository folder, create a file named `.env.hosted` with this one line. Git ignores
   the file, because the string contains the database password. Use no quotes or spaces. Anything
   extra that Neon puts at the end, such as `&channel_binding=require`, can stay.

   ```
   JOBSEARCH_DATABASE_URL=postgresql://USER:PASSWORD@HOST/neondb?sslmode=require
   ```

## 2. Create the tables and load the jobs

In PowerShell, from the repository folder:

```powershell
docker compose build
.\.venv\Scripts\python.exe scripts/generate_jobs.py --jobs 1500
docker run --rm --env-file .env.hosted jobsearch-api:local alembic upgrade head
docker run --rm --env-file .env.hosted -v "${PWD}/data:/app/data:ro" jobsearch-api:local python scripts/ingest.py data/jobs_v1.csv
docker run --rm --env-file .env.hosted -v "${PWD}/data:/app/data:ro" jobsearch-api:local python scripts/sync.py data/jobs_v2.csv
```

The second line dates the made-up postings relative to today. The last line should report 75 new,
120 changed and 60 expired jobs, which leaves 1,515 active. Against Neon, the first load took
71 seconds and the second 22. The database ends up at 22 MB.

## 3. Deploy on Railway

1. Sign up at [railway.com](https://railway.com) **with GitHub**. Railway uses the GitHub account to
   verify you. An unverified account is put on a *Limited Trial* with restricted outbound network
   access, which may stop the app from reaching Neon. [railway.com/verify](https://railway.com/verify)
   starts the check again.
2. Click **New Project**, choose the **GitHub repo** option and pick `semantic-job-search`. If it
   isn't listed, give Railway access to the repository when GitHub asks.
3. Choose **Add variables**, not *Deploy Now*. In the service's **Variables** tab open the **RAW
   Editor** and paste these three lines. The first is the line from `.env.hosted`.

   ```
   JOBSEARCH_DATABASE_URL=postgresql://USER:PASSWORD@HOST/neondb?sslmode=require
   PORT=8000
   OMP_NUM_THREADS=1
   ```

4. In the service's **Settings**, set the region to **US East (Virginia)** and the healthcheck path
   to `/health`.
5. Click **Deploy**. Railway finds the `Dockerfile` by itself. The first build downloads PyTorch and
   the model, so allow several minutes.
6. In **Settings > Networking > Public Networking**, click **Generate Domain**. If it asks for a
   port, enter `8000`. That address is the public link.

| setting | why |
|---|---|
| `PORT=8000` | the port uvicorn listens on in the Dockerfile; Railway sends traffic and health checks there |
| `OMP_NUM_THREADS=1` | one PyTorch thread for one CPU; see the measurements below |
| healthcheck `/health` | a deploy goes live only when the app is up and can reach the database |

To hide the password from the dashboard as well, open the menu next to the variable and choose
**Seal**. A sealed value can be replaced but not read again.

## 4. Check it

- `YOUR_LINK/health` should show `"status": "ok"` and 1,515 active jobs.
- `YOUR_LINK/` is the search page and `YOUR_LINK/docs` the API reference.
- `timings_ms` in a `/search` response shows how long each stage takes. If `keyword_ms` and
  `vector_ms` are in the hundreds, the app and the database are probably in different regions.

## Costs and limits

| | free allowance | when it runs out |
|---|---|---|
| Neon | 1 GB storage, 100 compute-hours a month | the database pauses until next month; no charge |
| Railway, first 30 days (trial) | 5 USD of usage, 1 GB of memory | the service stops until you switch to the Free plan |
| Railway, afterwards (Free plan) | 5 USD of usage a month, 1 vCPU and 0.5 GB of memory | the service stops until next month; no charge |

Railway charges memory at 10 USD per GB per month. The app uses about 0.4 GB, so even running
all month it costs about 4 USD, inside the allowance.

**After 30 days** the trial ends and the service stops. Choose the Free plan on
[the plans page](https://railway.com/workspace/plans) and deploy again. Two things change:

- The service sleeps after 5 to 10 quiet minutes. The first visit then waits for it to start and may
  show a 502 error once; reloading fixes it.
- Railway picks the region. If it is not Virginia, every search gets slower by about ten times the
  distance to Neon.

There is no login and no rate limit. The API only reads, every posting is made up, and neither
service has a card to charge, so the worst that heavy traffic can do is use up the month's allowance.

## What was measured before deploying

The same image with the Free plan's limits (`--cpus 1 --memory 512m`, no swap) on the laptop from the
README's benchmarks, next to a local database:

| | result |
|---|---|
| container start to first healthy response | 8 to 14 s |
| hybrid search, `OMP_NUM_THREADS=1` | 77 ms median over 10 searches |
| 30 searches, 5 at a time | all succeeded in 1.2 s |
| memory afterwards | 402 MB of 512 MB |

The thread setting matters. In an earlier run with 1 CPU and 2 GB, a search took 609 ms with
PyTorch's default of 8 threads, which took turns on the one CPU, and 51 ms with one thread. The
setting is a hosting variable and not part of the Dockerfile, because ingestion runs from the same
image and does benefit from more cores.

Render's free plan was the other candidate. With its 0.1 CPU the app needed 196 s to start and about
700 ms per search, and it has to start again after every 15 quiet minutes.

### What the live service does

Measured on 12 December 2026 on Railway's trial, with app and database both in Virginia:

| | median | slowest |
|---|---|---|
| embed the query | 47 ms | 69 ms |
| keyword search | 17 ms | 27 ms |
| vector search | 16 ms | 25 ms |
| whole search, on the server | 91 ms | 125 ms |

These are 20 searches one at a time. The very first search after a start took 1 second. Another 30
searches, 5 at a time, all succeeded in 5.2 s, with a server median of 76 ms. The laptop saw about 700 ms per
search, because each measurement opened a new connection to the other side of the world.

## Later

**Deploy a change:** push to GitHub. Railway builds and deploys the connected branch. If a change adds
a migration, run the `alembic` command from step 2 first.

**Refresh the jobs:** generate new data and sync it (the generator and the `sync.py` command from
step 2).

**Take it down:** delete the project in Railway, then the one in Neon.

## If something fails

| symptom | likely cause |
|---|---|
| `unsupported startup parameter` | the connection string is the pooled one; use the host without `-pooler` |
| the build succeeds but the healthcheck fails | a variable is missing or misspelled, or the account is on the Limited Trial and cannot reach Neon; the deploy log says which |
| `Application failed to respond` | `PORT` is not set to 8000, or the domain points to another port |
| `/health` returns 503 | the database URL is wrong or Neon's monthly allowance is used up |
| the first visit after a quiet spell is slow or shows 502 | Railway is starting the container and loading the model; reload |
| the container restarts and the log ends with `Killed` | it ran out of memory |
