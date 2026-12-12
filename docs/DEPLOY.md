# Putting the service online

The database runs on **Neon** (managed Postgres with pgvector) and the app runs on
**Google Cloud Run** (one container that serves both the search page and the API). Both shut
down when nobody is using them, so a demo stays inside the free allowances.

```
Browser ──HTTPS──► Cloud Run, us-east4 ──► Neon Postgres, AWS us-east-1
                   page + API + bge model   jobs + vectors
                                                  ▲
        your computer: migrations and data load ──┘  (once)
```

Both are in Northern Virginia on purpose. A hybrid search makes several database round trips
one after another, so the distance between app and database is paid several times per search.

You need: this repository with Docker running, a Neon account, and a Google Cloud account.
Google asks for a payment card when you sign up.

## 1. Create the database

1. Sign up at [neon.com](https://neon.com) and create a project: **Postgres 16**, region
   **AWS US East 1 (N. Virginia)**.
2. Open **Connect** and turn **Connection pooling off**. Copy the connection string. Its host
   name must not contain `-pooler`: the app sets `plan_cache_mode` as it connects, and Neon's
   pooler rejects that.
3. In the repository folder, create a file named `.env.hosted` with this one line. Git ignores
   the file, because the string contains the database password.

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
120 changed and 60 expired jobs, which leaves 1,515 active.

## 3. Create the Google Cloud project

1. Sign up at [console.cloud.google.com](https://console.cloud.google.com) and create a project.
2. Create a budget alert under **Billing > Budgets & alerts**, for example for 5 USD. It sends
   an email. It does not stop spending.
3. Open **Cloud Shell** (the terminal icon at the top right). It is a free terminal in the
   browser with `gcloud` and `git` already installed and signed in.

The remaining commands are for Cloud Shell. Replace `YOUR_PROJECT_ID` first.

```bash
gcloud config set project YOUR_PROJECT_ID
export PROJECT=$(gcloud config get-value project)
export NUMBER=$(gcloud projects describe $PROJECT --format='value(projectNumber)')
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com
gcloud projects add-iam-policy-binding $PROJECT --member=serviceAccount:$NUMBER-compute@developer.gserviceaccount.com --role=roles/run.builder --condition=None
```

The last command lets Cloud Build build the image. It can take a couple of minutes to apply.

## 4. Store the database password

Run the first line, paste the connection string (only the part after `JOBSEARCH_DATABASE_URL=`)
and press Enter. Nothing is shown while you paste.

```bash
read -rs DB_URL
```

```bash
printf %s "$DB_URL" | gcloud secrets create jobsearch-database-url --data-file=-
gcloud iam service-accounts create jobsearch-run
gcloud secrets add-iam-policy-binding jobsearch-database-url --member=serviceAccount:jobsearch-run@$PROJECT.iam.gserviceaccount.com --role=roles/secretmanager.secretAccessor
```

The app runs as `jobsearch-run`, an account that can read this one secret and nothing else.

## 5. Deploy

```bash
git clone https://github.com/Venkatesh-122/semantic-job-search.git && cd semantic-job-search
gcloud run deploy semantic-job-search --source . --region us-east4 --port 8000 --cpu 1 --memory 2Gi --max 1 --concurrency 10 --cpu-boost --set-env-vars OMP_NUM_THREADS=1 --service-account jobsearch-run@$PROJECT.iam.gserviceaccount.com --set-secrets JOBSEARCH_DATABASE_URL=jobsearch-database-url:1 --allow-unauthenticated
```

Answer `Y` if it asks to create a repository for the image. The first build downloads PyTorch and
the model, so allow several minutes. The command ends by printing the **Service URL**, which is
the public link.

| setting | why |
|---|---|
| `--max 1` | one small container at most, which bounds what heavy traffic can cost |
| `--concurrency 10` | equals the size of the app's database connection pool (5 + 5) |
| `--memory 2Gi` | room above the 414 MB measured under load; the 512 MiB default is too tight |
| `OMP_NUM_THREADS=1` | one PyTorch thread for one CPU; see the rehearsal below |
| `--port 8000` | the port uvicorn listens on in the Dockerfile |

### What a local rehearsal measured

The same image, limited to 1 CPU and 2 GB with Docker (`--cpus 1 --memory 2g`) on the laptop from
the README's benchmarks, next to a local database:

| | result |
|---|---|
| container start to first healthy response | 8 s |
| memory after 100 searches, 10 at a time | 414 MB |
| hybrid search, default threads | 609 ms |
| hybrid search, `OMP_NUM_THREADS=1` | 51 ms |

By default PyTorch started 8 threads, which then took turns on one CPU. The setting belongs in the
deploy command and not in the Dockerfile, because ingestion runs from the same image and does
benefit from more cores. Cloud Run's own numbers will differ: its CPUs are not this laptop's, and
a cold start also has to fetch the image.

## 6. Check it

- `SERVICE_URL/health` should show `"status": "ok"` and 1,515 active jobs.
- `SERVICE_URL/` is the search page and `SERVICE_URL/docs` the API reference.
- `timings_ms` in a `/search` response shows how long each stage takes. If `keyword_ms` and
  `vector_ms` are in the hundreds, the app and the database are probably in different regions.

## Later

**Deploy a change:** push to GitHub, then in Cloud Shell run `git pull` in the repository folder
and repeat the `gcloud run deploy` command. If a change adds a migration, run the `alembic`
command from step 2 first.

**Refresh the jobs:** generate new data and sync it (the generator and the `sync.py` command from
step 2).

**Take it down:** `gcloud run services delete semantic-job-search --region us-east4`, then delete
the project in Neon.

## Costs and limits

| | free allowance | when it runs out |
|---|---|---|
| Neon | 1 GB storage, 100 compute-hours a month | the database pauses until next month; no charge |
| Cloud Run | 2 million requests, 180,000 vCPU-seconds and 360,000 GB-seconds a month | usage is billed |

At 1 vCPU and 2 GB, Cloud Run's allowance is about 50 hours a month of time spent answering
requests. Time spent idle is free. New Google accounts start with a 90-day trial, and the card is
not charged during it. **When the trial ends, Google stops the service unless you have upgraded to
a paid account.** The free allowance continues after upgrading.

There is no login and no rate limit. The API only reads, and every posting is made up, so
the exposure is cost: `--max 1` bounds it and the budget alert reports it.

## If something fails

| symptom | likely cause |
|---|---|
| `unsupported startup parameter` | the connection string is the pooled one; use the host without `-pooler` |
| the build fails with a permission error | the `roles/run.builder` grant has not applied yet; wait two minutes and deploy again |
| the revision fails and the log says `Permission denied on secret` | the secret binding in step 4 is missing |
| `/health` returns 503 | the database URL is wrong or Neon's monthly allowance is used up |
| the first visit after a quiet spell is slow | Cloud Run is starting the container and loading the model |
