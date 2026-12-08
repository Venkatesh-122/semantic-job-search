# Search API image: FastAPI + bge-small-en-v1.5 on CPU, model baked in.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/hf \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app

# 1. CPU-only torch. The default PyPI wheel bundles CUDA libraries (several GB) that a CPU
#    service never loads. Same version as requirements.lock (2.15.0 matches 2.15.0+cpu).
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0

# 2. Dependencies, pinned by the lock file used as constraints: only what pyproject asks for
#    gets installed (no pytest/ruff), at the tested versions. A stub package lets this layer
#    stay cached while only the source code changes.
COPY pyproject.toml requirements.lock ./
RUN mkdir -p src/jobsearch && touch src/jobsearch/__init__.py \
    && pip install --constraint requirements.lock . \
    && pip uninstall -y jobsearch && rm -rf src build

# 3. The model is part of the image: no download at startup, no Hugging Face outage in the
#    request path, and every replica runs exactly the same weights.
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('${EMBEDDING_MODEL}')"
ENV HF_HUB_OFFLINE=1 \
    JOBSEARCH_EMBEDDING_MODEL=${EMBEDDING_MODEL}

# 4. The code.
COPY src ./src
RUN pip install --no-deps . && rm -rf build
COPY alembic.ini ./
COPY migrations ./migrations
COPY scripts ./scripts

RUN useradd --create-home --uid 10001 app
USER app

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

# One worker per container: each worker holds its own copy of the model (~130 MB), so scale
# with replicas. Migrations run in a separate one-shot container (see docker-compose.yml).
CMD ["uvicorn", "jobsearch.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
