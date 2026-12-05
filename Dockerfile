# Reproducible runtime: pinned interpreter image + fully pinned lockfile.
FROM python:3.12.10-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements.lock .
RUN pip install --no-deps -r requirements.lock

COPY pyproject.toml README.md ./
COPY src ./src
COPY tests ./tests

RUN mkdir -p /app/results

# Default: full benchmark on held-out sample data (~30 s). Tests: see Makefile.
CMD ["python", "-m", "mm.run", "--out", "/app/results"]
