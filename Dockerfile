# syntax=docker/dockerfile:1
# Targets:  app   API or dashboard; data and models are mounted (docker-compose.yml)
#           demo  self-contained portfolio demo with generated data (default; Hugging Face Spaces)
FROM python:3.15-slim AS app

# libgomp1: XGBoost and scikit-learn. curl: health checks.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Hugging Face Spaces runs containers as uid 1000
RUN useradd --create-home --uid 1000 proofcell && mkdir -p /app && chown proofcell /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 UV_SYSTEM_PYTHON=1 UV_NO_CACHE=1 HF_HOME=/tmp/hf
WORKDIR /app

# Dependencies first, so a source change does not reinstall them
COPY pyproject.toml README.md ./
RUN mkdir -p src/proofcell && echo '__version__ = "0"' > src/proofcell/__init__.py && uv pip install -e ".[app]"

COPY --chown=proofcell . .
RUN uv pip install --no-deps -e . && mkdir -p data models logs reports/metrics reports/figures && chown -R proofcell /app
USER proofcell

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD curl -fsS http://127.0.0.1:8000/health || exit 1
CMD ["proofcell", "serve", "--host", "0.0.0.0"]


FROM app AS demo
# Everything the demo needs is produced here from seeds and pinned, checksum-verified downloads.
RUN proofcell models download-ocr && proofcell models download-text
RUN proofcell data generate && proofcell anomaly train --rebuild && proofcell rag index
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s CMD curl -fsS http://127.0.0.1:7860/_stcore/health || exit 1
CMD ["bash", "docker/start-demo.sh"]
