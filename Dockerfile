# Core runtime image: ingestion, LightGBM pipeline and reporting.
# The deep-learning extra (torch/neuralforecast) is deliberately excluded to
# keep the image small; add `--extra dl` to the sync below if you need N-HiTS.
FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1     PYTHONDONTWRITEBYTECODE=1     UV_LINK_MODE=copy     UV_COMPILE_BYTECODE=1     UV_PROJECT_ENVIRONMENT=/usr/local

# libgomp1 provides the OpenMP runtime that LightGBM links against.
RUN apt-get update     && apt-get install -y --no-install-recommends libgomp1 ca-certificates     && apt-get clean     && find /var/lib/apt/lists -mindepth 1 -delete

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# Dependency layer first, so that editing source does not reinstall the world.
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --locked --no-dev

ENTRYPOINT ["loadforecast"]
CMD ["--help"]
