FROM python:3.13-slim-bookworm AS base

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        openssh-client \
        git \
        build-essential \
        gcc \
        g++ \
        python3-dev \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

COPY . /app

RUN mkdir -p /app/.results_cache

# `uv sync` resolves the workspace's deps AND installs the root project — which is
# now the viva_island_biogeography simulator package itself (the repo was un-split,
# so the package is no longer pulled in as the separate viva-island-biogeography-sim
# dependency). The container runs `vivarium-workbench serve` and studies reference
# composites by dotted path (viva_island_biogeography.*), so the package MUST be
# importable: do NOT pass --no-install-project. `--extra workspace` brings the
# framework the server needs. Run AFTER the full COPY so [tool.uv.sources] entries
# pointing at paths inside the workspace resolve.
RUN uv sync --extra workspace

EXPOSE 9863

CMD ["uv", "run", "vivarium-workbench", "serve", "--workspace", "/app", "--host", "0.0.0.0", "--port", "9863"]