FROM python:3.12-slim AS base

ARG INSTALL_PLAYWRIGHT=true
ARG PRELOAD_FASTEMBED=false
ARG FASTEMBED_MODEL=BAAI/bge-small-en-v1.5

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PLAYWRIGHT_BROWSERS_PATH=/ms-playwright \
    HOME=/tmp \
    XDG_CONFIG_HOME=/tmp/.config \
    XDG_CACHE_HOME=/tmp/.cache \
    DATA_DIR=/data \
    SNAPSHOT_DIR=/data/snapshots \
    MANIFEST_DB_PATH=/data/manifest.sqlite3 \
    FASTEMBED_CACHE_PATH=/data/models \
    SOURCES_CONFIG_PATH=/app/config/sources.yaml

WORKDIR /app

# Minimal OS utilities & runtime deps
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libstdc++6 \
        libgomp1 \
        libatomic1 \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency manifest first for better layer caching
COPY pyproject.toml README.md /app/
COPY src /app/src
COPY config /app/config

# Install package and runtime dependencies
RUN pip install --upgrade pip && pip install .

# Optionally install Playwright Chromium for JS-rendered Indian bank pages
RUN if [ "$INSTALL_PLAYWRIGHT" = "true" ]; then \
        mkdir -p /ms-playwright && \
        playwright install --with-deps chromium && \
        chmod -R a+rx /ms-playwright; \
    fi

# Optionally pre-download FastEmbed ONNX model for air-gapped execution
RUN mkdir -p /data/snapshots /data/models && \
    if [ "$PRELOAD_FASTEMBED" = "true" ]; then \
        python -c "from fastembed import TextEmbedding; list(TextEmbedding(model_name='${FASTEMBED_MODEL}', cache_dir='/data/models').embed(['warmup']))"; \
    fi

# Run as non-root user
RUN useradd --create-home --shell /bin/bash appuser && \
    chown -R appuser:appuser /app /data

USER appuser

ENTRYPOINT ["kmb-extract"]
CMD ["--help"]
