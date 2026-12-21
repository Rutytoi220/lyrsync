# Multi-stage Dockerfile for lyrsync
# Build CPU image:  docker build -t lyrsync:cpu .
# Build GPU image:  docker build --build-arg INSTALL_ML=true -t lyrsync:gpu .

FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    git \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src/ ./src/

ARG INSTALL_ML=false
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

RUN if [ "$INSTALL_ML" = "true" ]; then \
        pip install ".[watch,ml]"; \
    else \
        pip install ".[watch]"; \
    fi

FROM python:3.12-slim AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

COPY --from=builder /opt/venv /opt/venv

VOLUME ["/music", "/data"]
ENTRYPOINT ["lyrsync"]
CMD ["scan", "/music", "--watch", "--formats", "lrc,elrc", "--db", "/data/state.db"]
