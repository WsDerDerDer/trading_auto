# syntax=docker/dockerfile:1
# Multi-stage, non-root container image for exbot (P2-09)

FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.lock pyproject.toml ./
RUN pip install --upgrade pip && \
    pip install -r requirements.lock

COPY src ./src
RUN pip install --no-deps .


FROM python:3.11-slim AS runtime

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    EXBOT_HEALTH_HOST=127.0.0.1 \
    EXBOT_HEALTH_PORT=9108

RUN groupadd --gid 10001 exbot && \
    useradd --uid 10001 --gid exbot --create-home --shell /usr/sbin/nologin exbot

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --chown=exbot:exbot configs ./configs
COPY --chown=exbot:exbot src ./src

RUN mkdir -p /app/data /app/logs /app/state /app/reports && \
    chown -R exbot:exbot /app/data /app/logs /app/state /app/reports

USER exbot

EXPOSE 9108

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.environ.get('EXBOT_HEALTH_PORT', '9108'); urllib.request.urlopen(f'http://127.0.0.1:{port}/healthz', timeout=3)" || exit 1

STOPSIGNAL SIGTERM

ENTRYPOINT ["exbot"]
CMD ["watch", "--state-db", "/app/data/exbot_state.sqlite"]
