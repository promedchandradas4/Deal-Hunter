# syntax=docker/dockerfile:1

# ---- build stage: install the locked dependencies into a virtualenv
FROM python:3.12-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /usr/local/bin/uv
ARG INSTALL_ML=0
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy
WORKDIR /build
COPY pyproject.toml uv.lock ./
# INSTALL_ML=1 adds torch, scikit-learn, sentence-transformers and modal for the full ensemble (a much larger image)
RUN if [ "$INSTALL_ML" = "1" ]; then \
        uv sync --frozen --no-dev --no-install-project --extra ml; \
    else \
        uv sync --frozen --no-dev --no-install-project; \
    fi

# ---- runtime stage: slim image, non-root user, no build tooling
FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    PORT=8080
RUN useradd --create-home --uid 10001 app \
    && mkdir -p /app/data \
    && chown app:app /app/data
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY --chown=app:app app.py dashboard.py ui_theme.py ./
COPY --chown=app:app dealhunter ./dealhunter
COPY --chown=app:app landing ./landing

USER app
# SQLite memory and the optional vector store live here: mount a volume to keep them
VOLUME /app/data
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/healthz' % os.environ.get('PORT', '8080'), timeout=3)"]

CMD ["python", "app.py"]
