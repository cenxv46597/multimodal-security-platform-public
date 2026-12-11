# syntax=docker/dockerfile:1

# ==============================================================================
# Stage 1: Build React + TypeScript Frontend Assets
# ==============================================================================
FROM node:22-alpine AS frontend-builder

WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund

COPY frontend/ ./
# Vite outputs compiled bundle directly to ../platform_app/web_dist
RUN npm run build


# ==============================================================================
# Stage 2: Minimal Python FastAPI + SSE Runtime Image
# ==============================================================================
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    SARSEC_CONTAINER_MODE=1

WORKDIR /app

# Create non-root user for container security isolation
RUN groupadd --gid 10001 sarsec \
    && useradd --uid 10001 --gid sarsec --create-home --shell /usr/sbin/nologin sarsec

COPY pyproject.toml README.md SECURITY.md CHANGELOG.md ./
COPY platform_app/ ./platform_app/
COPY experiments/records/ ./experiments/records/
COPY --from=frontend-builder /build/platform_app/web_dist/ ./platform_app/web_dist/

RUN python -m pip install --upgrade pip \
    && python -m pip install . \
    && mkdir -p /app/.work/platform_execution_v1 \
    && chown -R sarsec:sarsec /app

USER sarsec

VOLUME ["/app/.work"]
EXPOSE 8765

HEALTHCHECK --interval=20s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/api/health', timeout=3).read()" || exit 1

CMD ["python", "-m", "platform_app", "serve", "--host", "0.0.0.0", "--port", "8765", "--seed-demo"]
