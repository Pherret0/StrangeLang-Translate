# Stage 1: Build the React + TypeScript + Vite frontend
FROM node:22-alpine AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: Minimal Python 3.13 runtime container (BSD-3-Clause)
FROM python:3.13-slim AS runtime

ARG PREBAKE_DICTIONARIES=true
ARG SPACY_MODEL=en_core_web_md
ARG INSTALL_TRF=false

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STRANGELANG_PACKS_DIR=/packs \
    STRANGELANG_CACHE_DIR=/var/cache/strangelang \
    STRANGELANG_STATIC_DIR=/app/static \
    STRANGELANG_SPACY_MODEL=${SPACY_MODEL} \
    STRANGELANG_TRF_BACKEND=auto \
    ALLOW_PACK_UPLOAD=true \
    PACK_IDLE_TTL_SECONDS=1800 \
    MAX_UPLOADED_PACKS=32 \
    MAX_PACK_UPLOAD_MB=25 \
    MAX_PACK_UNCOMPRESSED_MB=100 \
    MAX_TEXT_CHARS=50000 \
    MAX_FILE_UPLOAD_MB=2 \
    MAX_CONCURRENT_TRANSLATIONS=4 \
    ENABLE_LIVE_KAIKKI=true \
    KAIKKI_SESSION_RATE_LIMIT=30 \
    KAIKKI_IP_RATE_LIMIT=200 \
    KAIKKI_GLOBAL_RPS=5.0

WORKDIR /app

COPY pyproject.toml LICENSE README.md THIRD_PARTY_LICENSES.md ./
COPY src/ ./src/

RUN if [ "$INSTALL_TRF" = "true" ]; then \
        pip install --no-cache-dir ".[web,trf]"; \
    else \
        pip install --no-cache-dir ".[web]"; \
    fi \
    && python -m spacy download "${SPACY_MODEL}" \
    && mkdir -p /packs /var/cache/strangelang /data /app/static

# Optionally pre-bake ONLY permissive offline dictionaries (Britfone MIT, CMUdict, WordNet 3.0).
# ShareAlike CC BY-SA 4.0 Wiktionary/Kaikki data is NEVER baked into the container image.
RUN if [ "$PREBAKE_DICTIONARIES" = "true" ]; then \
        strangelang-translator prebake-dicts --cache-dir /var/cache/strangelang; \
    fi

COPY --from=frontend-builder /app/frontend/dist /app/static

RUN useradd --create-home --uid 10001 strangelang \
    && chown -R strangelang:strangelang /app /packs /var/cache/strangelang /data

USER strangelang
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3)"

CMD ["strangelang-translator", "serve", "--host", "0.0.0.0", "--port", "8000"]
