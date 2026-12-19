# ==============================================================================
# Stage 1: Build Vue 3 static SPA (no Node.js runtime in final image)
# ==============================================================================
ARG RUNTIME_BACKEND=onnx
FROM node:22-alpine AS frontend-builder
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ==============================================================================
# Stage 2a: Python ONNX-only production env (ZERO PyTorch, minimal RAM/image)
# ==============================================================================
FROM python:3.12-slim AS python-builder-onnx
WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
ENV PIP_NO_CACHE_DIR=1

RUN pip install --upgrade pip && \
    pip install \
      "onnxruntime==1.32.0" \
      "tokenizers==0.23.3" \
      "numpy==2.5.5" \
      "fastapi==0.168.3" \
      "uvicorn[standard]==0.58.0" \
      "pydantic==2.14.4"

COPY pyproject.toml ./
COPY src/ ./src/
RUN pip install --no-deps .

# ==============================================================================
# Stage 2b: Python PyTorch CPU fallback env (use --build-arg RUNTIME_BACKEND=pytorch)
# ==============================================================================
FROM python:3.12-slim AS python-builder-pytorch
WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
ENV PIP_NO_CACHE_DIR=1

RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.16.0" && \
    pip install \
      "transformers==5.27.1" \
      "safetensors==0.8.0" \
      "fastapi==0.168.3" \
      "uvicorn[standard]==0.58.0" \
      "pydantic==2.14.4"

COPY pyproject.toml ./
COPY src/ ./src/
RUN pip install --no-deps .

# Select runtime stage via build-arg (default: slim zero-PyTorch ONNX)
FROM python-builder-${RUNTIME_BACKEND} AS selected-python

# ==============================================================================
# Stage 3: Minimal hardened non-root runtime
# ==============================================================================
FROM python:3.12-slim AS runtime
WORKDIR /app

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    TOKENIZERS_PARALLELISM=false \
    APP_PORT=3000 \
    SQLITE_DB_PATH=/app/data/telemetry.db \
    MODEL_DIR=/app/models/mmBert-ticket-router-v1 \
    MODEL_MANIFEST_PATH=/app/models/mmBert-ticket-router-v1/manifest.json \
    FRONTEND_DIST_DIR=/app/frontend/dist

RUN groupadd --system --gid 10001 appgroup && \
    useradd --system --uid 10001 --gid appgroup --home /app --shell /usr/sbin/nologin appuser && \
    mkdir -p /app/data /app/models /app/config /app/artifacts /app/frontend/dist && \
    chown -R appuser:appgroup /app

COPY --from=selected-python /opt/venv /opt/venv
COPY --from=frontend-builder /build/frontend/dist /app/frontend/dist
COPY --chown=appuser:appgroup config/ /app/config/
COPY --chown=appuser:appgroup artifacts/ /app/artifacts/

USER appuser
EXPOSE 3000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:3000/readyz', timeout=3)" || exit 1

CMD ["uvicorn", "mmBert_router.api.app:app", "--host", "0.0.0.0", "--port", "3000", "--workers", "1", "--timeout-graceful-shutdown", "5", "--no-access-log"]
