#!/usr/bin/env bash
# Build a production-ready deployment ZIP for mmBert-ticket-router.
# Compatible with Linux bash and Windows Git Bash.
#
# Usage:
#   ./scripts/build_prod_zip.sh
#
# Produces:
#   dist_release/mmbert-router-<mode>-<timestamp>.zip

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

echo "============================================================"
echo "  mmBert-ticket-router — Packaging Production ZIP"
echo "============================================================"
echo ""
echo "Type de paquet :"
echo "  [1] Installation neuve (inclut .env.example + docker-compose.yml prod autonome)"
echo "  [2] Mise a jour        (exclut .env et tous les docker-compose*.yml)"
read -r -p "Choix [1/2] : " MODE_CHOICE

case "${MODE_CHOICE}" in
  1|install|INSTALL)
    MODE="install"
    ;;
  2|update|UPDATE)
    MODE="update"
    ;;
  *)
    echo "ERREUR : choix invalide (${MODE_CHOICE}). Utiliser 1 ou 2." >&2
    exit 1
    ;;
esac

echo ""
echo "Modele ONNX a inclure :"
echo "  [1] fp16 (recommande — 616 Mo, pic RAM minimal)"
echo "  [2] fp32 (1.23 Go)"
echo "  [3] fp16 + fp32 (comparatif Xeon)"
echo "  [4] Aucun (mise a jour code uniquement)"
read -r -p "Choix [1/2/3/4] : " MODEL_CHOICE

case "${MODEL_CHOICE}" in
  1) MODEL_OPT="fp16" ;;
  2) MODEL_OPT="fp32" ;;
  3) MODEL_OPT="both" ;;
  4) MODEL_OPT="none" ;;
  *)
    echo "ERREUR : choix modele invalide (${MODEL_CHOICE})." >&2
    exit 1
    ;;
esac

INCLUDE_CONFIG="y"
if [[ "${MODE}" == "update" ]]; then
  echo ""
  read -r -p "Inclure le dossier config/ (routing_policy, hygiene_rules, guardrail_rules) ? [y/N] : " CFG_ANS
  case "${CFG_ANS}" in
    y|Y|yes|YES|o|O|oui|OUI) INCLUDE_CONFIG="y" ;;
    *) INCLUDE_CONFIG="n" ;;
  esac
fi

echo ""
echo "[1/4] Build du frontend Vue 3 (frontend/dist)..."
(
  cd "${REPO_ROOT}/frontend"
  if [[ ! -d node_modules ]]; then
    npm ci --no-audit --no-fund
  fi
  npm run build
)

TIMESTAMP="$(date +%Y%m%d-%H%M%S)"
OUT_DIR="${REPO_ROOT}/dist_release"
STAGE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/mmbert-pkg-XXXXXX")"
ZIP_PATH="${OUT_DIR}/mmbert-router-${MODE}-${MODEL_OPT}-${TIMESTAMP}.zip"
mkdir -p "${OUT_DIR}"

cleanup() {
  rm -rf "${STAGE_DIR}"
}
trap cleanup EXIT

echo "[2/4] Collecte des fichiers de production (mode=${MODE}, modele=${MODEL_OPT})..."

# Always required for Docker build & runtime
cp "${REPO_ROOT}/Dockerfile" "${STAGE_DIR}/"
cp "${REPO_ROOT}/.dockerignore" "${STAGE_DIR}/"
cp "${REPO_ROOT}/pyproject.toml" "${STAGE_DIR}/"
cp -R "${REPO_ROOT}/src" "${STAGE_DIR}/src"

# Remove any Python bytecode caches from staging
find "${STAGE_DIR}" -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
find "${STAGE_DIR}" -type f -name "*.pyc" -delete 2>/dev/null || true

# Frontend (keep sources without node_modules so Docker multi-stage build works, plus compiled dist)
mkdir -p "${STAGE_DIR}/frontend"
cp "${REPO_ROOT}/frontend/package.json" "${STAGE_DIR}/frontend/"
cp "${REPO_ROOT}/frontend/package-lock.json" "${STAGE_DIR}/frontend/"
cp "${REPO_ROOT}/frontend/index.html" "${STAGE_DIR}/frontend/"
cp "${REPO_ROOT}/frontend/vite.config.ts" "${STAGE_DIR}/frontend/"
cp "${REPO_ROOT}/frontend/tsconfig.json" "${STAGE_DIR}/frontend/"
[[ -f "${REPO_ROOT}/frontend/tailwind.config.js" ]] && cp "${REPO_ROOT}/frontend/tailwind.config.js" "${STAGE_DIR}/frontend/"
[[ -f "${REPO_ROOT}/frontend/postcss.config.js" ]] && cp "${REPO_ROOT}/frontend/postcss.config.js" "${STAGE_DIR}/frontend/"
cp -R "${REPO_ROOT}/frontend/src" "${STAGE_DIR}/frontend/src"
cp -R "${REPO_ROOT}/frontend/dist" "${STAGE_DIR}/frontend/dist"

# Artifacts (metrics / benchmarks displayed in Preuves ML & FinOps)
if [[ -d "${REPO_ROOT}/artifacts" ]]; then
  mkdir -p "${STAGE_DIR}/artifacts"
  for f in audit_report.json benchmarks.json runtime_benchmarks.json policy_tuning_val.json; do
    [[ -f "${REPO_ROOT}/artifacts/${f}" ]] && cp "${REPO_ROOT}/artifacts/${f}" "${STAGE_DIR}/artifacts/"
  done
fi

# Config folder (always on install, optional on update)
if [[ "${INCLUDE_CONFIG}" == "y" && -d "${REPO_ROOT}/config" ]]; then
  cp -R "${REPO_ROOT}/config" "${STAGE_DIR}/config"
fi

# Install-only files: .env.example + standalone prod docker-compose.yml (no -f needed in prod!)
if [[ "${MODE}" == "install" ]]; then
  cp "${REPO_ROOT}/.env.example" "${STAGE_DIR}/.env.example"
  cat > "${STAGE_DIR}/docker-compose.yml" <<'EOF'
# Standalone production Docker Compose (generated from base + prod override)
# Usage:
#   cp .env.example .env   # then adjust PUBLIC_HOST / TRUSTED_PROXIES if needed
#   docker compose up -d --build

services:
  mmBert-ticket-router:
    build:
      context: .
      dockerfile: Dockerfile
    image: ${APP_IMAGE:-mmBert-ticket-router:1.0.0}
    container_name: ${CONTAINER_NAME:-mmBert-ticket-router}
    restart: unless-stopped
    environment:
      APP_HOST: ${APP_HOST:-0.0.0.0}
      APP_PORT: ${APP_PORT:-3000}
      APP_ENV: ${APP_ENV:-production}
      LOG_LEVEL: ${LOG_LEVEL:-INFO}
      INFERENCE_BACKEND: ${INFERENCE_BACKEND:-onnx_cpu}
      ONNX_PRECISION: ${ONNX_PRECISION:-fp16}
      MODEL_DIR: ${MODEL_DIR:-/app/models/mmBert-ticket-router-v1}
      MODEL_MANIFEST_PATH: ${MODEL_MANIFEST_PATH:-/app/models/mmBert-ticket-router-v1/manifest.json}
      STRICT_MODEL_CHECK: "${STRICT_MODEL_CHECK:-true}"
      ALLOW_PUBLIC_FALLBACK: "${ALLOW_PUBLIC_FALLBACK:-false}"
      TRUSTED_PROXIES: "${TRUSTED_PROXIES:-127.0.0.1,::1,10.0.0.0/8,172.16.0.0/12,192.168.0.0/16}"
      CORS_ALLOWED_ORIGINS: "${CORS_ALLOWED_ORIGINS:-https://mmbert-ticket-router-r-d.lombardandco.fr}"
      ROUTING_POLICY_PATH: ${ROUTING_POLICY_PATH:-/app/config/routing_policy.json}
      HYGIENE_RULES_PATH: ${HYGIENE_RULES_PATH:-/app/config/hygiene_rules.json}
      GUARDRAIL_RULES_PATH: ${GUARDRAIL_RULES_PATH:-/app/config/guardrail_rules.json}
      HYGIENE_ENABLED: "${HYGIENE_ENABLED:-true}"
      EXAMPLES_PATH: ${EXAMPLES_PATH:-/app/config/examples.json}
      BENCHMARKS_PATH: ${BENCHMARKS_PATH:-/app/artifacts/benchmarks.json}
      SQLITE_DB_PATH: ${SQLITE_DB_PATH:-/app/data/telemetry.db}
      METRICS_RETENTION_DAYS: "${METRICS_RETENTION_DAYS:-30}"
      MAX_TEXT_CHARS: "${MAX_TEXT_CHARS:-4000}"
      MAX_BODY_BYTES: "${MAX_BODY_BYTES:-16384}"
      OVER_LIMIT_POLICY: ${OVER_LIMIT_POLICY:-truncate}
      TRUNCATION_HEAD_RATIO: "${TRUNCATION_HEAD_RATIO:-0.75}"
      CPU_THREADS: "${CPU_THREADS:-2}"
      INTEROP_THREADS: "${INTEROP_THREADS:-1}"
      MAX_CONCURRENT_INFERENCES: "${MAX_CONCURRENT_INFERENCES:-1}"
      MAX_QUEUE_DEPTH: "${MAX_QUEUE_DEPTH:-4}"
      QUEUE_WAIT_TIMEOUT_MS: "${QUEUE_WAIT_TIMEOUT_MS:-15000}"
      INFERENCE_TIMEOUT_MS: "${INFERENCE_TIMEOUT_MS:-10000}"
      CIRCUIT_BREAKER_THRESHOLD: "${CIRCUIT_BREAKER_THRESHOLD:-5}"
      CIRCUIT_BREAKER_COOLDOWN_S: "${CIRCUIT_BREAKER_COOLDOWN_S:-30}"
      CACHE_MAX_ENTRIES: "${CACHE_MAX_ENTRIES:-64}"
      CACHE_TTL_SECONDS: "${CACHE_TTL_SECONDS:-600}"
      RATE_LIMIT_PER_MINUTE: "${RATE_LIMIT_PER_MINUTE:-20}"
      RATE_LIMIT_BURST: "${RATE_LIMIT_BURST:-5}"
      RATE_LIMIT_MAX_CLIENTS: "${RATE_LIMIT_MAX_CLIENTS:-4096}"
      IDEMPOTENCY_MAX_KEYS: "${IDEMPOTENCY_MAX_KEYS:-500}"
      IDEMPOTENCY_TTL_SECONDS: "${IDEMPOTENCY_TTL_SECONDS:-300}"
      SHUTDOWN_DRAIN_SECONDS: "${SHUTDOWN_DRAIN_SECONDS:-5}"
      FRONTEND_DIST_DIR: ${FRONTEND_DIST_DIR:-/app/frontend/dist}
    volumes:
      - ${MODELS_HOST_DIR:-./models}:/app/models:ro
      - mmBert_data:/app/data
    cpus: "${CPU_LIMIT:-2.0}"
    mem_limit: ${MEM_LIMIT:-3g}
    memswap_limit: ${MEMSWAP_LIMIT:-3g}
    read_only: true
    tmpfs:
      - /tmp:size=64m,noexec,nosuid
    logging:
      driver: json-file
      options:
        max-size: "10m"
        max-file: "3"
    networks:
      - frontend
    labels:
      - "traefik.enable=true"
      - "traefik.docker.network=${TRAEFIK_NETWORK:-frontend}"
      - "traefik.http.routers.mmBert-router.rule=Host(`${PUBLIC_HOST:-mmbert-ticket-router-r-d.lombardandco.fr}`)"
      - "traefik.http.routers.mmBert-router.entrypoints=${TRAEFIK_ENTRYPOINT:-websecure}"
      - "traefik.http.routers.mmBert-router.tls=true"
      - "traefik.http.services.mmBert-router.loadbalancer.server.port=3000"
      - "traefik.http.routers.mmBert-router.middlewares=mmBert-ratelimit@docker,mmBert-buffering@docker"
      - "traefik.http.middlewares.mmBert-ratelimit.ratelimit.average=${TRAEFIK_RATE_LIMIT_AVG:-30}"
      - "traefik.http.middlewares.mmBert-ratelimit.ratelimit.period=${TRAEFIK_RATE_LIMIT_PERIOD:-1m}"
      - "traefik.http.middlewares.mmBert-ratelimit.ratelimit.burst=${TRAEFIK_RATE_LIMIT_BURST:-10}"
      - "traefik.http.middlewares.mmBert-buffering.buffering.maxRequestBodyBytes=${TRAEFIK_MAX_BODY_BYTES:-32768}"

volumes:
  mmBert_data:

networks:
  frontend:
    name: ${TRAEFIK_NETWORK:-frontend}
    external: true
EOF
fi

# Model artifacts (only selected ONNX precision + required metadata/tokenizer)
if [[ "${MODEL_OPT}" != "none" ]]; then
  SRC_MODEL="${REPO_ROOT}/models/mmBert-ticket-router-v1"
  DST_MODEL="${STAGE_DIR}/models/mmBert-ticket-router-v1"
  mkdir -p "${DST_MODEL}"
  cp "${SRC_MODEL}/manifest.json" "${DST_MODEL}/"
  cp "${SRC_MODEL}/head_config.json" "${DST_MODEL}/"
  cp -R "${SRC_MODEL}/tokenizer" "${DST_MODEL}/tokenizer"
  if [[ "${MODEL_OPT}" == "fp16" || "${MODEL_OPT}" == "both" ]]; then
    if [[ ! -f "${SRC_MODEL}/model_fp16.onnx" ]]; then
      echo "ERREUR : ${SRC_MODEL}/model_fp16.onnx introuvable." >&2
      exit 1
    fi
    cp "${SRC_MODEL}/model_fp16.onnx" "${DST_MODEL}/"
  fi
  if [[ "${MODEL_OPT}" == "fp32" || "${MODEL_OPT}" == "both" ]]; then
    if [[ ! -f "${SRC_MODEL}/model_fp32.onnx" ]]; then
      echo "ERREUR : ${SRC_MODEL}/model_fp32.onnx introuvable." >&2
      exit 1
    fi
    cp "${SRC_MODEL}/model_fp32.onnx" "${DST_MODEL}/"
  fi
fi

# Always ensure data/ is NOT packaged
rm -rf "${STAGE_DIR}/data"

echo "[3/4] Creation de l'archive ZIP..."
if command -v zip >/dev/null 2>&1; then
  (cd "${STAGE_DIR}" && zip -r -q "${ZIP_PATH}" .)
else
  # Fallback for Windows Git Bash without zip.exe
  PY_BIN="$(command -v python3 || command -v python)"
  "${PY_BIN}" - "${STAGE_DIR}" "${ZIP_PATH}" <<'PYEOF'
import os, sys, zipfile
stage_dir, zip_path = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
    for root, _, files in os.walk(stage_dir):
        for name in files:
            full = os.path.join(root, name)
            arc = os.path.relpath(full, stage_dir)
            zf.write(full, arc)
PYEOF
fi

echo "[4/4] Termine !"
echo ""
echo "Archive prete : ${ZIP_PATH}"
ls -lh "${ZIP_PATH}"
echo ""
if [[ "${MODE}" == "install" ]]; then
  echo "Deploiement prod (installation neuve) :"
  echo "  unzip $(basename "${ZIP_PATH}") -d /opt/mmbert-ticket-router"
  echo "  cd /opt/mmbert-ticket-router && cp .env.example .env && docker compose up -d --build"
else
  echo "Deploiement prod (mise a jour — .env et docker-compose*.yml preserves) :"
  echo "  unzip -o $(basename "${ZIP_PATH}") -d /opt/mmbert-ticket-router"
  echo "  cd /opt/mmbert-ticket-router && docker compose up -d --build"
fi
