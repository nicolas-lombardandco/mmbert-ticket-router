# Build a production-ready deployment ZIP for mmBert-ticket-router (Windows PowerShell).
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File .\scripts\build_prod_zip.ps1
#
# Produces:
#   dist_release\mmbert-router-<mode>-<model>-<timestamp>.zip

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Resolve-Path (Join-Path $ScriptDir "..")
Set-Location $RepoRoot

Write-Host "============================================================"
Write-Host "  mmBert-ticket-router — Packaging Production ZIP (Windows)"
Write-Host "============================================================"
Write-Host ""
Write-Host "Type de paquet :"
Write-Host "  [1] Installation neuve (inclut .env.example + docker-compose.yml prod autonome)"
Write-Host "  [2] Mise a jour        (exclut .env et tous les docker-compose*.yml)"
$ModeChoice = Read-Host "Choix [1/2]"

switch ($ModeChoice) {
    "1" { $Mode = "install" }
    "2" { $Mode = "update" }
    default { throw "Choix invalide ($ModeChoice). Utiliser 1 ou 2." }
}

Write-Host ""
Write-Host "Modele ONNX a inclure :"
Write-Host "  [1] fp16 (recommande — 616 Mo, pic RAM minimal)"
Write-Host "  [2] fp32 (1.23 Go)"
Write-Host "  [3] fp16 + fp32 (comparatif Xeon)"
Write-Host "  [4] Aucun (mise a jour code uniquement)"
$ModelChoice = Read-Host "Choix [1/2/3/4]"

switch ($ModelChoice) {
    "1" { $ModelOpt = "fp16" }
    "2" { $ModelOpt = "fp32" }
    "3" { $ModelOpt = "both" }
    "4" { $ModelOpt = "none" }
    default { throw "Choix modele invalide ($ModelChoice)." }
}

$IncludeConfig = $true
if ($Mode -eq "update") {
    Write-Host ""
    $CfgAns = Read-Host "Inclure le dossier config/ (routing_policy, hygiene_rules, guardrail_rules) ? [y/N]"
    $IncludeConfig = ($CfgAns -match "^(y|Y|yes|o|O|oui)$")
}

Write-Host ""
Write-Host "[1/4] Build du frontend Vue 3 (frontend\dist)..."
Push-Location (Join-Path $RepoRoot "frontend")
try {
    if (-not (Test-Path "node_modules")) {
        npm ci --no-audit --no-fund
    }
    npm run build
} finally {
    Pop-Location
}

$Timestamp = Get-Date -Format "yyyyMMdd-HHmmss"
$OutDir = Join-Path $RepoRoot "dist_release"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$StageDir = Join-Path ([System.IO.Path]::GetTempPath()) ("mmbert-pkg-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $StageDir | Out-Null
$ZipPath = Join-Path $OutDir "mmbert-router-$Mode-$ModelOpt-$Timestamp.zip"

try {
    Write-Host "[2/4] Collecte des fichiers de production (mode=$Mode, modele=$ModelOpt)..."

    Copy-Item (Join-Path $RepoRoot "Dockerfile") $StageDir
    Copy-Item (Join-Path $RepoRoot ".dockerignore") $StageDir
    Copy-Item (Join-Path $RepoRoot "pyproject.toml") $StageDir
    Copy-Item -Recurse (Join-Path $RepoRoot "src") (Join-Path $StageDir "src")

    # Clean __pycache__ and .pyc
    Get-ChildItem -Path $StageDir -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force
    Get-ChildItem -Path $StageDir -Recurse -File -Filter "*.pyc" | Remove-Item -Force

    # Frontend (sources without node_modules + compiled dist)
    $FrontDst = Join-Path $StageDir "frontend"
    New-Item -ItemType Directory -Force -Path $FrontDst | Out-Null
    foreach ($f in @("package.json", "package-lock.json", "index.html", "vite.config.ts", "tsconfig.json", "tailwind.config.js", "postcss.config.js")) {
        $p = Join-Path $RepoRoot "frontend\$f"
        if (Test-Path $p) { Copy-Item $p $FrontDst }
    }
    Copy-Item -Recurse (Join-Path $RepoRoot "frontend\src") (Join-Path $FrontDst "src")
    Copy-Item -Recurse (Join-Path $RepoRoot "frontend\dist") (Join-Path $FrontDst "dist")

    # Artifacts
    $ArtSrc = Join-Path $RepoRoot "artifacts"
    if (Test-Path $ArtSrc) {
        $ArtDst = Join-Path $StageDir "artifacts"
        New-Item -ItemType Directory -Force -Path $ArtDst | Out-Null
        foreach ($f in @("audit_report.json", "benchmarks.json", "runtime_benchmarks.json", "policy_tuning_val.json")) {
            $p = Join-Path $ArtSrc $f
            if (Test-Path $p) { Copy-Item $p $ArtDst }
        }
    }

    # Config folder
    if ($IncludeConfig -and (Test-Path (Join-Path $RepoRoot "config"))) {
        Copy-Item -Recurse (Join-Path $RepoRoot "config") (Join-Path $StageDir "config")
    }

    # Install-only files: .env.example + standalone production docker-compose.yml
    if ($Mode -eq "install") {
        Copy-Item (Join-Path $RepoRoot ".env.example") (Join-Path $StageDir ".env.example")
        $ComposeContent = @'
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
'@
        Set-Content -Path (Join-Path $StageDir "docker-compose.yml") -Value $ComposeContent -Encoding UTF8
    }

    # Model artifacts
    if ($ModelOpt -ne "none") {
        $SrcModel = Join-Path $RepoRoot "models\mmBert-ticket-router-v1"
        $DstModel = Join-Path $StageDir "models\mmBert-ticket-router-v1"
        New-Item -ItemType Directory -Force -Path $DstModel | Out-Null
        Copy-Item (Join-Path $SrcModel "manifest.json") $DstModel
        Copy-Item (Join-Path $SrcModel "head_config.json") $DstModel
        Copy-Item -Recurse (Join-Path $SrcModel "tokenizer") (Join-Path $DstModel "tokenizer")
        if ($ModelOpt -eq "fp16" -or $ModelOpt -eq "both") {
            $p = Join-Path $SrcModel "model_fp16.onnx"
            if (-not (Test-Path $p)) { throw "Introuvable : $p" }
            Copy-Item $p $DstModel
        }
        if ($ModelOpt -eq "fp32" -or $ModelOpt -eq "both") {
            $p = Join-Path $SrcModel "model_fp32.onnx"
            if (-not (Test-Path $p)) { throw "Introuvable : $p" }
            Copy-Item $p $DstModel
        }
    }

    Write-Host "[3/4] Creation de l'archive ZIP..."
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [System.IO.Compression.ZipFile]::CreateFromDirectory($StageDir, $ZipPath)

    $SizeMb = [math]::Round((Get-Item $ZipPath).Length / 1MB, 1)
    Write-Host "[4/4] Termine !"
    Write-Host ""
    Write-Host "Archive prete : $ZipPath ($SizeMb Mo)"
} finally {
    if (Test-Path $StageDir) {
        Remove-Item -Recurse -Force $StageDir
    }
}
