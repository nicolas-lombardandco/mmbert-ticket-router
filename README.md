# mmBert-ticket-router

**Moteur souverain, autonome et prêt pour la production de triage, de routage multi-équipes et de détection de signaux critiques sur des tickets clients multilingues (`fr`, `en`, `es`, `ar`).**

> **Positionnement technique** : classifieur multi-têtes PyTorch dédié basé sur l'encodeur multilingue `jhu-clsp/mmBERT-base` (322M) avec *Weighted Layer Pooling* (4 dernières couches), *Task-Specific MLP* + *Multi-Sample Dropout*, calibration de température par tête/drapeau et arbitre déterministe versionné. Déployé en production sous **ONNX Runtime** (`allow_spinning=0`, zéro PyTorch dans l'image Docker finale). *(Voir [ADR-005](docs/adr/005-custom-multihead-vs-mmBert-sdk.md) et [ADR-006](docs/adr/006-cpu-runtime-pytorch-vs-onnx.md).)*

- **Démo live (CPU mutualisé, sans inscription)** : https://mmbert-ticket-router-r-d.lombardandco.fr
- **Documentation OpenAPI 3.1** : https://mmbert-ticket-router-r-d.lombardandco.fr/docs

---

## En un coup d'œil

| Axe | Choix d'ingénierie & preuve mesurée |
| --- | --- |
| **Performance ML (`1024` tokens, test gelé 493 uniques)** | **97,97 %** d'exactitude globale (6 têtes), **92,65 %** `team_f1_macro`, **98,96 %** rappel `P1`, **100,0 %** rappel juridique, **95,31 %** F1 churn, **98,01 %** F1 hostilité/ironie, **100 %** détection langue (`fr`/`en`/`es`/`ar`). |
| **Runtime CPU retenu** | **ONNX Runtime FP16** (`allow_spinning=0`, zéro PyTorch en prod) : pic RAM **1 353 Mo** (**−816 Mo** vs `onnx_fp32`, **−70 %** vs PyTorch FP32), **616 Mo** sur disque, **100 % accord** (`Δlogit = 0,0086`). *(Benchmarks `pytorch_fp32`, `onnx_fp32`, `onnx_fp16` et `onnx_int8_dynamic` tous inclus.)* |
| **Contexte & hygiène génériques** | Source de vérité unique dans `head_config.json` (surchargeable par `MAX_INPUT_TOKENS`), endpoints `GET /v1/capabilities` et `POST /v1/tokens/count` (tokenizer Rust < 1 ms), hygiène email configurable via `config/hygiene_rules.json` et garde-fous Stage 1B via `config/guardrail_rules.json` (zéro règle métier codée en dur). |
| **Souveraineté & RGPD** | 100 % local (zéro transfert vers un fournisseur LLM), zéro texte de ticket persisté en base ou en log, masquage PII en mémoire (IBAN mod-97, CB Luhn, email, téléphone strict, NIR mod-97). |
| **Résilience CPU sans swap** | Conteneur autonome non-root (`UID 10001`), `read_only: true`, `cpus: 2.0`, `mem_limit: 3g`, admission atomique (`1` actif + file `4` → `503`), circuit breaker 3 états, limite streaming ASGI `16 Kio` (y compris `chunked` → `413`), anti-spoofing `X-Forwarded-For` (`TRUSTED_PROXIES`), double rate-limit (`429` pédagogique + `Retry-After`). |
| **FinOps** | **0 €** de coût marginal par million de tickets sur serveur dédié européen existant (31,49 € TTC/mois) contre ~450 € / million via API LLM générative structurée. |

---

## Architecture hybride à 3 étages

Chaque ticket soumis sur `POST /v1/triage` traverse un pipeline déterministe + neuronal conçu pour allier rapidité, explicabilité et maîtrise du risque :

1. **Étage 1 — Hygiène RGPD, nettoyage email & garde-fous configurables (< 1 ms)**
   - **Stage 1A (normalisation & PII)** : normalisation Unicode NFKC (préservant accents et script arabe), détection et masquage PII en mémoire (IBAN ISO 13616 mod-97, cartes bancaires Luhn, emails, téléphones stricts `+`/`00` ou `0[1-9]` 10 chiffres, NIR mod-97).
   - **Stage 1A (hygiène configurable — `config/hygiene_rules.json`)** :
     - Bandeaux légaux/RGPD (`fr`, `en`, `es`, `ar`) retirés **uniquement** dans la zone finale (`min_start_ratio: 0.55`) pour ne jamais supprimer une vraie question juridique.
     - Blocs de logs / stack traces compactés en `[LOG_BLOCK: N lines]` afin de préserver la langue réelle du client.
     - Fils transférés (`Message transféré`, `Mensaje reenviado`, `Original Message`, `On ... wrote:`) dépriorisés (`deprioritize_not_drop`) afin de placer la nouvelle demande en tête.
   - **Stage 1B (garde-fous externalisés — `config/guardrail_rules.json`)** : règles déterministes à très haute précision (mise en demeure, fuite active, exfiltration comportementale `DET_SEC_DATA_EXFILTRATION`, articles 15/17 RGPD) avec exclusions anti-faux-positifs et validation anti-ReDoS au démarrage.
2. **Étage 2 — Inférence neuronale multi-têtes (`jhu-clsp/mmBERT-base`, `v2_mlp_wpool`)**
   - Une unique passe avant non-autorégressive prédisant simultanément les **6 têtes calibrées** :
     - `team` : `facturation`, `support_technique`, `securite_rgpd`, `commercial`, `litige_juridique`, `autre`
     - `priority` : `P1` (critique), `P2` (majeure), `P3` (normale), `P4` (mineure/cosmétique)
     - `churn_risk` : intention explicite, argotique ou diplomatique de départ/résiliation
     - `legal_escalation` : menace ou action juridique/réglementaire
     - `hostility_abuse` : insultes, intimidation ou sarcasme/ironie mordante ciblée
     - `language` : `fr`, `en`, `es`, `ar`
3. **Étage 3 — Arbitrage déterministe, incertitude & escalade (< 1 ms)**
   - Piloté par `config/routing_policy.json` (versionné et découplé des poids du modèle) :
     - **`PRIORITY_ESCALATION`** : priorité `P1`, escalade juridique, hostilité avérée ou incident sécurité critique *(avec indicateur orthogonal `team_needs_confirmation` si la confiance d'équipe reste sous son seuil)*.
     - **`AUTO_ROUTE`** : probabilité de l'équipe >= seuil par équipe **et** marge top-1 / top-2 >= `min_top_margin`.
     - **`HUMAN_TRIAGE`** : zone grise assumée — abstention et transmission à un opérateur avec le top-2 argumenté.

### Endpoints API principaux

| Endpoint | Méthode | Rôle |
| --- | :---: | --- |
| `/v1/triage` | `POST` | Triage complet 3 étages (`inference_backend`, `input_tokens`, `effective_tokens`, `max_input_tokens`, `hygiene_applied`, `team_needs_confirmation`). |
| `/v1/capabilities` | `GET` | Capacités dynamiques du déploiement actif (`max_input_tokens`, `over_limit_policy`, `inference_backend`, `model_version`, `policy_version`, `hygiene_enabled`). |
| `/v1/tokens/count` | `POST` | Comptage exact de tokens via le tokenizer Rust actif en mémoire (< 1 ms, zéro inférence ML, zéro PII persistée) + aperçu `hygiene_applied`. |
| `/v1/benchmarks` | `GET` | Métriques d'évaluation, courbes d'entraînement et comparatif multi-runtimes exposés à l'onglet *Preuves ML & FinOps*. |
| `/v1/metrics/summary` | `GET` | Télémétrie agrégée SQLite WAL (zéro PII). |
| `/healthz` / `/readyz` | `GET` | Sondes opérationnelles de vivacité et disponibilité (circuit breaker, file d'attente, SQLite). |

---

## Exemple d'appel API & sortie (`onnx_cpu_fp32`)

```bash
curl -sS -X POST https://mmbert-ticket-router-r-d.lombardandco.fr/v1/triage \
  -H "Content-Type: application/json" \
  -d '{"text":"Votre truc est aussi utile que le H en hawai","bypass_cache":true}'
```

```json
{
  "request_id": "5447e4c5-5e4a-4013-bdac-6cc3a305d50b",
  "model_version": "mmbert-ticket-router-v2.0.0",
  "policy_version": "1.1.0",
  "inference_backend": "onnx_cpu_fp32",
  "status": "PRIORITY_ESCALATION",
  "degraded_mode": false,
  "stage": "STAGE_2_MMBERT_NEURAL",
  "primary_team": "support_technique",
  "team_ranking": [
    { "team": "support_technique", "probability": 0.599217 },
    { "team": "autre", "probability": 0.296427 }
  ],
  "top_margin": 0.30279,
  "priority": "P3",
  "priority_score": 0.31922,
  "churn_risk": { "active": false, "probability": 0.05965 },
  "legal_escalation": { "active": false, "probability": 0.001359 },
  "hostility_abuse": { "active": true, "probability": 0.929983 },
  "language": "fr",
  "language_confidence": 0.998098,
  "triggered_rules": ["ARBITER_PRIORITY_ESCALATION"],
  "pii_types_detected": [],
  "decision_reasons": [
    "escalate:hostility_abuse",
    "team_needs_human_confirmation",
    "top2_candidates:support_technique,autre"
  ],
  "input_truncated": false,
  "input_tokens": 13,
  "effective_tokens": 13,
  "max_input_tokens": 256,
  "hygiene_applied": [],
  "team_needs_confirmation": true,
  "latency": {
    "stage1_ms": 0.066,
    "queue_wait_ms": 0.021,
    "stage2_ms": 64.604,
    "stage3_ms": 0.063,
    "total_ms": 64.754,
    "cache_hit": false
  }
}
```

---

## Données d'entraînement (100 % synthétiques & auditées)

> **Transparence données** : 100 % du corpus (`dataset.json` → `data/dataset_clean.jsonl`) est composé de **données synthétiques**. Aucune donnée client réelle, aucun identifiant privé et aucune donnée propriétaire n'ont été utilisés.

* **Corpus brut → nettoyé** : `5 309` lignes brutes → **`4 468` tickets uniques** après suppression de `841` doublons (`590` train, `154` val, `97` test).
* **Découpage stratifié** : `train = 3 452` · `val = 523` · `test = 493` (disjoints par familles de templates).
* **Couverture multilingue** : `fr` (`1 655`) · `en` (`1 021`) · `es` (`973`) · `ar` (`819`).
* **Audit automatisé (`artifacts/audit_report.json`)** : `passed = true`, **0 erreur**, **0 avertissement**, **0 fuite exacte**, **0 quasi-doublon inter-splits**, **0 quasi-doublon intra-split** (diversité d'ouvertures `49,8 %`).
* **Lot de test gelé** : `493` tickets uniques dont **91,7 %** de cas difficiles, empreinte `test_sha256 = 6a2f08579287f94d898062f5f0ef40d9f6bfffc13e545564462cc0e08c86be46`.

---

## Résultats mesurés (`jhu-clsp/mmBERT-base`, `1024` tokens, 493 tickets gelés)

| Métrique (lot de test gelé, 493 uniques) | Baseline TF-IDF + LogReg | Fine-Tuné `mmBERT-base` (`1024` tok) | Écart |
| --- | --- | --- | --- |
| **Exactitude globale (6 têtes)** | 89,38 % | **97,97 %** | **+8,59 pts** |
| **`team` F1 macro** | 75,58 % | **92,65 %** | **+17,07 pts F1** |
| **`priority` rappel `P1`** | 80,21 % | **98,96 %** | **+18,75 pts P1** |
| **`churn_risk` F1** | 23,08 % | **95,31 %** | **+72,23 pts F1** |
| **`hostility_abuse` F1** | 74,88 % | **98,01 %** | **+23,13 pts F1** |
| **`legal_escalation` rappel** | 98,00 % | **100,0 %** | **+2,00 pts** |
| **`language` (`fr`/`en`/`es`/`ar`)** | 100,0 % | **100,0 %** | 0,0 pt |

### Comparatif runtimes CPU (sous-processus isolés, 493 tickets gelés, 2 threads, `allow_spinning=0`)

Voir l'analyse complète dans [ADR-006](docs/adr/006-cpu-runtime-pytorch-vs-onnx.md) :

| Runtime | Disque | Cold start | P50 / P95 | CPU / req | Repos | Pic RAM (`VmHWM`) | `team_f1` | `churn_f1` | Accord | Décision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `pytorch_fp32` | 1 173,9 Mo | 23,9 s | 119,5 / 145,4 ms | 231,4 ms | 0,16 % | 4 489,8 Mo *(> 3 Go)* | 95,27 % | 94,49 % | 100,0 % | `QUALIFIED` (réf.) |
| `onnx_fp32` | 1 174,6 Mo | 3,2 s | 72,7 / 82,2 ms | 131,2 ms | 0,00 % | 2 169,1 Mo | — | — | 100,0 % | `QUALIFIED` |
| **`onnx_fp16`** | **616,2 Mo** | *à re-confirmer* | **~85,9 ms P95** | — | **0,00 %** | **1 353,0 Mo (−816 Mo)** | — | — | **100,0 %** | **`RECOMMENDED`** (`Δlogit=0,0086`) |
| `onnx_int8_dynamic` | 294,7 Mo | 1,8 s | 64,3 / 86,2 ms | 113,7 ms | 0,00 % | 820,7 Mo | 93,86 % | **74,77 %** | 97,77 % | `REJECTED` (−19,7 pts churn) |

---

## Limites connues & Roadmap `v3.0`

* **Montée en contexte `1024` tokens (`v3.0.0`)** : padding dynamique prêt dans `ml/train_mmBert.py`, parité ONNX multi-longueurs (`16`, `128`, `256`, `512`, `1024`) prête dans `ml/export_onnx.py` et UI Vue 3 dynamique branchée sur `GET /v1/capabilities` + `POST /v1/tokens/count`. Reste à lancer le fine-tuning `v3.0.0` enrichi en longs emails (`fr`, `en`, `es`, `ar`) et recalibrer `routing_policy.json` en `1.2.0` sur `val`.
* **Formulations diplomatiques anglaises de `churn_risk`** : renforcement ciblé en `train` sur les menaces indirectes de départ couplées à une panne critique `P1`.
* **Mesures réelles sur l'hôte cible** : publication des latences P50/P95/P99 et de la RAM mesurées directement sur **Intel Xeon E3-1220 v2** dès le déploiement production.

---

## Architecture du dépôt (Library-First)

```text
src/mmBert_router/
├── config.py          # Chargeur d'environnement fail-fast (MAX_INPUT_TOKENS, OVER_LIMIT_POLICY, HYGIENE_*, ONNX_PRECISION, TRUSTED_PROXIES)
├── core/              # Noyau métier pur (ZÉRO dépendance FastAPI / PyTorch / ONNX / SQLite)
│   ├── hygiene.py     # Stage 1A configurable (disclaimers finaux, logs, fils transférés, anti-ReDoS)
│   ├── guardrails.py  # Stage 1B externalisé (config/guardrail_rules.json, anti-ReDoS)
│   └── router.py      # Orchestrateur hybride 3 étages + TokenLimitExceededError
├── infra/             # onnx_backend.py, mmBert_backend.py, concurrency.py, postprocess.py, model_arch.py & SQLite WAL
└── api/               # Exposition FastAPI, OpenAPI 3.1, /v1/capabilities, /v1/tokens/count, RFC 9457, rate-limit, idempotence
ml/                    # Pipeline hors ligne (prepare, audit, baseline, train_mmBert, red_team, export_onnx, benchmark_runtimes, tune_policy, evaluate)
frontend/              # SPA statique Vue.js 3 + TypeScript strict + Vite + Tailwind CSS (jauge tokens temps réel)
config/                # routing_policy.json, hygiene_rules.json, guardrail_rules.json & 8 scénarios pièges
artifacts/             # audit_report.json, benchmarks.json & runtime_benchmarks.json
docs/                  # 6 ADR, guide ML, runbook opérationnel
tests/                 # Tests d'architecture AST, unitaires, intégration API, concurrence, hygiène & ML
```

---

## Pré-requis & installation complète de l'environnement

Pour reproduire **100 %** de l'environnement (dev local, build frontend, tests, entraînement GPU et export ONNX) :

| Outil | Version recommandée | Rôle |
| --- | --- | --- |
| **Git** | ≥ 2.40 | Clonage du dépôt |
| **Python** | **3.12** | API FastAPI, tests & pipeline ML |
| **`uv`** | Dernière | Gestion rapide du virtualenv et des dépendances (`pyproject.toml`) |
| **Node.js & npm** | **22 LTS** | Build & tests du frontend Vue 3 + Vite + Tailwind CSS |
| **Docker & Compose v2** | Dernière | Démo autonome, dev hot-reload & production |
| **GPU NVIDIA + CUDA** *(optionnel)* | ≥ 12 Go VRAM | Uniquement pour ré-entraîner `jhu-clsp/mmBERT-base` en `1024` tokens |
| **Ollama** *(optionnel)* | Dernière | Uniquement pour le red-teaming adversarial (`qwen4:35b-a3b`) |

### Installation rapide — Linux (Debian / Ubuntu / Pop!_OS)

```bash
# 1. Outils système & Python 3.12
sudo apt update && sudo apt install -y git curl python3.12 python3.12-venv

# 2. uv (gestionnaire Python)
curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env" 2>/dev/null || export PATH="$HOME/.local/bin:$PATH"

# 3. Node.js 22 LTS (via nvm)
curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.1/install.sh | bash
source "$HOME/.nvm/nvm.sh"
nvm install 22 && nvm use 22

# 4. Docker Engine + Compose v2 (si non installé)
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker "$USER"   # puis reconnecter la session

# 5. (Optionnel) Ollama pour le red-teaming adversarial
curl -fsSL https://ollama.com/install.sh | sh
```

### Installation rapide — Windows (PowerShell + `winget`)

```powershell
winget install --id Git.Git -e
winget install --id Python.Python.3.12 -e
winget install --id astral-sh.uv -e
winget install --id OpenJS.NodeJS.LTS -e
winget install --id Docker.DockerDesktop -e
# (Optionnel) Ollama :
winget install --id Ollama.Ollama -e
```

### Vérification des versions & clonage

```bash
git --version && python3 --version && uv --version && node --version && npm --version && docker compose version
# (Optionnel GPU) Vérifier CUDA : nvidia-smi

git clone https://github.com/nicolas-lombardandco/mmbert-ticket-router.git
cd mmbert-ticket-router
cp .env.example .env
```

---

## Développement local & prise en main rapide

### Option 1 : Mode démo autonome en une commande (backend `stub`)

```bash
docker compose up --build
```

Accès direct : `http://localhost:3000` (Playground + Preuves ML) et `http://localhost:3000/docs` (OpenAPI 3.1).

### Option 2 : Développement hot-reload avec ONNX Runtime FP32 + Vite HMR

```bash
docker compose -f docker-compose.dev.yml up --build
```

* **Frontend Vue 3 (HMR)** : `http://localhost:5173`
* **API FastAPI (`--reload`, CPU 2 threads)** : `http://localhost:3000`
* **Vérification du backend actif** : `curl -s http://localhost:3000/healthz` *(doit indiquer `"backend":"onnx_cpu_fp32"`)*

*(Tous les paramètres des fichiers `docker-compose*.yml` sont surchargeables via `.env` ou variables shell, ex. `INFERENCE_BACKEND=stub STRICT_MODEL_CHECK=false docker compose -f docker-compose.dev.yml up`.)*

### Option 3 : Développement natif sans Docker

```bash
uv venv --python 3.12
uv pip install -e ".[api,onnx_cpu,dev]"

# Qualité & tests
.venv/bin/ruff check src/ ml/ tests/
.venv/bin/python -m mypy src/mmBert_router
.venv/bin/pytest -q

# Frontend
cd frontend && npm ci && npm run build
```

---

## Pipeline ML reproductible (station GPU locale)

### 1. Installer les dépendances ML

```bash
uv pip install -e ".[api,ml,dev]"
```

### 2. Nettoyer et auditer le dataset (bloquant)

```bash
.venv/bin/python -m ml.prepare_dataset --input dataset.json --output data/dataset_clean.jsonl
.venv/bin/python -m ml.audit_dataset --dataset data/dataset_clean.jsonl --output artifacts/audit_report.json
```

### 3. Entraîner `jhu-clsp/mmBERT-base` (`v2_mlp_wpool`, padding dynamique)

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m ml.train_mmBert \
  --dataset data/dataset_clean.jsonl \
  --output-dir models/mmBert-ticket-router-v1 \
  --arch-version v2_mlp_wpool \
  --epochs 10 --batch-size 2 --grad-accum 8 \
  --lr 3e-5 --max-length 1024 --grad-checkpointing \
  --model-version mmbert-ticket-router-v2.0.0
```

Le checkpoint autonome exporté dans `models/mmBert-ticket-router-v1/` contient `model.safetensors`, `head_config.json` (source de vérité de `max_length`), `manifest.json` (empreinte SHA-256 + températures par tête/drapeau), `encoder/` et `tokenizer/`.

### 4. Red-teaming adversarial optionnel (Ollama — `qwen4:35b-a3b`)

Génère des *hard negatives* synthétiques (anti-contamination stricte contre le split `test`, déchargement automatique VRAM en fin d'exécution) avec [`qwen4:35b-a3b`](https://ollama.com/library/qwen4:35b-a3b) :

```bash
ollama pull qwen4:35b-a3b

.venv/bin/python -m ml.red_team \
  --model qwen4:35b-a3b \
  --rounds 16 \
  --dataset data/dataset_clean.jsonl \
  --output artifacts/hard_negatives.jsonl
```

### 5. Export ONNX Runtime (`fp32` + `fp16` + `int8_dynamic`)

```bash
.venv/bin/python -m ml.export_onnx \
  --model-dir models/mmBert-ticket-router-v1 \
  --precisions fp32 fp16 int8_dynamic
```

*Note : la conversion FP16 utilise `onnxruntime.transformers.float16.convert_float_to_float16` avec `disable_shape_infer=True`, `keep_io_types=True` et un tri topologique post-conversion. La parité numérique est vérifiée automatiquement aux longueurs `16`, `128`, `256`, `512` et `1024` tokens.*

### 6. Benchmark isolé des 4 runtimes (`pytorch_fp32`, `onnx_fp32`, `onnx_fp16`, `onnx_int8_dynamic`)

```bash
.venv/bin/python -m ml.benchmark_runtimes \
  --model-dir models/mmBert-ticket-router-v1 \
  --dataset data/dataset_clean.jsonl \
  --output artifacts/runtime_benchmarks.json \
  --runtimes pytorch_fp32 onnx_fp32 onnx_fp16 onnx_int8_dynamic
```

### 7. Calibration de politique (`val` uniquement) & évaluation gelée

```bash
.venv/bin/python -m ml.tune_policy \
  --dataset data/dataset_clean.jsonl \
  --model-dir models/mmBert-ticket-router-v1 \
  --policy-version 1.2.1

.venv/bin/python -m ml.evaluate \
  --dataset data/dataset_clean.jsonl \
  --model-dir models/mmBert-ticket-router-v1 \
  --output artifacts/benchmarks.json \
  --audit-report artifacts/audit_report.json \
  --policy config/routing_policy.json \
  --examples config/examples.json \
  --bench-samples 30
```

---

## Mise en production (Debian 12 + Traefik)

### 1. Prérequis & vérification hôte

* Réseau Docker externe `frontend` géré par Traefik (récupérer son CIDR pour `TRUSTED_PROXIES` via `docker network inspect frontend --format '{{range .IPAM.Config}}{{.Subnet}}{{end}}'`).
* DNS `mmbert-ticket-router-r-d.lombardandco.fr` pointant vers le serveur.
* Relevé de référence avant déploiement : `uptime && free -h && df -h / && docker stats --no-stream`.

### 2. Packaging ZIP prêt pour la prod (Linux / Git Bash / PowerShell)

Des scripts interactifs compilent le frontend Vue 3, collectent uniquement les fichiers requis (sans `.git`, `.venv`, `ml/`, `tests/`, `data/`, `dataset.json`) et génèrent `dist_release/mmbert-router-<mode>-<model>-<timestamp>.zip` :

* **Installation neuve** : inclut `.env.example` et un **`docker-compose.yml` de production autonome** (plus besoin de `-f docker-compose.prod.yml`).
* **Mise à jour** : exclut strictement `.env`, `.env.example` et tous les `docker-compose*.yml` pour préserver ta config serveur (`config/` optionnel).
* **Choix modèle ONNX** : `fp16` (recommandé), `fp32`, `fp16 + fp32`, ou `aucun` (mise à jour code seul).

```bash
# Linux / Git Bash Windows
chmod +x scripts/build_prod_zip.sh
./scripts/build_prod_zip.sh
```

```powershell
# Windows PowerShell
powershell -ExecutionPolicy Bypass -File .\scripts\build_prod_zip.ps1
```

### 3. Transfert des artefacts ONNX & contrôle d'intégrité

Seuls les fichiers requis pour la précision choisie (`model_fp16.onnx` recommandé, ou `model_fp32.onnx`) sont nécessaires en production :

```bash
rsync -avz \
  models/mmBert-ticket-router-v1/model_fp16.onnx \
  models/mmBert-ticket-router-v1/manifest.json \
  models/mmBert-ticket-router-v1/head_config.json \
  models/mmBert-ticket-router-v1/tokenizer \
  user@serveur:/opt/mmBert-ticket-router/models/mmBert-ticket-router-v1/

# Sur le serveur : vérifier l'empreinte SHA-256 contre manifest.json
cd /opt/mmBert-ticket-router
sha256sum models/mmBert-ticket-router-v1/model_fp16.onnx
grep -A4 '"fp16"' models/mmBert-ticket-router-v1/manifest.json
```

### 4. Démarrage durci & vérifications

```bash
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build

curl -fsS https://mmbert-ticket-router-r-d.lombardandco.fr/healthz
curl -fsS https://mmbert-ticket-router-r-d.lombardandco.fr/readyz
curl -fsS https://mmbert-ticket-router-r-d.lombardandco.fr/v1/capabilities
curl -fsS https://mmbert-ticket-router-r-d.lombardandco.fr/v1/metrics/summary
```

La surcharge production (`docker-compose.prod.yml`) impose :

* `INFERENCE_BACKEND=onnx_cpu`, `ONNX_PRECISION=fp16`, `INFERENCE_TIMEOUT_MS=10000`, `QUEUE_WAIT_TIMEOUT_MS=15000`, `STRICT_MODEL_CHECK=true`, `ALLOW_PUBLIC_FALLBACK=false`, volume modèle en **lecture seule** (`/app/models:ro`)
* `cpus: "2.0"`, `mem_limit: 3g`, `memswap_limit: 3g`, `read_only: true`, utilisateur non-root `appuser` (UID `10001`)
* `TRUSTED_PROXIES` aligné sur Traefik, double rate-limit (Traefik + FastAPI) et logs bornés (`3 × 10 Mo`, zéro PII)

**Rollback immédiat (< 60 s)** :

```bash
docker compose -f docker-compose.yml -f docker-compose.prod.yml down
```

---

## Tests, CI & Décisions d'Architecture (ADR)

* **Qualité vérifiée en CI** (`.github/workflows/ci.yml`) : `ruff`, `mypy --strict`, test AST Library-First (zéro import `torch`/`fastapi`/`onnxruntime`/`sqlite3` dans `core/`), job `onnx-isolation` (vérifie l'absence totale de `torch`/`transformers`), `pytest`, build TypeScript/Vite et build Docker `RUNTIME_BACKEND=onnx`.
* **Dossiers d'Architecture (ADR)** :
  * [ADR-001](docs/adr/001-mmBert-encoder-vs-llm.md) : encodeur Système 1 `mmBERT-base` vs LLM génératif
  * [ADR-002](docs/adr/002-vue-static-vs-nuxt-ssr.md) : Vue.js 3 statique vs Nuxt.js SSR
  * [ADR-003](docs/adr/003-sqlite-wal-vs-distributed.md) : conteneur autonome SQLite WAL vs pile distribuée
  * [ADR-004](docs/adr/004-abstention-and-cpu-bounds.md) : politique d'abstention `HUMAN_TRIAGE` et bornage CPU 2 threads
  * [ADR-005](docs/adr/005-custom-multihead-vs-mmBert-sdk.md) : classifieur multi-têtes PyTorch dédié sur `mmBERT-base` vs SDK générique externe
  * [ADR-006](docs/adr/006-cpu-runtime-pytorch-vs-onnx.md) : runtime CPU de production — PyTorch FP32 vs ONNX FP32 vs ONNX FP16 vs ONNX INT8 dynamique
* **Exploitation & ML** : [Guide ML](docs/ml-guide.md) · [Runbook Ops](docs/runbook.md)
