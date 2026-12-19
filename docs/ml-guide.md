# Guide ML & Reproductibilité — `mmBert-ticket-router`

## 1. Taxonomie figée (6 têtes)
- `team` (6 classes) : `facturation`, `support_technique`, `securite_rgpd`, `commercial`, `litige_juridique`, `autre`
- `priority` (4 niveaux ordinaux) : `P1` (critique), `P2` (majeure), `P3` (standard), `P4` (mineure/cosmétique)
- 3 drapeaux booléens : `churn_risk`, `legal_escalation`, `hostility_abuse`
- `language` (4 langues) : `fr`, `en`, `es`, `ar`

## 2. Commandes reproductibles (station GPU locale)
```bash
# 1. Nettoyage, déduplication & audit qualité (0 fuite inter-splits)
python -m ml.prepare_dataset --input dataset.json --output data/dataset_clean.jsonl
python -m ml.audit_dataset --dataset data/dataset_clean.jsonl --output artifacts/audit_report.json

# 2. Fine-tuning multi-têtes mmBERT-base + calibration par tête/drapeau sur val
python -m ml.train_mmBert --dataset data/dataset_clean.jsonl --output-dir models/mmBert-ticket-router-v1

# 3. Red-teaming adversarial optionnel (Ollama)
python -m ml.red_team --model mistral:latest --rounds 8 --output artifacts/hard_negatives.jsonl

# 4. Évaluation (baseline TF-IDF vs mmBERT-base) + benchmarks GPU vs CPU (1/2/4 threads)
python -m ml.evaluate --dataset data/dataset_clean.jsonl --model-dir models/mmBert-ticket-router-v1 --output artifacts/benchmarks.json
```
