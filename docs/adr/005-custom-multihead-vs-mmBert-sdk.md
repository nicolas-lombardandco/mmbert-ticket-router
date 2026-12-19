# ADR-005 : Classifieur multi-têtes PyTorch dédié sur `mmBERT-base` contre SDK générique mmBert (Option A)

## Contexte
L'objectif de production est un triage multi-têtes sur une **taxonomie fermée** (`6` équipes, `4` priorités, `3` drapeaux critiques, `4` langues) déployé sur un serveur dédié Linux Intel Xeon 4 cœurs sans GPU ni swap.

## Décision
Charger directement le backbone multilingue `mmBERT-base` (322M, issu de mmBert) avec **4 têtes linéaires dédiées et *mean pooling* masqué** en PyTorch pur, plutôt que d'embarquer le SDK générique mmBert/VegaML.

## Conséquences
- **Positives** :
  - Une **seule passe avant** pour les 6 têtes (~114 ms P50 sur 2 threads CPU locaux).
  - **Zéro dépendance SDK superflue** en production (seuls `torch`, `transformers`, `safetensors`).
  - Contrôle total sur le **mean pooling masqué** (`ModernBert`), la pondération de classes, la **calibration par tête/drapeau** (`temperature scaling`) et l'exécution strictement bornée (sémaphore + file atomique + *circuit breaker*).
- **Négatives** :
  - Taxonomie fermée (un changement de classes impose un ré-entraînement ciblé des têtes).
