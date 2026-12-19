# ADR-001 : Encodeur Système 1 `mmBERT-base` (322M) contre LLM génératif

## Contexte
Le système doit trier des tickets clients multilingues (`fr`, `en`, `es`, `ar`) en temps réel sur un serveur dédié Linux Intel Xeon E3-1220 v2 (4 cœurs, 0 octet de swap, 100 % CPU).

## Décision
Retenir un modèle encodeur non-autorégressif multilingue `mmBERT-base` (322M) fine-tuné multi-têtes plutôt qu'une API LLM externe ou un LLM 7B/8B local.

## Conséquences
- **Positives** : latence prévisible en une seule passe avant (< 350 ms CPU cible, < 20 ms GPU), 0 € de coût marginal par million de tickets, souveraineté totale (aucune donnée transmise à un tiers), sorties probabilistes calibrées.
- **Négatives** : nécessite un jeu de données supervisé et une boucle de fine-tuning / calibration hors ligne.
