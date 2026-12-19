# ADR-004 : Politique d'abstention `HUMAN_TRIAGE` et bornage CPU à 2 threads

## Contexte
Un routage automatique aveugle sur des tickets ambigus dégrade les opérations support. Côté infrastructure, un serveur mutualisé à 4 threads physiques déjà chargé ne doit jamais être saturé.

## Décision
1. Appliquer une double condition pour `AUTO_ROUTE` (seuil par équipe + marge minimale top-1/top-2), sinon basculer en `HUMAN_TRIAGE`.
2. Borner PyTorch/OpenMP à 2 threads, 1 inférence neuronale simultanée (sémaphore), file bornée à 4 requêtes, timeout à 3 000 ms et circuit breaker.

## Conséquences
- **Positives** : élimine les erreurs silencieuses sur la zone grise, protège les services voisins (Traefik, Supabase, WireGuard, TeamSpeak) et prévient tout OOM.
- **Négatives** : en cas de pic simultané au-delà de la file, des réponses HTTP `503` pédagogiques avec `Retry-After` sont renvoyées.
