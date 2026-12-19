# Runbook Opérationnel — `mmBert-ticket-router`

## 1. Déploiement sur Debian 12 derrière Traefik

1. Vérifier l'état de référence de l'hôte : `uptime`, `free -h`, `df -h /`.
2. Copier le checkpoint fine-tuné (`model.safetensors`, `head_config.json`, `manifest.json`, `encoder/`, `tokenizer/`) dans `./models/mmBert-ticket-router-v1/`.
3. Vérifier l'empreinte SHA-256 : `sha256sum models/mmBert-ticket-router-v1/model.safetensors`.
4. Démarrer la pile de production :
   ```bash
   docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build
   ```
5. Vérifier les sondes :
   ```bash
   curl -fsS https://mmBert-ticket-router-r-d.lombardandco.fr/healthz
   curl -fsS https://mmBert-ticket-router-r-d.lombardandco.fr/readyz
   ```

## 2. Supervision sur hôte mutualisé sans swap

- Surveiller `docker stats mmBert-ticket-router` (RAM cible < 2,6 Gio, plafond dur 3 Gio).
- Surveiller `GET /v1/metrics/summary` (latence P50/P95 hors cache, taux 429/503, `circuit_state`).
- Les journaux Docker sont bornés à 3 × 10 Mo et ne contiennent jamais de texte de ticket ni de PII.

## 3. Procédure de rollback (< 60 s)

Critères de rollback : *load average* 5 min > 3,8 causé par le service, RAM disponible hôte < 6 Gio, ou taux d'erreurs 5xx > 2 % sur 5 minutes.

```bash
docker compose -f docker-compose.yml -f docker-compose.prod.yml down
# Ou restaurer le dossier models/mmBert-ticket-router-v1 précédent puis relancer up -d
```
