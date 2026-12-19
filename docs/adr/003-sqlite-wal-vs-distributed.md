# ADR-003 : Conteneur autonome SQLite WAL contre pile distribuée

## Contexte
Le projet doit être portable (lancement local en une commande par un recruteur) et ne pas coupler son cycle de vie à Supabase, Redis ou Celery sur l'hôte partagé.

## Décision
Embarquer une base SQLite locale en mode WAL stockant exclusivement des compteurs entiers agrégés et des seaux d'histogramme de latence (aucune colonne texte libre).

## Conséquences
- **Positives** : zéro dépendance externe, conformité RGPD structurelle (impossibilité physique de stocker un ticket), empreinte disque minuscule (< 5 Mo).
- **Négatives** : adapté à une instance unique (suffisant pour le profil cible et le serveur 4 cœurs).
