# ADR-002 : Frontend statique Vue.js 3 (Vite) contre Nuxt.js SSR

## Contexte
L'interface est une console interactive à deux vues (Playground Live + Preuves ML & FinOps) destinée à être hébergée sur un serveur mutualisé sans swap.

## Décision
Compiler une SPA statique Vue.js 3 + TypeScript strict + Tailwind CSS servie directement par FastAPI dans le même conteneur.

## Conséquences
- **Positives** : zéro processus Node.js en production (0 Mo RAM gaspillée), bundle ultra-léger (~36 Ko gzip), déploiement mono-conteneur simple.
- **Négatives** : pas de SSR dynamique (non nécessaire pour une console interactive d'API).
