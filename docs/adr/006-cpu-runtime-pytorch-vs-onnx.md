# ADR-006 : Runtime CPU de production — PyTorch FP32 vs ONNX FP32 vs ONNX FP16 vs ONNX INT8 dynamique

- **Statut** : Accepté (qualification finale sur l'hôte Xeon prévue à l'Étape 5 avec bascule sans code vers `onnx_fp32` si nécessaire)
- **Date** : Décembre 2026
- **Modèle évalué** : `mmbert-ticket-router-v2.0.0` (`jhu-clsp/mmBERT-base`, architecture `v2_mlp_wpool`, 322M paramètres)
- **Références liées** : [ADR-001](001-mmBert-encoder-vs-llm.md), [ADR-004](004-abstention-and-cpu-bounds.md), [ADR-005](005-custom-multihead-vs-mmBert-sdk.md)

---

## Contexte

Le service `mmBert-ticket-router` tourne en production sur un serveur dédié mutualisé **Debian 12** équipé d'un **Intel Xeon E3-1220 v2** (architecture Ivy Bridge 2012, 4 cœurs / 4 threads, jeu d'instructions **AVX1 + F16C**, **sans AVX2, sans VNNI et sans calcul matriciel FP16 natif**, DDR3, **0 octet de swap**, *load average* de fond d'environ `2,15` partagé avec Traefik, Supabase, WireGuard et TeamSpeak).

Le conteneur de production est strictement borné par `cpus: "2.0"`, `mem_limit: 3g` et `memswap_limit: 3g` (voir [ADR-004](004-abstention-and-cpu-bounds.md)). Dans ce contexte sans swap, le choix du runtime d'inférence CPU conditionne directement :

1. **La survie mémoire (anti-OOM-Kill)** : le pic mémoire (`VmHWM`) au chargement et sous charge doit rester largement sous `3 072 Mo`.
2. **La sobriété CPU au repos** : les threads du runtime ne doivent pas pratiquer d'attente active (*thread spinning*) entre deux requêtes, au risque de dégrader le *load average* de l'hôte partagé.
3. **La latence P95 et le temps de démarrage à froid (*cold start*)** sur 2 threads CPU.
4. **L'absence totale de régression critique** sur les 6 têtes calibrées — en particulier `p1_recall`, `legal_escalation_recall`, `churn_risk_f1`, `hostility_abuse_f1` et `team_f1_macro`.
5. **La légèreté de l'image Docker de production** : éliminer `torch` et `transformers` de l'image finale si ONNX Runtime (`onnxruntime` + `tokenizers` Rust + `numpy`) tient ses engagements.

---

## Options évaluées & détails de conversion

Quatre runtimes ont été construits à partir exactement du même checkpoint validé (`models/mmBert-ticket-router-v1/model.safetensors`, `test_sha256 = 6a2f08579287f94d898062f5f0ef40d9f6bfffc13e545564462cc0e08c86be46`) :

1. **`pytorch_fp32`** *(référence historique)* : exécution PyTorch CPU-only + `transformers`.
2. **`onnx_fp32`** : export ONNX opset 17 avec axes dynamiques (`batch_size`, `sequence_length`), `do_constant_folding=True`, `ORT_ENABLE_ALL`, `allow_spinning=0`, tokenisation Rust pure (`tokenizers`), zéro PyTorch.
3. **`onnx_fp16`** : conversion depuis `model_fp32.onnx` via `onnxruntime.transformers.float16.convert_float_to_float16` avec `keep_io_types=True`, `disable_shape_infer=True`, **protection FP32 des opérateurs numériquement sensibles** (`LayerNormalization`, `SimplifiedLayerNormalization`, `SkipLayerNormalization`, `Softmax`, `ReduceMean`, `Pow`, `Sqrt`, `Cast`, `Resize`) et **exclusion explicite des 4 têtes MLP finales et de `layer_weights`** (`node_block_list`).
4. **`onnx_int8_dynamic`** : quantification dynamique des poids (`MatMul`/`Gemm`) depuis `model_fp32.onnx` avec exclusion des 44 nœuds appartenant aux 4 têtes finales.

*(Les formats **FP8** — conçu pour les GPU Ada/Hopper/Blackwell — et **INT8 statique QDQ** — complexe à calibrer et plus fragile hors distribution sans AVX2/VNNI — ont été écartés dès la conception.)*

---

## Protocole de mesure (lot de test gelé complet : 493 tickets)

Chaque runtime a été évalué dans un **sous-processus Python strictement isolé** (`ml/benchmark_runtimes.py`) afin d'éviter toute pollution de RAM entre allocateurs et de mesurer fidèlement `VmRSS` et `VmHWM` via `/proc/self/status`, le temps CPU via `resource.getrusage`, ainsi qu'une fenêtre d'observation de **5 secondes au repos** après les 493 inférences pour détecter tout *thread spinning*.

Paramètres identiques sur les 4 exécutions : `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `intra_op_num_threads=2`, `inter_op_num_threads=1`, `session.intra_op.allow_spinning=0`, `batch_size=1`, `bypass_cache=True`, 5 passes de warmup préalable.

### Résultats comparatifs complets (493 tickets gelés)

| Runtime | Disque | Cold Start | P50 / P95 / P99 | CPU / req | CPU repos | RAM RSS → Pic (`VmHWM`) | `max_abs_diff` | Accord `team` | Acc globale | `team_f1` | `churn_f1` | `hostility_f1` | `P1` / `legal` rec | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `pytorch_fp32` | 1 173,9 Mo | 21,04 s | 109,6 / 137,7 / 152,8 ms | 215,1 ms | 0,16 % | 2 134,5 → **4 489,8 Mo** | 0,0 | 100,0 % | 97,84 % | 95,27 % | 94,49 % | 97,14 % | 97,92 % / 100,0 % | `QUALIFIED` (réf.) |
| `onnx_fp32` | 1 174,6 Mo | 2,99 s | 69,2 / 93,1 / 100,1 ms | 126,2 ms | 0,00 % | 1 607,7 → 2 169,2 Mo | 0,00001 | 100,0 % | 97,84 % | 95,27 % | 94,49 % | 97,14 % | 97,92 % / 100,0 % | `QUALIFIED` (repli) |
| **`onnx_fp16`** | **587,6 Mo** | **2,56 s** | **70,0 / 91,4 / 99,6 ms** | **125,2 ms** | **0,00 %** | **1 353,2 → 1 353,2 Mo** | **0,03644** | **100,0 %** | **97,84 %** | **95,27 %** | **94,49 %** | **97,14 %** | **97,92 % / 100,0 %** | **`RECOMMENDED`** |
| `onnx_int8_dynamic` | 294,7 Mo | 1,75 s | 59,9 / 80,2 / 91,1 ms | 106,5 ms | 0,00 % | 639,8 → 820,9 Mo | 1,94737 | 97,77 % | 96,52 % | 93,86 % | **74,77 %** | 95,90 % | 95,31 % / 98,00 % | **`REJECTED`** |

### Portes automatiques de qualification appliquées

Une variante est automatiquement classée **`REJECTED`** si l'une des conditions suivantes est violée :
- Perte de `team_f1_macro`, `churn_risk_f1` ou `hostility_abuse_f1` supérieure à **0,5 point** par rapport à `pytorch_fp32`.
- `p1_recall` ou `legal_escalation_recall` inférieur à **95,0 %**.
- Taux d'accord de routage d'équipe inférieur à **98,5 %**.
- CPU au repos supérieur à **2,0 %** (signe de *thread spinning*) ou dérive mémoire supérieure à `150 Mo`.

---

## Analyse des constats majeurs

### 1. Pourquoi `pytorch_fp32` ne peut pas aller en production sous `mem_limit: 3g`
Le pic mémoire (`VmHWM`) de `pytorch_fp32` atteint **4 489,8 Mo** dès le chargement des poids et du graphe, soit **+1,42 Go au-dessus du plafond de `3 Go` sans swap**. En production sur Debian 12, le conteneur PyTorch aurait été tué par l'OOM-Killer du noyau Linux au démarrage ou au premier redémarrage.

### 2. Pourquoi `onnx_fp16` surpasse même `onnx_fp32`
Contrairement à l'intuition courante voulant que FP16 soit pénalisant sur CPU x86, les mesures révèlent trois bénéfices cumulés :
- **Aucune pénalité de latence (`70,0 ms` P50 / `91,4 ms` P95 vs `69,2 / 93,1 ms` en FP32)** : avec `ORT_ENABLE_ALL`, ONNX Runtime décompresse et pré-pack les tenseurs FP16 dans ses buffers d'exécution dès l'ouverture de la session (ce qui explique un RSS de `1 351 Mo` pour `588 Mo` sur disque) au lieu de payer des `Cast` à chaque requête.
- **Disparition totale du pic mémoire de chargement (`1 353,2 Mo` pic = RSS établi)** : en FP32, charger un protobuf de `1,17 Go` tout en allouant les buffers d'exécution génère un pic transitoire de `+562 Mo` (`2 169,2 Mo`). Avec `model_fp16.onnx` (`587,6 Mo`), ce pic disparaît complètement — soit **−69,9 % de pic RAM vs PyTorch** (`−3,14 Go`) et **−37,6 % vs ONNX FP32** (`−816 Mo`), laissant plus de `1,65 Go` de marge de sécurité sous le plafond `3 Go`.
- **Parité décisionnelle intégrale (`0,00 pt` de perte)** : la protection des nœuds `LayerNormalization`/`Softmax`/`ReduceMean` et des 4 têtes MLP maintient `max_abs_logit_diff` à `0,03644`, avec **100,0 % d'accord** et des métriques strictement identiques jusqu'à la quatrième décimale sur les 493 tickets.
- **Zéro fuite mémoire et zéro *spinning*** : dérive de `+2,5 Mo` seulement sur 493 inférences consécutives (`1 350,7 → 1 353,2 Mo`) et `0,00 %` de CPU au repos.

### 3. Pourquoi `onnx_int8_dynamic` est formellement rejeté
Malgré une empreinte RAM très basse (`820,9 Mo`) et un gain de `10,1 ms` en P50 face à `onnx_fp16`, la quantification dynamique INT8 sur l'encodeur ModernBERT/mmBERT provoque une dérive de logits (`1,947`) qui détruit les signaux fins :
- `churn_risk_f1` : **−19,72 pts** (`94,49 % → 74,77 %`)
- `p1_recall` : **−2,61 pts** (`97,92 % → 95,31 %`)
- `legal_escalation_recall` : **−2,00 pts** (`100,0 % → 98,00 %`)
- `team_f1_macro` : **−1,41 pt** (`95,27 % → 93,86 %`)
- `hostility_abuse_f1` : **−1,24 pt** (`97,14 % → 95,90 %`)
- Accord de routage : **97,77 %** (sous la porte bloquante de `98,5 %`)

Sacrifier près de 20 points de F1 sur la détection de churn pour économiser 10 millisecondes est inacceptable en production.

---

## Décision

1. **Retenir `onnx_fp16` comme runtime de production par défaut** (`INFERENCE_BACKEND=onnx_cpu`, `ONNX_PRECISION=fp16`), servi dans une **image Docker mince 100 % sans PyTorch ni Transformers** (`onnxruntime` + `tokenizers` Rust + `numpy`, `allow_spinning=0`, vérification SHA-256 stricte au démarrage).
2. **Conserver `onnx_fp32` comme repli immédiat sans modification de code** (`ONNX_PRECISION=fp32`, déjà qualifié à `100 %` d'accord et `2 169 Mo` pic sous le plafond `3 Go`).
3. **Rejeter définitivement `onnx_int8_dynamic`** (documenté dans `artifacts/runtime_benchmarks.json` et l'onglet Preuves ML du frontend).

---

## Conséquences & plan de qualification sur l'hôte cible (Xeon E3-1220 v2)

### Gains immédiats validés
- **Démarrage à froid 8,2× plus rapide** (`21,04 s → 2,56 s`).
- **Latence P50 réduite de 36,2 %** (`109,6 ms → 69,95 ms`) et **P95 réduite de 33,6 %** (`137,7 ms → 91,44 ms`).
- **Charge CPU/requête réduite de 41,8 %** (`215,1 ms → 125,2 ms`) et **CPU au repos à 0,00 %**.
- **Pic RAM divisé par 3,3** (`4 490 Mo → 1 353 Mo`) et **poids disque divisés par 2** (`1 175 Mo → 588 Mo`).
- **Image Docker de production réduite sous ~450 Mo** (suppression complète de `torch` et `transformers`, vérifiée par un job dédié en CI).

### Qualification directe sur le Xeon E3-1220 v2 (Étape 5)
Le Xeon Ivy Bridge disposant de `F16C` + `AVX1` (sans `AVX2`), les deux fichiers `model_fp16.onnx` et `model_fp32.onnx` seront comparés sur 30 requêtes fraîches directement sur Debian 12 lors de la mise en ligne :
- Si `onnx_fp16` conserve une latence équivalente ou meilleure à `onnx_fp32` sur le Xeon, `model_fp32.onnx` est supprimé du serveur et `ONNX_PRECISION=fp16` est verrouillé définitivement.
- Si Ivy Bridge pénalise la latence FP16, la bascule vers `ONNX_PRECISION=fp32` s'effectue en moins de 30 secondes par simple variable d'environnement dans `docker-compose.prod.yml`.

| Environnement matériel | Runtime | P50 / P95 | RAM RSS (`docker stats`) | CPU au repos | Statut |
| --- | --- | ---: | ---: | ---: | --- |
| Station locale (2 threads, 493 tickets) | `onnx_fp16` | 70,0 / 91,4 ms | 1 353 Mo (pic 1 353 Mo) | 0,00 % | Mesuré & validé |
| Intel Xeon E3-1220 v2 (Debian 12, 2 threads) | `onnx_fp16` vs `onnx_fp32` | *À relever à l'Étape 5* | *À relever à l'Étape 5* | *Cible < 1 %* | En attente déploiement |