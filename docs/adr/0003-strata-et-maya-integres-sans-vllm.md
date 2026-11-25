# Strata et Maya sont intégrés au dépôt, vLLM est abandonné

Les moteurs retenus dans cette décision sont Strata (github.com/Niko1221/Strata) et Maya (github.com/mw00/project-maya), deux projets tiers sous licence MIT dérivés de llama.cpp. Leurs sources sont importées dans le dépôt par `git subtree` (dans `modules/llm/engines/{strata,maya}`) et modifiées pour exposer le contrat gRPC du produit. Le retrait de vLLM à ce stade ramenait l'intégration des LLM à un seul type de moteur.

## Conséquences

Le module LLM utilise désormais Maya pour GLM 5.3 Flash et vLLM pour Inkling 2 Mini. Strata et son modèle Qwen sont retirés du catalogue. L'artefact Inkling contient le wheel CUDA de vLLM avec le correctif Ampere épinglé, et un adaptateur au contrat gRPC du Brain. Voir [la préparation de l'artefact](../../modules/llm/engines/inkling/README.serveur-ia.md).

- On garde leurs fichiers `LICENSE` et les mentions de copyright, y compris celles de llama.cpp/ggml.
- Les correctifs de l'amont se récupèrent par `git subtree pull`. Plus on modifie leur code, plus les fusions deviennent manuelles.
- On exclut du dépôt `ref/upstream-llama.cpp`, les poids et les artefacts de build.
- Les deux projets embarquent chacun leur copie de ggml ; on pourra les fusionner plus tard.

## Options écartées

- **Dépendances épinglées sans modification** : impossible d'y ajouter le serveur gRPC.
- **Forks séparés sous le compte de l'auteur** : on préfère un seul dépôt organisé en modules.
