# Strata et Maya sont intégrés au dépôt, vLLM est abandonné

Les moteurs du module LLM sont Strata (github.com/Niko1221/Strata) et Maya (github.com/mw00/project-maya), deux projets tiers sous licence MIT dérivés de llama.cpp. Leurs sources sont importées dans le dépôt par `git subtree` (dans `modules/llm/engines/{strata,maya}`) et modifiées pour exposer le contrat gRPC du produit. vLLM n'est plus supporté : l'auteur a choisi de ne garder que Strata et Maya pour les LLM, ce qui laisse un seul type de moteur LLM à intégrer.

## Conséquences

- On garde leurs fichiers `LICENSE` et les mentions de copyright, y compris celles de llama.cpp/ggml.
- Les correctifs de l'amont se récupèrent par `git subtree pull`. Plus on modifie leur code, plus les fusions deviennent manuelles.
- On exclut du dépôt `ref/upstream-llama.cpp`, les poids et les artefacts de build.
- Les deux projets embarquent chacun leur copie de ggml ; on pourra les fusionner plus tard.

## Options écartées

- **Dépendances épinglées sans modification** : impossible d'y ajouter le serveur gRPC.
- **Forks séparés sous le compte de l'auteur** : on préfère un seul dépôt organisé en modules.
