# Plan d'implémentation de serveur-ia (V1)

Ce plan découle des décisions du 2026-11-16, consignées dans [GLOSSARY.md](../GLOSSARY.md) et [docs/adr](adr/). Il couvre la **V1 : socle + module LLM + module Audio**. Le Studio, la Recherche et l'OSINT sont esquissés à la fin.

Chaque étape indique ce qu'elle produit et **quand elle est finie**, avec un critère vérifiable. Les étapes d'une même phase sont dans l'ordre. Les phases 3 à 6 peuvent avancer en parallèle une fois la phase 2 terminée.

---

## Phase 0 : préalables (sur l'existant)

**0.1 Sauver l'existant.** Pousser les 3 commits non poussés de `/mnt/donnees/gestion` et les 11 de `/mnt/donnees/studio`. Commiter les modifications locales de `/mnt/donnees/audio`. Copier les `compose.override.y*ml` et les unités systemd (`maya-s24`, `strata-orca`, `strata-jeu`) dans un dossier d'archive versionné.
*Fini quand* GitHub reflète ce qui tourne, et que les overrides et unités sont versionnés quelque part.

**0.2 Relever les références.** Pour Strata et Maya, noter le commit exact en production, la version CUDA, la commande de build, les fichiers JSON de configuration et les modèles utilisés. Pour VoxMind, noter les modèles ONNX et leurs sources.
*Fini quand* un fichier `docs/references.md` liste tout ce qu'il faut pour reconstruire les moteurs à l'identique.

---

## Phase 1 : fondations du dépôt

**1.1 Créer le dépôt `serveur-ia`** (privé jusqu'à la première publication), avec `LICENSE` MIT, `GLOSSARY.md` et `docs/adr/` repris d'ici. Arborescence cible :

```
serveur-ia/
├── GLOSSARY.md
├── docs/                      adr/, plan, guides (EN)
├── protos/                    contrat gRPC des moteurs
│   ├── engine/v1/engine.proto
│   ├── llm/v1/llm.proto
│   └── audio/v1/audio.proto
├── src/
│   ├── ServeurIa.Brain/            hôte ASP.NET (Program.cs minimal)
│   ├── ServeurIa.Core/             domaine du socle : Host, Gpu, Profile, Scheduler, Account…
│   ├── ServeurIa.Infrastructure/   EF Core, détection matériel, processus, téléchargements
│   └── ServeurIa.Engine.Sdk/       aide C# pour écrire un moteur gRPC
├── engines/python-sdk/        paquet Python `serveur_ia_engine` (même rôle)
├── modules/
│   ├── llm/
│   │   ├── ServeurIa.Modules.Llm/  logique C# du module (API OpenAI/Anthropic, profils)
│   │   └── engines/{strata,maya}/  sources importées par git subtree
│   └── audio/
│       ├── ServeurIa.Modules.Audio/
│       └── engines/voice/          moteur C# (repris de VoxMind)
├── web/                       console React + TS (une app, un dossier par module)
├── tests/                     tests .NET (unitaires, contrat, intégration)
└── deploy/                    Dockerfile, compose.yaml, scripts d'installation
```

*Fini quand* `dotnet build` et `npm run build` (dans `web/`) passent sur une solution vide.

**1.2 Conventions.** .NET 10, `Directory.Build.props` (nullable, warnings en erreur, analyzers), `Directory.Packages.props` (versions centralisées), `.editorconfig`, identifiants en anglais, termes du glossaire dans les noms (classe `Scheduler`, pas `JobQueue`).
*Fini quand* `dotnet format --verify-no-changes` passe.

**1.3 CI GitHub Actions.** Trois tâches : build et test .NET, build et test `web/` (Vitest), lint et test du SDK Python. Le build CUDA des moteurs vient en phase 7.
*Fini quand* une PR vide est verte.

---

## Phase 2 : contrat des moteurs (gRPC)

C'est la pièce centrale (ADR 0002) : à figer avant le socle et les modules.

**2.1 `engine.proto` (commun à tous les moteurs).**
- `Describe()` : identifiant, module, version, capacités, modèles chargés.
- `Health()` : état (`STARTING`, `READY`, `BUSY`, `FAILED`) et VRAM réellement utilisée.
- `Shutdown()` : arrêt propre. Le cerveau envoie ensuite SIGTERM puis SIGKILL après un délai.
- Le transport est un socket Unix (`/run/serveur-ia/engines/<id>.sock`), fonctionnel sous Linux et WSL2. Pas de port réseau.

**2.2 `llm.proto`.** `Generate` (flux de jetons, échantillonnage, arrêt, outils, images pour la vision), `Tokenize`, `CountTokens`, `ListModels`. Les champs couvrent ce dont l'API OpenAI et Anthropic a besoin (rôles, `tool_calls`, `usage`).

**2.3 `audio.proto`.** `Transcribe` (fichier ou flux, mots horodatés), `Diarize` (segments par locuteur et empreintes), `EmbedVoice`, `Synthesize` (flux PCM, voix, clonage par référence), `ListVoices`.

**2.4 Manifeste de moteur** (`engine.yaml` à côté de chaque moteur) : id, module, type d'environnement (`dotnet`, `python-venv`, `native`), commande de lancement, besoins (VRAM estimée par modèle, nombre de cartes min/max, RAM hôte, architecture CUDA minimale), modèles requis (dépôt, révision, sha256, licence).

**2.5 SDK moteur.** C# (`ServeurIa.Engine.Sdk`) et Python (`serveur_ia_engine`) : serveur gRPC sur le socket reçu en argument, `Health` et `Shutdown` déjà implémentés, lecture des cartes assignées depuis `CUDA_VISIBLE_DEVICES`, journalisation sur stdout en JSON.

**2.6 Moteur factice** (`tests/FakeEngine`) qui implémente `llm.proto` et `audio.proto` avec des réponses déterministes et une VRAM simulée. Il sert à tous les tests du socle.

*Fini quand* le moteur factice démarre, répond à `Health`, et qu'un test de contrat C# appelle chaque RPC par socket Unix.

---

## Phase 3 : socle du cerveau

**3.1 Persistance.** EF Core + SQLite, un seul fichier `data/serveur-ia.db`, migrations versionnées (`MigrateAsync` au démarrage, jamais `EnsureCreated`). Premières tables : `Accounts`, `ApiKeys`, `Settings` (modules, profils, moteurs activés), `Tasks`, `ModelDownloads`, `LicenseAcceptances`, `AuditLog`.
*Fini quand* une base vide se crée et migre en test.

**3.2 Détection de l'hôte.** NVML (P/Invoke sur `libnvidia-ml.so`) : cartes, VRAM totale et libre, température, architecture CUDA. Plus la RAM et l'OS, y compris la détection de WSL2. Repli sur `nvidia-smi --query-gpu … --format=csv` si NVML est absent.
*Fini quand* `GET /api/host` renvoie les 2 RTX 3090 de ton serveur, et un hôte simulé en test.

**3.3 Comptes et accès.**
- Console : comptes `admin` et `user`, mots de passe hachés (ASP.NET Core Identity ou PBKDF2), cookie de session `HttpOnly`, `Secure`, `SameSite=Strict`, protection CSRF. Le premier compte est créé par l'assistant.
- API : clés à portées (`llm`, `audio`, `admin`…), stockées hachées en SHA-256, comparées en temps constant, affichées une seule fois. Elles sont acceptées en `Authorization: Bearer` et en `x-api-key` (compatibilité OpenAI et Anthropic).
- Séparation des données : toute donnée personnelle (personnes, voix, historique) porte un `AccountId`, et un filtre global EF Core l'impose.
*Fini quand* les tests prouvent qu'un compte ne lit jamais les personnes d'un autre, et qu'une clé `llm` est refusée sur `/v1/audio/*`.

**3.4 Superviseur de moteurs.** Il lance le processus décrit par le manifeste, avec `CUDA_VISIBLE_DEVICES` (les cartes assignées), le chemin du socket et l'environnement. Il attend `READY` via `Health`, avec un délai maximal par moteur. Il capture les journaux, détecte un crash (code de sortie, `Health` en échec) et arrête le moteur (`Shutdown`, puis SIGTERM, puis SIGKILL sur le groupe de processus). Un moteur qui crashe n'est pas relancé en boucle : il passe en `FAILED` avec ses dernières lignes de journal.
*Fini quand* les tests avec le moteur factice couvrent lancement, prêt, crash, arrêt propre et arrêt forcé, et qu'aucun processus orphelin ne reste.

**3.5 Ordonnanceur (ADR 0001).**
- Une file par priorité : interactif (discussion, transcription courte) avant lot (transcription longue, tâches futures du studio).
- Placement : la VRAM estimée dans le manifeste, recoupée avec la mesure NVML. Les cartes autorisées par le profil actif.
- Éviction : pour faire de la place, on arrête un moteur résident inactif, le moins récemment utilisé en premier. On n'interrompt jamais une demande en cours.
- Réutilisation : une demande va d'abord à un moteur déjà chargé avec le bon modèle.
- Garde-fous : seuil de température par carte et RAM hôte minimale (Maya demande environ 88 Go).
- Exposition : état de la file, des cartes et des moteurs, poussé en temps réel (SSE) à la console.
*Fini quand* des tests de scénario passent avec le moteur factice et des cartes simulées. Exemples : « Maya occupe 2 cartes et une transcription arrive » ; « deux lots de suite » ; « une carte trop chaude » ; « le profil jeu interdit la carte 1 ».

**3.6 Profils et modules.** Activer ou désactiver un module, créer ou modifier un profil (moteurs autorisés, cartes, contexte LLM), basculer de profil. Une bascule attend la fin des demandes en cours, puis arrête les moteurs qui ne sont plus autorisés. Export et import YAML.
*Fini quand* la bascule normal → jeu → normal fonctionne en test et que l'export puis l'import redonnent la même configuration.

**3.7 Modèles et licences.** Téléchargement depuis Hugging Face (révision épinglée, sha256 vérifié, reprise en cas de coupure, progression). L'acceptation de la licence est enregistrée avant tout téléchargement. Rien n'est téléchargé sans acceptation.
**Import d'un modèle déjà présent sur l'hôte**, sans le copier : le cerveau enregistre le chemin, calcule le sha256 une seule fois, en tâche de fond, et monte le fichier en lecture seule pour le moteur. Sur ton serveur, cela concerne les GGUF existants, environ 180 Go :
- **Strata** : `/mnt/donnees/strata/modeles/ista/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-0000{1,2}-of-00002.gguf`, `modeles/ista/mmproj-Qwen3.8-Flash-Next-BF16.gguf`, `mtp/` et `packs/`.
- **Maya** : `/mnt/donnees/maya/models/Maya-S24/GLM-5.3-Flash-Maya-S24-IQ2_XXS_S-0000{1,2,3}-of-00003.gguf` et `pack/`.

*Fini quand* un modèle de test est téléchargé, vérifié, et refusé si son empreinte ne correspond pas. Un modèle local doit aussi s'importer sans aucune copie sur le disque.

**3.8 Tâches longues.** Table `Tasks` (état, progression, résultat, erreur), annulation, suivi en temps réel (SSE). Une tâche annulée avant de démarrer ne coûte rien. En cours, elle va jusqu'au bout (pas de préemption) ou est annulée par l'utilisateur via le moteur.

**3.9 API d'administration.** `/api/host`, `/api/engines`, `/api/scheduler`, `/api/profiles`, `/api/modules`, `/api/models`, `/api/accounts`, `/api/keys`, `/api/tasks`, documentées en OpenAPI. Le client TypeScript de la console est généré à partir de ce schéma.

---

## Phase 4 : console React

**4.1 Coquille.** Vite + React + TypeScript, routeur, TanStack Query, client généré (3.9), i18n FR/EN dès le premier écran (aucun texte en dur), thème clair et sombre, accessibilité (navigation au clavier, contrastes). Les pages de chaque module vivent dans `web/src/modules/<module>/`.

**4.2 Assistant d'installation** (la priorité d'ergonomie, Q4) :
1. Création du compte admin.
2. Détection de l'hôte, avec un diagnostic clair si quelque chose manque : pilote NVIDIA, WSL2, RAM.
3. Choix des modules, avec pour chacun ce qu'il demande (VRAM, RAM, disque) et un avertissement si l'hôte ne suffit pas.
4. Acceptation des licences des modèles, puis téléchargement avec progression.
5. Test de bout en bout de chaque module activé.

*Fini quand* une installation vierge arrive à « LLM et Audio fonctionnent » sans éditer aucun fichier.

**4.3 Tableau de bord.** Cartes (VRAM, température, moteur occupant), moteurs (état, journaux), file, tâches, profil actif avec bascule.

**4.4 Administration.** Comptes, clés (création avec portées, révocation), profils, modules, modèles téléchargés et espace disque.

---

## Phase 5 : module LLM

**5.1 Importer Strata et Maya** par `git subtree` dans `modules/llm/engines/strata` et `.../maya`, aux commits relevés en 0.2. Exclure `ref/`, les poids et les artefacts de build. Garder les `LICENSE` et ajouter `THIRD_PARTY_NOTICES.md` (llama.cpp/ggml, licences des sous-dossiers `third_party/`).
*Fini quand* les deux arbres sont dans le dépôt avec leur historique, et que `git subtree pull` est documenté.

**5.2 Les compiler dans le dépôt.** Scripts de build CMake/CUDA reproductibles, dans un conteneur `nvidia/cuda` devel. Architectures ciblées : à fixer (au minimum sm_86 pour les RTX 3090, et sm_89/sm_120 pour le public). Vérifier si le code commun (ggml) peut être partagé entre les deux, sans le faire en V1.
*Fini quand* les binaires produits donnent les mêmes réponses que ceux de ton serveur sur un jeu de requêtes de référence.

**5.3 Ajouter le serveur gRPC (patch).** Leur couche de service est en Python (`serve/server.py --engine strata`). Le serveur gRPC (`llm.proto`) s'y ajoute avec le SDK Python (2.5), à côté ou à la place du HTTP existant. Les patchs sont isolés dans des fichiers à part autant que possible, pour faciliter les futurs `subtree pull`.
*Fini quand* les tests de contrat (2.6) passent contre Strata et contre Maya réels, sur ton serveur.

**5.4 Manifestes** `engine.yaml` pour Strata et Maya. Les variantes de modèle (ISTA IQ3_S ; DeepSeek V4.1 Flash, GLM Huihui) sont des choix de modèle d'un même moteur, pas des moteurs différents. Le profil jeu fixe le contexte réduit.

**5.5 API publique compatible.**
- OpenAI : `POST /v1/chat/completions` (flux SSE, outils, images), `POST /v1/completions`, `GET /v1/models`.
- Anthropic : `POST /v1/messages` (flux, outils), `POST /v1/messages/count_tokens`.
- Le modèle demandé détermine le moteur, et l'ordonnanceur le charge au besoin.

*Fini quand* la suite de contrats OpenAI et Anthropic passe avec le moteur factice. Puis SillyTavern, Hermes et Claude Code (via `ANTHROPIC_BASE_URL`) fonctionnent contre Strata et Maya sur ton serveur.

**5.6 Page Discussion** dans la console : conversations par compte, choix du modèle, flux de jetons, pièces jointes images.

---

## Phase 6 : module Audio

**6.1 Moteur `voice` en C#.** Reprendre de VoxMind `VoxMind.Parakeet` (ASR), la diarisation et les empreintes (sherpa-onnx), `VoxMind.F5Tts` et Kokoro. Les placer derrière `audio.proto` avec le SDK C#. Passer ONNX Runtime sur le fournisseur CUDA, puisque VoxMind était en CPU seulement. Le conflit `libonnxruntime.so` entre sherpa-onnx et Microsoft.ML.OnnxRuntime reste dans ce processus, jamais dans le cerveau. Abandonner les restes de VoxMind (Cohere, Coqui, bascule par fichier, `SessionManager`).
*Fini quand* `Transcribe`, `Diarize`, `EmbedVoice` et `Synthesize` passent les tests de contrat. La transcription des `test_audio/*.wav` de VoxMind donne le bon nombre de locuteurs.

**6.2 Pipeline de transcription dans le cerveau.** Décodage ffmpeg, puis découpage, ASR, diarisation, alignement mots/locuteurs (repris de `resume_transcription/alignment.py`), puis reconnaissance des personnes. Formats de sortie : json, text, srt, vtt, dialogue.

**6.3 Registre de personnes par compte.** Références vocales, fusion, alias, seuils (similarité 0.75 et marge 0.08 dans l'ancien système, à recalibrer pour les empreintes ERes2Net), au plus 5 références par personne, et purge complète d'une personne. Le consentement est enregistré à l'ajout d'une référence. Les empreintes ne quittent jamais le compte qui les possède.

**6.4 Résumés.** Le module Audio appelle le module LLM en interne (pas par HTTP), avec les modèles de prompts « structuré » et « narratif » de l'ancien système.

**6.5 API publique.** `POST /v1/audio/transcriptions` (compatible OpenAI), `POST /v1/audio/speech`, ainsi que des routes natives pour les personnes, les voix et les résumés.

**6.6 Pages console.** Transcription (avec forme d'onde et locuteurs), Personnes, Voix, Synthèse vocale.

*Fini quand* TalkTrack et la console transcrivent, reconnaissent et résument sur ton serveur.

---

## Phase 7 : MCP

**7.1** Serveur MCP en HTTP streamable dans le cerveau, avec le SDK C# officiel (`ModelContextProtocol`). Authentification par clé et portées.
**7.2** Outils redessinés, en anglais et documentés : `chat`, `transcribe`, `summarize`, `speak`, `list_people`, `scheduler_status`, `switch_profile`… Chaque outil appelle les mêmes services que l'API, sans logique dupliquée.
*Fini quand* Claude Code, branché sur `/mcp`, transcrit un fichier et le résume.

---

## Phase 8 : livraison

**8.1 Image Docker** (`deploy/Dockerfile`). Base `nvidia/cuda` runtime, plus le runtime ASP.NET 10, ffmpeg, la console compilée et le cerveau. Utilisateur non root. Les moteurs ne sont **pas** dans l'image : leur environnement (build C#, venv Python, binaires Strata/Maya) est téléchargé dans le volume `engines/` selon les modules activés. Ce choix par défaut pourra être revu, car tu n'as pas exprimé de préférence.
**8.2 Artefacts des moteurs.** La CI compile les moteurs pour chaque architecture CUDA ciblée et les publie dans les Releases GitHub, avec leurs sha256. Le cerveau les télécharge et les vérifie comme des modèles (3.7).
**8.3 `deploy/compose.yaml`.** Un seul service avec les GPU, les volumes `data/`, `models/` et `engines/`, et le port 443 avec TLS automatique (Caddy ou Kestrel). Le compose ne contient aucun secret.
**8.4 Installation sous Windows.** Guide WSL2 + Docker, et un script PowerShell de vérification (pilote, WSL2, mémoire allouée à WSL), sur le modèle de `deployer.ps1` du studio.
**8.5 Documentation publique en anglais.** Démarrage rapide, configuration matérielle requise par module, sécurité, sauvegarde et restauration.
**8.6 Workflow de release.** Tag, puis image publiée sur GHCR, artefacts des moteurs et notes de version.
*Fini quand* une machine vierge (Linux, puis Windows WSL2) passe de `docker compose up` à « LLM et Audio fonctionnent » avec l'assistant seul.

---

## Phase 9 : bascule de ton serveur

**9.1 Démarrage côte à côte.** Faire tourner serveur-ia sur un port à part pendant que l'ancien système tourne. Comme les deux ne peuvent pas avoir les cartes en même temps, tester par créneaux : arrêter les moteurs de l'ancien, puis lancer le nouveau.
**9.2 Table de correspondance des clients.** SillyTavern, Hermes, TalkTrack, le mod VaMX et Claude Code : ancienne URL et route, nouvelle URL et route, clé. Les clés de l'ancienne gestion (SHA-256) peuvent être importées si le format de hachage est identique. Sinon, on en émet de nouvelles.
**9.3 Personnes et voix.** Les empreintes de l'ancien système (centroïdes pyannote) ne sont **pas compatibles** avec celles de sherpa-onnx (ERes2Net). Il faut ré-enrôler les personnes à partir de nouveaux extraits audio. Les voix TTS (fichiers de référence) se réimportent telles quelles.
**9.4 Bascule et retour arrière.** Arrêter l'ancien système en gardant ses conteneurs et ses données intacts pendant un délai convenu, pour pouvoir revenir en arrière.
*Fini quand* tous les clients utilisent serveur-ia pendant une semaine sans retour à l'ancien.

---

## Après la V1

- **Module Studio.** Reprendre de studio-sequences le domaine (séquences, montage, LoRA, écoute) en C#, et réécrire ses étapes (H3, LTX, Qwen-Image, YuE2, TRELLIS.2, Blender, écoute) en moteurs Python gRPC. La répartition multi-GPU (`repartition.py`) devient de la logique d'ordonnanceur. C'est le plus gros module : à découper lui-même par sous-capacité.
- **Module Recherche.** Module natif du cerveau, SearXNG et un navigateur sans tête en conteneurs compagnons ([ADR 0004](adr/0004-recherche-native-searxng-compagnon.md), spécification dans [modules/search.md](modules/search.md)).
- **Module OSINT.** Spiderfoot, crawl4ai et qdrant épinglés.

---

## Risques et points à trancher en cours de route

| Risque | Où | Parade |
|---|---|---|
| Patchs gRPC dans Strata et Maya qui rendent les `subtree pull` douloureux | 5.3 | Patchs isolés dans des fichiers à part ; fusion de l'amont à intervalle régulier |
| ONNX Runtime sur CUDA instable avec sherpa-onnx | 6.1 | Garder une option CPU par modèle dans le manifeste |
| Maya demande environ 88 Go de RAM : hors de portée de la plupart des hôtes publics | 3.5, 4.2 | Besoins affichés par l'assistant ; Strata comme moteur LLM par défaut |
| Architectures CUDA multiples, donc builds longs en CI | 8.2 | Commencer par sm_86, élargir à la demande |
| Ré-enrôlement des personnes lors de la bascule | 9.3 | Prévenir les utilisateurs de TalkTrack ; outil d'enrôlement par lot |
| Charge de travail : réécriture complète par un seul développeur | tout | Respecter l'ordre des phases ; aucune fonction hors V1 avant 8.6 |
