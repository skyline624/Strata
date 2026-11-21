# Déploiement du moteur `drama` en production

Procédure préparée le 2026-11-21. Les étapes 1 à 3 ne touchent pas au service ; **l'étape 4 l'arrête quelques minutes**. Toutes les commandes se lancent sur `ssh serveur-ia`.

## Ce qui est prêt (hors prod)

- **Commit** : `342b58bb9`, branche `claude/beautiful-germain-d776dd`, poussé sur `origin`. Il n'est pas fusionné dans `main`.
- **Image du cerveau** : `ghcr.io/skyline624/serveur-ia:prod-342b58b`, 16,6 Go, construite depuis `git archive 342b58bb9`. Elle contient le manifeste `drama` et la console à jour.
- **Artefact moteur** : `/mnt/donnees/serveur-ia-dev/deploy-drama/out/drama-0.1.0-linux-x64.tar.gz`, 631 Mo, avec son `.sha256` (`d519a5f6…a6d4d6`).
- **Poids** (révision du 14/10) : `/mnt/donnees/serveur-ia-dev/drama-3/gguf/drama3-1014-q8.gguf` et `mmproj-drama3-1014-bf16.gguf`. Leurs tailles et sha256 figurent dans le manifeste.
- **Disque** : 50 Go libres. Les liens physiques des étapes 2 et 3 ne coûtent rien.

## 1. Sauvegarde

Suivre `docs/guide/backup.md`. Au minimum, sauvegarder la base SQLite avant de changer d'image : les migrations s'appliquent au démarrage, et il ne faut jamais relancer une image plus ancienne sur une base migrée.

## 2. Artefact

```sh
cp /mnt/donnees/serveur-ia-dev/deploy-drama/out/drama-0.1.0-linux-x64.tar.gz* /mnt/donnees/serveur-ia-prod/artifacts/
```

## 3. Poids, par liens physiques

Le dossier de dev et la prod sont sur le même système de fichiers. Un lien symbolique, lui, serait cassé dans le conteneur.

```sh
mkdir -p /mnt/donnees/serveur-ia-prod/import/drama-3
ln /mnt/donnees/serveur-ia-dev/drama-3/gguf/drama3-1014-q8.gguf          /mnt/donnees/serveur-ia-prod/import/drama-3/
ln /mnt/donnees/serveur-ia-dev/drama-3/gguf/mmproj-drama3-1014-bf16.gguf /mnt/donnees/serveur-ia-prod/import/drama-3/
```

## 4. Nouveau cerveau (coupure de quelques minutes)

À faire de préférence quand GLM (`maya`) est déchargé, c'est-à-dire avec les deux cartes à environ 1 MiB.

```sh
cd /mnt/donnees/serveur-ia-prod/repo && git fetch origin && git checkout 342b58bb9   # garde les overlays de compose cohérents
cd deploy
docker compose stop                          # délai de grâce de 120 s ; les moteurs s'arrêtent avec le conteneur
sed -i 's/^SERVEURIA_TAG=.*/SERVEURIA_TAG=prod-342b58b/' .env
docker compose up -d                         # sain en 40 à 50 s environ
```

**Retour arrière** : remettre `SERVEURIA_TAG=prod-ca9ee1bc8` et la base sauvegardée à l'étape 1, puis `docker compose up -d`.

## 5. Installer le moteur et importer le modèle

Ces appels demandent une clé de portée `admin` (`ops/prod-keys.sh`, `admin-cli`), envoyée à `https://127.0.0.1:443` avec `curl -k`.

```sh
curl -k -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{"artifact":"/artifacts/drama-0.1.0-linux-x64.tar.gz"}' https://127.0.0.1/api/engines/drama/install
curl -k -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{"engineId":"drama","modelId":"drama-3","fileMap":{"drama3-1014-q8.gguf":"/import/drama-3/drama3-1014-q8.gguf","mmproj-drama3-1014-bf16.gguf":"/import/drama-3/mmproj-drama3-1014-bf16.gguf"}}' \
  https://127.0.0.1/api/models/import
```

- **Installation** : elle lance un `pip install` (numpy, tokenizers, gguf), ce qui demande un accès au réseau.
- **Import** : il relit les 42,6 Go pour vérifier les sha256, ce qui prend quelques minutes.

## 6. Vérification

- `GET /api/audio/models` doit lister `qwen3-tts` et `drama-3`.
- Dans la console, page Synthèse : choisir « Drama 3 » et une voix de référence, puis générer. Le premier appel démarre le moteur en 30 s à 2 min, ce qui évince GLM et `voice`.
- Revenir à Qwen3-TTS : le moteur `voice` doit redémarrer normalement.

## Effets à connaître

- **Cartes** : `drama` prend les deux cartes (environ 23,7 Go chacune). Il ne coexiste ni avec GLM (`maya`) ni avec `voice`, et l'ordonnanceur évince le moteur inactif. GLM met environ 2 min à se recharger.
- **Mémoire** : environ 40 Go de RAM hôte ; le profil `game` ajoute 32 Go de mémoire épinglée.
- **Licence** : Fish Audio Community License. Usage personnel uniquement : pas d'API ouverte à des tiers, pas de clonage sans consentement.
