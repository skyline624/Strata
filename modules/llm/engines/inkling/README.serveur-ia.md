# Inkling 2 Mini avec vLLM sur Ampere

Le moteur `inkling` appartient au module `llm`. Le Brain l'installe depuis un artefact, réserve les deux GPU et démarre l'adaptateur gRPC. L'adaptateur supervise vLLM via un socket Unix privé. Le checkpoint [Inkling 2 Mini Uncensored d'OpenUncensored](https://huggingface.co/OpenUncensored/Inkling-2-Mini-Uncensored) conserve l'identifiant API `inkling-2-mini`.

## Préparer l'artefact

Depuis la racine du dépôt, avec Git, curl, les outils GNU usuels et Python muni du paquet `wheel` :

```sh
sh deploy/engines/build-artifact-inkling.sh
```

Le script vérifie le SHA-256 du wheel Linux x86-64 de vLLM et du correctif Ampere. Il applique les changements Python de [vLLM #69165](https://github.com/vllm-project/vllm/pull/69165) au wheel CUDA 13 de sa révision de base, puis produit `out/artifacts/inkling-0.1.0-linux-x64.tar.gz` et son fichier `.sha256`. La variable `VLLM_BASE_WHEEL` accepte un chemin absolu vers le wheel de base déjà téléchargé.

## Installer par le Brain

1. Déployer une image Brain qui inclut ce manifeste, puis placer l'artefact et sa somme SHA-256 dans le répertoire d'artefacts monté dans le conteneur. L'administrateur peut lancer l'installation par `POST /api/engines/inkling/install`, avec `{"artifact":"/artifacts/inkling-0.1.0-linux-x64.tar.gz"}`. L'installateur crée le venv et récupère les dépendances CUDA 13 et Python.
2. Dans Modèles, accepter la licence et télécharger depuis le catalogue, ou importer les fichiers de la révision Hugging Face indiquée par le manifeste. Pour réutiliser un téléchargement, rendre son dossier accessible au conteneur par le montage d'import puis importer chaque fichier avec son chemin relatif. Le Brain vérifie leurs tailles et sommes SHA-256. Prévoir l'espace du venv et des fichiers temporaires de pip en plus des 18,8 Gio du modèle.
3. Autoriser `inkling` sur les deux cartes si le profil actif restreint les moteurs. Le profil d'arguments `normal` démarre à 131 072 tokens, `long` demande 262 144 tokens. Tous deux utilisent les experts NVFP4/MXFP8 du checkpoint, le cache BF16 et DSpark. Les valeurs de VRAM et de RAM du manifeste sont des réservations initiales à vérifier sur le serveur.

Après installation, vérifier la réponse de `GET /v1/models`, puis une génération texte en streaming avec `model: "inkling-2-mini"`, une image, un appel d'outil et l'annulation d'une requête. Mesurer le contexte et l'occupation de chaque carte sur une instance à deux GPU.
