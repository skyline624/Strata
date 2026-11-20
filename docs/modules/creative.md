# Moteurs créatifs du Studio

Les modules Musique et Image lancent les traitements dans le conteneur du Studio. L’ordonnanceur attribue une carte à l’analyse musicale et à l’entraînement. Les modèles 3D (TRELLIS.2, Pixal3D) relèvent du module 3D, décrit dans [3d.md](3d.md) ; seul l’environnement de TRELLIS.2 est encore construit ici. La préparation de la planche de visages et le rendu Blender utilisent le CPU. Les tâches conservent l’identifiant du compte, les médias produits et les erreurs dans la base du Studio.

## Reconstruction des environnements

Sur un hôte Linux, la commande suivante reconstruit les environnements depuis le dépôt. Le répertoire de destination doit être neuf. Il contient ensuite les dossiers `python`, `ecoute`, `trellis2` (module 3D) et `blender`. Le dossier `pixal3d` du module 3D ne se construit pas ici : voir [3d.md](3d.md). Les liens symboliques des environnements Python se résolvent aux chemins `/opt` déclarés dans Compose.

```bash
docker buildx build --output type=local,dest=/mnt/donnees/serveur-ia-prod/module-runtimes/creative deploy/creative
```

L’option `--creative` de `deploy/install.sh` effectue cette construction si les environnements sont absents et active `deploy/creative/compose.yaml`. La préparation utilise les poids YuNet et SFace. L’analyse musicale utilise les poids d’Écoute, et Music Flamingo lorsque l’utilisateur coche « Relever aussi les paroles ».

Placez les poids autorisés dans le dossier d’import du Studio, sous `studio-modules/{visages,trois_d,ecoute}` (`trois_d` : TRELLIS.2, BiRefNet, DINOv3 et, pour Pixal3D, ses poids et ceux de MoGe). Les noms, tailles et empreintes sont versionnés sous `modules/image/creative/visages.toml`, `modules/3d/models` et `modules/music/models/listening`. Pour vérifier et transférer une installation de poids déjà disponible, exécutez depuis le dépôt :

```bash
python3 deploy/stage-catalog-assets.py "$SOURCE_MODELES" "$IMPORT_STUDIO/studio-modules" \
  modules/image/creative/visages.toml modules/3d/models/trellis2.toml modules/music/models/listening/*.toml
```

Le modèle de base choisi dans Personnages détermine les poids et l’environnement utilisés pour l’entraînement. Qwen-Image utilise `image-qwen`, MiniMax H3 utilise `video-h3` et LTX 2.5 utilise `video-ltx`. Les checkpoints produits sont rattachés au compte dans le registre LoRA. Le module Vidéo consigne la file de réalisation dans la base du Studio. Suspendre arrête les lancements après la prise en cours. Une prise interrompue peut être relancée depuis la réalisation sans régénérer les plans achevés.
