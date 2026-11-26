# Moteurs natifs de Recherche et d’OSINT

Sur un hôte Linux avec systemd, `deploy/install.sh --search --osint --build` installe les cinq moteurs et lance le conteneur du Studio. Le dépôt fournit SearXNG et ses dépendances dans `deploy/searxng/bundle` pour Linux x86-64. L’installateur vérifie et extrait cette archive localement. Docker assemble les systèmes de fichiers des autres moteurs à l’installation. Les processus SearXNG, Chromium/Playwright, Crawl4AI, Qdrant et SpiderFoot sont ensuite lancés à la demande des modules, par systemd sur l’hôte.

Chaque module ouvre un socket Unix de contrôle privé. systemd démarre le moteur sous son propre compte de service, dans un système de fichiers en lecture seule. Dès que le moteur écoute, le module relaie son API sur une adresse de boucle locale du Studio. À l’arrêt du Studio, la connexion de contrôle se ferme et le moteur reçoit SIGTERM. Si le moteur tombe, le module se reconnecte. Les cinq sockets de contrôle sont rétablis par systemd au démarrage de l’hôte.

Les artefacts, les états persistants et les sockets se trouvent dans `$SERVEURIA_HOME/module-runtimes`. Les sockets systemd sont installés dans `/etc/systemd/system`. Qdrant, Crawl4AI et Playwright disposent chacun d’un espace réseau privé. Chromium rejoint uniquement le proxy filtrant du Studio via un socket Unix. SearXNG et SpiderFoot exposent leur API sur un socket Unix dans leur répertoire temporaire privé.

## Migration d’une installation existante

1. Installer les runtimes avec `sudo python3 deploy/modules/install.py --home /mnt/donnees/serveur-ia-prod --env-file deploy/.env searxng playwright crawl4ai qdrant spiderfoot`. Conserver la clé d’index et le secret SearXNG du déploiement existant.
2. Contrôler l’absence de tâches actives. Sauvegarder la base du Studio, sa configuration de déploiement et la référence de son image. Tester les migrations sur une copie de la base.
3. Arrêter le Studio et ses anciens moteurs depuis le projet Compose précédent. Lancer `sudo python3 deploy/modules/migrate-data.py --home /mnt/donnees/serveur-ia-prod`. Le script copie les volumes Qdrant et SpiderFoot arrêtés, compare les chemins et les SHA-256 avant activation et conserve les originaux.
4. Ajouter `modules/compose.search.yaml`, `modules/compose.documents.yaml` et `modules/compose.osint.yaml` à la liste `COMPOSE_FILE`, à la suite du Compose principal et des options propres au site. Démarrer la nouvelle image du Studio.
5. Contrôler les collections et les points Qdrant avant toute écriture. Rejouer une recherche, un rendu JavaScript et un ajout/retrait de document, puis tester le redémarrage du Studio.

Pour un retour arrière immédiat pendant la recette, arrêter le nouveau Studio, restaurer le déploiement précédent et sa base sauvegardée, et redémarrer ses moteurs avec leurs volumes d’origine. Après de nouvelles écritures en production, sauvegarder et réconcilier ces écritures avant tout retour à l’ancien stockage.

`systemctl list-units 'serveur-ia-module-*@*.service'` indique les moteurs en activité. Pour consulter un journal, utiliser par exemple `journalctl -u 'serveur-ia-module-qdrant@*'`.
