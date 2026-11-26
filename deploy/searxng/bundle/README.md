# SearXNG embarqué

`linux-amd64.tar.xz` contient le moteur SearXNG et ses dépendances pour Linux x86-64. L’installateur prend cette archive dans le dépôt, contrôle son SHA-256 et l’extrait pour le service `systemd`. La configuration de l’instance, dont Ahmia, reste dans [settings.yml](../settings.yml). Les secrets sont créés lors de l’installation.

`searxng-source.tar.gz` contient les sources amont et leur licence au commit `a7163d091037cae586c444b05f22ecca162bb492`. Le système de fichiers provient de l’image `searxng/searxng@sha256:a7fc607aa6723f5a8982105bcc5ffba4d1b9fc7c6922a31a88d6e4cba49ef12a` pour `linux/amd64`. Il a été exporté depuis un conteneur créé sans montage, puis compressé avec `xz -T2 -6`.

Pour une mise à jour, conserver ensemble l’archive du moteur, l’archive des sources correspondantes et le SHA-256 déclaré dans [install.py](../../modules/install.py).
