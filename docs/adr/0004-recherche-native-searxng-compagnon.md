# La recherche web est un module natif du cerveau, avec SearXNG et un navigateur en conteneurs compagnons

Le module Recherche (portée `search`) vit dans le cerveau, sans moteur gRPC. Il remplace la ligne « Module Recherche. Vane épinglé, piloté comme un moteur » du plan d'implémentation. Vane est une application Node de 13 Go, sans GPU, qui rappelle le LLM en HTTP avec sa propre clé au lieu de passer par `ILlmClient` ; son classifieur sautait la recherche pour la culture générale et ses modes lents venaient d'appels LLM en série. Le contrat « moteur » du produit n'a pas de sens pour lui, et l'ancienne pile n'a aucune donnée à migrer.

- Le cerveau porte la recherche (`ISearchProvider`), la lecture de pages (HTML en markdown, PDF), le classement des passages par BM25 sans embeddings, et l'agent de recherche qui rédige la réponse avec des citations `[n]` vérifiées par le code. `ILlmClient` est étendu avec une surcharge acceptant des outils et `tool_choice`, que le contrat moteur et `LlmGateway` gèrent déjà.
- **SearXNG** (AGPL-3.0) tourne comme conteneur compagnon, image officielle non modifiée, épinglée par digest, profil compose `search`, sans port publié. Seul son `settings.yml` est livré ; la clé secrète est générée à l'installation. Le produit reste MIT : SearXNG n'est jamais embarqué dans le dépôt ni dans l'image, et on lui parle en HTTP/JSON.
- **Playwright** (image officielle Microsoft, épinglée par digest) est un second compagnon pour les pages qui demandent du JavaScript, piloté par le cerveau avec Microsoft.Playwright. Un navigateur contourne les filtres applicatifs : il vit donc sur un réseau Docker `internal` (aucune route vers Internet ni vers le réseau local), et sa seule sortie est un proxy filtrant hébergé par le cerveau, qui résout les noms lui-même et ne se connecte qu'à des adresses publiques validées à la connexion. Sans le proxy, le navigateur n'a pas de réseau (échec fermé).
- `SafeFetcher` est partagé : il résout puis se connecte aux seules adresses publiques (pas de loopback, réseau privé, lien-local et métadonnées, CGNAT, ULA, IPv4 mappée en IPv6, multicast), valide chaque redirection, plafonne taille et durée, et respecte robots.txt par défaut. `ImageLoader` du module LLM l'utilise à son tour, ce qui supprime son `shortcut:` sans filtre d'adresses.
- Sans compagnons, le module se déclare dégradé ; le cerveau ne dépend pas d'eux au démarrage.

## Conséquences

- Les moteurs de SearXNG répondent mal depuis une IP résidentielle (seul Bing répondait sur l'ancienne pile). Le `settings.yml` livré ne garde que ceux qui répondent, et la console montre les moteurs en panne. Un fournisseur par API avec la clé de l'utilisateur pourra s'ajouter derrière `ISearchProvider`.
- Deux conteneurs de plus à maintenir, épinglés par digest : une montée de version se fait en changeant le digest après test. La version du client Playwright du cerveau doit suivre celle de l'image (même version mineure).
- Le cerveau ouvre un port de proxy (3128) joignable depuis le réseau du navigateur. Le contenu des pages est une donnée balisée, et les outils de l'agent sont en lecture seule.
- La section « Services » de `docs/guide/licenses.md` et `THIRD_PARTY_NOTICES.md` doit rester à jour (AGPL-3.0 de SearXNG, lien vers ses sources).

## Options écartées

- **Vane tel quel, piloté comme un moteur** : application lourde, contournement du classifieur, SearXNG caché dans la même image, pas de passage par `ILlmClient`.
- **crawl4ai** : 8 Go, Python et Redis internes, jamais utilisé par la recherche de l'ancienne gestion.
- **Qdrant et embeddings en V1** : Vane ne persistait aucun vecteur et le Qdrant de l'ancienne pile est vide ; BM25 suffit pour classer quelques dizaines de pages.
- **Chromium dans l'image du cerveau** : image plus lourde et navigateur dans le même processus de confiance que le cerveau.
- **API payante seule** : dépendance à un fournisseur et à une clé ; elle reste possible plus tard comme second fournisseur.
