# Inventaire fonctionnel de la bascule

Les tableaux recensent les opérations déclarées dans les sources de Studio Séquences et de Gestion. Ils indiquent le lot cible. Le détail ci-dessous distingue les opérations exécutées sur le serveur des portages à terminer.

## Recette du 18 novembre 2026

| Fonction | Point d’entrée du nouveau Studio | Résultat observé |
|---|---|---|
| Bibliothèque | Bibliothèques Image et Vidéo, `/media/groups`, API `/api/media/groups` | Deux images importées sous un compte utilisateur, ordre du groupe conservé et accès refusé depuis un autre compte. Le test de sélection multiple dans la console passe. |
| Brouillons | `/api/{module}/drafts/{key}` | Le brouillon et ses références sont retrouvés après une nouvelle connexion. Une écriture concurrente avec une ancienne révision reçoit HTTP 409. |
| Traduction et dialogue | `/llm/translation`, Chat → Améliorer un prompt, `/api/llm/conversations` | Une tâche Maya a produit une traduction en anglais. Le dialogue conserve ses instructions et ses références. |
| Profil Jeu | Administration → Profils, `/api/profiles/jeu/activate` | Strata a effectué une génération en profil Jeu. Consommations observées de 18 595 et 18 737 Mio. Le profil normal a été réactivé. Le maintien simultané de tous les modèles audio et du LLM de l’ancien Gestion reste à qualifier. |
| Audio | Transcriptions et Synthèse | Test GPU de deux voix françaises superposées sur des canaux séparés. Le fichier de recette historique `deux_voix.wav` a donné deux locuteurs avec un plafond de sept. VoiceDesign et le clonage d’une référence synthétique ont produit du WAV à 24 kHz. L’identification nominative en conditions réelles reste à rejouer. |
| Génération | Modules Image, Vidéo, Musique | Qwen Image, H3, LTX et YuE2 ont terminé une génération après le retrait des anciens montages. |
| OSINT | `/api/osint/documents` | Une page publique de test a été extraite par Crawl4AI, retrouvée dans Qdrant puis retirée. |

## Console et parcours créatifs

La version `ca20f22d6` expose les quatre parcours dans la console. Recette réalisée dans Chrome avec un compte utilisateur temporaire sur le serveur à deux RTX 3090.

| Parcours | Vérification |
|---|---|
| `/music/listen` | Import d’une prise WAV, écoute, sélection du morceau de destination et relecture de l’identifiant de la prise retenue dans la playlist. |
| `/image/characters` | Sélection d’une image de la bibliothèque, saisie de l’identité et de la légende, téléchargement du ZIP et vérification de l’image et de la ligne de `metadata.csv`, y compris les guillemets. |
| `/image/scene` | Placement d’un cube, export GLB, enregistrement du rendu PNG en bibliothèque et récupération de sa position après rechargement. |
| `/video/guided` | Découpage du scénario en trois plans, suspension des nouveaux lancements et reprise des plans sauvegardés après rechargement. Quatre prises générées avec LTX 2.5, remplacement de la prise du deuxième plan, vérification de l’ordre des trois séquences retenues et lecture HTTP de l’export 720p. |

### Livraison du 19 novembre 2026

| Module | Fonctions raccordées au Studio |
|---|---|
| Écoute et Suno | Analyse et séparation par tâche GPU, pistes dans la bibliothèque, description et paroles facultatives par Music Flamingo. Rédaction, validation et correction de propositions à partir des fiches de référence et de prise. |
| Personnages | Images ou vidéos sources, détection YuNet, regroupement SFace, choix de l’identité, légendes modifiables, constitution du dataset et entraînement Qwen-Image. Le checkpoint est publié dans le registre LoRA du compte. |
| 3D | Génération et texturage TRELLIS, stockage de maillages GLB autonomes, réouverture dans la scène, aperçu WebGL, export et rendu Blender sur le serveur. |
| Réalisation guidée | Un réalisateur côté serveur lance les plans successivement. Chaque plan conserve son identifiant de prise en base. La console permet la suspension, la reprise, le choix des prises et le montage. |

La recette sur les RTX 3090 a produit des pistes séparées, un GLB généré puis texturé, un rendu Blender, un checkpoint LoRA et un montage de trois plans. Dans Chrome, un compte utilisateur a rouvert le modèle, ajouté une primitive et retrouvé les deux éléments après rechargement. Les instructions de reconstruction sont dans [Moteurs créatifs](modules/creative.md).

## Écrans

- Studio · `/`, `/creer`, `/creer/:kind/:engine?`, `/bibliotheque`, `/montage`, `/ecoute`, `/taches/:id?`, `/atelier`, `/ressources`, `/systeme`, `*`
- Gestion · `/`, `/discussion`, `/recherche`, `/audio`, `/studio`, `/taches`, `/fichiers`, `/cles`, `/systeme`

## Recettes

| Lot | Parcours |
|---|---|
| 3D et scènes | Texturer un modèle, recharger la scène puis effectuer le rendu. |
| Personnages et LoRA | Modifier une légende, entraîner et publier un checkpoint utilisable. |
| Musique et Suno | Séparer les pistes, comparer deux prises et publier en playlist. |
| Vidéo et montage | Remplacer une prise et reprendre après interruption. |
| Image | Générer depuis une référence puis retrouver le média. |
| Audio | Transcrire deux voix, vérifier les identités et générer une voix décrite. |
| Bibliothèque | Importer en lot, grouper, reprendre un brouillon depuis le même compte. |
| Recherche | Ouvrir une source depuis les résultats. |
| LLM | Traduire, améliorer un prompt avec référence et reprendre la discussion. |
| Administration | Activer le profil Jeu, vérifier la mémoire GPU et rétablir le profil normal. |
| Tâches | Suivre puis annuler une tâche et vérifier la libération du GPU. |
| Comptes | Révoquer une clé et vérifier le refus. |
| Console | Vérifier la santé, les modules actifs et le routage des écrans. |

## Studio · 92 opérations

| Méthode | Ancien chemin | Traitement | Lot cible |
|---|---|---|---|
| GET | `/api/v1/bibliotheque` | `bibliotheque` | Bibliothèque |
| POST | `/api/v1/bibliotheque/suppressions` | `supprimer_ressources` | Bibliothèque |
| GET | `/api/v1/bibliotheque/{identifiant}` | `ressource` | Bibliothèque |
| DELETE | `/api/v1/bibliotheque/{identifiant}` | `supprimer_ressource` | Bibliothèque |
| GET | `/api/v1/brouillons/{cle}` | `brouillon` | Bibliothèque |
| PUT | `/api/v1/brouillons/{cle}` | `sauver_brouillon` | Bibliothèque |
| GET | `/api/v1/directives/guides/{sujet}` | `guide_studio` | LLM |
| PATCH | `/api/v1/directives/loras/{lora_id}/fiche` | `decrire_lora` | Personnages et LoRA |
| POST | `/api/v1/directives/prompts-ref2va` | `rediger_prompt_ref2va` | LLM |
| POST | `/api/v1/ecoute/analyses` | `analyser_musique` | Musique et Suno |
| GET | `/api/v1/ecoute/analyses` | `lister_analyses_musique` | Musique et Suno |
| GET | `/api/v1/ecoute/analyses/{analyse_id}` | `inspecter_analyse_musique` | Musique et Suno |
| GET | `/api/v1/ecoute/analyses/{analyse_id}/brouillon-suno` | `rediger_prompt_suno` | Musique et Suno |
| POST | `/api/v1/ecoute/analyses/{analyse_id}/paroles` | `importer_paroles_musique` | Musique et Suno |
| GET | `/api/v1/ecoute/analyses/{prise_id}/comparaison` | `comparer_prise_suno` | Musique et Suno |
| POST | `/api/v1/ecoute/playlists/assemblages` | `assembler_playlist` | Musique et Suno |
| POST | `/api/v1/ecoute/playlists/miniatures` | `miniature_playlist` | Musique et Suno |
| POST | `/api/v1/ecoute/playlists/videos` | `video_playlist` | Musique et Suno |
| POST | `/api/v1/ecoute/validations-suno` | `valider_prompt_suno` | Musique et Suno |
| GET | `/api/v1/entrees/racines` | `racines` | Console |
| GET | `/api/v1/entrees/scripts` | `lister_scripts` | Console |
| GET | `/api/v1/evenements` | `evenements` | Tâches |
| POST | `/api/v1/image/images` | `generer_images` | Image |
| GET | `/api/v1/image/images` | `lister_images` | Image |
| GET | `/api/v1/image/images/{image_id}` | `inspecter_image` | Image |
| GET | `/api/v1/image/loras` | `lister_lora_image` | Personnages et LoRA |
| POST | `/api/v1/lora/entrainements` | `entrainer_lora` | Personnages et LoRA |
| GET | `/api/v1/lora/entrainements/{entrainement}/checkpoints` | `lister_checkpoints_lora` | Personnages et LoRA |
| POST | `/api/v1/lora/entrainements/{entrainement}/publication` | `publier_lora` | Personnages et LoRA |
| POST | `/api/v1/lora/preparations` | `creer_preparation_lora` | Personnages et LoRA |
| GET | `/api/v1/lora/preparations` | `lister_preparations_lora` | Personnages et LoRA |
| GET | `/api/v1/lora/preparations/{preparation}` | `etat_preparation_lora` | Personnages et LoRA |
| POST | `/api/v1/lora/preparations/{preparation}/analyses` | `analyser_sources_lora` | Personnages et LoRA |
| GET | `/api/v1/lora/preparations/{preparation}/candidats` | `consulter_candidats_lora` | Personnages et LoRA |
| PATCH | `/api/v1/lora/preparations/{preparation}/candidats/{candidat}/legende` | `modifier_legende_lora` | Personnages et LoRA |
| POST | `/api/v1/lora/preparations/{preparation}/datasets` | `figer_dataset_lora` | Personnages et LoRA |
| PUT | `/api/v1/lora/preparations/{preparation}/identite` | `choisir_identite_lora` | Personnages et LoRA |
| POST | `/api/v1/lora/preparations/{preparation}/images-directes` | `ajouter_images_directes_lora` | Personnages et LoRA |
| POST | `/api/v1/lora/preparations/{preparation}/legendes` | `legender_dataset_lora` | Personnages et LoRA |
| GET | `/api/v1/lora/preparations/{preparation}/planche` | `planche_candidats_lora` | Personnages et LoRA |
| POST | `/api/v1/lora/preparations/{preparation}/references` | `ajouter_references_lora` | Personnages et LoRA |
| PATCH | `/api/v1/lora/preparations/{preparation}/selection` | `selectionner_candidats_lora` | Personnages et LoRA |
| POST | `/api/v1/lora/preparations/{preparation}/sources` | `ajouter_sources_lora` | Personnages et LoRA |
| POST | `/api/v1/maquette/maquettes` | `construire_maquette` | 3D et scènes |
| GET | `/api/v1/maquette/maquettes` | `lister_maquettes` | 3D et scènes |
| GET | `/api/v1/maquette/maquettes/{maquette_id}` | `inspecter_maquette` | 3D et scènes |
| POST | `/api/v1/maquette/maquettes/{maquette_id}/apercus` | `apercu_maquette` | 3D et scènes |
| POST | `/api/v1/maquette/maquettes/{maquette_id}/rendus` | `rendre_maquette` | 3D et scènes |
| POST | `/api/v1/medias/imports` | `importer` | Bibliothèque |
| GET | `/api/v1/medias/{identifiant}/apercu` | `apercu_media` | Bibliothèque |
| GET | `/api/v1/medias/{identifiant}/contenu` | `contenu` | Bibliothèque |
| GET | `/api/v1/medias/{identifiant}/extrait` | `extrait_media` | Bibliothèque |
| GET | `/api/v1/modules` | `catalogue_modules` | Console |
| POST | `/api/v1/musique/musiques` | `generer_musique` | Musique et Suno |
| GET | `/api/v1/musique/musiques` | `lister_musiques` | Musique et Suno |
| GET | `/api/v1/musique/musiques/{musique_id}` | `inspecter_musique` | Musique et Suno |
| GET | `/api/v1/musique/partitions` | `partitions` | Musique et Suno |
| POST | `/api/v1/musique/partitions` | `planifier_partition_musique` | Musique et Suno |
| GET | `/api/v1/musique/partitions/{partition_id}` | `inspecter_partition` | Musique et Suno |
| GET | `/api/v1/ressources` | `ressources_modeles` | Administration |
| POST | `/api/v1/ressources/proposition` | `proposer_repartition` | Administration |
| PUT | `/api/v1/ressources/reglages` | `enregistrer_reglages_ressources` | Administration |
| POST | `/api/v1/ressources/simulation` | `simuler_ressources` | Administration |
| GET | `/api/v1/sante` | `sante` | Console |
| GET | `/api/v1/systeme/etat` | `etat_studio` | Administration |
| POST | `/api/v1/systeme/reserve-ram` | `reserve_ram_commander` | Administration |
| GET | `/api/v1/systeme/reserve-ram` | `reserve_ram_etat` | Administration |
| GET | `/api/v1/taches` | `lister_taches` | Tâches |
| POST | `/api/v1/taches/groupes` | `declarer_groupe` | Bibliothèque |
| POST | `/api/v1/taches/groupes/{groupe_id}/fermeture` | `fermer_groupe` | Bibliothèque |
| GET | `/api/v1/taches/{tache_id}` | `etat_tache` | Tâches |
| POST | `/api/v1/taches/{tache_id}/annulation` | `annuler_tache` | Tâches |
| GET | `/api/v1/taches/{tache_id}/journaux` | `journaux` | Tâches |
| POST | `/api/v1/trois-d/modeles` | `generer_modele_3d` | 3D et scènes |
| GET | `/api/v1/trois-d/modeles` | `lister_modeles_3d` | 3D et scènes |
| GET | `/api/v1/trois-d/modeles/{modele_3d_id}` | `inspecter_modele_3d` | 3D et scènes |
| POST | `/api/v1/trois-d/texturages` | `texturer_modele_3d` | 3D et scènes |
| GET | `/api/v1/video/loras` | `lister_lora` | Personnages et LoRA |
| GET | `/api/v1/video/modeles` | `lister_modeles_video` | Vidéo et montage |
| POST | `/api/v1/video/montages` | `assembler_sequences` | Vidéo et montage |
| GET | `/api/v1/video/montages` | `lister_montages` | Vidéo et montage |
| GET | `/api/v1/video/montages/{montage_id}` | `montage` | Vidéo et montage |
| POST | `/api/v1/video/planifications` | `planifier_sequence` | Vidéo et montage |
| POST | `/api/v1/video/sequences` | `generer_sequence` | Vidéo et montage |
| GET | `/api/v1/video/sequences` | `lister_sequences` | Vidéo et montage |
| GET | `/api/v1/video/sequences/{sequence_id}` | `inspecter_sequence` | Vidéo et montage |
| POST | `/api/v1/video/sequences/{sequence_id}/continuations` | `continuer_sequence` | Vidéo et montage |
| GET | `/api/v1/video/sequences/{sequence_id}/planche` | `planche_sequence` | Vidéo et montage |
| GET | `/api/v1/video/sequences/{sequence_id}/raccord` | `raccord_sequence` | Vidéo et montage |
| POST | `/api/v1/video/sequences/{sequence_id}/verifications` | `verifier_sequence` | Vidéo et montage |
| GET | `/docs` | `documentation` | Console |
| GET | `/{chemin:path}` | `interface` | Console |

## Gestion · 76 opérations

| Méthode | Ancien chemin | Traitement | Lot cible |
|---|---|---|---|
| GET/POST/PUT/PATCH/DELETE | `/audio/{chemin:path}` | `audio_natif` | Audio |
| POST | `/detokenize` | `detokeniser` | LLM |
| GET | `/docs` | `page_habituelle` | Console |
| POST | `/gestion/cles` | `creer_une_cle` | Comptes |
| GET | `/gestion/cles` | `lister_les_cles` | Comptes |
| DELETE | `/gestion/cles/{nom}` | `revoquer_une_cle` | Comptes |
| POST | `/gestion/cles/{nom}/reactivation` | `reactiver_une_cle` | Comptes |
| POST | `/gestion/connexion` | `ouvrir_une_session` | Comptes |
| POST | `/gestion/deconnexion` | `fermer_la_session` | Comptes |
| GET | `/gestion/etat` | `etat` | Administration |
| GET | `/gestion/file` | `etat_file` | Administration |
| GET | `/gestion/llm` | `lire_llm` | Administration |
| POST | `/gestion/llm/selection` | `selectionner_llm` | Administration |
| POST | `/gestion/mode-jeu` | `activer_le_mode_jeu` | Administration |
| DELETE | `/gestion/mode-jeu` | `arreter_le_mode_jeu` | Administration |
| GET | `/gestion/mode-jeu` | `lire_le_mode_jeu` | Administration |
| GET | `/gestion/moi` | `moi` | Comptes |
| GET | `/gestion/sante` | `sante` | Console |
| POST | `/gestion/sessions/fermeture` | `fermer_toutes_les_sessions` | Comptes |
| GET | `/gestion/systeme` | `lire_le_systeme` | Administration |
| POST | `/gestion/systeme/{operation}` | `operation_systeme` | Administration |
| GET | `/gestion/tableau` | `tableau` | Administration |
| GET | `/openapi.json` | `schema_habituel` | Console |
| GET | `/studio/api/openapi.json` | `schema_du_studio` | Console |
| GET/POST/PUT/PATCH/DELETE | `/studio/api/v1/{chemin:path}` | `studio` | Console |
| POST | `/tokenize` | `tokeniser` | LLM |
| GET/POST/PUT/PATCH/DELETE | `/v1/audio/{chemin:path}` | `audio_openai` | Audio |
| POST | `/v1/chat/completions` | `relayer_l_inference` | LLM |
| POST | `/v1/completions` | `relayer_l_inference` | LLM |
| POST | `/v1/conversations` | `creer_conversation` | LLM |
| GET | `/v1/conversations` | `lister_conversations` | LLM |
| GET | `/v1/conversations/{conversation_id}` | `lire_conversation` | LLM |
| PATCH | `/v1/conversations/{conversation_id}` | `modifier_conversation` | LLM |
| DELETE | `/v1/conversations/{conversation_id}` | `supprimer_conversation` | LLM |
| POST | `/v1/conversations/{conversation_id}/cancel` | `annuler_discussion` | LLM |
| POST | `/v1/conversations/{conversation_id}/medias` | `deposer_media` | Bibliothèque |
| GET | `/v1/conversations/{conversation_id}/medias/{media_id}/apercu` | `apercu_media` | Bibliothèque |
| GET | `/v1/conversations/{conversation_id}/medias/{media_id}/contenu` | `contenu_media` | Bibliothèque |
| GET | `/v1/conversations/{conversation_id}/run` | `etat_discussion` | LLM |
| GET | `/v1/conversations/{conversation_id}/run/events` | `evenements_discussion` | LLM |
| GET | `/v1/conversations/{conversation_id}/runs` | `historique_discussion` | LLM |
| POST | `/v1/conversations/{conversation_id}/runs` | `lancer_discussion` | LLM |
| POST | `/v1/fichiers` | `deposer_fichier` | Bibliothèque |
| GET | `/v1/fichiers` | `lister_fichiers` | Bibliothèque |
| GET | `/v1/fichiers/{fichier_id}` | `lire_fichier` | Bibliothèque |
| DELETE | `/v1/fichiers/{fichier_id}` | `supprimer_fichier` | Bibliothèque |
| GET | `/v1/fichiers/{fichier_id}/contenu` | `contenu_fichier` | Bibliothèque |
| POST | `/v1/messages` | `relayer_l_inference` | LLM |
| POST | `/v1/messages/count_tokens` | `compter_les_tokens` | LLM |
| GET | `/v1/models` | `modeles` | LLM |
| POST | `/v1/prompts/ameliorations` | `ameliorer_un_prompt` | LLM |
| POST | `/v1/prompts/dialogues` | `dialoguer_sur_un_prompt` | LLM |
| POST | `/v1/prompts/traductions` | `traduire_un_prompt` | LLM |
| POST | `/v1/realisations` | `creer_realisation` | Vidéo et montage |
| GET | `/v1/realisations` | `lister_realisations` | Vidéo et montage |
| GET | `/v1/realisations/{ident}` | `lire_realisation` | Vidéo et montage |
| DELETE | `/v1/realisations/{ident}` | `supprimer_realisation` | Vidéo et montage |
| POST | `/v1/realisations/{ident}/annulation` | `annuler_realisation` | Vidéo et montage |
| POST | `/v1/realisations/{ident}/lancement` | `lancer_realisation` | Vidéo et montage |
| POST | `/v1/realisations/{ident}/pause` | `mettre_en_pause` | Vidéo et montage |
| PUT | `/v1/realisations/{ident}/plan` | `modifier_plan` | Vidéo et montage |
| POST | `/v1/realisations/{ident}/segments/{numero}/choix` | `choisir_tentative` | Vidéo et montage |
| POST | `/v1/responses` | `relayer_l_inference` | LLM |
| GET | `/v1/responses/{reponse_id}` | `lire_une_reponse` | LLM |
| POST | `/v1/responses/{reponse_id}/cancel` | `annuler_une_reponse` | LLM |
| GET | `/v1/taches` | `lister_taches` | Tâches |
| POST | `/v1/taches/audio/resumes` | `compte_rendu` | Audio |
| POST | `/v1/taches/audio/transcriptions` | `transcription_longue` | Audio |
| GET | `/v1/taches/{tache_id}` | `lire_tache` | Tâches |
| POST | `/v1/taches/{tache_id}/annulation` | `annuler_tache` | Tâches |
| GET | `/v1/taches/{tache_id}/evenements` | `evenements_tache` | Tâches |
| POST | `/v1/traductions/libre` | `traduire_comme_libretranslate` | LLM |
| GET | `/v1/traductions/libre/languages` | `langues_libretranslate` | LLM |
| GET/POST/PUT/PATCH/DELETE | `/v1/voices{reste:path}` | `voix` | Console |
| GET/POST/PUT/PATCH/DELETE | `/vane/api/{chemin:path}` | `vane` | Recherche |
| GET | `/{chemin:path}` | `page_de_l_interface` | Console |
