# Serveur IA

Un seul système qui reçoit des demandes d'IA (texte, audio, studio, recherche) et les fait exécuter par des modèles sur les cartes graphiques d'un hôte. Le terme anglais, utilisé dans le code, suit chaque terme entre parenthèses.

## Langage

### Architecture

**Cerveau** (_Brain_) :
La partie qui décide : elle reçoit les demandes, tient la configuration et la logique métier, et ordonne l'accès aux cartes. Elle n'exécute aucun modèle.
_À éviter_ : orchestrateur, gestion, backend, passerelle

**Moteur** (_Engine_) :
Un programme séparé du cerveau qui exécute un modèle sur commande du cerveau, sans logique métier. Le cerveau le lance et l'arrête.
_À éviter_ : worker, backend, service d'inférence, sidecar

**Module** (_Module_) :
Une capacité du système qu'on active ou non : LLM, Audio, Studio, Recherche, OSINT. Un module regroupe sa logique, ses moteurs et ses pages.
_À éviter_ : service, projet, fonctionnalité, plugin

**Socle** (_Core_) :
Ce que tous les modules partagent : comptes, clés, ordonnanceur, cycle de vie des moteurs, configuration, console.
_À éviter_ : framework, commun, shared

### Ressources

**Hôte** (_Host_) :
La machine sur laquelle tourne une installation, décrite par ses cartes, sa mémoire et son système d'exploitation. Une installation ne gère qu'un hôte.
_À éviter_ : machine, serveur, nœud

**Carte** (_Gpu_) :
Une carte graphique de l'hôte, avec sa mémoire vidéo. Seul le cerveau décide quel moteur l'occupe.
_À éviter_ : device, GPU (dans le discours métier)

**Ordonnanceur** (_Scheduler_) :
La partie du cerveau qui décide quelle demande passe, quand, et sur quelles cartes.
_À éviter_ : file, arbitre, dispatcher

**Profil** (_Profile_) :
Un mode d'usage de l'hôte, qui fixe quels moteurs ont droit à quelles cartes : normal, jeu…
_À éviter_ : mode, preset

### Accès

**Compte** (_Account_) :
Une personne qui se connecte à la console et possède ses données (historique, personnes, voix).
_À éviter_ : utilisateur (ambigu avec l'usager d'une API), user

**Clé** (_ApiKey_) :
Un secret rattaché à un compte qui donne accès à l'API pour certaines portées (llm, audio, studio, admin…).
_À éviter_ : token, jeton
