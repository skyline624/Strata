# Le cerveau est le seul arbitre des cartes et du cycle de vie des moteurs

Dans les trois projets d'origine, trois arbitres se disputaient les GPU : la file de la gestion, les verrous et la répartition du studio, et le `gpu_lock` de l'audio. Ils se coordonnaient mal, par HTTP et Docker. Désormais, un seul ordonnanceur dans le cerveau assigne les cartes, lance les moteurs (avec `CUDA_VISIBLE_DEVICES`) et les arrête pour libérer la VRAM. Un moteur ne choisit jamais sa carte et ne reste jamais résident de sa propre initiative.

Politique : des priorités (interactif avant lot), l'éviction des moteurs résidents inactifs, et aucune préemption d'une tâche en cours. Le profil actif fixe quels moteurs ont droit à quelles cartes. Affinité : plutôt que de décharger un moteur inactif qu'une demande de même priorité en file peut réutiliser, l'ordonnanceur sert d'abord cette demande ; une demande ne se fait plus doubler ainsi après deux minutes d'attente.

## Options écartées

- **Moteurs permanents pilotés par Load/Unload** : la VRAM dépendrait du bon déchargement de chaque moteur, et les fuites CUDA arrivent. Seul l'arrêt du processus garantit la libération.
- **Placement fin délégué au moteur** : on retomberait sur plusieurs arbitres.
