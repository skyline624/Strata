# Importer des empreintes

Les empreintes vocales de l'ancien registre (pyannote 4, vecteurs de 256 valeurs) ne sont pas utilisables : le moteur `voice` calcule
des vecteurs ERes2Net de **512 valeurs**, dans un autre espace (`ModelId` `3dspeaker-eres2net-base-sv-zh-cn-16k`), et la reconnaissance
ignore les empreintes d'un autre modèle. On les **recalcule** donc depuis l'audio : l'import envoie des extraits de parole, le moteur
`voice` en tire une empreinte par extrait, et le cerveau la range dans le registre du compte cible.

Rien n'est copié depuis l'ancienne base sauf les noms et la correspondance (personne, enregistrement, locuteur). Les mp3 restent chez
leur propriétaire : le cerveau ne garde que les empreintes (les extraits envoyés sont effacés à la fin de la requête).

## Consentement

Une empreinte ne se garde qu'avec le consentement de la personne. L'ancien système n'avait pas de champ de consentement : l'enrôlement
explicite valait acte volontaire. L'import exige donc une **attestation par lot**, dans le manifeste :

| Champ | Rôle |
|---|---|
| `consent.attestedBy` | qui atteste (1 à 100 caractères) |
| `consent.attestedAt` | date de l'attestation, jamais dans le futur ; elle devient `ConsentAt` de chaque empreinte |
| `consent.statement` | déclaration (20 à 2000 caractères), recopiée dans le journal d'audit (`voiceimport.apply`) |

Déclaration proposée (celle du script) :

> Je déclare que chaque personne enregistrée dans ces extraits a accepté que sa voix soit conservée pour la reconnaître dans mes
> enregistrements, et que je peux importer ces empreintes.

(`I attest that each person recorded in these clips agreed that their voice be kept to recognise them in my recordings, and that I
may import these voice prints.`) Sans attestation valide, la requête est refusée, même en simulation. La source de chaque empreinte
(`talktrack:<enregistrement>:<locuteur>`) garde l'origine : c'est elle qui rend l'import rejouable et annulable.

## Interface

Réservée aux administrateurs : une clé de portées `audio` et `admin` (compte administrateur), ou la console admin.

### `POST /api/audio/persons/import`

`multipart/form-data` : un champ texte `manifest` (JSON) et une partie par extrait (WAV, nommée par `clips[].file`, 20 Mo au plus,
300 Mo par requête). **Simulation par défaut** ; `?apply=true` pour écrire.

```json
{ "account": "<guid du compte cible>",
  "createNew": false,
  "consent": { "attestedBy": "...", "attestedAt": "2026-11-17T10:00:00Z", "statement": "..." },
  "persons": [ { "name": "...", "aliases": [], "createNew": null,
                 "clips": [ { "file": "clip0", "source": "talktrack:recording_20261016_141954:SPEAKER_00" } ] } ] }
```

- `account` est **obligatoire**, sans valeur par défaut : une personne appartient à un compte et le registre de l'ancien système, partagé
  entre clients, ne se projette pas tout seul. Le compte de l'appelant n'est jamais utilisé implicitement.
- Un nom est cherché **sans casse** parmi les noms et alias des personnes du compte : trouvé, on **fusionne** (les alias sont ajoutés,
  sauf ceux déjà pris par une autre personne) ; absent, la personne est créée. Avec `createNew`, un nom déjà pris est un **conflit**
  (rien n'est fait pour cette personne). Un nom ne figure qu'une fois dans le manifeste.
- Idempotent sur `source` : une source déjà importée dans le compte est ignorée (`exists`). Rejouer ne duplique rien.
- Un extrait plus court que `MinSpeechSeconds` (3 s) est rejeté (`tooShort`) ; un fichier absent ou illisible aussi (`invalid`).
  Une personne qui n'aurait aucune empreinte utilisable n'est pas créée (`skip`).
- Une personne garde ses `MaxPrintsPerPerson` (5) empreintes les plus longues, existantes comprises : les extraits en trop sont
  `overflow`, et une empreinte existante plus courte que les nouvelles est supprimée (`printsEvicted`).
- Chaque extrait passe par `EmbedVoice` du moteur `voice` (bail de l'ordonnanceur). Tout est écrit en une seule transaction.

Réponse : `applied`, `account`, `personsCreated`, `personsMerged`, `printsAdded`, `printsRejected`, `printsExisting`, `printsEvicted`,
et `persons[]` (`index` dans le manifeste, `action` `create|merge|skip|conflict`, `personId` si écrit, `aliasesAdded`, `aliasesSkipped`,
`printsEvicted`, `clips[]` avec `source`, `status` `new|exists|tooShort|invalid|embedFailed|overflow`, `speechSeconds`, `reason`).
Aucun nom ni vecteur dans la réponse ni dans les journaux.

### `GET /api/audio/persons/import/validation?account=<guid>[&threshold=0.55&margin=0.08]`

Validation croisée « un contre tous » des empreintes du compte : pour chaque personne qui en a au moins deux d'un même modèle, chaque
empreinte est retirée puis reconnue contre toutes les autres, avec les règles de la reconnaissance (seuil, marge). Par modèle :
`vectorLength`, `persons`, `tested`, `correct`, `wrongPerson`, `unrecognised`, `accuracy`, et les cosinus `sameMin`, `sameMedian`
(meilleur score avec la même personne) et `otherMax` (meilleur score avec une autre). `sameMin` au-dessus de `otherMax` + marge : le
seuil sépare. Seuil et marge par défaut : ceux de `Audio` (0.55 et 0.08).

### `DELETE /api/audio/persons/import?account=<guid>&sourcePrefix=talktrack:[&deleteEmptyPersons=true]`

**Retour arrière.** Supprime les empreintes du compte dont la source commence par le préfixe (3 caractères au moins). Avec
`deleteEmptyPersons`, supprime aussi les personnes ainsi vidées, sauf celles liées à une transcription. Réponse :
`{ "printsDeleted": n, "personsDeleted": m }`. Journal d'audit : `voiceimport.rollback`.

## Faire l'import de TalkTrack

Le script `tools/talktrack-import/talktrack_import.py` (Python 3, ffmpeg, bibliothèque standard) tourne sur le poste qui a les
enregistrements. Il découpe, pour chaque (enregistrement, locuteur) de l'ancien registre, les plus longs tours propres de ce locuteur
d'après `transcript.json` (120 s au plus, mono 16 kHz), puis appelle l'endpoint, une personne par requête.

1. **Correspondance** (nom, enregistrement, locuteur), lue en lecture seule sur le serveur ; elle contient des noms : hors de git.

   ```
   ssh serveur-ia 'sudo python3 -I -' < tools/talktrack-import/dump_registry.py > registry-mapping.json
   ```

2. **Plan** sans réseau : découpe et compte.

   ```
   python tools/talktrack-import/talktrack_import.py plan --mapping registry-mapping.json
   ```

3. **Simulation** contre le serveur (clé `audio` + `admin`, certificat auto-signé : `--insecure` ou `--cafile data/tls/cert.pem`) :

   ```
   set SERVEURIA_KEY=sia_...
   python tools/talktrack-import/talktrack_import.py import --mapping registry-mapping.json ^
     --url https://192.168.1.33 --insecure --account <guid> --attested-by "<qui atteste>"
   ```

4. **Import réel** : la même commande avec `--apply`.
5. **Validation** : `python tools/talktrack-import/talktrack_import.py validate --url ... --insecure --account <guid>`.
6. **Retour arrière** si besoin : `... rollback --account <guid> --prefix talktrack: [--delete-empty-persons] --apply`.

Le script n'affiche que des nombres, des positions et des statuts. Les alias de fusion de l'ancien registre ne portent que des
identifiants (le nom absorbé n'a pas été gardé) : il n'y a pas d'alias à reprendre, mais le manifeste accepte `aliases` pour en ajouter.

## Avant de supprimer l'ancien registre

Lancer la validation et regarder `accuracy`, `sameMin` et `otherMax` : sur du français avec un modèle entraîné sur du chinois, vérifier
que les mêmes voix restent au-dessus de 0,55 et les voix différentes sous 0,42 (voir [calibration](../audio-calibration.md)).
