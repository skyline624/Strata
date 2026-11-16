# Calibration de la reconnaissance des personnes

Le module Audio compare l'empreinte vocale d'un locuteur (un vecteur ERes2Net, modèle `3dspeaker-eres2net-base-sv-zh-cn-16k`)
à celles des personnes du compte, par similarité cosinus. Une personne est reconnue quand :

1. le locuteur a au moins `MinSpeechSeconds` de parole (3 s) ;
2. son meilleur score contre les empreintes de cette personne atteint `Threshold` ;
3. ce score dépasse celui de la deuxième meilleure personne d'au moins `Margin`.

Les empreintes d'un autre modèle d'empreinte (`ModelId` différent) sont ignorées. Une personne garde ses 5 empreintes les plus longues.

Réglages (configuration `Audio`, variables `SERVEURIA_Audio__Threshold`, `SERVEURIA_Audio__Margin`...) :

| Réglage | Ancien système (pyannote 4) | Défaut ERes2Net |
|---|---|---|
| `Threshold` | 0.75 | **0.55** |
| `Margin` | 0.08 | 0.08 (inchangé) |
| `MinSpeechSeconds` | 3 | 3 |

## Mesure

Test `VoiceEngineModelTests.TheDefaultThresholdAndMarginSeparateGenuineFromImpostorVoices` (catégorie `Models`, moteur réel sur CPU,
derrière l'ordonnanceur). Données : les trois enregistrements VoxMind (`0-four-speakers-zh`, `2-two-speakers-en`,
`3-two-speakers-en`), soit 8 locuteurs d'après la diarisation du moteur.

- **Paire authentique** : deux empreintes du même locuteur, calculées sur deux extraits disjoints. Deux variantes : la première
  et la seconde moitié (dans le temps) de sa parole, et des extraits de 3 s.
- **Paire imposteur** : deux empreintes de locuteurs différents.

| Cas | Paires | min | p10 | médiane | p90 | max |
|---|---|---|---|---|---|---|
| Moitiés, même locuteur | 4 | 0.420 | 0.420 | 0.782 | 0.886 | 0.886 |
| Moitiés, locuteurs différents | 62 | -0.130 | -0.030 | 0.077 | 0.247 | 0.388 |
| Extraits 3 s, même locuteur | 42 | 0.351 | 0.551 | 0.702 | 0.789 | 0.839 |
| Extraits 3 s, locuteurs différents | 189 | -0.190 | -0.009 | 0.110 | 0.305 | 0.412 |

Les scores ERes2Net sont bien plus bas que ceux de pyannote : un seuil de 0.75 rejetterait la plupart des extraits de 3 s du même
locuteur (médiane 0.70). À 0.55, aucun imposteur n'est accepté sur ces données (le plus proche est à 0.41, soit 0.14 sous le seuil),
la médiane authentique dépasse le seuil plus la marge (0.63), et environ 90 % des extraits de 3 s authentiques passent.

## Limites

- Peu de données : 8 locuteurs, 4 paires authentiques de moitiés. Tout vient de trois enregistrements, chacun d'une seule session.
  Une même voix sur des micros ou des jours différents scorera plus bas. À refaire avec de vraies données avant de se fier à la
  reconnaissance automatique : le seuil est un réglage, pas une constante.
- Le modèle est entraîné sur du mandarin ; l'anglais et le français fonctionnent mais sans garantie.
- Une paire authentique de moitiés tombe à 0.42 (sous le seuil) : une reconnaissance manquée coûte moins qu'une fausse
  reconnaissance, d'où un seuil au-dessus du maximum imposteur plutôt qu'au plus bas authentique. Les locuteurs non reconnus restent
  anonymes et l'utilisateur peut les nommer.
- La marge ne joue qu'entre personnes enregistrées : deux personnes à voix proches (0.55 et 0.50) ne sont pas départagées.

## Relancer

```
# modèles dans un chemin ASCII (jonction à cause d'espeak, voir le README du moteur voice), ffmpeg dans le PATH
export SERVEURIA_MODELS_DIR=$TEMP/vmodels
export VOICE_TEST_AUDIO_DIR=/chemin/vers/VoxMind/test_audio
dotnet test tests/ServeurIa.Tests --filter Category=Models --logger "console;verbosity=normal"
```

Le test affiche les distributions et échoue si les défauts de `AudioOptions` ne séparent plus les deux familles.
Sans les variables d'environnement, il est ignoré.
