"""Pilote de l'écoute : analyse complète d'un morceau, une étape par processus neuf.

    <env ecoute>/bin/python -s sequences/moteurs/ecoute_etape.py <etape> --dossier runtime/taches/<id>
    <env ecoute>/bin/python -s sequences/moteurs/ecoute_etape.py <etape> --dossier <d1> --dossier <d2> …
    <env ecoute>/bin/python -s sequences/moteurs/ecoute_etape.py <etape> --lot runtime/lots/<id>/lot-<etape>.json

Exécuté par l'environnement séparé de l'écoute (`scripts/installer_ecoute.sh` : torch 2.8, demucs, madmom, essentia,
transformers), avec le code de Music-Source-Separation-Training dans PYTHONPATH : ce fichier n'importe que la
bibliothèque standard au chargement, le reste dans les fonctions. Le module `sequences.modules.ecoute` l'importe pour
partager ses constantes, sans rien charger de lourd.

Le dossier contient `etape.json` (écrit par l'exécuteur) : morceau, chemins absolus des poids, options. Étapes :

- `separation` : voix par Mel-RoFormer (Kim), batterie, basse, guitare, piano, autres et voix de référence par HT-Demucs
  à six sources (à quatre, sans guitare ni piano, si ses poids ne sont pas installés) → `pistes/*.flac`,
  `separation.json` ;
- `analyse` : tempo, temps, mesures et sections (All-In-One), tonalité (Essentia), accords (madmom), hauteur de la
  voix (torchcrepe), activité vocale, mesures du mixage, genres, ambiances et instruments (têtes Discogs-EffNet
  d'Essentia), genres, ambiances et voix par CLAP en zéro-shot sur le vocabulaire Suno (mélange entier, et selon la
  rubrique : chaque section et chaque piste séparée) → `analyse.json` ;
- `description` (si demandée) : description en langage naturel du mélange par un captioner, ACE-Step Captioner
  (Qwen2.5-Omni-7B affiné, morceau entier jusqu'à 300 s, puis section par section) ou Music Flamingo (sur
  consignes : morceau entier, fiche de son et chaque section, en trois passages échantillonnés, et feuille des
  paroles, en un passage glouton) → `description.json`.

Les paroles horodatées ne sont pas transcrites ici : la voix séparée part ensuite vers Parakeet v3, le service de
transcription du serveur, par la gestion qui arbitre les cartes (voir `sequences.modules.ecoute`). La feuille de
Music Flamingo, sans horodatage mais bien plus juste sur le chant, en corrige les mots.

Chaque étape écrit `mesures-<etape>.json` (durées, pics de VRAM et de RAM), `progression.json`, et `erreur.json`
(erreur structurée) avant un code de sortie non nul. Toutes les sorties passent par un fichier temporaire renommé.
Un seul modèle est sur la carte à la fois : chacun est libéré avant le suivant.

Lot : avec plusieurs `--dossier`, ou `--lot <fichier>` (le fichier du lot de `modules.base.ContexteLot` : ses `membres`
portent chacun un `dossier`), l'étape se fait pour chaque morceau, dans l'ordre, en un seul processus : les modèles ne
sont chargés qu'une fois (au premier morceau qui s'en sert, dont les mesures portent donc le temps de chargement).
Chaque dossier reçoit ses propres sorties, `mesures-<etape>.json` (avec `lot` : rang, taille, modèles chargés pendant
ce morceau), `progression.json` et, s'il échoue, `erreur.json` : un morceau en erreur n'arrête pas les autres. Un
morceau dont le dossier contient `annulation` est sauté. Entre deux morceaux la VRAM est rendue ; les modèles gardés
en VRAM sont ceux d'un seul usage à la fois (CLAP, torchcrepe, Music Flamingo), ceux qui servent tour à tour
(Mel-RoFormer, HT-Demucs, All-In-One) attendent dans la RAM du processus, comme un seul modèle est sur la carte à la
fois. Un manque de mémoire après un autre morceau arrête le processus avec le code 76 (`CODE_LOT_A_RELANCER`) sans
erreur pour ce morceau ni pour ceux qui suivent : le worker les relance dans un processus neuf. Avec un seul dossier,
le comportement est celui d'un morceau seul : modèles rendus après usage, code de sortie 1 ou 2 en cas d'erreur.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

ETAPE = "etape.json"
PROGRESSION = "progression.json"
PISTES = "pistes"
SEPARATION = "separation.json"
ANALYSE = "analyse.json"
DESCRIPTION = "description.json"
ETAPES = ("separation", "analyse", "description")
SORTIES = {"separation": SEPARATION, "analyse": ANALYSE, "description": DESCRIPTION}
# Pistes produites par la séparation ; `voix_demucs` (voix de HT-Demucs) n'alimente qu'All-In-One, entraîné dessus.
# `guitare` et `piano` n'existent que si HT-Demucs à six sources a séparé le morceau.
NOMS_PISTES = ("voix", "accompagnement", "batterie", "basse", "autres", "guitare", "piano", "voix_demucs")
# Pistes dont l'énergie par section est mesurée, et pistes instrumentales que CLAP écoute à part.
PISTES_ENERGIE = ("voix", "batterie", "basse", "autres", "guitare", "piano")
PISTES_CLAP = ("batterie", "basse", "autres", "guitare", "piano")
# Sources de HT-Demucs (quatre ou six) → nom des pistes.
SOURCES_DEMUCS = {
    "drums": "batterie",
    "bass": "basse",
    "other": "autres",
    "vocals": "voix_demucs",
    "guitar": "guitare",
    "piano": "piano",
}
# Piste CLAP plus basse que ce niveau efficace (dBFS) : instrument absent, sa similarité n'aurait pas de sens.
CLAP_PISTE_MUETTE_DB = -45.0
# Fenêtre de CLAP, en secondes.
CLAP_FENETRE_S = 10.0
TAUX = 44100

# Mel-RoFormer de Kim (configuration officielle de Music-Source-Separation-Training,
# configs/KimberleyJensen/config_vocals_mel_band_roformer_kj.yaml).
ROFORMER = {
    "dim": 384,
    "depth": 6,
    "stereo": True,
    "num_stems": 1,
    "time_transformer_depth": 1,
    "freq_transformer_depth": 1,
    "num_bands": 60,
    "dim_head": 64,
    "heads": 8,
    "attn_dropout": 0.0,
    "ff_dropout": 0.0,
    "flash_attn": True,
    "dim_freqs_in": 1025,
    "sample_rate": TAUX,
    "stft_n_fft": 2048,
    "stft_hop_length": 441,
    "stft_win_length": 2048,
    "stft_normalized": False,
    "mask_estimator_depth": 2,
    "multi_stft_resolution_loss_weight": 1.0,
    "multi_stft_resolutions_window_sizes": (4096, 2048, 1024, 512, 256),
    "multi_stft_hop_size": 147,
    "multi_stft_normalized": False,
}
ROFORMER_MORCEAU = 352800
ROFORMER_RECOUVREMENT = 2
ROFORMER_LOT = 2
# Seuils de l'activité vocale : trames de 50 ms au-dessus du 95e centile moins 30 dB (et au-dessus de -50 dBFS),
# plages fusionnées si moins de 1,5 s les sépare, gardées à partir de 0,6 s.
ACTIVITE_ECART_DB = 30.0
ACTIVITE_PLANCHER_DB = -50.0
ACTIVITE_FUSION_S = 1.5
ACTIVITE_MIN_S = 0.6
# Voix présente si son énergie dépasse celle du mélange moins 25 dB.
VOIX_PRESENCE_DB = -25.0
# Vocalises sans paroles : voix séparée audible sous le seuil de présence, et CLAP qui entend une voix plutôt qu'un
# instrumental. Mêmes seuils que `domaine.ecoute.VOCALISES_PISTE_DB` et `VOCALISES_ECART_CLAP`.
VOCALISES_PISTE_DB = -35.0
VOCALISES_ECART_CLAP = 0.08
# Voix démentie par le mélange : la voix séparée de Mel-RoFormer garde parfois un lead de synthé ou une nappe (banc
# d'écoute du 7 novembre 2026 : 5 instrumentaux Slakh sur 8 entre -25 et -10 dB). Sur le mélange, Essentia (« voice »
# sous 0,5, quand 14 morceaux chantés donnent 0,62 au moins) et CLAP (instrumental devant la voix, quand les chantés
# vont de -0,22 à +0,07) les reconnaissent : la voix est écartée si les deux entendent un instrumental, ou si CLAP
# l'entend net (écart d'au moins 0,15). Mêmes seuils que `domaine.ecoute.VOIX_CHANT_MIN` et
# `VOIX_ECART_INSTRUMENTAL_NET`.
VOIX_CHANT_MIN = 0.5
VOIX_ECART_INSTRUMENTAL_NET = 0.15
# Captioners de l'étape `description` : moteur, classes et options de chargement de transformers (le talker
# d'ACE-Step, qui parle, n'est pas créé), consigne et longueur des passages. ACE-Step lit jusqu'à 300 s d'un coup
# (préprocesseur) ; au-delà, le morceau est décrit section par section (sections d'All-In-One).
DESCRIPTEURS: dict[str, dict[str, Any]] = {
    "acestep": {
        "moteur": "transformers",
        "modele": "Qwen2_5OmniForConditionalGeneration",
        "processeur": "Qwen2_5OmniProcessor",
        "options": {"enable_audio_output": False},
        "consigne": "*Task* Describe this audio in detail",
        "fenetre_s": 300.0,
    },
    # Music Flamingo suit une consigne : le morceau entier (jusqu'à 20 min, fenêtres de 30 s de son encodeur) est
    # décrit puis transcrit en feuille de paroles, et chaque section (30 s au plus) décrite à part.
    "music_flamingo": {
        "moteur": "consignes",
        "modele": "MusicFlamingoForConditionalGeneration",
        "processeur": "AutoProcessor",
        "consigne": (
            "Describe this track in full detail - tell me the genre, tempo, and key, then dive into the instruments, "
            "production style, and overall mood it creates, and how it evolves from start to end."
        ),
        "consigne_paroles": "Generate a structured lyric sheet from the input music.",
        # Fiche de son en tags Suno : ce que le mode inspiration de Suno tire de l'audio (époque, timbres, effets,
        # accroche), quand on ne lui donne que du texte.
        "consigne_son": (
            "Tag the sound of this track for a music generator. Answer with exactly these eleven lines, each in the "
            "form 'Label: tag, tag', with at most three short English tags per line, no sentences and no artist or "
            "band names; write 'none' when something is absent.\nEra:\nGenre:\nMood:\nDrums:\nBass:\nLead synth:\n"
            "Pads and keys:\nGuitar:\nVocals:\nEffects and mix:\nMain hook:"
        ),
        "consigne_section": (
            "This excerpt is the {etiquette} of a song ({debut} to {fin}). Describe what plays in it: instruments and "
            "their timbre, vocals, drums, energy compared with a typical {etiquette}. Three sentences at most."
        ),
        "fenetre_s": 1200.0,
        "fenetre_section_s": 30.0,
    },
}
# Music Flamingo décrit le morceau, sa fiche de son et ses sections `PASSAGES_FLAMINGO` fois, en échantillonnage : les
# écarts entre passages montrent ce dont il est sûr. Les passages d'une même description sont générés ENSEMBLE, en une
# seule génération (les mêmes entrées copiées `PASSAGES_FLAMINGO` fois dans un lot : l'audio est lu et le texte décodé
# une fois pour les trois, au prix d'un cache d'attention triplé). La graine est unique par appel groupé :
# `GRAINE_FLAMINGO`, posée juste avant la génération, pour qu'une reprise redonne les mêmes textes ; les trois copies
# du lot tirent chacune leurs jetons. Si la carte manque de mémoire, l'appel retombe sur les passages un par un
# (graine `GRAINE_FLAMINGO` + n pour le passage n) et la mesure `replis_memoire` de la phase « description » le note.
# La feuille de paroles reste gloutonne, un seul passage.
PASSAGES_FLAMINGO = 3
GRAINE_FLAMINGO = 1000
ECHANTILLONNAGE_FLAMINGO = {"do_sample": True, "temperature": 0.7, "top_p": 0.9}
DESCRIPTION_JETONS = 1024
# Music Flamingo : jetons au plus de la feuille de paroles (5 000 caractères chez Suno) et de chaque section ;
# sections générées ensemble.
PAROLES_JETONS = 1400
SECTION_JETONS = 200
SON_JETONS = 220
SECTIONS_LOT = 4
# Descriptions de Music Flamingo sans suite de 8 jetons répétée : en génération gloutonne, il lui arrive de boucler
# sur une progression d'accords jusqu'à la limite (VHS DREAMS 88, 2 novembre 2026). La feuille de paroles n'a pas ce
# garde-fou (un refrain se répète) : ses boucles sont coupées à la lecture (`lire_feuille_paroles`).
SANS_REPETITION = 8
# Un passage plus court que 4 s rejoint le précédent.
DESCRIPTION_MIN_S = 4.0

# Code de sortie d'un lot arrêté par un manque de mémoire après un autre morceau : même valeur que
# `sequences.infrastructure.lots.CODE_LOT_A_RELANCER` (ce fichier n'importe pas le studio).
CODE_LOT_A_RELANCER = 76

VARIABLES = {
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "TF_CPP_MIN_LOG_LEVEL": "2",
    "TF_FORCE_GPU_ALLOW_GROWTH": "true",
}


class ErreurEtape(Exception):
    """Erreur structurée, au même format que `ErreurMetier.en_dict()` du studio."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        details: dict[str, Any] | None = None,
        action: str | None = None,
        reessayable: bool = False,
    ) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.details = details or {}
        self.action = action
        self.reessayable = reessayable

    def en_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "details": self.details,
            "action": self.action,
            "reessayable": self.reessayable,
        }


class Modeles:
    """Modèles chargés par une étape, gardés d'un morceau à l'autre quand l'étape en traite plusieurs (`garder`).

    Un seul morceau : rien n'est gardé après usage (`rendre` et `garer` retirent le modèle), comme avant les lots.
    Plusieurs morceaux : `rendre` ne fait rien, le modèle reste chargé pour le morceau suivant ; `garer` remet un
    modèle `parquable` dans la RAM, pour qu'un seul modèle à la fois occupe la carte comme pour un morceau seul.
    `charges` : noms des modèles réellement chargés, dans l'ordre.
    """

    def __init__(self, garder: bool = False) -> None:
        self.garder = garder
        self.charges: list[str] = []
        self._modeles: dict[str, Any] = {}
        self._parquables: set[str] = set()

    def obtenir(self, nom: str, charger, *, parquable: bool = False):
        if nom not in self._modeles:
            self._modeles[nom] = charger()
            self.charges.append(nom)
            if parquable:
                self._parquables.add(nom)
        return self._modeles[nom]

    def rendre(self, nom: str) -> None:
        if not self.garder:
            self._modeles.pop(nom, None)

    def garer(self, nom: str) -> None:
        modele = self._modeles.get(nom)
        if self.garder and nom in self._parquables and modele is not None:
            modele.cpu()
        else:
            self._modeles.pop(nom, None)

    def garer_tous(self) -> None:
        for nom in list(self._parquables & self._modeles.keys()):
            self.garer(nom)


def ecrire_json(chemin: Path, contenu: dict) -> None:
    temporaire = chemin.with_name(f".{chemin.name}.partiel")
    temporaire.write_text(json.dumps(contenu, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    temporaire.replace(chemin)


class Suivi:
    """Progression ({pas, total}) et mesures de l'étape : durée de chaque phase, pic de VRAM de chaque modèle."""

    def __init__(self, dossier: Path, total: int) -> None:
        self.dossier = dossier
        self.total = total
        self.pas = 0
        self.debut = time.monotonic()
        self.mesures: dict[str, Any] = {"phases": {}}
        ecrire_json(dossier / PROGRESSION, {"pas": 0, "total": total})

    def avancer(self, pas: int = 1) -> None:
        self.pas = min(self.total, self.pas + pas)
        ecrire_json(self.dossier / PROGRESSION, {"pas": self.pas, "total": self.total})

    def phase(self, nom: str, debut: float, **valeurs: Any) -> None:
        self.mesures["phases"][nom] = {"duree_s": round(time.monotonic() - debut, 2), **valeurs}

    def terminer(self) -> dict[str, Any]:
        self.mesures["duree_s"] = round(time.monotonic() - self.debut, 2)
        self.mesures["ram_pic_gio"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)
        return self.mesures


def _vram_pic() -> float | None:
    """Pic de VRAM réservée depuis la dernière libération (hors contexte CUDA, environ 0,3 Gio de plus)."""
    import torch

    if not torch.cuda.is_available():
        return None
    return round(torch.cuda.max_memory_reserved() / 2**30, 2)


def _liberer() -> None:
    """Rend la VRAM du modèle qui vient de servir et repart de zéro pour le pic du suivant."""
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _appareil():
    import torch

    if not torch.cuda.is_available():
        raise ErreurEtape(
            "gpu_indisponible", "Aucune carte graphique n'est visible pour l'analyse.", action="verifier_le_gpu"
        )
    return torch.device("cuda")


# --- Audio ------------------------------------------------------------------------------------------------------


def charger_audio(chemin: str | Path, taux: int = TAUX):
    """Décode n'importe quel format lu par FFmpeg en stéréo flottante (2, n) ; un morceau mono est doublé."""
    import numpy as np

    try:
        brut = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(chemin), "-ac", "2", "-ar", str(taux), "-f", "f32le", "-"],
            capture_output=True,
            check=True,
        ).stdout
    except subprocess.CalledProcessError as erreur:
        raise ErreurEtape(
            "audio_illisible",
            "FFmpeg ne peut pas décoder ce fichier audio.",
            details={"fichier": str(chemin), "ffmpeg": erreur.stderr.decode(errors="replace")[-500:]},
        ) from erreur
    signal = np.frombuffer(brut, np.float32).reshape(-1, 2).T.copy()
    if signal.shape[1] < taux:
        raise ErreurEtape("audio_trop_court", "Le morceau dure moins d'une seconde.", details={"fichier": str(chemin)})
    return signal


def ecrire_piste(chemin: Path, signal) -> float:
    """FLAC 24 bits ; une piste qui dépasse 0 dBFS est ramenée à 0 dBFS. Rend le gain appliqué (1 sinon)."""
    import numpy as np
    import soundfile as sf

    pic = float(np.abs(signal).max()) if signal.size else 0.0
    gain = 1.0 / pic if pic > 1.0 else 1.0
    temporaire = chemin.with_name(f".{chemin.name}.partiel")
    sf.write(temporaire, (signal * gain).T, TAUX, subtype="PCM_24", format="FLAC")
    temporaire.replace(chemin)
    return gain


def lire_piste(chemin: Path, mono: bool = False):
    import soundfile as sf

    signal, _ = sf.read(chemin, dtype="float32", always_2d=True)
    signal = signal.T
    return signal.mean(axis=0) if mono else signal


# --- Séparation --------------------------------------------------------------------------------------------------


def _fenetre(taille: int, fondu: int):
    import torch

    fenetre = torch.ones(taille)
    fenetre[:fondu] = torch.linspace(0, 1, fondu)
    fenetre[-fondu:] = torch.linspace(1, 0, fondu)
    return fenetre


def demixer(modele, melange, appareil, *, morceau: int, recouvrement: int, lot: int, suivi: Suivi | None = None):
    """Séparation par morceaux recouvrants, fondus linéaires (même calcul que `demix` de MSST, mode générique)."""
    import torch

    signal = torch.from_numpy(melange)
    longueur = signal.shape[-1]
    fondu, pas = morceau // 10, morceau // recouvrement
    bord = morceau - pas
    if longueur > 2 * bord:
        signal = torch.nn.functional.pad(signal[None], (bord, bord), mode="reflect")[0]
    total = signal.shape[-1]
    resultat = torch.zeros_like(signal)
    poids = torch.zeros(total)
    modele_fenetre = _fenetre(morceau, fondu)
    debuts = list(range(0, total, pas))
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for indice in range(0, len(debuts), lot):
            groupe = debuts[indice : indice + lot]
            parts = []
            for debut in groupe:
                part = signal[:, debut : debut + morceau]
                n = part.shape[-1]
                mode = "reflect" if n > morceau // 2 else "constant"
                parts.append(torch.nn.functional.pad(part[None], (0, morceau - n), mode=mode)[0])
            sortie = modele(torch.stack(parts).to(appareil)).float().cpu()
            if sortie.dim() == 4:
                sortie = sortie[:, 0]
            for j, debut in enumerate(groupe):
                n = min(morceau, total - debut)
                fenetre = modele_fenetre.clone()
                if debut == 0:
                    fenetre[:fondu] = 1
                if debut + pas >= total:
                    fenetre[-fondu:] = 1
                resultat[:, debut : debut + n] += sortie[j, :, :n] * fenetre[:n]
                poids[debut : debut + n] += fenetre[:n]
            if suivi is not None:
                suivi.avancer()
    resultat /= poids.clamp(min=1e-8)
    if longueur > 2 * bord:
        resultat = resultat[:, bord:-bord]
    return resultat.numpy()


def choisir_demucs(poids: dict[str, Any]) -> tuple[str, str]:
    """Modèle de HT-Demucs à charger : celui à six sources s'il est installé (batterie, basse, autres, voix, guitare,
    piano), sinon celui à quatre sources. Rend (nom, chemin)."""
    six = poids.get("htdemucs_6s")
    if six and Path(six).is_file():
        return "htdemucs_6s", str(six)
    return "htdemucs", str(poids["htdemucs"])


def pistes_separees(gains: dict[str, Any]) -> dict[str, str]:
    """Pistes écrites par la séparation, avec leur fichier : celles dont un gain d'écriture a été relevé."""
    return {nom: f"{PISTES}/{nom}.flac" for nom in NOMS_PISTES if nom in gains}


def separer(dossier: Path, etape: dict, modeles: Modeles | None = None) -> dict[str, Any]:
    import torch

    modeles = modeles or Modeles()
    appareil = _appareil()
    melange = charger_audio(etape["audio"])
    pas = ROFORMER_MORCEAU // ROFORMER_RECOUVREMENT
    longueur = melange.shape[1] + (
        2 * (ROFORMER_MORCEAU - pas) if melange.shape[1] > 2 * (ROFORMER_MORCEAU - pas) else 0
    )
    suivi = Suivi(dossier, math.ceil(math.ceil(longueur / pas) / ROFORMER_LOT) + 2)
    pistes = dossier / PISTES
    pistes.mkdir(exist_ok=True)

    debut = time.monotonic()

    def charger_roformer():
        from models.bs_roformer.mel_band_roformer import MelBandRoformer

        roformer = MelBandRoformer(**ROFORMER)
        roformer.load_state_dict(torch.load(etape["poids"]["roformer_voix"], map_location="cpu", weights_only=True))
        return roformer

    roformer = modeles.obtenir("roformer", charger_roformer, parquable=True).to(appareil).eval()
    voix = demixer(
        roformer,
        melange,
        appareil,
        morceau=ROFORMER_MORCEAU,
        recouvrement=ROFORMER_RECOUVREMENT,
        lot=ROFORMER_LOT,
        suivi=suivi,
    )
    suivi.phase("voix", debut, modele="mel_band_roformer_kim", vram_pic_gio=_vram_pic())
    del roformer
    modeles.garer("roformer")
    _liberer()
    gains = {"voix": ecrire_piste(pistes / "voix.flac", voix)}
    gains["accompagnement"] = ecrire_piste(pistes / "accompagnement.flac", melange - voix)
    del voix

    debut = time.monotonic()
    from demucs.apply import apply_model
    from demucs.states import load_model

    nom_demucs, chemin_demucs = choisir_demucs(etape["poids"])
    demucs = modeles.obtenir(f"demucs:{nom_demucs}", lambda: load_model(chemin_demucs), parquable=True)
    demucs = demucs.to(appareil).eval()
    signal = torch.from_numpy(melange)
    reference = signal.mean(0)
    moyenne, ecart = reference.mean(), reference.std().clamp(min=1e-8)
    with torch.inference_mode():
        sources = apply_model(
            demucs, ((signal - moyenne) / ecart)[None], shifts=1, split=True, overlap=0.25, device=appareil
        )[0]
    sources = (sources * ecart + moyenne).numpy()
    suivi.phase("pistes", debut, modele=nom_demucs, sources=list(demucs.sources), vram_pic_gio=_vram_pic())
    suivi.avancer()
    for source, piste in zip(demucs.sources, sources, strict=True):
        gains[SOURCES_DEMUCS[source]] = ecrire_piste(pistes / f"{SOURCES_DEMUCS[source]}.flac", piste)
    del demucs
    modeles.garer(f"demucs:{nom_demucs}")
    _liberer()
    suivi.avancer()
    sortie = {
        "duree_s": round(melange.shape[1] / TAUX, 3),
        "taux": TAUX,
        "modele": nom_demucs,
        "pistes": pistes_separees(gains),
        "gains": {nom: round(gain, 6) for nom, gain in gains.items()},
    }
    ecrire_json(dossier / SEPARATION, sortie)
    return suivi.terminer()


# --- Attention de voisinage (All-In-One) ----------------------------------------------------------------------------


def _voisins(longueur: int, noyau: int, dilatation: int, appareil):
    """Indices des voisins (longueur, noyau) et indices de biais relatif, selon les règles de NATTEN : `noyau` voisins
    dans le groupe de dilatation, fenêtre décalée (non tronquée) aux bords, biais `rpb[j - i + noyau - 1]`."""
    import torch

    if longueur < noyau * dilatation:
        raise ValueError(f"longueur {longueur} inférieure à noyau × dilatation ({noyau} × {dilatation})")
    position = torch.arange(longueur, device=appareil)
    groupe = position % dilatation
    rang = position // dilatation
    taille_groupe = (longueur - groupe + dilatation - 1) // dilatation
    debut = torch.minimum((rang - noyau // 2).clamp(min=0), taille_groupe - noyau)
    rangs = debut[:, None] + torch.arange(noyau, device=appareil)[None, :]
    return groupe[:, None] + dilatation * rangs, rangs - rang[:, None] + noyau - 1


def natten1dqkrpb(requete, cle, rpb, noyau, dilatation):
    """(B, H, L, D) × (B, H, L, D) → scores (B, H, L, noyau), biais relatif ajouté."""
    import torch

    indices, biais = _voisins(requete.shape[2], noyau, dilatation, requete.device)
    scores = torch.einsum("bhld,bhlkd->bhlk", requete, cle[:, :, indices])
    return scores if rpb is None else scores + rpb[:, biais].unsqueeze(0)


def natten1dav(attention, valeur, noyau, dilatation):
    """(B, H, L, noyau) × (B, H, L, D) → (B, H, L, D)."""
    import torch

    indices, _ = _voisins(valeur.shape[2], noyau, dilatation, valeur.device)
    return torch.einsum("bhlk,bhlkd->bhld", attention, valeur[:, :, indices])


def natten2dqkrpb(requete, cle, rpb, noyau, dilatation):
    """(B, H, X, Y, D) → scores (B, H, X, Y, noyau²), voisins rangés ligne par ligne comme NATTEN."""
    import torch

    ix, bx = _voisins(requete.shape[2], noyau, dilatation, requete.device)
    iy, by = _voisins(requete.shape[3], noyau, dilatation, requete.device)
    scores = torch.einsum("bhxyd,bhxuyvd->bhxyuv", requete, cle[:, :, ix][:, :, :, :, iy])
    if rpb is not None:
        scores = scores + rpb[:, bx[:, None, :, None], by[None, :, None, :]].unsqueeze(0)
    return scores.flatten(-2)


def natten2dav(attention, valeur, noyau, dilatation):
    """(B, H, X, Y, noyau²) × (B, H, X, Y, D) → (B, H, X, Y, D)."""
    import torch

    ix, _ = _voisins(valeur.shape[2], noyau, dilatation, valeur.device)
    iy, _ = _voisins(valeur.shape[3], noyau, dilatation, valeur.device)
    poids = attention.unflatten(-1, (noyau, noyau))
    return torch.einsum("bhxyuv,bhxuyvd->bhxyd", poids, valeur[:, :, ix][:, :, :, :, iy])


def installer_natten() -> None:
    """All-In-One importe l'ancienne API `natten.functional`, absente des NATTEN récents et compilée sinon : ces
    versions en PyTorch pur la remplacent (égales au NATTEN 0.17.5 compilé, écart 4e-15 en float64)."""
    import types

    if "natten.functional" in sys.modules:
        return
    paquet, fonctions = types.ModuleType("natten"), types.ModuleType("natten.functional")
    for nom in ("natten1dqkrpb", "natten1dav", "natten2dqkrpb", "natten2dav"):
        setattr(fonctions, nom, globals()[nom])
    paquet.functional = fonctions
    sys.modules["natten"] = paquet
    sys.modules["natten.functional"] = fonctions


def _importer_allin1() -> None:
    """`allin1/__init__` charge la visualisation et la séparation : seuls ses sous-modules servent ici."""
    import importlib.util
    import types

    installer_natten()
    if "allin1" in sys.modules:
        return
    spec = importlib.util.find_spec("allin1")
    paquet = types.ModuleType("allin1")
    paquet.__path__ = list(spec.submodule_search_locations)
    sys.modules["allin1"] = paquet


# --- Analyse -----------------------------------------------------------------------------------------------------


def lire_gains(dossier: Path) -> dict[str, float]:
    """Gains appliqués à l'écriture des pistes (`separation.json`) ; vide si la séparation n'en a pas relevé."""
    chemin = dossier / SEPARATION
    return json.loads(chemin.read_text("utf-8")).get("gains", {}) if chemin.is_file() else {}


def piste_mono(dossier: Path, nom: str, gains: dict[str, float]):
    """Piste séparée relue en mono, à son niveau d'origine (gain d'écriture compensé) ; None si elle n'existe pas."""
    chemin = dossier / PISTES / f"{nom}.flac"
    return lire_piste(chemin, mono=True) / gains.get(nom, 1.0) if chemin.is_file() else None


def piste_allin1(dossier: Path, nom: str, gains: dict[str, float]):
    """Piste d'entrée d'All-In-One, entraîné sur les quatre sources de HT-Demucs : avec six sources, « autres » y
    reprend la guitare et le piano séparés."""
    signal = piste_mono(dossier, nom, gains)
    if nom == "autres":
        for supplement in ("guitare", "piano"):
            reste = piste_mono(dossier, supplement, gains)
            if reste is not None:
                signal = signal + reste
    return signal


def spectrogrammes_allin1(dossier: Path):
    """Entrée d'All-In-One : spectrogrammes logarithmiques des quatre pistes de HT-Demucs (« autres » avec guitare et
    piano si la séparation en a six), chaque piste relue en PCM 16 bits mono comme à l'entraînement (pistes écrites
    par demucs.separate)."""
    import numpy as np
    from madmom.audio.signal import FramedSignalProcessor, Signal
    from madmom.audio.spectrogram import FilteredSpectrogramProcessor, LogarithmicSpectrogramProcessor
    from madmom.audio.stft import ShortTimeFourierTransformProcessor
    from madmom.processors import SequentialProcessor

    chaine = SequentialProcessor(
        [
            FramedSignalProcessor(frame_size=2048, fps=100),
            ShortTimeFourierTransformProcessor(),
            FilteredSpectrogramProcessor(num_bands=12, fmin=30, fmax=17000, norm_filters=True),
            LogarithmicSpectrogramProcessor(mul=1, add=1),
        ]
    )
    spectres = []
    gains = lire_gains(dossier)
    for nom in ("basse", "batterie", "autres", "voix_demucs"):
        piste = piste_allin1(dossier, nom, gains)
        pic = float(np.abs(piste).max())
        if pic > 1:
            piste = piste / pic
        entier = np.round(piste * 32767).astype(np.int16)
        spectres.append(chaine(Signal(entier, sample_rate=TAUX, num_channels=1)))
    return np.stack(spectres)


def structure(dossier: Path, etape: dict, appareil, cache: Modeles | None = None) -> dict[str, Any]:
    """Tempo, temps, mesures et sections fonctionnelles : ensemble des huit modèles Harmonix d'All-In-One."""
    import numpy as np
    import torch

    _importer_allin1()
    from allin1.models.allinone import AllInOne
    from allin1.models.ensemble import Ensemble
    from allin1.postprocessing import (
        estimate_tempo_from_beats,
        postprocess_functional_structure,
        postprocess_metrical_structure,
    )
    from omegaconf import OmegaConf

    cache = cache or Modeles()
    spectre = torch.from_numpy(spectrogrammes_allin1(dossier))[None].to(appareil)

    def charger():
        modeles = []
        for chemin in etape["poids"]["allin1"]:
            point = torch.load(chemin, map_location="cpu", weights_only=False)
            modele = AllInOne(OmegaConf.create(point["config"]))
            modele.load_state_dict(point["state_dict"])
            modeles.append(modele.eval())
        ensemble = Ensemble(modeles).eval()
        # Ensemble range ses modèles dans une simple liste : .to() et .cpu() ne les suivraient pas (07/11, lots :
        # « Input type (torch.cuda.FloatTensor) and weight type (torch.FloatTensor) »). En ModuleList, ils suivent.
        ensemble.models = torch.nn.ModuleList(modeles)
        return ensemble

    ensemble = cache.obtenir("allin1", charger, parquable=True).to(appareil).eval()
    with torch.inference_mode():
        sorties = ensemble(spectre)
        metrique = postprocess_metrical_structure(sorties, ensemble.cfg)
        sections = postprocess_functional_structure(sorties, ensemble.cfg)
    cache.garer("allin1")
    temps = [round(float(t), 3) for t in metrique["beats"]]
    positions = [int(p) for p in metrique["beat_positions"]]
    ecarts = np.diff(temps) if len(temps) > 2 else np.array([])
    return {
        "bpm": float(estimate_tempo_from_beats(metrique["beats"])) if len(temps) > 1 else None,
        "bpm_moyen": round(60.0 / float(np.median(ecarts)), 2) if ecarts.size else None,
        "regularite": round(float(np.std(ecarts) / np.mean(ecarts)), 4) if ecarts.size else None,
        "temps": temps,
        "positions": positions,
        "premiers_temps_mesure": [round(float(t), 3) for t in metrique["downbeats"]],
        "sections": [{"debut": round(s.start, 3), "fin": round(s.end, 3), "etiquette": s.label} for s in sections],
    }


def tempo_madmom(melange) -> dict[str, Any]:
    """Second avis sur le tempo, indépendant d'All-In-One : temps de madmom (RNN puis DBN, 55 à 215 BPM), tempo tiré
    de la médiane des écarts entre temps. Sur le processeur ; la fiche ne s'en sert que pour trancher une octave
    (`domaine.ecoute.arbitrer_octave`). `melange` : stéréo à `TAUX` Hz."""
    import numpy as np
    from madmom.audio.signal import Signal
    from madmom.features.beats import DBNBeatTrackingProcessor, RNNBeatProcessor

    signal = Signal(melange.mean(axis=0).astype("float32"), sample_rate=TAUX, num_channels=1)
    temps = DBNBeatTrackingProcessor(fps=100, min_bpm=55, max_bpm=215)(RNNBeatProcessor()(signal))
    ecarts = np.diff(temps) if len(temps) > 2 else np.array([])
    return {
        "bpm": round(60.0 / float(np.median(ecarts)), 2) if ecarts.size else None,
        "nb_temps": int(len(temps)),
    }


def tonalite(accompagnement) -> dict[str, Any]:
    """Tonalité par trois profils d'Essentia et par le CNN de madmom (Korzeniowski et Widmer 2018) sur l'accompagnement
    (sans la voix) ; le domaine les fait voter (`choisir_tonalite`, le CNN pèse double). Le CNN reçoit un `Signal`
    flottant et un processeur neuf : le processeur garde en cache sa fenêtre FFT selon le type du premier signal reçu,
    et un signal d'un autre type passé ensuite rendrait des sorties constantes."""
    import essentia.standard as es
    from madmom.audio.signal import Signal
    from madmom.features.key import KEY_LABELS, CNNKeyRecognitionProcessor

    mono = accompagnement.mean(axis=0).astype("float32")
    profils = {}
    for profil in ("temperley", "bgate", "edma"):
        cle, mode, force = es.KeyExtractor(profileType=profil, sampleRate=TAUX)(mono)
        profils[profil] = {"cle": cle, "mode": mode, "force": round(float(force), 3)}
    probabilites = CNNKeyRecognitionProcessor()(Signal(mono, sample_rate=TAUX, num_channels=1))[0]
    meilleure = int(probabilites.argmax())
    cle, mode = KEY_LABELS[meilleure].split()
    profils["madmom"] = {"cle": cle, "mode": mode, "force": round(float(probabilites[meilleure]), 3)}
    return {"profils": profils}


def accords(accompagnement) -> list[dict[str, Any]]:
    """Accords majeurs et mineurs (chroma profond et CRF de madmom) sur l'accompagnement ; « N » : pas d'accord."""
    from madmom.audio.chroma import DeepChromaProcessor
    from madmom.audio.signal import Signal
    from madmom.features.chords import DeepChromaChordRecognitionProcessor

    signal = Signal(accompagnement.mean(axis=0).astype("float32"), sample_rate=TAUX, num_channels=1)
    segments = DeepChromaChordRecognitionProcessor()(DeepChromaProcessor()(signal))
    return [{"debut": round(float(a), 3), "fin": round(float(b), 3), "accord": str(c)} for a, b, c in segments]


def voix_entendue(analyse: dict[str, Any]) -> bool:
    """Une voix à décrire dans la feuille de paroles : plages chantées, ou vocalises sans paroles (voix séparée
    audible, CLAP qui entend une voix ; termes de voix dans l'ordre male, female, instrumental)."""
    activite = analyse["activite_vocale"]
    if activite.get("presente"):
        return True
    clap = (analyse.get("clap") or {}).get("voix") or []
    if len(clap) != 3 or activite.get("rapport_voix_melange_db", -99.0) < VOCALISES_PISTE_DB:
        return False
    return max(clap[0], clap[1]) - clap[2] >= VOCALISES_ECART_CLAP


def voix_dementie(chant: float | None, clap_voix: list[float] | None) -> str | None:
    """Raison d'écarter la voix qu'entend la piste séparée (`VOIX_CHANT_MIN`, `VOIX_ECART_INSTRUMENTAL_NET`) : « clap »
    quand CLAP entend net un instrumental sur le mélange, « essentia_clap » quand Essentia et CLAP s'accordent sur un
    instrumental ; None sinon, ou sans CLAP. `chant` : probabilité « voice » d'Essentia ; `clap_voix` : similarités
    male, female, instrumental."""
    if not clap_voix or len(clap_voix) != 3:
        return None
    ecart = clap_voix[2] - max(clap_voix[0], clap_voix[1])
    if ecart >= VOIX_ECART_INSTRUMENTAL_NET:
        return "clap"
    if chant is not None and chant < VOIX_CHANT_MIN and ecart > 0:
        return "essentia_clap"
    return None


def confirmer_voix(resultat: dict[str, Any]) -> None:
    """Retire la voix de l'analyse (plages, hauteur) quand le mélange la dément (`voix_dementie`) ; la raison reste
    dans `activite_vocale.dementie`."""
    activite = resultat["activite_vocale"]
    if not activite.get("presente"):
        return
    bloc = (resultat.get("etiquettes") or {}).get("voix_instrumental") or {}
    chant = dict(zip(bloc.get("classes", []), bloc.get("moyenne", []), strict=False)).get("voice")
    raison = voix_dementie(chant, (resultat.get("clap") or {}).get("voix"))
    if raison:
        resultat["activite_vocale"] = {
            **activite,
            "presente": False,
            "plages": [],
            "duree_chantee_s": 0.0,
            "dementie": raison,
        }
        resultat["voix"] = {"trames_voisees": 0}


def activite_vocale(voix16, melange16) -> dict[str, Any]:
    """Plages chantées de la voix séparée (RMS sur 50 ms) et présence de voix par rapport au mélange."""
    import numpy as np

    trame = 800

    def rms_db(signal):
        noyau = np.ones(trame) / trame
        return 20 * np.log10(np.sqrt(np.convolve(signal**2, noyau, mode="same"))[::trame] + 1e-9)

    voix_db = rms_db(voix16)
    rapport = 10 * np.log10((np.mean(voix16**2) + 1e-12) / (np.mean(melange16**2) + 1e-12))
    seuil = max(float(np.percentile(voix_db, 95)) - ACTIVITE_ECART_DB, ACTIVITE_PLANCHER_DB)
    plages, debut = [], None
    for indice, actif in enumerate(np.append(voix_db > seuil, False)):
        instant = indice * trame / 16000
        if actif and debut is None:
            debut = instant
        elif not actif and debut is not None:
            plages.append([debut, instant])
            debut = None
    fusion: list[list[float]] = []
    for plage in plages:
        if fusion and plage[0] - fusion[-1][1] < ACTIVITE_FUSION_S:
            fusion[-1][1] = plage[1]
        else:
            fusion.append(plage)
    presente = rapport > VOIX_PRESENCE_DB
    fusion = [p for p in fusion if p[1] - p[0] >= ACTIVITE_MIN_S] if presente else []
    return {
        "presente": bool(presente),
        "rapport_voix_melange_db": round(float(rapport), 2),
        "seuil_db": round(seuil, 2),
        "plages": [[round(a, 2), round(b, 2)] for a, b in fusion],
        "duree_chantee_s": round(sum(b - a for a, b in fusion), 2),
    }


def hauteur_voix(voix16, plages, appareil) -> dict[str, Any]:
    """Hauteur de la voix séparée (torchcrepe, modèle complet, pas de 10 ms) sur les plages chantées : notes, tessiture,
    vibrato des notes tenues."""
    import numpy as np
    import torch
    import torchcrepe

    if not plages:
        return {"trames_voisees": 0}
    f0, periodicite = torchcrepe.predict(
        torch.from_numpy(voix16)[None],
        16000,
        hop_length=160,
        fmin=50,
        fmax=1100,
        model="full",
        batch_size=1024,
        device=appareil,
        return_periodicity=True,
    )
    f0, periodicite = f0[0].cpu().numpy(), periodicite[0].cpu().numpy()
    dans_plage = np.zeros(len(f0), dtype=bool)
    for a, b in plages:
        dans_plage[int(a * 100) : int(b * 100) + 1] = True
    voise = (periodicite > 0.6) & dans_plage
    if voise.sum() < 50:
        return {"trames_voisees": int(voise.sum())}
    notes = 69 + 12 * np.log2(f0[voise] / 440.0)
    histogramme = np.bincount(np.round(notes).astype(int).clip(0, 127), minlength=128)
    # Vibrato : plages voisées continues d'au moins 0,4 s, modulation de 4 à 8 Hz d'au moins 20 cents.
    vibratos, tenues = [], 0
    indices = np.flatnonzero(voise)
    coupures = np.flatnonzero(np.diff(indices) > 1)
    for bloc in np.split(indices, coupures + 1):
        if len(bloc) < 40:
            continue
        tenues += 1
        cents = 1200 * np.log2(f0[bloc] / np.median(f0[bloc]))
        lisse = np.convolve(cents, np.ones(15) / 15, mode="same")
        residu = (cents - lisse)[7:-7]
        if len(residu) < 26:
            continue
        spectre = np.abs(np.fft.rfft(residu * np.hanning(len(residu)))) ** 2
        frequences = np.fft.rfftfreq(len(residu), d=0.01)
        bande = (frequences >= 4) & (frequences <= 8)
        utile = (frequences >= 0.5) & (frequences <= 20)
        if not bande.any() or spectre[utile].sum() <= 0:
            continue
        part = spectre[bande].sum() / spectre[utile].sum()
        etendue = float(np.percentile(residu, 95) - np.percentile(residu, 5)) / 2
        if part > 0.5 and etendue >= 20:
            vibratos.append((float(frequences[bande][np.argmax(spectre[bande])]), etendue))
    return {
        "trames_voisees": int(voise.sum()),
        "f0_mediane_hz": round(float(np.median(f0[voise])), 1),
        "notes_centiles": {
            str(c): round(float(np.percentile(notes, c)), 2) for c in (1, 5, 10, 25, 50, 75, 90, 95, 99)
        },
        "histogramme_notes": {str(n): int(c) for n, c in enumerate(histogramme) if c},
        "notes_tenues": tenues,
        "vibrato": {
            "notes": len(vibratos),
            "frequence_hz": round(float(np.median([v[0] for v in vibratos])), 2) if vibratos else None,
            "etendue_cents": round(float(np.median([v[1] for v in vibratos])), 1) if vibratos else None,
        },
    }


def mixage(melange) -> dict[str, Any]:
    """Volume perçu (BS.1770), plage de volume (EBU 3342 simplifiée), crête vraie, équilibre spectral, largeur."""
    import numpy as np
    import pyloudnorm
    from scipy.signal import resample_poly

    compteur = pyloudnorm.Meter(TAUX)
    integre = float(compteur.integrated_loudness(melange.T))
    # Volume à court terme : fenêtres de 3 s tous les 0,5 s ; portes absolue (-70) et relative (-20 LU).
    fenetre, pas = 3 * TAUX, TAUX // 2
    court = []
    for debut in range(0, max(1, melange.shape[1] - fenetre + 1), pas):
        bloc = melange[:, debut : debut + fenetre]
        if bloc.shape[1] == fenetre:
            court.append(compteur.integrated_loudness(bloc.T))
    court = np.array([v for v in court if np.isfinite(v) and v > -70])
    plage = None
    if court.size:
        energie = 10 * np.log10(np.mean(10 ** (court / 10)))
        retenu = court[court > energie - 20]
        plage = float(np.percentile(retenu, 95) - np.percentile(retenu, 10)) if retenu.size else None
    crete_vraie = 20 * np.log10(float(np.abs(resample_poly(melange, 4, 1, axis=1)).max()) + 1e-12)
    mono = melange.mean(axis=0)
    efficace = 20 * np.log10(float(np.sqrt(np.mean(mono**2))) + 1e-12)
    spectre = np.abs(np.fft.rfft(mono[: min(len(mono), 2**23)])) ** 2
    frequences = np.fft.rfftfreq(min(len(mono), 2**23), 1 / TAUX)
    total = spectre[(frequences >= 20) & (frequences <= 20000)].sum() + 1e-12
    bandes = {
        "sub": (20, 60),
        "basses": (60, 250),
        "bas_medium": (250, 2000),
        "haut_medium": (2000, 6000),
        "aigus": (6000, 20000),
    }
    parts = {
        nom: round(float(spectre[(frequences >= a) & (frequences < b)].sum() / total), 4)
        for nom, (a, b) in bandes.items()
    }
    centroide = float((frequences * spectre).sum() / spectre.sum()) if spectre.sum() > 0 else 0.0
    milieu = (melange[0] + melange[1]) / 2
    cote = (melange[0] - melange[1]) / 2
    correlation = float(np.corrcoef(melange[0], melange[1])[0, 1]) if np.std(melange[0]) and np.std(melange[1]) else 1.0
    return {
        "lufs_integre": round(integre, 2) if np.isfinite(integre) else None,
        "plage_volume_lu": round(plage, 2) if plage is not None else None,
        "crete_vraie_dbtp": round(crete_vraie, 2),
        "facteur_crete_db": round(crete_vraie - efficace, 2),
        "plr_db": round(crete_vraie - integre, 2) if np.isfinite(integre) else None,
        "bandes": parts,
        "centroide_hz": round(centroide, 1),
        "cote_milieu_db": round(float(10 * np.log10((np.mean(cote**2) + 1e-12) / (np.mean(milieu**2) + 1e-12))), 2),
        "correlation_stereo": round(correlation, 3),
    }


def energies_sections(dossier: Path, melange, sections: list[dict]) -> dict[str, Any]:
    """Niveau de chaque piste dans chaque section, en dB par rapport au niveau moyen du mélange (gains d'écriture des
    pistes compensés) : dit quels instruments jouent où (intro sans batterie, refrain a cappella…)."""
    import numpy as np

    gains = lire_gains(dossier)
    pistes = {"melange": melange.mean(axis=0)}
    for nom in PISTES_ENERGIE:
        piste = piste_mono(dossier, nom, gains)
        if piste is not None:  # guitare et piano : seulement si la séparation a six sources
            pistes[nom] = piste

    def niveau(signal) -> float:
        return float(10 * np.log10(np.mean(signal.astype("float64") ** 2) + 1e-12))

    reference = niveau(pistes["melange"])
    resultat = []
    for section in sections:
        a, b = int(section["debut"] * TAUX), int(section["fin"] * TAUX)
        resultat.append({nom: round(niveau(p[a:b]) - reference, 2) for nom, p in pistes.items()} if b > a else {})
    return {
        "reference_db": round(reference, 2),
        "pistes_db": {nom: round(niveau(p) - reference, 2) for nom, p in pistes.items() if nom != "melange"},
        "sections": resultat,
    }


def etiquettes(
    melange16, sections: list[dict], duree_s: float, modeles: dict[str, Any], cache: Modeles | None = None
) -> dict[str, Any]:
    """Genres (400 styles Discogs), ambiances et instruments (MTG-Jamendo), genre de la voix, voix ou instrumental,
    dansabilité : têtes d'Essentia sur les plongements Discogs-EffNet du mélange, sur le processeur. Pour les ambiances
    et les instruments, moyenne aussi par section (le solo de guitare, le pont au piano). Probabilités brutes, dans
    l'ordre des classes ; la fiche les trie et les traduit. `cache` : modèles gardés d'un morceau à l'autre."""
    import numpy as np
    from essentia.standard import TensorflowPredict2D, TensorflowPredictEffnetDiscogs

    cache = cache or Modeles()
    effnet = cache.obtenir(
        "essentia:effnet",
        lambda: TensorflowPredictEffnetDiscogs(graphFilename=modeles["effnet"], output="PartitionedCall:1"),
    )
    plongements = effnet(melange16.astype("float32"))
    n = len(plongements)
    instants = (np.arange(n) + 0.5) * duree_s / max(n, 1)
    # Plongement moyen (1 280 valeurs) : la comparaison d'une prise Suno à sa référence en tire une similarité de style.
    resultat: dict[str, Any] = {"plongements": n, "plongement": [round(float(x), 4) for x in plongements.mean(axis=0)]}
    for nom, tete in modeles["tetes"].items():
        meta = json.loads(Path(tete["classes"]).read_text("utf-8"))
        modele = cache.obtenir(
            f"essentia:{nom}",
            lambda tete=tete, meta=meta: TensorflowPredict2D(
                graphFilename=tete["modele"],
                input=meta["schema"]["inputs"][0]["name"],
                output=meta["schema"]["outputs"][0]["name"],
            ),
        )
        predictions = modele(plongements)
        resultat[nom] = {"classes": meta["classes"], "moyenne": [round(float(x), 4) for x in predictions.mean(axis=0)]}
        if nom in ("ambiance", "instrument"):
            par_section = []
            for section in sections:
                masque = (instants >= section["debut"]) & (instants < section["fin"])
                moyenne = predictions[masque].mean(axis=0) if masque.any() else None
                par_section.append(None if moyenne is None else [round(float(x), 4) for x in moyenne])
            resultat[nom]["sections"] = par_section
    return resultat


def _importer_laion_clap(dossier_roberta: str):
    """laion_clap crée trois tokenizers à son import (BERT, RoBERTa, BART) et télécharge RoBERTa à la création du
    modèle. Hors ligne : RoBERTa naît de sa configuration épinglée, sans poids (ils sont dans le point de contrôle
    CLAP), son tokenizer de son vocabulaire épinglé, et ceux de BERT et BART, inutiles ici, ne sont pas créés. Depuis
    transformers 5, BartTokenizer est RobertaTokenizer : RoBERTa est donc remplacé en dernier."""
    import transformers

    tokenizer = transformers.RobertaTokenizer.from_pretrained.__func__
    for nom in ("BertTokenizer", "BartTokenizer"):
        getattr(transformers, nom).from_pretrained = classmethod(lambda cls, *_a, **_k: None)
    transformers.RobertaTokenizer.from_pretrained = classmethod(lambda cls, *_a, **_k: tokenizer(cls, dossier_roberta))
    transformers.RobertaModel.from_pretrained = classmethod(
        lambda cls, *_a, **_k: cls(transformers.RobertaConfig.from_pretrained(dossier_roberta))
    )
    import laion_clap

    return laion_clap


def fenetres_clap(audio, longueur: int):
    """Fenêtres de CLAP de `longueur` échantillons, bout à bout depuis le début (le reste plus court qu'une fenêtre est
    laissé), la dernière complétée par du silence si le morceau est plus court qu'une fenêtre."""
    import numpy as np

    fenetres = [audio[i : i + longueur] for i in range(0, max(1, len(audio) - longueur + 1), longueur)]
    return np.stack([np.pad(f, (0, longueur - len(f))) for f in fenetres]).astype("float32")


def normaliser(vecteurs):
    """Vecteurs (ou un vecteur) ramenés à la norme 1."""
    import numpy as np

    return vecteurs / np.maximum(np.linalg.norm(vecteurs, axis=-1, keepdims=True), 1e-12)


def fenetres_section(nombre: int, section: dict[str, Any], fenetre_s: float = CLAP_FENETRE_S) -> list[int]:
    """Fenêtres de CLAP d'une section : celles dont le milieu tombe dans la section ; une section plus courte qu'une
    fenêtre, sans milieu dedans, prend la fenêtre la plus proche de son milieu."""
    milieux = [(i + 0.5) * fenetre_s for i in range(nombre)]
    dedans = [i for i, m in enumerate(milieux) if section["debut"] <= m < section["fin"]]
    if dedans or not milieux:
        return dedans
    centre = (section["debut"] + section["fin"]) / 2
    return [min(range(nombre), key=lambda i: abs(milieux[i] - centre))]


def niveau_db(signal) -> float:
    """Niveau efficace d'un signal, en dBFS."""
    import numpy as np

    return float(10 * np.log10(np.mean(np.asarray(signal, dtype="float64") ** 2) + 1e-12)) if len(signal) else -120.0


def pistes_audibles(pistes: dict[str, Any] | None) -> dict[str, Any]:
    """Pistes dont le niveau efficace atteint `CLAP_PISTE_MUETTE_DB` ; les autres (instrument absent) sont écartées."""
    return {nom: p for nom, p in (pistes or {}).items() if p is not None and niveau_db(p) >= CLAP_PISTE_MUETTE_DB}


def similarites_clap(
    vocabulaire: dict[str, dict[str, Any]],
    textes: dict[str, Any],
    plongements,
    sections: list[dict[str, Any]],
    pistes: dict[str, Any],
) -> dict[str, Any]:
    """Similarités cosinus (arrondies à 4 décimales) entre les phrases du vocabulaire et le son :

    - une liste par rubrique (dans l'ordre des termes) pour le mélange entier, plongement moyen de ses fenêtres ;
    - `sections` : pour chaque section de la structure (même ordre), les rubriques marquées `par_section`, sur le
      plongement moyen des fenêtres de la section ;
    - `pistes` : pour chaque piste séparée, les rubriques marquées `par_piste`, sur son plongement moyen.

    `textes` : plongements normalisés des phrases, par rubrique ; `plongements` : fenêtres normalisées du mélange ;
    `pistes` : plongements normalisés des fenêtres de chaque piste audible."""
    resultat: dict[str, Any] = {}
    moyen = normaliser(plongements.mean(axis=0))
    for nom, rubrique in textes.items():
        resultat[nom] = [round(float(x), 4) for x in rubrique @ moyen]
    par_section = [nom for nom, r in vocabulaire.items() if r.get("par_section")]
    par_piste = [nom for nom, r in vocabulaire.items() if r.get("par_piste")]
    if par_section:
        resultat["sections"] = []
        for section in sections:
            indices = fenetres_section(len(plongements), section)
            vecteur = normaliser(plongements[indices].mean(axis=0)) if indices else None
            resultat["sections"].append(
                {}
                if vecteur is None
                else {nom: [round(float(x), 4) for x in textes[nom] @ vecteur] for nom in par_section}
            )
    if par_piste:
        resultat["pistes"] = {
            piste: {
                nom: [round(float(x), 4) for x in textes[nom] @ normaliser(fenetres.mean(axis=0))] for nom in par_piste
            }
            for piste, fenetres in pistes.items()
        }
    return resultat


def clap(
    melange,
    vocabulaire: dict[str, dict[str, Any]],
    modeles: dict[str, str],
    appareil,
    sections: list[dict[str, Any]] | None = None,
    pistes: dict[str, Any] | None = None,
    cache: Modeles | None = None,
) -> dict[str, Any]:
    """Zéro-shot de LAION CLAP (musique) : similarité cosinus entre le plongement moyen du morceau (fenêtres de 10 s à
    48 kHz) et des phrases tirées du vocabulaire Suno (genres, ambiances, voix, timbres). Rend les similarités dans
    l'ordre du vocabulaire, et le plongement moyen (512 valeurs) pour comparer une prise Suno à sa référence.

    `sections` (structure d'All-In-One) et `pistes` (signaux mono à 44,1 kHz des pistes séparées, au niveau d'origine)
    ajoutent, pour les rubriques marquées `par_section` et `par_piste`, les clés `sections` et `pistes` de
    `similarites_clap` ; une piste sous `CLAP_PISTE_MUETTE_DB` en est omise."""
    import librosa
    import numpy as np
    import torch

    def charger():
        laion_clap = _importer_laion_clap(modeles["roberta"])
        module = laion_clap.CLAP_Module(enable_fusion=False, amodel="HTSAT-base", device=appareil)
        module.load_ckpt(modeles["modele"], verbose=False)
        module.eval()
        return module

    modele = (cache or Modeles()).obtenir("clap", charger)
    n = int(CLAP_FENETRE_S * 48000)

    def plonger(signal):
        fenetres = fenetres_clap(librosa.resample(signal, orig_sr=TAUX, target_sr=48000), n)
        return fenetres, normaliser(np.asarray(modele.get_audio_embedding_from_data(x=fenetres, use_tensor=False)))

    with torch.inference_mode():
        fenetres, plongements = plonger(melange.mean(axis=0))
        moyen = normaliser(plongements.mean(axis=0))
        resultat: dict[str, Any] = {"fenetres": len(fenetres), "plongement": [round(float(x), 5) for x in moyen]}
        textes = {}
        for nom, rubrique in vocabulaire.items():
            phrases = [rubrique["gabarit"].format(terme) for terme in rubrique["termes"]]
            textes[nom] = normaliser(np.asarray(modele.get_text_embedding(phrases, use_tensor=False)))
        a_ecouter = pistes_audibles(pistes) if any(r.get("par_piste") for r in vocabulaire.values()) else {}
        plongements_pistes = {piste: plonger(signal)[1] for piste, signal in a_ecouter.items()}
    return resultat | similarites_clap(vocabulaire, textes, plongements, sections or [], plongements_pistes)


def analyser(dossier: Path, etape: dict, modeles: Modeles | None = None) -> dict[str, Any]:
    import librosa

    modeles = modeles or Modeles()
    appareil = _appareil()
    suivi = Suivi(dossier, 9)
    debut = time.monotonic()
    resultat: dict[str, Any] = {"structure": structure(dossier, etape, appareil, modeles)}
    suivi.phase("structure", debut, modele="allin1_harmonix", vram_pic_gio=_vram_pic())
    _liberer()
    suivi.avancer()

    debut = time.monotonic()
    accompagnement = lire_piste(dossier / PISTES / "accompagnement.flac")
    resultat["tonalite"] = tonalite(accompagnement)
    suivi.phase("tonalite", debut, modele="essentia_keyextractor+madmom_cnn")
    suivi.avancer()
    debut = time.monotonic()
    resultat["accords"] = accords(accompagnement)
    suivi.phase("accords", debut, modele="madmom_deepchroma_crf")
    suivi.avancer()
    del accompagnement

    debut = time.monotonic()
    melange = charger_audio(etape["audio"])
    voix16 = librosa.resample(lire_piste(dossier / PISTES / "voix.flac", mono=True), orig_sr=TAUX, target_sr=16000)
    melange16 = librosa.resample(melange.mean(axis=0), orig_sr=TAUX, target_sr=16000)
    resultat["activite_vocale"] = activite_vocale(voix16, melange16)
    suivi.phase("activite_vocale", debut)
    suivi.avancer()

    debut = time.monotonic()
    resultat["structure"]["tempo_madmom"] = tempo_madmom(melange)
    suivi.phase("tempo_madmom", debut, modele="madmom_rnn_dbn")
    suivi.avancer()

    debut = time.monotonic()
    resultat["voix"] = hauteur_voix(voix16, resultat["activite_vocale"]["plages"], appareil)
    suivi.phase("voix", debut, modele="torchcrepe_full", vram_pic_gio=_vram_pic())
    _liberer()
    suivi.avancer()

    debut = time.monotonic()
    resultat["mixage"] = mixage(melange)
    resultat["energies"] = energies_sections(dossier, melange, resultat["structure"]["sections"])
    suivi.phase("mixage", debut)
    suivi.avancer()

    if etape["poids"].get("essentia"):
        debut = time.monotonic()
        duree = melange.shape[1] / TAUX
        resultat["etiquettes"] = etiquettes(
            melange16, resultat["structure"]["sections"], duree, etape["poids"]["essentia"], modeles
        )
        suivi.phase("etiquettes", debut, modele="essentia_discogs_effnet")
    suivi.avancer()

    if etape["poids"].get("clap") and etape.get("vocabulaire_clap"):
        debut = time.monotonic()
        gains = lire_gains(dossier)
        par_piste = any(rubrique.get("par_piste") for rubrique in etape["vocabulaire_clap"].values())
        resultat["clap"] = clap(
            melange,
            etape["vocabulaire_clap"],
            etape["poids"]["clap"],
            appareil,
            sections=resultat["structure"]["sections"],
            pistes={nom: piste_mono(dossier, nom, gains) for nom in PISTES_CLAP} if par_piste else None,
            cache=modeles,
        )
        suivi.phase("clap", debut, modele="laion_clap_musique", vram_pic_gio=_vram_pic())
        modeles.rendre("clap")
        _liberer()
    suivi.avancer()
    confirmer_voix(resultat)
    ecrire_json(dossier / ANALYSE, resultat)
    return suivi.terminer()


# --- Description --------------------------------------------------------------------------------------------------


def fenetres_description(duree_s: float, sections: list[dict[str, Any]], longueur_s: float) -> list[dict[str, Any]]:
    """Passages décrits : le morceau entier s'il tient dans `longueur_s`, sinon ses sections, bout à bout de 0 à la
    fin ; une section de moins de `DESCRIPTION_MIN_S` rejoint la précédente (la première, la suivante), une section
    trop longue est coupée en parts égales."""
    if duree_s <= longueur_s:
        return [{"debut": 0.0, "fin": round(duree_s, 3), "etiquette": None}]
    debuts = [0.0] + [s["debut"] for s in sections[1:]]
    morceaux: list[list[Any]] = []
    for indice, debut in enumerate(debuts):
        fin = debuts[indice + 1] if indice + 1 < len(debuts) else duree_s
        etiquette = sections[indice].get("etiquette") if sections else None
        if morceaux and fin - debut < DESCRIPTION_MIN_S:
            morceaux[-1][1] = fin
        elif morceaux and morceaux[-1][1] - morceaux[-1][0] < DESCRIPTION_MIN_S:
            morceaux[-1][1:] = [fin, etiquette]
        else:
            morceaux.append([debut, fin, etiquette])
    passages: list[dict[str, Any]] = []
    for debut, fin, etiquette in morceaux:
        parts = math.ceil((fin - debut) / longueur_s - 1e-9)
        pas = (fin - debut) / parts
        passages += [
            {"debut": round(debut + i * pas, 3), "fin": round(debut + (i + 1) * pas, 3), "etiquette": etiquette}
            for i in range(parts)
        ]
    return passages


def _conversation(profil: dict[str, Any], extrait) -> list[dict[str, Any]]:
    return [
        {"role": "user", "content": [{"type": "text", "text": profil["consigne"]}, {"type": "audio", "audio": extrait}]}
    ]


def _decrire_transformers(reglage, profil, passages, melange16, suivi: Suivi, debut: float, cache: Modeles) -> None:
    """Génération par transformers, passage après passage (ACE-Step : un seul passage le plus souvent)."""
    import torch
    import transformers

    _appareil()

    def charger():
        processeur = getattr(transformers, profil["processeur"]).from_pretrained(reglage["dossier"])
        modele = getattr(transformers, profil["modele"]).from_pretrained(
            reglage["dossier"], dtype="auto", device_map="auto", **profil["options"]
        )
        modele.eval()
        return processeur, modele

    nom_cache = f"captioner:{reglage['modele']}:{reglage['dossier']}"
    processeur, modele = cache.obtenir(nom_cache, charger)
    suivi.phase("chargement", debut, modele=reglage["modele"], vram_pic_gio=_vram_pic())
    suivi.avancer()
    debut = time.monotonic()
    jetons = 0
    for passage in passages:
        extrait = melange16[int(passage["debut"] * 16000) : int(passage["fin"] * 16000)]
        texte = processeur.apply_chat_template(
            _conversation(profil, extrait), add_generation_prompt=True, tokenize=False
        )
        entrees = processeur(text=texte, audio=[extrait], return_tensors="pt", padding=True).to(modele.device)
        entrees["input_features"] = entrees["input_features"].to(modele.thinker.dtype)
        with torch.inference_mode():
            sortie = modele.thinker.generate(**entrees, max_new_tokens=DESCRIPTION_JETONS, do_sample=False)
        nouveaux = sortie[0, entrees["input_ids"].shape[1] :]
        jetons += int(nouveaux.shape[0])
        passage["texte"] = processeur.tokenizer.decode(nouveaux, skip_special_tokens=True).strip()
        suivi.avancer()
    suivi.phase("description", debut, modele=reglage["modele"], jetons=jetons, vram_pic_gio=_vram_pic())
    del modele
    cache.rendre(nom_cache)
    _liberer()


def extrait_fenetres(extrait, taux: int = 16000, fenetre_s: float = 30.0, reste_min_s: float = 1.0):
    """Extrait sans le reste de moins de `reste_min_s` qui dépasserait sa dernière fenêtre : Music Flamingo coupe
    l'audio en fenêtres de 30 s, et une fenêtre de quelques échantillons (morceau de 240,001 s) fait déborder son
    encodeur (index hors limites sur la carte)."""
    reste = len(extrait) % int(fenetre_s * taux)
    return extrait[: len(extrait) - reste] if 0 < reste < reste_min_s * taux else extrait


def _horodatage(secondes: float) -> str:
    return f"{int(secondes // 60)}:{secondes % 60:04.1f}"


def pas_flamingo(passages: int, sections: int, voix: bool) -> int:
    """Pas de progression de Music Flamingo : chargement, feuille de paroles si une voix chante, puis un pas par entrée
    des générations groupées (passages du morceau, fiche de son, sections) : les `PASSAGES_FLAMINGO` passages d'une
    entrée comptent ensemble pour un seul pas, y compris si la génération retombe sur les passages un par un."""
    return 1 + int(voix) + passages + 1 + sections


def generer_essais(generer, profil, passages, sections, melange16) -> list[dict[str, Any]]:
    """`PASSAGES_FLAMINGO` descriptions échantillonnées du morceau : chaque entrée (le morceau entier, `passages`, puis
    la fiche de son, puis les `sections` par lots de `SECTIONS_LOT`) est générée une fois pour les `PASSAGES_FLAMINGO`
    passages à la fois. `generer` prend une liste de (consigne, audio), le nombre de jetons au plus, `echantillon=True`
    et `copies=PASSAGES_FLAMINGO`, et rend `copies` listes de textes, une par passage, chacune avec un texte par
    entrée. Rend les passages dans l'ordre, chacun `{"passages", "son", "sections"}`."""

    def extrait(passage: dict[str, Any]):
        return melange16[int(passage["debut"] * 16000) : int(passage["fin"] * 16000)]

    def groupe(lot: list[tuple[str, Any]], maximum: int) -> list[list[str]]:
        textes = generer(lot, maximum, echantillon=True, copies=PASSAGES_FLAMINGO)
        if len(textes) != PASSAGES_FLAMINGO or any(len(t) != len(lot) for t in textes):
            raise ValueError(f"{len(lot)} entrées attendues pour chacun des {PASSAGES_FLAMINGO} passages")
        return textes

    # Morceau entier : une entrée à la fois, la plus longue (20 min, 30 000 jetons) tient sur une carte.
    decrits = [groupe([(profil["consigne"], extrait(passage))], DESCRIPTION_JETONS) for passage in passages]
    son = groupe([(profil["consigne_son"], melange16)], SON_JETONS)
    decoupes: list[list[dict[str, Any]]] = [[] for _ in range(PASSAGES_FLAMINGO)]
    for i in range(0, len(sections), SECTIONS_LOT):
        lot = sections[i : i + SECTIONS_LOT]
        consignes = [
            profil["consigne_section"].format(
                etiquette=s["etiquette"] or "passage", debut=_horodatage(s["debut"]), fin=_horodatage(s["fin"])
            )
            for s in lot
        ]
        textes = groupe(list(zip(consignes, map(extrait, lot), strict=True)), SECTION_JETONS)
        for essai in range(PASSAGES_FLAMINGO):
            decoupes[essai] += [{**s, "texte": t} for s, t in zip(lot, textes[essai], strict=True)]
    return [
        {
            "passages": [
                {**passage, "texte": decrit[essai][0]} for passage, decrit in zip(passages, decrits, strict=True)
            ],
            "son": son[essai][0],
            "sections": decoupes[essai],
        }
        for essai in range(PASSAGES_FLAMINGO)
    ]


class GenerateurFlamingo:
    """Les générations de Music Flamingo : un lot d'entrées (consigne, audio) en une seule génération.

    Avec `copies > 1` (échantillonnage), le lot est copié `copies` fois en entier et généré d'un coup, sous la graine
    `GRAINE_FLAMINGO` : les copies partagent le même appel (lecture de l'audio, décodage jeton à jeton), chacune tire
    ses jetons. Les copies sont faites ici (`torch.cat` du lot entier) et non par `num_return_sequences` : Music
    Flamingo range les fenêtres audio de 30 s de tous les échantillons bout à bout dans `input_features` (une ligne par
    fenêtre, pas par échantillon), et `generate` les répéterait fenêtre par fenêtre (`repeat_interleave` sur la première
    dimension) : chaque copie entendrait de mauvaises fenêtres dès que l'audio dure plus de 30 s.

    Si la génération groupée manque de mémoire (le cache d'attention est multiplié par `copies`), l'appel libère le
    cache CUDA et retombe sur les copies une à une (graine `GRAINE_FLAMINGO` + n), comme avant ; chaque repli est noté
    dans `replis`. `torch` est le module, passé pour pouvoir simuler la carte dans les tests."""

    def __init__(self, modele, processeur, torch, suivi: Suivi) -> None:
        self.modele = modele
        self.processeur = processeur
        self.torch = torch
        self.suivi = suivi
        self.jetons = 0
        self.groupes = 0  # appels rendus en une seule génération groupée
        self.replis: list[dict[str, Any]] = []  # appels retombés sur les passages un par un

    def semer(self, decalage: int = 0) -> None:
        self.torch.manual_seed(GRAINE_FLAMINGO + decalage)

    def _vider_cuda(self) -> None:
        import gc

        gc.collect()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()

    def _entrees(self, lot: list[tuple[str, Any]]):
        textes = [
            self.processeur.apply_chat_template(
                [{"role": "user", "content": [{"type": "text", "text": consigne}, {"type": "audio"}]}],
                add_generation_prompt=True,
                tokenize=False,
            )
            for consigne, _ in lot
        ]
        entrees = self.processeur(text=textes, audio=[extrait_fenetres(audio) for _, audio in lot]).to(
            self.modele.device
        )
        entrees["input_features"] = entrees["input_features"].to(self.modele.dtype)
        return entrees

    def _generer(self, entrees, maximum: int, repetitions: bool, echantillon: bool, copies: int) -> list[list[str]]:
        """`copies` textes par entrée, en une génération. Les copies des entrées vivent le temps de cette fonction :
        une exception les libère avec son cadre, avant le repli."""
        lot = entrees["input_ids"].shape[0]
        if copies > 1:
            entrees = {cle: self.torch.cat([valeur] * copies, dim=0) for cle, valeur in entrees.items()}
        with self.torch.inference_mode():
            sortie = self.modele.generate(
                **entrees,
                max_new_tokens=maximum,
                **(ECHANTILLONNAGE_FLAMINGO if echantillon else {"do_sample": False}),
                **({} if repetitions else {"no_repeat_ngram_size": SANS_REPETITION}),
            )
        nouveaux = sortie[:, entrees["input_ids"].shape[1] :]
        self.jetons += int((nouveaux != self.processeur.tokenizer.pad_token_id).sum())
        textes = [self.processeur.decode(n, skip_special_tokens=True).strip() for n in nouveaux]
        return [textes[i * lot : (i + 1) * lot] for i in range(copies)]

    def __call__(
        self,
        lot: list[tuple[str, Any]],
        maximum: int,
        *,
        repetitions: bool = False,
        echantillon: bool = False,
        copies: int = 1,
    ) -> list[list[str]]:
        """`copies` listes de textes (une par passage), chacune avec un texte par entrée de `lot`. Un pas de
        progression par entrée, quel que soit le nombre de copies."""
        if copies > 1 and not echantillon:
            raise ValueError("Des copies identiques n'ont de sens qu'en échantillonnage.")
        entrees = self._entrees(lot)
        textes = None
        if copies > 1:
            self.semer()
            try:
                textes = self._generer(entrees, maximum, repetitions, echantillon, copies)
                self.groupes += 1
            except Exception as erreur:
                if not _manque_de_memoire(erreur):
                    raise
                self.replis.append({"entrees": len(lot), "jetons_max": maximum, "erreur": type(erreur).__name__})
            if textes is None:
                self._vider_cuda()
                textes = []
                for essai in range(copies):
                    self.semer(essai)
                    textes += self._generer(entrees, maximum, repetitions, echantillon, 1)
        else:
            textes = self._generer(entrees, maximum, repetitions, echantillon, 1)
        self.suivi.avancer(len(lot))
        return textes


def _decrire_consignes(
    reglage, profil, passages, melange16, suivi: Suivi, debut: float, cache: Modeles
) -> dict[str, Any]:
    """Music Flamingo, qui suit une consigne : feuille de paroles (un passage glouton), puis `PASSAGES_FLAMINGO`
    passages échantillonnés de description du morceau entier (`passages`, un seul jusqu'à 20 min), de fiche de son et
    de description de chaque section, par lots, les passages d'une même description générés ensemble
    (`GenerateurFlamingo`). Rend `essais` (les trois passages) et, pour la compatibilité, les passages, sections et
    fiche de son du premier, et la feuille."""
    import torch
    import transformers

    _appareil()

    def charger():
        processeur = getattr(transformers, profil["processeur"]).from_pretrained(reglage["dossier"])
        modele = getattr(transformers, profil["modele"]).from_pretrained(
            reglage["dossier"], dtype=torch.bfloat16, device_map="cuda:0" if torch.cuda.is_available() else "cpu"
        )
        modele.eval()
        return processeur, modele

    nom_cache = f"captioner:{reglage['modele']}:{reglage['dossier']}"
    processeur, modele = cache.obtenir(nom_cache, charger)
    suivi.phase("chargement", debut, modele=reglage["modele"], vram_pic_gio=_vram_pic())
    suivi.avancer()
    debut = time.monotonic()
    generer = GenerateurFlamingo(modele, processeur, torch, suivi)

    # Sans voix ni vocalises, pas de feuille : le modèle remplit sinon la place de « Ooh » jusqu'à la limite.
    feuille = (
        generer([(profil["consigne_paroles"], melange16)], PAROLES_JETONS, repetitions=True)[0][0]
        if reglage["voix"]
        else None
    )
    sections = fenetres_description(len(melange16) / 16000, reglage["sections"], profil["fenetre_section_s"])
    essais = generer_essais(generer, profil, passages, sections, melange16)
    suivi.phase(
        "description",
        debut,
        modele=reglage["modele"],
        essais=len(essais),
        jetons=generer.jetons,
        appels_groupes=generer.groupes,
        replis_memoire=len(generer.replis),
        **({"replis": generer.replis} if generer.replis else {}),
        vram_pic_gio=_vram_pic(),
    )
    modele = generer = None  # `generer` tient aussi le modèle : les relâcher ici rend sa VRAM à _liberer
    cache.rendre(nom_cache)
    _liberer()
    premier = essais[0]
    return {
        "passages": premier["passages"],
        "sections": premier["sections"],
        "son": premier["son"],
        "paroles": feuille,
        "essais": essais,
    }


def decrire(dossier: Path, etape: dict, modeles: Modeles | None = None) -> dict[str, Any]:
    """Description du mélange par le captioner demandé, passage par passage : en génération gloutonne pour ACE-Step,
    en `PASSAGES_FLAMINGO` passages échantillonnés pour Music Flamingo. `modeles` : le captioner reste chargé d'un
    morceau à l'autre quand l'étape en traite plusieurs."""
    modeles = modeles or Modeles()
    reglage = etape["description"]
    profil = DESCRIPTEURS[reglage["modele"]]
    debut = time.monotonic()
    melange16 = charger_audio(etape["audio"], 16000).mean(axis=0)
    analyse = json.loads((dossier / ANALYSE).read_text("utf-8"))
    sections = analyse["structure"]["sections"]
    passages = fenetres_description(len(melange16) / 16000, sections, profil["fenetre_s"])
    resultat: dict[str, Any] = {"modele": reglage["modele"], "passages": passages}
    if profil["moteur"] == "consignes":
        # Chargement, feuille de paroles, puis morceau entier, fiche de son et chaque section, chacun en trois passages
        # générés ensemble.
        decoupe = fenetres_description(len(melange16) / 16000, sections, profil["fenetre_section_s"])
        voix = voix_entendue(analyse)
        suivi = Suivi(dossier, pas_flamingo(len(passages), len(decoupe), voix))
        resultat |= _decrire_consignes(
            {**reglage, "sections": sections, "voix": voix}, profil, passages, melange16, suivi, debut, modeles
        )
    else:
        suivi = Suivi(dossier, len(passages) + 1)
        _decrire_transformers(reglage, profil, passages, melange16, suivi, debut, modeles)
    ecrire_json(dossier / DESCRIPTION, resultat)
    return suivi.terminer()


# --- Point d'entrée ----------------------------------------------------------------------------------------------


def _manque_de_memoire(erreur: BaseException) -> bool:
    return "out of memory" in str(erreur).lower() or type(erreur).__name__ == "OutOfMemoryError"


def _erreur_inattendue(erreur: Exception) -> ErreurEtape:
    memoire = _manque_de_memoire(erreur)
    return ErreurEtape(
        "memoire_gpu_insuffisante" if memoire else "etape_en_echec",
        "La carte graphique manque de mémoire pour l'analyse." if memoire else "L'analyse du morceau a échoué.",
        details={"exception": type(erreur).__name__, "message": str(erreur), "trace": traceback.format_exc()},
        action="liberer_le_gpu_puis_relancer" if memoire else "consulter_le_journal",
        reessayable=memoire,
    )


EXECUTEURS = {"separation": separer, "analyse": analyser, "description": decrire}


def lire_lot(fichier: Path) -> list[Path]:
    """Dossiers des morceaux d'un fichier de lot (`modules.base.ContexteLot`), dans l'ordre du groupe."""
    return [Path(membre["dossier"]) for membre in json.loads(fichier.read_text("utf-8"))["membres"]]


def _journal(**evenement: Any) -> None:
    print(json.dumps(evenement, ensure_ascii=False), flush=True)


def executer_etape(etape: str, dossiers: list[Path]) -> int:
    """L'étape pour chaque dossier, dans l'ordre, modèles chargés une fois ; rend le code de sortie du processus.

    Un seul dossier : un morceau seul (erreur dans son dossier, code 1 ou 2, modèles rendus après usage). Plusieurs :
    chaque morceau écrit ses sorties et ses mesures dès qu'il est fini, un morceau en erreur ne retient que lui
    (code 2 ou 1 à la fin), et un manque de mémoire après un autre morceau arrête le processus (code 76) sans erreur
    pour ce morceau ni les suivants, que le worker relance dans un processus neuf.
    """
    en_lot = len(dossiers) > 1
    executer = EXECUTEURS[etape]
    modeles = Modeles(garder=en_lot)
    code = 0
    tentes = 0
    for rang, dossier in enumerate(dossiers):
        if en_lot and (dossier / "annulation").is_file():
            _journal(evenement="morceau", etape=etape, rang=rang, dossier=str(dossier), issue="annule")
            continue
        tentes += 1
        chargees = len(modeles.charges)
        debut = time.monotonic()
        issue = "ok"
        try:
            mesures = executer(dossier, json.loads((dossier / ETAPE).read_text("utf-8")), modeles)
            if en_lot:
                mesures["lot"] = {"rang": rang, "taille": len(dossiers), "modeles_charges": modeles.charges[chargees:]}
            ecrire_json(dossier / f"mesures-{etape}.json", mesures)
        except ErreurEtape as erreur:
            ecrire_json(dossier / "erreur.json", erreur.en_dict())
            code, issue = code or 2, "echec"
        except Exception as erreur:  # noqa: BLE001 - tout échec d'étape doit laisser une erreur structurée
            if en_lot and tentes > 1 and _manque_de_memoire(erreur):
                _journal(evenement="lot_a_relancer", etape=etape, rang=rang, dossier=str(dossier))
                return CODE_LOT_A_RELANCER
            ecrire_json(dossier / "erreur.json", _erreur_inattendue(erreur).en_dict())
            code, issue = code or 1, "echec"
        if en_lot:
            modeles.garer_tous()
            _liberer()
            _journal(
                evenement="morceau",
                etape=etape,
                rang=rang,
                dossier=str(dossier),
                issue=issue,
                duree_s=round(time.monotonic() - debut, 2),
            )
    return code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("etape", choices=ETAPES)
    parser.add_argument("--dossier", type=Path, action="append", help="dossier d'une tâche (répétable : un lot)")
    parser.add_argument("--lot", type=Path, help="fichier d'un lot : les dossiers de ses membres")
    args = parser.parse_args(argv)
    if bool(args.dossier) == (args.lot is not None):
        parser.error("indiquer --dossier (une ou plusieurs fois) ou --lot, pas les deux")
    os.environ.update({nom: valeur for nom, valeur in VARIABLES.items() if nom not in os.environ})
    return executer_etape(args.etape, args.dossier or lire_lot(args.lot))


if __name__ == "__main__":
    sys.exit(main())
