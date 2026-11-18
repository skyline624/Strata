"""Écoute d'un morceau : demande d'analyse et fiche tirée des mesures du pilote `ecoute_etape`.

La fiche (version 1) rassemble sous une forme stable ce que mesurent les étapes : tempo et mesure, sections
horodatées avec les pistes qui y jouent, tonalité, accords et progressions en degrés, voix, paroles calées sur les
sections, mixage. Chaque rubrique porte son vocabulaire Suno (anglais), matière de la rédaction (`redaction.suno`).
Fonctions pures : le pilote mesure, le module lit les fichiers et appelle `construire_fiche`.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

from sequences.domaine.erreurs import ErreurMetier

VERSION_FICHE = 1
# Langues de Parakeet v3 (service de transcription du serveur), qui transcrit les paroles : 25 langues européennes.
LANGUES = frozenset("bg hr cs da nl en et fi fr de el hu it lv lt mt pl pt ro sk sl es sv ru uk".split())

NOTES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_CLASSES = {nom: i for i, nom in enumerate(NOTES)} | {
    "Db": 1,
    "Eb": 3,
    "Gb": 6,
    "Ab": 8,
    "Bb": 10,
    "Cb": 11,
    "Fb": 4,
    "E#": 5,
    "B#": 0,
}
# Graphie usuelle des tonalités (Fa♯ majeur, Si♭ majeur, Do♯ mineur…).
_MAJEURES = ("C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
_MINEURES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B")
_FRANCAIS = {"C": "Do", "D": "Ré", "E": "Mi", "F": "Fa", "G": "Sol", "A": "La", "B": "Si"}
# Degrés diatoniques (demi-tons, qualité) des modes majeur et mineur naturel ; la dominante majeure du mineur
# harmonique est admise.
_GAMMES = {
    "major": {(0, "maj"), (2, "min"), (4, "min"), (5, "maj"), (7, "maj"), (9, "min")},
    "minor": {(0, "min"), (3, "maj"), (5, "min"), (7, "min"), (7, "maj"), (8, "maj"), (10, "maj")},
}
_DEGRES = ("I", "bII", "II", "bIII", "III", "IV", "#IV", "V", "bVI", "VI", "bVII", "VII")

# Étiquettes d'All-In-One (Harmonix) → nom français et balise Suno ; « start » et « end » sont les silences des bords.
SECTIONS = {
    "intro": ("intro", "[Intro]"),
    "verse": ("couplet", "[Verse]"),
    "chorus": ("refrain", "[Chorus]"),
    "bridge": ("pont", "[Bridge]"),
    "inst": ("instrumental", "[Instrumental]"),
    "solo": ("solo", "[Solo]"),
    "break": ("pause", "[Break]"),
    "outro": ("outro", "[Outro]"),
}
BORDS = ("start", "end")
# Une piste joue dans une section si son niveau y dépasse le niveau moyen du mélange moins 20 dB.
SEUIL_PISTE_DB = -20.0
# Pistes que le pilote mesure par section : les quatre de la séparation, plus guitare et piano pour une fiche récente
# (une fiche ancienne n'a pas les deux dernières, qui restent alors absentes des sections).
PISTES_MESUREES = ("voix", "batterie", "basse", "autres", "guitare", "piano")
# Instrument soliste d'une section « solo » d'après la piste la plus forte parmi guitare, piano et autres ; « autres »
# (synthés, vents, cordes) ne dit pas lequel : le captioner et Essentia départagent.
SOLISTES_PISTES = {"guitare": "Guitar", "piano": "Piano"}
# Une section est chantée si la voix y occupe au moins 20 % du temps.
SEUIL_SECTION_CHANTEE = 0.2
# Une ligne de paroles se coupe sur un silence de 0,45 s, ou sur une majuscule après trois mots et 0,15 s de pause.
COUPURE_LIGNE_S = 0.45
COUPURE_MAJUSCULE_S = 0.15
# Un mot transcrit compte s'il tombe dans une plage chantée élargie de 0,5 s de chaque côté.
MARGE_PLAGE_S = 0.5
# Captioners de l'étape `description` ; leurs réglages sont dans le pilote.
DESCRIPTEURS = ("acestep", "music_flamingo")
# Recalage des paroles horodatées sur la feuille d'un captioner : seulement si au moins 30 % des mots transcrits s'y
# retrouvent (sinon, la feuille décrit sans doute un autre chant, ou l'invente).
RECALAGE_MIN = 0.3
_ENTETE_FEUILLE = re.compile(r"^\s*(?:\*\*(?P<gras>[^*]+)\*\*|\[(?P<crochets>[^\]]+)\]|#+\s*(?P<titre>.+?))\s*:?\s*$")
_FIN_PHRASE = re.compile(r"(?<=[,.;!?])\s+")
_MOT = re.compile(r"[\w']+")
# Boucles d'une feuille de paroles (génération gloutonne) : au-delà de quatre phrases, ou de quatre mots, identiques de
# suite, le reste est coupé (« Ooh, ooh, … » jusqu'à la limite de jetons sur un instrumental).
BOUCLE_MAX = 4
# Une feuille qui ne contient que ces onomatopées décrit un instrumental.
ONOMATOPEES = frozenset("ooh oh ah ahh aah la na da mm mmm hmm yeah hey woah whoa uh huh instrumental".split())
FEUILLE_MAX = 6000
# Music Flamingo décrit le morceau en trois passages (`description["essais"]`) : un terme (genre, instrument, tag de la
# fiche de son, terme d'une section) n'est retenu que s'il est cité dans au moins 2 passages sur 3. Un passage isolé
# invente volontiers un genre ou un instrument (VHS DREAMS 88 : « house » dans un seul texte) ; le vote écarte ces
# inventions sans écarter ce que le modèle répète. Sans essais (fiche antérieure), un seul passage : rien n'est voté.
VOTES_MIN = 2
# Termes qu'un captioner peut nommer, cherchés dans sa description (motif, terme Suno). Genres : dans l'ordre où le
# texte les cite, un terme contenu dans un terme déjà retenu (« trance » dans « progressive trance ») écarté.
GENRES_CAPTIONER: tuple[tuple[str, str], ...] = (
    (r"progressive trance", "progressive trance"),
    (r"progressive metal", "progressive metal"),
    (r"progressive rock", "progressive rock"),
    (r"synth-?wave|retrowave|outrun", "synthwave"),
    (r"synth-? ?pop", "synth-pop"),
    (r"electro-?pop", "electropop"),
    (r"dream pop", "dream pop"),
    (r"indie pop", "indie pop"),
    (r"indie rock", "indie rock"),
    (r"indie folk", "indie folk"),
    (r"pop[- ]rock", "pop rock"),
    (r"arena rock", "arena rock"),
    (r"hard rock", "hard rock"),
    (r"alternative rock", "alternative rock"),
    (r"post-? ?rock", "post-rock"),
    (r"drum (?:and|&|n) bass", "drum and bass"),
    (r"hip-? ?hop", "hip hop"),
    (r"lo-? ?fi", "lo-fi"),
    (r"r&b|rnb", "r&b"),
    (r"chillwave", "chillwave"),
    (r"trance", "trance"),
    (r"house", "house"),
    (r"techno", "techno"),
    (r"dubstep", "dubstep"),
    (r"edm", "edm"),
    (r"heavy metal|metal", "metal"),
    (r"rock", "rock"),
    (r"pop", "pop"),
    (r"folk", "folk"),
    (r"country", "country"),
    (r"jazz", "jazz"),
    (r"blues", "blues"),
    (r"soul", "soul"),
    (r"funk", "funk"),
    (r"disco", "disco"),
    (r"ambient", "ambient"),
    (r"cinematic", "cinematic"),
    (r"orchestral", "orchestral"),
    (r"trap", "trap"),
    (r"reggae", "reggae"),
)
# Instruments : (motif, terme Suno, famille). Le style retient le terme le plus cité de chaque famille, familles par
# nombre de textes (morceau et sections) qui la citent : les synthés d'une piste ne masquent pas sa guitare.
INSTRUMENTS_CAPTIONER: tuple[tuple[str, str, str], ...] = (
    (
        r"(?:distorted|overdriven|heavy|crunchy) (?:electric )?guitars?|guitar riffs?",
        "distorted electric guitar",
        "guitare",
    ),
    (r"clean (?:electric )?guitars?", "clean electric guitar", "guitare"),
    (r"electric guitars?", "electric guitar", "guitare"),
    (r"acoustic guitars?", "acoustic guitar", "guitare"),
    (r"synth[- ]?bass|bass synth\w*", "synth bass", "basse"),
    (r"bass guitar|electric bass", "bass guitar", "basse"),
    (r"808s?", "808 bass", "basse"),
    (r"(?:lead synths?|synth leads?|soaring (?:melodic )?synth\w*|synth melod\w*)", "synth leads", "synthe"),
    (r"arpeggiat\w* (?:lead )?synth\w*|synth arpeggios?", "arpeggiated synths", "synthe"),
    (r"synth pads?|pads", "synth pads", "synthe"),
    (r"electronic drums?|drum machine|electronic drum (?:kit|beat|pattern)", "electronic drums", "batterie"),
    (r"live drums|drum kit|acoustic drums", "live drums", "batterie"),
    (r"electric piano|rhodes", "electric piano", "claviers"),
    (r"piano", "piano", "claviers"),
    (r"organ", "organ", "claviers"),
    (r"strings|string section|violins?|cellos?", "strings", "cordes"),
    (r"saxophone|sax", "saxophone", "vents"),
    (r"brass|horns|trumpets?", "brass", "vents"),
    (r"choir", "choir", "choeur"),
)
# Ambiance et dynamique d'une section décrite par le captioner (motif, terme Suno), pour les balises de paroles.
AMBIANCES_CAPTIONER: tuple[tuple[str, str], ...] = (
    (r"build(?:s|ing)? (?:up |the )?tension|build-?up|anticipat\w*|risers?", "building tension"),
    (r"fad(?:e|es|ing)(?: out)?|gradually fades", "fade out"),
    (r"aggressive|gritty|heavy", "aggressive"),
    (r"euphoric", "euphoric"),
    (r"uplifting", "uplifting"),
    (r"anthemic", "anthemic"),
    (r"dark|brooding", "dark"),
    (r"melanchol\w*|sad", "melancholic"),
    (r"dreamy|ethereal", "dreamy"),
    (r"atmospheric|spacious|ambient", "atmospheric"),
    (r"calm|relaxed|gentle", "calm"),
    (r"reflective|contemplative|introspective", "reflective"),
)
# Instrument soliste nommé par le captioner dans la description d'une section « solo ».
SOLISTES_CAPTIONER: tuple[tuple[str, str], ...] = (
    (r"guitar", "Guitar"),
    (r"saxophone|sax", "Sax"),
    (r"electric piano|rhodes|piano", "Piano"),
    (r"violin|fiddle", "Violin"),
    (r"trumpet", "Trumpet"),
    (r"flute", "Flute"),
    (r"synth", "Synth"),
)
# Famille de chaque genre, pour reconnaître un morceau hybride (synthwave et metal) ; « pop » n'en a pas : elle se
# dit de tout.
FAMILLES_GENRES = {
    **dict.fromkeys(
        (
            "progressive trance",
            "synthwave",
            "synth-pop",
            "electropop",
            "chillwave",
            "trance",
            "house",
            "techno",
            "dubstep",
            "edm",
            "drum and bass",
        ),
        "electronique",
    ),
    **dict.fromkeys(
        (
            "progressive metal",
            "progressive rock",
            "indie rock",
            "pop rock",
            "arena rock",
            "hard rock",
            "alternative rock",
            "post-rock",
            "metal",
            "rock",
        ),
        "rock",
    ),
    **dict.fromkeys(("indie folk", "folk", "country"), "acoustique"),
    **dict.fromkeys(("hip hop", "lo-fi", "r&b", "trap"), "urbain"),
    **dict.fromkeys(("jazz", "blues", "soul", "funk", "disco", "reggae"), "groove"),
    **dict.fromkeys(("ambient", "cinematic", "orchestral"), "orchestral"),
}
_TIRETS = re.compile(r"[\u2010-\u2015]")
# Genre d'Essentia gardé en tête du Style à côté de ceux du captioner : probabilité d'au moins 0,35.
GENRE_NET = 0.35
_PRONOMS_I = re.compile(r"^I('m|'ve|'ll|'d)?$")
_VOYELLES = re.compile(r"[aeiouyàâäéèêëîïôöùûüÿœæ]+", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class DemandeEcoute:
    """Analyse d'un morceau du stockage (chemin relatif). `paroles` : transcrire la voix ; `langue` : imposée à
    Parakeet v3 (sinon détectée). `description` : captioner qui décrit le morceau en langage naturel (`DESCRIPTEURS`),
    aucun par défaut. `reference_id` : pour une prise Suno, l'analyse du morceau imité ; `proposition_id` : la
    proposition Suno qui l'a produite."""

    audio: str
    paroles: bool = True
    langue: str | None = None
    description: str | None = None
    reference_id: str | None = None
    proposition_id: str | None = None

    def __post_init__(self) -> None:
        if self.description is not None and self.description not in DESCRIPTEURS:
            raise ErreurMetier(
                "descripteur_inconnu",
                "Captioner inconnu pour la description du morceau.",
                details={"description": self.description, "possibles": list(DESCRIPTEURS)},
                action="corriger_la_demande",
            )
        if self.langue is not None and self.langue not in LANGUES:
            raise ErreurMetier(
                "langue_inconnue",
                "Langue des paroles inconnue de Parakeet v3 : donnez un code comme en, fr, es.",
                details={"langue": self.langue},
                action="corriger_la_demande",
            )

    def en_parametres(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def depuis_parametres(cls, parametres: dict[str, Any]) -> DemandeEcoute:
        return cls(
            audio=parametres["audio"],
            paroles=bool(parametres.get("paroles", True)),
            langue=parametres.get("langue"),
            description=parametres.get("description"),
            reference_id=parametres.get("reference_id"),
            proposition_id=parametres.get("proposition_id"),
        )


# --- Notes et tonalités ---------------------------------------------------------------------------------------------


def classe(nom: str) -> int:
    """Classe de hauteur (0 = do) d'un nom de note anglais : « F# », « Bb »…"""
    try:
        return _CLASSES[nom.strip()]
    except KeyError:
        raise ValueError(f"note inconnue : {nom!r}") from None


def nom_note(midi: float) -> str:
    """Note MIDI arrondie, en notation anglaise : 54 → « F#3 »."""
    n = round(midi)
    return f"{NOTES[n % 12]}{n // 12 - 1}"


def nom_tonalite(tonique: int, mode: str) -> dict[str, str]:
    lettre = (_MAJEURES if mode == "major" else _MINEURES)[tonique % 12]
    francais = _FRANCAIS[lettre[0]] + lettre[1:].replace("#", "♯").replace("b", "♭")
    return {
        "suno": f"{lettre} {'major' if mode == 'major' else 'minor'}",
        "nom": f"{francais} {'majeur' if mode == 'major' else 'mineur'}",
    }


def lire_accord(etiquette: str) -> tuple[int, str] | None:
    """« F#:maj » → (6, "maj") ; « N » (pas d'accord) → None."""
    if ":" not in etiquette:
        return None
    racine, qualite = etiquette.split(":", 1)
    return classe(racine), "min" if qualite.startswith("min") else "maj"


def degre(etiquette: str, tonique: int, mode: str) -> str | None:
    """Degré d'un accord dans la tonalité, en chiffres romains (minuscules pour un accord mineur) : « vi », « bVII »."""
    accord = lire_accord(etiquette)
    if accord is None:
        return None
    romain = _DEGRES[(accord[0] - tonique) % 12]
    if accord[1] == "min":
        alteration = romain[0] if romain[0] in "b#" else ""
        return alteration + romain[len(alteration) :].lower()
    return romain


def diatonique(etiquette: str, tonique: int, mode: str) -> bool:
    accord = lire_accord(etiquette)
    return accord is not None and ((accord[0] - tonique) % 12, accord[1]) in _GAMMES[mode]


# Poids des votants de la tonalité (1 par défaut). Le CNN de madmom pèse 2 : il l'emporte sur deux profils d'Essentia
# d'accord contre lui et ne cède qu'aux trois unanimes. Mesuré le 8 novembre 2026 sur 160 extraits de GiantSteps Key
# (électro) : score MIREX 0,666 pour les trois profils seuls, 0,739 pour le CNN seul (0,46 en majeur), 0,730 pour ce
# vote (0,57 en majeur).
POIDS_PROFILS = {"madmom": 2.0}


def choisir_tonalite(profils: dict[str, dict], accords: list[dict]) -> dict[str, Any]:
    """Tonalité retenue : celle qui totalise le plus de voix (`POIDS_PROFILS`), puis celle que soutient le votant le
    plus lourd, puis de plus grande force ; la part du temps harmonique jouée sur ses accords diatoniques sert de
    contrôle. Sans le CNN (analyse antérieure), c'est le vote à égalité des trois profils d'Essentia."""
    votes: dict[tuple[int, str], list[tuple[float, float]]] = {}
    for nom, profil in profils.items():
        poids = POIDS_PROFILS.get(nom, 1.0)
        votes.setdefault((classe(profil["cle"]), profil["mode"]), []).append((poids, profil["force"]))
    (tonique, mode), voix = max(
        votes.items(),
        key=lambda item: (sum(p for p, _ in item[1]), max(p for p, _ in item[1]), max(f for _, f in item[1])),
    )
    forces = [f for _, f in voix]
    harmonique = [a for a in accords if lire_accord(a["accord"]) is not None]
    duree = sum(a["fin"] - a["debut"] for a in harmonique)
    dans_gamme = sum(a["fin"] - a["debut"] for a in harmonique if diatonique(a["accord"], tonique, mode))
    return {
        **nom_tonalite(tonique, mode),
        "tonique": NOTES[tonique],
        "mode": mode,
        "force": round(sum(forces) / len(forces), 3),
        "accord_des_profils": f"{len(forces)}/{len(profils)}",
        "part_diatonique": round(dans_gamme / duree, 3) if duree else None,
    }


# --- Accords et progressions ----------------------------------------------------------------------------------------


def suite_accords(accords: list[dict], debut: float = 0.0, fin: float = float("inf"), *, min_s: float = 0.5) -> list:
    """Accords d'un intervalle, sans « N », sans accord de moins de `min_s`, répétitions consécutives fusionnées."""
    suite: list[str] = []
    for accord in accords:
        if accord["fin"] <= debut or accord["debut"] >= fin or lire_accord(accord["accord"]) is None:
            continue
        if min(accord["fin"], fin) - max(accord["debut"], debut) < min_s:
            continue
        if not suite or suite[-1] != accord["accord"]:
            suite.append(accord["accord"])
    return suite


def boucle_dominante(suite: list[str]) -> list[str]:
    """Enchaînement le plus fréquent de quatre accords (sinon trois, puis deux) répété au moins deux fois."""
    for taille in (4, 3, 2):
        compte = Counter(tuple(suite[i : i + taille]) for i in range(len(suite) - taille + 1))
        if compte:
            boucle, nombre = compte.most_common(1)[0]
            if nombre >= 2:
                return list(boucle)
    return suite[:4]


# --- Paroles -----------------------------------------------------------------------------------------------------


def syllabes(mot: str, langue: str | None = "en") -> int:
    """Estimation du nombre de syllabes chantées d'un mot : groupes de voyelles, moins le « e » muet final de
    l'anglais (« time », « waves ») ; en chanson française, le « e » final se chante souvent et reste compté."""
    lettres = re.sub(r"[^\wà-ÿœæ']", "", mot.lower())
    if not lettres:
        return 0
    groupes = len(_VOYELLES.findall(lettres))
    muet = lettres.endswith(("e", "es")) and not lettres.endswith(("le", "les", "ee", "ees", "ye"))
    if langue == "en" and muet and groupes > 1:
        groupes -= 1
    return max(1, groupes)


def lignes_paroles(segments: list[dict], langue: str | None = "en") -> list[dict[str, Any]]:
    """Lignes chantées tirées des mots horodatés de Whisper : coupure sur un silence, ou sur une majuscule après une
    courte pause (le pronom anglais « I » n'en est pas une)."""
    lignes: list[dict[str, Any]] = []
    for segment in segments:
        mots = segment.get("mots") or []
        if not mots:
            if segment.get("texte"):
                lignes.append({"debut": segment["debut"], "fin": segment["fin"], "texte": segment["texte"].strip()})
            continue
        courante: list[dict] = []
        for mot in mots:
            if courante:
                pause = mot["debut"] - courante[-1]["fin"]
                majuscule = mot["mot"][:1].isupper() and not _PRONOMS_I.match(mot["mot"].strip(".,!?;:"))
                if pause >= COUPURE_LIGNE_S or (majuscule and len(courante) >= 3 and pause >= COUPURE_MAJUSCULE_S):
                    lignes.append(_ligne(courante, langue))
                    courante = []
            courante.append(mot)
        if courante:
            lignes.append(_ligne(courante, langue))
    return lignes


def _ligne(mots: list[dict], langue: str | None) -> dict[str, Any]:
    texte = " ".join(m["mot"].strip() for m in mots).strip()
    return {
        "debut": mots[0]["debut"],
        "fin": mots[-1]["fin"],
        "texte": texte,
        "syllabes": sum(syllabes(m["mot"], langue) for m in mots),
    }


# --- Étiquettes (genres, ambiances, instruments) ----------------------------------------------------------------------

# Ambiances MTG-Jamendo → mot Suno ; None : un usage plutôt qu'une ambiance (publicité, film, jeu…), écarté.
AMBIANCES_SUNO: dict[str, str | None] = {
    "action": None,
    "adventure": "adventurous",
    "advertising": None,
    "background": None,
    "ballad": "ballad",
    "calm": "calm",
    "children": None,
    "christmas": None,
    "commercial": None,
    "cool": "cool",
    "corporate": None,
    "dark": "dark",
    "deep": "deep",
    "documentary": None,
    "drama": "dramatic",
    "dramatic": "dramatic",
    "dream": "dreamy",
    "emotional": "emotional",
    "energetic": "energetic",
    "epic": "epic",
    "fast": None,
    "film": None,
    "fun": "fun",
    "funny": "playful",
    "game": None,
    "groovy": "groovy",
    "happy": "happy",
    "heavy": "heavy",
    "holiday": None,
    "hopeful": "hopeful",
    "inspiring": "inspiring",
    "love": "romantic",
    "meditative": "meditative",
    "melancholic": "melancholic",
    "melodic": "melodic",
    "motivational": "motivational",
    "movie": None,
    "nature": None,
    "party": "party",
    "positive": "positive",
    "powerful": "powerful",
    "relaxing": "relaxed",
    "retro": "retro",
    "romantic": "romantic",
    "sad": "sad",
    "sexy": "sensual",
    "slow": None,
    "soft": "soft",
    "soundscape": "atmospheric",
    "space": "spacey",
    "sport": None,
    "summer": "summery",
    "trailer": None,
    "travel": None,
    "upbeat": "upbeat",
    "uplifting": "uplifting",
}
# Instruments MTG-Jamendo → mot Suno ; None : pas un instrument à nommer (« beat », la voix, traitée à part).
INSTRUMENTS_SUNO: dict[str, str | None] = {
    "accordion": "accordion",
    "acousticbassguitar": "acoustic bass",
    "acousticguitar": "acoustic guitar",
    "bass": "bass",
    "beat": None,
    "bell": "bells",
    "bongo": "bongos",
    "brass": "brass",
    "cello": "cello",
    "clarinet": "clarinet",
    "classicalguitar": "classical guitar",
    "computer": None,
    "doublebass": "upright bass",
    "drummachine": "drum machine",
    "drums": "drums",
    "electricguitar": "electric guitar",
    "electricpiano": "electric piano",
    "flute": "flute",
    "guitar": "guitar",
    "harmonica": "harmonica",
    "harp": "harp",
    "horn": "horns",
    "keyboard": "keys",
    "oboe": "oboe",
    "orchestra": "orchestra",
    "organ": "organ",
    "pad": "synth pads",
    "percussion": "percussion",
    "piano": "piano",
    "pipeorgan": "pipe organ",
    "rhodes": "Rhodes piano",
    "sampler": None,
    "saxophone": "saxophone",
    "strings": "strings",
    "synthesizer": "synths",
    "trombone": "trombone",
    "trumpet": "trumpet",
    "viola": "viola",
    "violin": "violin",
    "voice": None,
}
# Instrument dominant d'une section « solo » → balise Suno (« [Guitar Solo] »).
SOLOS = {
    "electricguitar": "Guitar",
    "guitar": "Guitar",
    "acousticguitar": "Guitar",
    "classicalguitar": "Guitar",
    "piano": "Piano",
    "electricpiano": "Piano",
    "rhodes": "Piano",
    "keyboard": "Keys",
    "saxophone": "Sax",
    "synthesizer": "Synth",
    "pad": "Synth",
    "violin": "Violin",
    "strings": "Strings",
    "trumpet": "Trumpet",
    "brass": "Brass",
    "flute": "Flute",
    "harmonica": "Harmonica",
    "organ": "Organ",
    "cello": "Cello",
    "accordion": "Accordion",
}
# Seuils des têtes d'Essentia, recalés sur deux morceaux (essais du 23 octobre 2026) : un genre compte s'il atteint
# 40 % du premier, et les genres ne passent dans le Style que si le premier atteint 0,15 (synth-pop à 0,265 juste pour
# une chanson YuE2, « ambient » à 0,118 faux pour un rock indé acoustique) ; une ambiance à partir de 0,08 et un
# instrument de 0,15 (sigmoïdes, moyennes sur le morceau) ; la voix est dite masculine ou féminine à partir de 0,7, le
# morceau dansant aussi.
GENRE_RELATIF = 0.4
SEUIL_GENRE = 0.15
SEUIL_AMBIANCE = 0.08
SEUIL_INSTRUMENT = 0.15
SEUIL_VOIX = 0.7
SEUIL_DANSE = 0.7


def _classement(classes: list[str], valeurs: list[float], *, seuil: float, nombre: int, relatif: float = 0.0):
    paires = sorted(zip(classes, valeurs, strict=True), key=lambda paire: -paire[1])
    haut = paires[0][1] if paires else 0.0
    return [(c, round(p, 3)) for c, p in paires[:nombre] if p >= seuil and p >= relatif * haut]


def _mots(etiquettes: list[str], table: dict[str, str | None], nombre: int) -> list[str]:
    mots = list(dict.fromkeys(m for e in etiquettes if (m := table.get(e))))
    # « guitar » seul n'ajoute rien quand la guitare est déjà dite acoustique ou électrique.
    if "guitar" in mots and any(m.endswith(" guitar") for m in mots):
        mots.remove("guitar")
    return mots[:nombre]


def resumer_etiquettes(etiquettes: dict[str, Any] | None) -> dict[str, Any]:
    """Genres, ambiances, instruments, genre de la voix et dansabilité retenus parmi les sorties des têtes d'Essentia,
    avec leurs mots Suno. Sans étiquettes (analyse antérieure), des listes vides."""
    vide = {
        "genres": [],
        "genres_fiables": False,
        "ambiances": [],
        "instruments": [],
        "voix": None,
        "dansabilite": None,
        "plongement": None,
    }
    if not etiquettes:
        return {**vide, "suno": {"genres": [], "ambiances": [], "instruments": []}}

    def bloc(nom: str) -> tuple[list[str], list[float]]:
        return etiquettes[nom]["classes"], etiquettes[nom]["moyenne"]

    genres = [
        {"style": c.split("---")[-1], "famille": c.split("---")[0], "probabilite": p}
        for c, p in _classement(*bloc("genre"), seuil=0.05, nombre=4, relatif=GENRE_RELATIF)
    ]
    ambiances = [
        {"etiquette": c, "probabilite": p} for c, p in _classement(*bloc("ambiance"), seuil=SEUIL_AMBIANCE, nombre=8)
    ]
    instruments = [
        {"etiquette": c, "probabilite": p}
        for c, p in _classement(*bloc("instrument"), seuil=SEUIL_INSTRUMENT, nombre=8)
    ]
    voix = dict(zip(*bloc("genre_voix"), strict=True)) if "genre_voix" in etiquettes else {}
    chant = dict(zip(*bloc("voix_instrumental"), strict=True)) if "voix_instrumental" in etiquettes else {}
    danse = dict(zip(*bloc("dansabilite"), strict=True)).get("danceable") if "dansabilite" in etiquettes else None
    mots_ambiances = _mots([a["etiquette"] for a in ambiances], AMBIANCES_SUNO, 3)
    if danse is not None and danse >= SEUIL_DANSE:
        mots_ambiances.append("danceable")
    fiables = bool(genres) and genres[0]["probabilite"] >= SEUIL_GENRE
    return {
        "genres": genres,
        "genres_fiables": fiables,
        "ambiances": ambiances,
        "instruments": instruments,
        "voix": {"masculine": voix.get("male"), "feminine": voix.get("female"), "chant": chant.get("voice")}
        if voix
        else None,
        "dansabilite": danse,
        "plongement": etiquettes.get("plongement"),
        "suno": {
            "genres": list(dict.fromkeys(g["style"].lower() for g in genres))[:3] if fiables else [],
            "ambiances": mots_ambiances,
            "instruments": _mots([i["etiquette"] for i in instruments], INSTRUMENTS_SUNO, 4),
        },
    }


def instruments_section(etiquettes: dict[str, Any] | None, indice: int) -> list[dict[str, Any]]:
    """Trois instruments les plus probables d'une section (indice dans les sections d'All-In-One), voix exclue."""
    bloc = (etiquettes or {}).get("instrument") or {}
    sections = bloc.get("sections") or []
    if indice >= len(sections) or sections[indice] is None:
        return []
    paires = _classement(bloc["classes"], sections[indice], seuil=SEUIL_INSTRUMENT, nombre=6)
    return [{"etiquette": c, "probabilite": p} for c, p in paires if INSTRUMENTS_SUNO.get(c)][:3]


# Timbres rétro, électro et rock en termes Suno, soumis à CLAP sur le mélange, sur chaque section et sur chaque piste
# séparée : terme → famille. Les familles portent les noms de celles d'`INSTRUMENTS_CAPTIONER` (batterie, basse,
# synthe, guitare, claviers, vents) ; « texture » regroupe les traitements et les échantillons de voix.
FAMILLES_TIMBRES: dict[str, str] = {
    **dict.fromkeys(
        (
            "gated reverb snare",
            "80s drum machine",
            "808 drums",
            "live drum kit",
            "four-on-the-floor kick",
            "double kick drums",
            "breakbeat drums",
            "electronic drum kit",
        ),
        "batterie",
    ),
    **dict.fromkeys(
        (
            "sawtooth synth bass",
            "side-chained synth bass",
            "sub bass",
            "808 bass",
            "slap bass",
            "fretless bass",
            "picked electric bass",
        ),
        "basse",
    ),
    **dict.fromkeys(
        (
            "sawtooth lead",
            "square-wave lead",
            "arpeggiated synth",
            "analog synth pads",
            "FM bell synth",
            "supersaw",
            "pluck synth",
        ),
        "synthe",
    ),
    **dict.fromkeys(
        (
            "clean electric guitar",
            "distorted electric guitar",
            "palm-muted guitar riff",
            "acoustic guitar",
            "chorused clean guitar",
            "lead guitar solo",
        ),
        "guitare",
    ),
    **dict.fromkeys(("electric piano", "grand piano", "organ", "clavinet"), "claviers"),
    **dict.fromkeys(("saxophone", "brass section", "synth brass", "trumpet"), "vents"),
    **dict.fromkeys(
        ("tape saturation", "vinyl crackle", "vocal chops", "white noise riser", "vocoder vocals"), "texture"
    ),
}
# Familles de timbres qui correspondent à chaque piste séparée : CLAP compare une piste à tout le vocabulaire, mais une
# basse n'a que faire d'un « gated reverb snare » (fuites entre pistes). `autres` garde ce qui n'est ni batterie, ni
# basse, ni guitare, ni piano ; le piano séparé garde les claviers.
FAMILLES_PISTES: dict[str, tuple[str, ...]] = {
    "batterie": ("batterie",),
    "basse": ("basse",),
    "guitare": ("guitare",),
    "piano": ("claviers",),
    "autres": ("synthe", "claviers", "vents", "texture"),
}
# Vocabulaire Suno soumis à CLAP en zéro-shot : une phrase par terme, comparée au plongement moyen du morceau.
VOCABULAIRE_CLAP: dict[str, dict[str, Any]] = {
    "genres": {
        "gabarit": "This is a {} song.",
        "termes": (
            "pop, indie pop, synth-pop, dance pop, electropop, dream pop, rock, indie rock, alternative rock, "
            "pop rock, folk rock, acoustic rock, hard rock, punk rock, pop punk, emo, grunge, post-rock, metal, folk, "
            "indie folk, country, americana, singer-songwriter, blues, soul, r&b, funk, disco, gospel, jazz, "
            "lo-fi hip hop, hip hop, trap, cloud rap, reggae, reggaeton, latin pop, afrobeats, electronic, house, "
            "techno, trance, drum and bass, dubstep, edm, synthwave, chillwave, ambient, downtempo, trip hop, "
            "cinematic, orchestral, classical, piano ballad, power ballad, chanson, city pop"
        ).split(", "),
    },
    "ambiances": {
        "gabarit": "This is a {} song.",
        "termes": (
            "happy, uplifting, euphoric, energetic, upbeat, playful, romantic, tender, nostalgic, melancholic, sad, "
            "bittersweet, dreamy, calm, relaxed, peaceful, dark, brooding, angry, aggressive, tense, epic, triumphant, "
            "hopeful, mysterious, sensual, groovy, laid-back, intimate, anthemic"
        ).split(", "),
    },
    "voix": {
        "gabarit": "This is a song with {}.",
        "termes": ["male vocals", "female vocals", "instrumental music without vocals"],
    },
    # Marques lues par le pilote : `par_section` (similarité calculée pour chaque section) et `par_piste` (pour chaque
    # piste séparée qui joue).
    "timbres": {
        "gabarit": "This is the sound of {}.",
        "termes": list(FAMILLES_TIMBRES),
        "par_section": True,
        "par_piste": True,
    },
}
# Un terme compte s'il est à moins de 0,04 (genres) ou 0,05 (ambiances) du premier, avec une similarité d'au moins
# 0,30 et 0,25 (essais du 23 octobre 2026 : « indie pop, indie rock » à 0,44 et 0,41 pour un rock indé acoustique).
CLAP_ECART = {"genres": 0.04, "ambiances": 0.05, "timbres": 0.04}
CLAP_SEUIL = {"genres": 0.30, "ambiances": 0.25, "timbres": 0.25}
# Timbres : mêmes règles, sur les termes de la famille de la piste (ou de tout le vocabulaire pour le mélange et pour
# une section), trois au plus. Valeurs prudentes posées avant tout essai réel (les phrases « This is the sound of … »
# n'ont pas été mesurées sur des pistes séparées) : seuil 0,25 et écart 0,04, À RECALER sur de vraies fiches.
TIMBRES_RETENUS = 3
# Voix selon CLAP, en dernier recours : « male vocals » et « female vocals » écartés d'au moins 0,05 (mêmes essais :
# 0,10 et 0,11 dans le bon sens, là où la tête d'Essentia hésitait à 50/50 et la hauteur restait dans la zone commune).
CLAP_ECART_VOIX = 0.05
# Vocalises sans paroles (« ooh », « ah ») : la détection des plages chantées les manque, la voix séparée restant sous
# le seuil de présence du pilote. Elles comptent quand la voix séparée reste audible (au moins -35 dB sous le mélange)
# et que CLAP entend une voix plutôt qu'un instrumental (écart d'au moins 0,08). Un seul cas réel (VHS DREAMS 88,
# 2 novembre 2026 : -29 dB, écart 0,13) ; deux instrumentaux YuE2 écartés (-53 et -32 dB, écarts négatifs) : seuils à
# recaler. Le pilote (`moteurs.ecoute_etape`) applique les mêmes pour demander la feuille de paroles.
VOCALISES_PISTE_DB = -35.0
VOCALISES_ECART_CLAP = 0.08
# Voix démentie par le mélange : la voix séparée garde parfois un lead de synthé ou une nappe (banc d'écoute du
# 7 novembre 2026 : 5 instrumentaux Slakh sur 8 vus chantés). Essentia (« voice » sous 0,5 ; 0,62 au moins sur 14
# morceaux chantés) et CLAP (instrumental devant la voix ; de -0,22 à +0,07 sur les chantés) l'écartent ensemble, ou
# CLAP seul quand son écart atteint 0,15. Le pilote applique les mêmes dès l'analyse ; la fiche les rejoue pour une
# analyse antérieure.
VOIX_CHANT_MIN = 0.5
VOIX_ECART_INSTRUMENTAL_NET = 0.15


def _timbres_retenus(valeurs: list[float], familles: tuple[str, ...] | None = None) -> list[dict[str, Any]]:
    """Timbres d'une piste, d'une section ou du mélange (`valeurs` : similarités alignées sur les termes de la
    rubrique « timbres ») : `TIMBRES_RETENUS` au plus, au-dessus de `CLAP_SEUIL` et à moins de `CLAP_ECART` du meilleur
    terme de la piste. `familles` restreint aux termes de ces familles (`FAMILLES_PISTES`) ; le meilleur terme est alors
    celui de ces familles."""
    termes = VOCABULAIRE_CLAP["timbres"]["termes"]
    if len(valeurs) != len(termes):
        return []
    paires = sorted(
        ((t, s) for t, s in zip(termes, valeurs, strict=True) if familles is None or FAMILLES_TIMBRES[t] in familles),
        key=lambda paire: -paire[1],
    )
    if not paires:
        return []
    haut = paires[0][1]
    return [
        {"terme": t, "similarite": s}
        for t, s in paires[:TIMBRES_RETENUS]
        if s >= CLAP_SEUIL["timbres"] and s >= haut - CLAP_ECART["timbres"]
    ]


def resumer_clap(clap: dict[str, Any] | None) -> dict[str, Any] | None:
    """Termes de CLAP les plus proches du morceau, par rubrique, et ceux qui passent dans le vocabulaire Suno.

    Les timbres (`par_section`, `par_piste`) se résument aussi par section (`sections` : une entrée par section de la
    structure, dans l'ordre, `{"timbres": [{"terme", "similarite"}]}`) et par piste séparée (`pistes` : seulement les
    pistes qui ont des timbres retenus), en ne gardant pour une piste que ses familles (`FAMILLES_PISTES`). Une fiche
    d'avant ces mesures n'a ni l'une ni l'autre."""
    if not clap:
        return None
    resume: dict[str, Any] = {"plongement": clap.get("plongement"), "suno": {}}
    for nom, rubrique in VOCABULAIRE_CLAP.items():
        valeurs = clap.get(nom)
        if not valeurs or len(valeurs) != len(rubrique["termes"]):
            continue
        paires = sorted(zip(rubrique["termes"], valeurs, strict=True), key=lambda paire: -paire[1])
        resume[nom] = [{"terme": t, "similarite": s} for t, s in paires[:5]]
        if nom == "timbres":
            resume["suno"][nom] = [t["terme"] for t in _timbres_retenus(valeurs)]
        elif nom in CLAP_ECART:
            haut = paires[0][1]
            resume["suno"][nom] = [t for t, s in paires[:3] if s >= CLAP_SEUIL[nom] and s >= haut - CLAP_ECART[nom]]
    pistes = {
        piste: retenus
        for piste, rubriques in (clap.get("pistes") or {}).items()
        if piste in FAMILLES_PISTES
        and (retenus := _timbres_retenus((rubriques or {}).get("timbres") or [], FAMILLES_PISTES[piste]))
    }
    if pistes:
        resume["pistes"] = {piste: {"timbres": retenus} for piste, retenus in pistes.items()}
    if clap.get("sections"):
        resume["sections"] = [
            {"timbres": _timbres_retenus((entree or {}).get("timbres") or [])} for entree in clap["sections"]
        ]
    return resume


def vocabulaire_etiquete(
    etiquettes: dict[str, Any], clap: dict[str, Any] | None, termes: dict[str, list[str]] | None = None
) -> dict[str, list[str]]:
    """Genres et ambiances de CLAP (zéro-shot sur le vocabulaire Suno, plus sûr pour le genre), à défaut ceux
    d'Essentia ; instruments et dansabilité d'Essentia, entraîné pour eux.

    Avec les `termes` d'un captioner qui a écouté le morceau (`termes_captioner`) : genres du style d'Essentia s'il est
    net (`GENRE_NET`), puis du captioner, puis de CLAP, trois au plus ; instruments du captioner, complétés par ceux
    d'Essentia seulement s'il en nomme moins de trois (Essentia prenait la guitare d'une piste synthwave pour un
    piano)."""
    suno = dict(etiquettes["suno"])
    mots_clap = (clap or {}).get("suno") or {}
    if mots_clap.get("genres"):
        suno["genres"] = mots_clap["genres"]
    if mots_clap.get("ambiances"):
        dansant = "danceable" in suno["ambiances"]
        suno["ambiances"] = [*mots_clap["ambiances"], *(["danceable"] if dansant else [])]
    if termes and termes.get("genres"):
        premier = (etiquettes.get("genres") or [None])[0]
        net = [premier["style"].lower()] if premier and premier["probabilite"] >= GENRE_NET else []
        suno["genres"] = sans_doublons([*net, *termes["genres"], *suno["genres"]])[:3]
    if termes and termes.get("instruments"):
        complements = suno["instruments"] if len(termes["instruments"]) < 3 else []
        suno["instruments"] = sans_doublons([*termes["instruments"], *complements])[:4]
    return suno


def sans_doublons(termes: list[str]) -> list[str]:
    """Termes dans l'ordre, sans répétition ni terme contenu dans un terme déjà retenu (« guitar » après « electric
    guitar », « pop » après « synth-pop »)."""
    retenus: list[str] = []
    for terme in termes:
        if not any(re.search(rf"(?<!\w){re.escape(terme)}(?!\w)", r) for r in retenus):
            retenus.append(terme)
    return retenus


# --- Voix et mixage ------------------------------------------------------------------------------------------------


def vocalises(
    piste_voix_db: float | None, clap_voix: dict[str, float] | None, genre_voix: dict[str, Any] | None
) -> dict[str, Any] | None:
    """Vocalises sans paroles d'un morceau sans plages chantées (`VOCALISES_PISTE_DB`, `VOCALISES_ECART_CLAP`), avec
    leur genre probable (tête d'Essentia nette, sinon CLAP) ; None si rien ne l'indique. `clap_voix` : similarité de
    chaque terme de voix de CLAP."""
    if piste_voix_db is None or piste_voix_db < VOCALISES_PISTE_DB or not clap_voix:
        return None
    feminine, masculine = clap_voix.get("female vocals", 0.0), clap_voix.get("male vocals", 0.0)
    ecart = max(feminine, masculine) - clap_voix.get("instrumental music without vocals", 0.0)
    if ecart < VOCALISES_ECART_CLAP:
        return None
    genre = next((g for g in ("masculine", "feminine") if ((genre_voix or {}).get(g) or 0) >= SEUIL_VOIX), None)
    if genre is None and abs(masculine - feminine) >= CLAP_ECART_VOIX:
        genre = "masculine" if masculine > feminine else "feminine"
    return {"genre": genre, "piste_voix_db": round(piste_voix_db, 2), "ecart_clap": round(ecart, 4)}


def vocalises_fiche(fiche: dict[str, Any]) -> dict[str, Any] | None:
    """Vocalises d'une fiche : celles qu'elle a retenues, ou, pour une fiche antérieure, celles que disent sa piste
    voix, CLAP et Essentia. None pour un morceau chanté."""
    voix = fiche["voix"]
    if voix.get("presente"):
        return None
    if "vocalises" in voix:
        return voix["vocalises"]
    clap = {v["terme"]: v["similarite"] for v in (fiche.get("clap") or {}).get("voix") or []}
    return vocalises((fiche.get("pistes") or {}).get("voix"), clap, (fiche.get("etiquettes") or {}).get("voix"))


def activite_confirmee(
    activite: dict[str, Any], etiquettes_voix: dict[str, Any] | None, clap_voix: list[dict[str, Any]] | None
) -> dict[str, Any]:
    """Activité vocale du pilote, sans voix quand le mélange la dément (`VOIX_CHANT_MIN`,
    `VOIX_ECART_INSTRUMENTAL_NET`) : plages vidées, raison dans `dementie`. Une activité déjà démentie ou sans voix
    reste telle quelle."""
    clap = {v["terme"]: v["similarite"] for v in clap_voix or []}
    instrumental = clap.get("instrumental music without vocals")
    if not activite.get("presente") or instrumental is None:
        return activite
    ecart = instrumental - max(clap.get("female vocals", 0.0), clap.get("male vocals", 0.0))
    chant = (etiquettes_voix or {}).get("chant")
    if ecart >= VOIX_ECART_INSTRUMENTAL_NET:
        raison = "clap"
    elif chant is not None and chant < VOIX_CHANT_MIN and ecart > 0:
        raison = "essentia_clap"
    else:
        return activite
    return {**activite, "presente": False, "plages": [], "duree_chantee_s": 0.0, "dementie": raison}


def resumer_voix(
    voix: dict[str, Any],
    activite: dict[str, Any],
    duree_s: float,
    genre_voix: dict[str, Any] | None = None,
    clap_voix: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Tessiture, genre probable et vibrato, avec leurs mots Suno. Le genre vient de la tête d'Essentia quand elle est
    nette (`SEUIL_VOIX`) ; sinon de la hauteur, seulement hors de la zone commune (médiane sous 165 Hz ou au-dessus de
    250) ; à défaut, de CLAP quand ses deux voix s'écartent assez (`CLAP_ECART_VOIX`)."""
    resume: dict[str, Any] = {
        "presente": bool(activite.get("presente")),
        "part_chantee": round(activite.get("duree_chantee_s", 0.0) / duree_s, 3) if duree_s else 0.0,
        "suno": [],
    }
    if activite.get("dementie"):
        resume["dementie"] = activite["dementie"]
    centiles = voix.get("notes_centiles")
    if not resume["presente"]:
        clap = {v["terme"]: v["similarite"] for v in clap_voix or []}
        trouvees = vocalises(activite.get("rapport_voix_melange_db"), clap, genre_voix)
        resume["vocalises"] = trouvees
        if trouvees:
            resume["voix_probable"] = trouvees["genre"]
            genre = {"masculine": "male ", "feminine": "female "}.get(trouvees["genre"], "")
            resume["suno"] = [f"wordless {genre}vocals"]
        else:
            resume["suno"] = ["instrumental"]
        return resume
    if not centiles:
        return resume
    mediane = voix["f0_mediane_hz"]
    probable = "masculine" if mediane < 165 else "feminine" if mediane > 250 else None
    source = "hauteur" if probable else None
    for genre in ("masculine", "feminine"):
        if ((genre_voix or {}).get(genre) or 0) >= SEUIL_VOIX:
            probable, source = genre, "essentia"
    if probable is None and clap_voix:
        similarites = {v["terme"]: v["similarite"] for v in clap_voix}
        ecart = similarites.get("male vocals", 0.0) - similarites.get("female vocals", 0.0)
        if abs(ecart) >= CLAP_ECART_VOIX:
            probable, source = ("masculine" if ecart > 0 else "feminine"), "clap"
    resume.update(
        f0_mediane_hz=mediane,
        tessiture={
            "basse": nom_note(centiles["5"]),
            "haute": nom_note(centiles["95"]),
            "mediane": nom_note(centiles["50"]),
            "etendue_demi_tons": round(centiles["95"] - centiles["5"]),
        },
        voix_probable=probable,
        source_genre=source,
    )
    vibrato = voix.get("vibrato") or {}
    tenues = voix.get("notes_tenues") or 0
    part = (vibrato.get("notes") or 0) / tenues if tenues else 0.0
    resume["vibrato"] = {**vibrato, "part_des_notes_tenues": round(part, 3)}
    mots: list[str] = []
    if probable == "masculine":
        mots.append("male vocals")
    elif probable == "feminine":
        mots.append("female vocals")
    if part >= 0.3 and (vibrato.get("etendue_cents") or 0) >= 50:
        mots.append("strong vibrato")
    elif part >= 0.15:
        mots.append("light vibrato")
    resume["suno"] = mots
    return resume


def resumer_mixage(mixage: dict[str, Any]) -> dict[str, Any]:
    """Mesures du mixage et leurs mots de production (dynamique, largeur, graves, brillance)."""
    mots: list[str] = []
    plr = mixage.get("plr_db")
    if plr is not None:
        if plr < 8:
            mots.append("loud, heavily compressed master")
        elif plr < 11:
            mots.append("punchy, compressed master")
        elif plr > 16:
            mots.append("dynamic, natural-sounding production")
    correlation, cote = mixage.get("correlation_stereo", 1.0), mixage.get("cote_milieu_db", -99.0)
    if correlation < 0.5 or cote > -6:
        mots.append("wide stereo image")
    elif correlation > 0.95 and cote < -18:
        mots.append("narrow, near-mono mix")
    bandes = mixage.get("bandes") or {}
    graves = bandes.get("sub", 0) + bandes.get("basses", 0)
    if graves > 0.65:
        mots.append("heavy low end")
    elif bandes and graves < 0.3:
        mots.append("light low end")
    medium = bandes.get("bas_medium", 0) + bandes.get("basses", 0)
    aigus = bandes.get("haut_medium", 0) + bandes.get("aigus", 0)
    brillance = round(10 * math.log10(aigus / medium), 1) if aigus > 0 and medium > 0 else None
    if brillance is not None:
        if brillance > -11:
            mots.append("bright, crisp mix")
        elif brillance < -21:
            mots.append("dark, warm mix")
    return {**mixage, "brillance_db": brillance, "suno": mots}


# Octave du tempo : All-In-One trouve parfois la moitié ou le double du tempo (174 → 87 en drum and bass). Les temps de
# madmom tranchent : quand ils donnent le double ou la moitié du tempo d'All-In-One, à 4 % près, leur tempo l'emporte ;
# sinon All-In-One reste. Mesuré le 8 novembre 2026 sur 102 morceaux annotés (GiantSteps Tempo, Slakh) : Acc1 de 76,5 %
# à 87,3 % (13 corrigés, 2 cassés, des cas ambigus 87/174 et 90/180). Les règles par plage ou par préférence autour de
# 120 BPM cassaient autant qu'elles corrigeaient.
TOLERANCE_OCTAVE = 0.04


def arbitrer_octave(bpm: float | None, bpm_madmom: float | None) -> tuple[float | None, dict[str, Any]]:
    """Tempo retenu entre All-In-One (`bpm`) et madmom, et la trace de la décision : `accord`, `octave_madmom` (madmom
    donne le double ou la moitié : son tempo l'emporte), `allin1` (désaccord d'un autre ordre : All-In-One reste) ou
    `sans_second_avis` (analyse antérieure, ou tempo manquant)."""

    def proche(a: float, b: float) -> bool:
        return abs(a - b) / b <= TOLERANCE_OCTAVE

    trace: dict[str, Any] = {"bpm_madmom": bpm_madmom, "decision": "allin1", "facteur": 1.0}
    if not bpm or not bpm_madmom:
        return bpm, {**trace, "decision": "sans_second_avis"}
    if proche(bpm_madmom, bpm):
        return bpm, {**trace, "decision": "accord"}
    for facteur in (2.0, 0.5):
        if proche(bpm_madmom, bpm * facteur):
            return bpm_madmom, {**trace, "decision": "octave_madmom", "facteur": facteur, "bpm_allin1": bpm}
    return bpm, trace


def mots_tempo(bpm: float | None, mesure: str | None) -> str | None:
    if not bpm:
        return None
    allure = (
        "slow"
        if bpm < 70
        else "mid-tempo"
        if bpm < 100
        else "upbeat"
        if bpm < 125
        else "fast"
        if bpm < 150
        else "very fast"
    )
    texte = f"{round(bpm)} BPM, {allure}"
    return f"{texte}, {mesure} time" if mesure and mesure != "4/4" else texte


def soliste_mesure(niveaux: dict[str, Any]) -> str | None:
    """Soliste d'une section « solo » d'après les niveaux de ses pistes (`energies.sections`, dB par rapport au
    mélange) : celui de la piste la plus forte parmi guitare, piano et autres, si elle joue (`SEUIL_PISTE_DB`).
    None sans mesure de guitare ni de piano (fiche ancienne), si aucune ne joue, ou si « autres » domine : le captioner
    et Essentia tranchent alors (`SOLISTES_PISTES`)."""
    if niveaux.get("guitare") is None and niveaux.get("piano") is None:
        return None
    actives = {
        piste: niveaux[piste]
        for piste in ("guitare", "piano", "autres")
        if niveaux.get(piste) is not None and niveaux[piste] > SEUIL_PISTE_DB
    }
    if not actives:
        return None
    return SOLISTES_PISTES.get(max(actives, key=lambda piste: actives[piste]))


# --- Fiche ---------------------------------------------------------------------------------------------------------


def construire_fiche(
    *,
    source: dict[str, Any],
    separation: dict[str, Any],
    analyse: dict[str, Any],
    paroles: dict[str, Any] | None = None,
    paroles_attendues: bool = False,
    mesures: dict[str, Any] | None = None,
    description: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fiche complète d'un morceau à partir des sorties du pilote (separation.json, analyse.json et, si demandée,
    description.json) ; les paroles (`paroles`, au format d'`ajouter_paroles`) peuvent venir ensuite.
    `paroles_attendues` : une transcription doit suivre (la gestion la demande à Parakeet après l'analyse)."""
    duree = float(separation["duree_s"])
    structure = analyse["structure"]
    positions = structure.get("positions") or []
    mesure = f"{max(positions)}/4" if positions else None
    tonalite = choisir_tonalite(analyse["tonalite"]["profils"], analyse["accords"])
    tonique, mode = classe(tonalite["tonique"]), tonalite["mode"]
    energies = (analyse.get("energies") or {}).get("sections", [])
    etiquettes = resumer_etiquettes(analyse.get("etiquettes"))
    clap = resumer_clap(analyse.get("clap"))
    activite = activite_confirmee(analyse["activite_vocale"], etiquettes["voix"], (clap or {}).get("voix"))
    plages = activite.get("plages", [])
    temps_mesure = structure.get("premiers_temps_mesure", [])
    # Timbres de CLAP par section de la structure (même ordre) ; vide pour une analyse d'avant ces mesures.
    timbres_sections = (clap or {}).get("sections") or []

    sections = []
    for indice, brute in enumerate(structure["sections"]):
        etiquette = brute["etiquette"]
        if etiquette in BORDS and (indice == 0 or indice == len(structure["sections"]) - 1):
            continue
        debut, fin = brute["debut"], brute["fin"]
        nom, balise = SECTIONS.get(etiquette, (etiquette, f"[{etiquette.title()}]"))
        chante = sum(max(0.0, min(fin, b) - max(debut, a)) for a, b in plages)
        niveaux = energies[indice] if indice < len(energies) else {}
        suite = suite_accords(analyse["accords"], debut, fin)
        section = {
            "debut": debut,
            "fin": fin,
            "duree_s": round(fin - debut, 2),
            "etiquette": etiquette,
            "nom": nom,
            "balise_suno": balise,
            "mesures": sum(1 for t in temps_mesure if debut <= t < fin),
            "chantee": (chante / (fin - debut) if fin > debut else 0) >= SEUIL_SECTION_CHANTEE,
            "niveau_db": niveaux.get("melange"),
            "pistes": sorted(
                nom_piste
                for nom_piste in PISTES_MESUREES
                if niveaux.get(nom_piste) is not None and niveaux[nom_piste] > SEUIL_PISTE_DB
            ),
            "accords": suite,
            "degres": [degre(a, tonique, mode) for a in suite],
            "instruments": instruments_section(analyse.get("etiquettes"), indice),
            "paroles": [],
        }
        if indice < len(timbres_sections):
            section["timbres"] = timbres_sections[indice]["timbres"]
        if etiquette == "solo" and (mesure_solo := soliste_mesure(niveaux)):
            section["soliste"] = mesure_solo
        sections.append(section)
    for section in sections:
        identiques = [s for s in sections if s["etiquette"] == section["etiquette"]]
        section["numero"] = identiques.index(section) + 1 if len(identiques) > 1 else None

    suite_globale = suite_accords(analyse["accords"])
    boucle = boucle_dominante(suite_globale)
    voix = resumer_voix(analyse.get("voix") or {}, activite, duree, etiquettes["voix"], (clap or {}).get("voix"))
    mixage = resumer_mixage(analyse["mixage"])
    resume_description = resumer_description(description)
    for section in sections:
        # Le soliste mesuré (piste la plus forte) passe devant celui que nomme le captioner.
        if section["etiquette"] == "solo" and resume_description and not section.get("soliste"):
            section["soliste"] = soliste_captioner(resume_description, section["debut"], section["fin"])
    bpm, arbitrage = arbitrer_octave(
        structure.get("bpm_moyen") or structure.get("bpm"), (structure.get("tempo_madmom") or {}).get("bpm")
    )
    fiche = {
        "version": VERSION_FICHE,
        "source": {**source, "duree_s": duree},
        "tempo": {
            "bpm": round(bpm, 1) if bpm else None,
            "bpm_allin1": structure.get("bpm"),
            "arbitrage": arbitrage,
            "regularite": structure.get("regularite"),
            "mesure": mesure,
            "temps": structure.get("temps", []),
            "premiers_temps_mesure": temps_mesure,
            "suno": mots_tempo(bpm, mesure),
        },
        "tonalite": {**tonalite, "profils": analyse["tonalite"]["profils"]},
        "accords": {
            "segments": analyse["accords"],
            "boucle": boucle,
            "boucle_degres": [degre(a, tonique, mode) for a in boucle],
        },
        "sections": sections,
        "structure_suno": [s["balise_suno"] for s in sections],
        "voix": {**voix, "plages": plages, "mesures": analyse.get("voix")},
        "paroles": None,
        "paroles_attendues": bool(paroles_attendues and plages),
        "mixage": mixage,
        "pistes": (analyse.get("energies") or {}).get("pistes_db"),
        "etiquettes": {cle: valeur for cle, valeur in etiquettes.items() if cle != "suno"},
        "clap": {cle: valeur for cle, valeur in clap.items() if cle != "suno"} if clap else None,
        "vocabulaire_suno": {
            "tempo": mots_tempo(bpm, mesure),
            "tonalite": tonalite["suno"],
            "voix": voix["suno"],
            "production": mixage["suno"],
            **vocabulaire_etiquete(etiquettes, clap, (resume_description or {}).get("termes")),
        },
        "description": resume_description,
        "mesures": mesures or {},
    }
    return ajouter_paroles(fiche, paroles) if paroles is not None else fiche


def valider_paroles(
    segments: list[dict[str, Any]], *, langue: str | None, modele: str, duree_s: float
) -> dict[str, Any]:
    """Transcription importée, contrôlée : temps finis, dans le morceau (une seconde de marge), début avant fin, mots
    non vides. Rend le format d'`ajouter_paroles`."""

    def refuser(message: str, **details: Any) -> None:
        raise ErreurMetier("paroles_invalides", message, details=details, action="corriger_la_transcription")

    def instants(element: dict[str, Any], ou: str) -> tuple[float, float]:
        try:
            debut, fin = float(element["debut"]), float(element["fin"])
        except (KeyError, TypeError, ValueError):
            refuser("Chaque segment et chaque mot donnent `debut` et `fin` en secondes.", element=ou)
        if not (math.isfinite(debut) and math.isfinite(fin)) or not 0 <= debut <= fin <= duree_s + 1:
            refuser("Temps hors du morceau ou fin avant début.", element=ou, debut=debut, fin=fin, duree_s=duree_s)
        return round(debut, 3), round(fin, 3)

    if langue is not None and not re.fullmatch(r"[a-z]{2,3}", langue):
        refuser("Code de langue attendu (en, fr…).", langue=langue)
    propres = []
    for i, segment in enumerate(segments):
        debut, fin = instants(segment, f"segment {i}")
        mots = []
        for j, mot in enumerate(segment.get("mots") or []):
            texte = str(mot.get("mot", "")).strip()
            if texte:
                a, b = instants(mot, f"segment {i}, mot {j}")
                mots.append({"mot": texte, "debut": a, "fin": b})
        propres.append({"debut": debut, "fin": fin, "texte": str(segment.get("texte") or "").strip(), "mots": mots})
    return {"langue": langue, "modele": modele[:80], "segments": propres}


def ajouter_paroles(fiche: dict[str, Any], paroles: dict[str, Any]) -> dict[str, Any]:
    """Nouvelle fiche avec une transcription : `{"langue", "modele", "segments": [{"debut", "fin", "texte", "mots":
    [{"mot", "debut", "fin"}]}]}`, temps en secondes depuis le début du morceau. Les mots hors des plages chantées
    (élargies de `MARGE_PLAGE_S`) sont écartés : sur la voix séparée, ce sont des restes d'instruments ou des
    inventions du modèle. Les lignes sont découpées sur les silences et calées sur les sections."""
    plages = [(a - MARGE_PLAGE_S, b + MARGE_PLAGE_S) for a, b in fiche["voix"].get("plages", [])]

    def chante(debut: float, fin: float) -> bool:
        milieu = (debut + fin) / 2
        return any(a <= milieu <= b for a, b in plages)

    segments, ecartes = [], 0
    for segment in paroles.get("segments", []):
        mots = segment.get("mots") or []
        gardes = [mot for mot in mots if chante(mot["debut"], mot["fin"])]
        ecartes += len(mots) - len(gardes)
        if gardes:
            texte = segment.get("texte") if len(gardes) == len(mots) else " ".join(m["mot"] for m in gardes)
            segments.append({**segment, "texte": texte, "mots": gardes})
        elif not mots and segment.get("texte") and chante(segment["debut"], segment["fin"]):
            segments.append(segment)
    lignes = lignes_paroles(segments, paroles.get("langue"))
    transcrites = "\n".join(ligne["texte"] for ligne in lignes)
    recalage = None
    feuille = (fiche.get("description") or {}).get("paroles")
    if feuille and not feuille["instrumental"]:
        mots = [mot for segment in segments for mot in segment.get("mots") or []]
        recalees = recaler_paroles(mots, feuille, fiche["voix"].get("plages", []), paroles.get("langue"))
        if recalees:
            lignes, recalage = recalees[0], {"modele": fiche["description"]["modele"], **recalees[1]}
    nouvelle = {**fiche, "paroles_attendues": False}
    nouvelle["sections"] = [
        {
            **section,
            "paroles": [
                ligne for ligne in lignes if section["debut"] <= (ligne["debut"] + ligne["fin"]) / 2 < section["fin"]
            ],
        }
        for section in fiche["sections"]
    ]
    nouvelle["paroles"] = {
        "langue": paroles.get("langue"),
        "modele": paroles.get("modele"),
        "lignes": lignes,
        "texte": "\n".join(ligne["texte"] for ligne in lignes),
        "mots": sum(len(segment.get("mots") or []) for segment in segments),
        "mots_ecartes": ecartes,
        # Avec une feuille de captioner : les lignes en viennent, le texte brut de la transcription reste à côté.
        "recalage": recalage,
        "transcription": transcrites if recalage else None,
    }
    return nouvelle


def textes_paroles(fiche: dict[str, Any]) -> str:
    """Tout ce que la référence chante, pour refuser des paroles recopiées : lignes de la fiche, transcription brute
    et feuille du captioner (l'une peut avoir entendu ce que l'autre a manqué)."""
    paroles = fiche.get("paroles") or {}
    feuille = (fiche.get("description") or {}).get("paroles") or {}
    return "\n".join(t for t in (paroles.get("texte"), paroles.get("transcription"), feuille.get("texte")) if t)


def _textes_passages(passages: list[dict[str, Any]]) -> str:
    return "\n\n".join(
        f"[{p.get('etiquette') or 'passage'} {p['debut']:.0f}-{p['fin']:.0f} s] {p['texte']}" for p in passages
    )


def essais_description(description: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Passages de vote de Music Flamingo (`description["essais"]`), ceux qui décrivent quelque chose : `{"passages",
    "sections", "son"}`, textes vides écartés. Vide s'il y en a moins de `VOTES_MIN` (fiche antérieure, ou essais qui
    ont échoué) : le vote est alors impossible et la lecture retombe sur le premier passage seul."""
    essais = []
    for essai in (description or {}).get("essais") or []:
        passages = [p for p in essai.get("passages") or [] if p.get("texte")]
        if passages:
            sections = [s for s in essai.get("sections") or [] if s.get("texte")]
            essais.append({"passages": passages, "sections": sections, "son": essai.get("son") or ""})
    return essais if len(essais) >= VOTES_MIN else []


def resumer_description(description: dict[str, Any] | None) -> dict[str, Any] | None:
    """Description du captioner : un passage (morceau entier) donne un texte ; plusieurs (sections), un texte par
    section, préfixé de sa section et de ses bornes. Music Flamingo ajoute la description de chaque section, à la
    suite de celle du morceau, et une feuille de paroles (`lire_feuille_paroles`). Avec ses trois essais
    (`essais_description`), les termes et la fiche de son sont ceux que `VOTES_MIN` essais au moins citent ; le texte,
    les passages et les paroles restent ceux du premier."""
    passages = [p for p in (description or {}).get("passages") or [] if p.get("texte")]
    if not passages:
        return None
    texte = passages[0]["texte"] if len(passages) == 1 else _textes_passages(passages)
    resume = {"modele": description["modele"], "texte": texte, "passages": passages}
    sections = [s for s in description.get("sections") or [] if s.get("texte")]
    if sections:
        resume["sections"] = sections
        resume["texte"] = f"{texte}\n\n{_textes_passages(sections)}"
    if description.get("paroles") is not None:
        resume["paroles"] = lire_feuille_paroles(description["paroles"])
    essais = essais_description(description)
    if essais:
        resume["essais"] = essais
    if description["modele"] == "music_flamingo":
        resume["termes"] = termes_captioner_votes(essais) if essais else termes_captioner(passages, sections)
    if essais and any(e["son"] for e in essais):
        resume["son"] = lire_fiches_son([e["son"] for e in essais])
    elif description.get("son"):
        resume["son"] = lire_fiche_son(description["son"])
    return resume


def termes_description(description: dict[str, Any]) -> dict[str, list[str]]:
    """Genres et instruments d'une description résumée (`resumer_description`), relus dans ses textes : votés si elle
    a ses essais, sinon ceux du morceau entier et des sections (`termes_captioner`)."""
    essais = essais_description(description)
    if essais:
        return termes_captioner_votes(essais)
    return termes_captioner(description.get("passages") or [], description.get("sections") or [])


# Lignes de la fiche de son de Music Flamingo (« Label: tag, tag ») et leur rubrique.
RUBRIQUES_SON = {
    "era": "epoque",
    "genre": "genres",
    "mood": "ambiances",
    "drums": "batterie",
    "bass": "basse",
    "lead synth": "lead",
    "pads and keys": "nappes",
    "guitar": "guitare",
    "vocals": "voix",
    "effects and mix": "effets",
    "main hook": "accroche",
}
SON_TAGS = 3
SON_TAG_MAX = 40
_ABSENT = re.compile(r"^(?:none|n/?a|not applicable|nothing|no|absent|-+)$|^(?:no|none|without) ")


def lire_fiche_son(texte: str, *, tags_max: int | None = SON_TAGS) -> dict[str, list[str]]:
    """Fiche de son du captioner, rubrique par rubrique (`RUBRIQUES_SON`) : trois tags au plus (`tags_max`), courts, en
    minuscules, sans les « none » ni les négations (« no vocals ») qui iraient à l'encontre du Style. Une ligne
    inconnue ou mal formée est ignorée ; une rubrique répétée garde sa première occurrence."""
    fiche: dict[str, list[str]] = {}
    for ligne in texte.splitlines():
        if ":" not in ligne:
            continue
        label, valeur = ligne.split(":", 1)
        rubrique = RUBRIQUES_SON.get(re.sub(r"[^a-z ]", "", label.lower()).strip())
        if rubrique is None or rubrique in fiche:
            continue
        tags = []
        for tag in re.split(r"[,;/]", _TIRETS.sub("-", valeur)):
            tag = tag.strip(" .*'\"").lower()
            if tag and len(tag) <= SON_TAG_MAX and not _ABSENT.search(tag) and tag not in tags:
                tags.append(tag)
        fiche[rubrique] = tags[:tags_max]
    return fiche


def _voter(listes: list[list[str]]) -> list[str]:
    """Termes cités par au moins `VOTES_MIN` des listes (une par essai, un terme compte une fois par liste) : les plus
    cités d'abord, puis dans l'ordre du premier essai qui les cite (donc de l'essai 1 d'abord)."""
    votes: Counter[str] = Counter()
    premiers: dict[str, tuple[int, int]] = {}
    for essai, termes in enumerate(listes):
        for rang, terme in enumerate(dict.fromkeys(termes)):
            votes[terme] += 1
            premiers.setdefault(terme, (essai, rang))
    return sorted((t for t in votes if votes[t] >= VOTES_MIN), key=lambda t: (-votes[t], premiers[t]))


def lire_fiches_son(textes: list[str]) -> dict[str, list[str]]:
    """Fiche de son votée des essais de Music Flamingo : par rubrique, les tags que `VOTES_MIN` essais au moins citent
    (trois au plus, les plus cités d'abord). Une rubrique que l'un des essais donne reste présente, vide si aucun tag
    ne passe le vote."""
    lues = [lire_fiche_son(texte, tags_max=None) for texte in textes]
    rubriques = dict.fromkeys(rubrique for lue in lues for rubrique in lue)
    return {rubrique: _voter([lue.get(rubrique, []) for lue in lues])[:SON_TAGS] for rubrique in rubriques}


def _texte_captioner(texte: str) -> str:
    """Texte d'un captioner en minuscules, tirets typographiques (« Synth‑Pop ») ramenés au trait d'union."""
    return _TIRETS.sub("-", texte.lower())


def _trouver(motif: str, texte: str) -> re.Match | None:
    """Motif cherché comme mot entier ; ses espaces (hors classes de caractères) acceptent aussi un trait d'union, que
    Music Flamingo met souvent (« electric‑guitar solo », « hard‑rock/heavy‑metal track »)."""
    souple = re.sub(r" (?![^\[]*\])", "[- ]", motif)
    return re.search(rf"(?<![\w-])(?:{souple})(?![\w-])", texte)


def _citations_instruments(
    passages: list[dict[str, Any]], sections: list[dict[str, Any]]
) -> tuple[Counter[str], dict[str, int]]:
    """Instruments (`INSTRUMENTS_CAPTIONER`) que citent les textes d'un passage de description, morceau entier puis
    sections : nombre de textes qui citent chaque terme, et rang du premier."""
    comptes: Counter[str] = Counter()
    premiers: dict[str, int] = {}
    for rang, texte in enumerate(_texte_captioner(t["texte"]) for t in [*passages, *sections]):
        trouves = [terme for motif, terme, _ in INSTRUMENTS_CAPTIONER if _trouver(motif, texte)]
        # « electric guitar » dans un texte qui dit « distorted electric guitar » ne compte qu'une fois.
        for terme in trouves:
            if not any(terme != autre and terme in autre for autre in trouves):
                comptes[terme] += 1
                premiers.setdefault(terme, rang)
    return comptes, premiers


def _instruments_retenus(comptes: Counter[str], premiers: dict[str, int]) -> list[str]:
    """Quatre familles d'instruments au plus, les plus citées d'abord, chacune sous son terme le plus cité."""
    familles: dict[str, list[str]] = {}
    for _, terme, famille in INSTRUMENTS_CAPTIONER:
        if comptes[terme]:
            familles.setdefault(famille, []).append(terme)
    retenus = sorted(
        (-sum(comptes[t] for t in termes), min(premiers[t] for t in termes), _terme_famille(termes, comptes, premiers))
        for termes in familles.values()
    )
    return [terme for _, _, terme in retenus[:4]]


def termes_captioner(passages: list[dict[str, Any]], sections: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Genres (trois au plus, tirés de la description du morceau entier) et instruments (quatre familles au plus,
    tirés aussi des sections) que nomme un captioner, en vocabulaire Suno (`GENRES_CAPTIONER`,
    `INSTRUMENTS_CAPTIONER`)."""
    genres = genres_cites(" ".join(p["texte"] for p in passages))
    comptes, premiers = _citations_instruments(passages, sections)
    return {"genres": genres[:3], "instruments": _instruments_retenus(comptes, premiers)}


def termes_captioner_votes(essais: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Comme `termes_captioner`, sur les essais de Music Flamingo (`essais_description`) : un genre ou un instrument
    n'est retenu que si `VOTES_MIN` essais au moins le citent. Un genre se vote sous son nom exact (« hard rock » d'un
    essai et « rock » d'un autre ne s'additionnent pas). Les instruments retenus se comptent ensuite sur tous les
    textes des essais, les familles se classent et se nomment comme pour un seul passage ; à égalité, le rang est celui
    du premier essai qui cite le terme."""
    genres = _voter([genres_cites(" ".join(p["texte"] for p in e["passages"])) for e in essais])
    votes: Counter[str] = Counter()
    comptes: Counter[str] = Counter()
    premiers: dict[str, int] = {}
    for essai, e in enumerate(essais):
        cites, rangs = _citations_instruments(e["passages"], e["sections"])
        for terme, nombre in cites.items():
            votes[terme] += 1
            comptes[terme] += nombre
            premiers[terme] = min(premiers.get(terme, 1000 * len(essais)), 1000 * essai + rangs[terme])
    gardes = {terme for terme in votes if votes[terme] >= VOTES_MIN}
    comptes = Counter({terme: nombre for terme, nombre in comptes.items() if terme in gardes})
    return {"genres": genres[:3], "instruments": _instruments_retenus(comptes, premiers)}


def _terme_famille(termes: list[str], comptes: Counter[str], premiers: dict[str, int]) -> str:
    """Terme d'une famille pour le Style : le plus cité ; une guitare tantôt claire, tantôt saturée (VHS DREAMS 88 :
    intro claire, pont et solo saturés) reste « electric guitar »."""
    if len({t for t in termes if t.startswith(("clean ", "distorted "))}) > 1:
        return "electric guitar"
    return max(termes, key=lambda t: (comptes[t], -premiers[t]))


def termes_section(texte: str) -> dict[str, list[str]]:
    """Instruments (un par famille, dans l'ordre où le texte les cite), genres et ambiances qu'un captioner nomme
    dans la description d'une section, en vocabulaire Suno."""
    texte_bas = _texte_captioner(texte)
    instruments: dict[str, tuple[int, str]] = {}
    for motif, terme, famille in INSTRUMENTS_CAPTIONER:
        trouve = _trouver(motif, texte_bas)
        # Le premier motif d'une famille est le plus précis (« distorted electric guitar » avant « electric guitar »).
        if trouve and famille not in instruments:
            instruments[famille] = (trouve.start(), terme)
    ambiances = sorted(
        (trouve.start(), terme) for motif, terme in AMBIANCES_CAPTIONER if (trouve := _trouver(motif, texte_bas))
    )
    return {
        "instruments": [terme for _, terme in sorted(instruments.values())],
        "genres": genres_cites(texte),
        "ambiances": list(dict.fromkeys(terme for _, terme in ambiances)),
    }


def genres_cites(texte: str) -> list[str]:
    """Genres d'un texte de captioner (`GENRES_CAPTIONER`) dans l'ordre où il les cite, un terme contenu dans un terme
    déjà retenu écarté."""
    texte = _texte_captioner(texte)
    positions = sorted(
        (trouve.start(), terme) for motif, terme in GENRES_CAPTIONER if (trouve := _trouver(motif, texte))
    )
    genres: list[str] = []
    for _, terme in positions:
        if not any(re.search(rf"(?<!\w){re.escape(terme)}(?!\w)", retenu) for retenu in genres):
            genres.append(terme)
    return genres


def familles_captioner(description: dict[str, Any] | None) -> dict[str, int]:
    """Familles de genres (`FAMILLES_GENRES`) que nomme un captioner, avec le nombre de ses textes (morceau entier et
    sections) qui en citent une : deux familles citées chacune plusieurs fois font un morceau hybride. Ne lit que le
    morceau et les sections de la description : pour les essais, voir `familles_par_essai`."""
    textes = [*((description or {}).get("passages") or []), *((description or {}).get("sections") or [])]
    comptes: Counter[str] = Counter()
    for texte in textes:
        comptes.update({FAMILLES_GENRES[g] for g in genres_cites(texte["texte"]) if g in FAMILLES_GENRES})
    return dict(comptes.most_common())


def familles_par_essai(description: dict[str, Any] | None) -> list[dict[str, int]]:
    """`familles_captioner` de chaque essai de Music Flamingo (`essais_description`) ; celle de la description seule
    (une liste d'un élément) sans essais, ce qui laisse la détection d'hybride comme avant."""
    essais = essais_description(description)
    return [familles_captioner(essai) for essai in essais] if essais else [familles_captioner(description)]


def _soliste_section(sections: list[dict[str, Any]], debut: float, fin: float) -> str | None:
    recouvrement = [(min(fin, s["fin"]) - max(debut, s["debut"]), s) for s in sections]
    recouvrement = [(duree, s) for duree, s in recouvrement if duree > 0]
    if not recouvrement:
        return None
    texte = _texte_captioner(max(recouvrement, key=lambda paire: paire[0])[1]["texte"])
    cites = [(trouve.start(), nom) for motif, nom in SOLISTES_CAPTIONER if (trouve := _trouver(motif, texte))]
    return min(cites)[1] if cites else None


def soliste_captioner(description: dict[str, Any] | None, debut: float, fin: float) -> str | None:
    """Instrument soliste qu'un captioner nomme dans la description de la section [debut, fin] (celle qui la
    recouvre le plus), le premier cité, en balise Suno (« Guitar »). Avec les essais de Music Flamingo
    (`essais_description`), chaque essai nomme le sien et il faut que `VOTES_MIN` essais s'accordent, sinon None."""
    essais = essais_description(description)
    if essais:
        nommes = [_soliste_section(e["sections"], debut, fin) for e in essais]
        votes = _voter([[nom] if nom else [] for nom in nommes])
        return votes[0] if votes else None
    return _soliste_section((description or {}).get("sections") or [], debut, fin)


def lire_feuille_paroles(feuille: str) -> dict[str, Any]:
    """Feuille de paroles d'un captioner (`**Verse 1**`, `[Chorus]` ou `# Bridge`, puis les paroles) : sections dans
    l'ordre, phrases (coupées aux retours à la ligne et à la ponctuation, que le modèle met souvent à la place des
    fins de ligne) et texte chanté. Sans paroles, ou « Instrumental » seul, le morceau est dit instrumental."""
    sections: list[dict[str, Any]] = []
    for ligne in feuille.splitlines():
        entete = _ENTETE_FEUILLE.match(ligne)
        if entete:
            sections.append({"balise": next(v for v in entete.groupdict().values() if v).strip(), "phrases": []})
        elif ligne.strip():
            if not sections:
                sections.append({"balise": None, "phrases": []})
            phrases = sections[-1]["phrases"]
            for phrase in (_sans_boucle(p.strip()) for p in _FIN_PHRASE.split(ligne.strip()) if p.strip()):
                cle = _normaliser(phrase)
                if [_normaliser(p) for p in phrases[-BOUCLE_MAX:]] != [cle] * BOUCLE_MAX:
                    phrases.append(phrase)
    sections = [s for s in sections if s["phrases"]]
    texte = "\n".join(phrase for s in sections for phrase in s["phrases"])
    # Les bribes d'une lettre (« …ooh, o », coupé par la limite de jetons) ne comptent pas.
    mots = {_normaliser(m) for m in _MOT.findall(texte) if len(m) > 1}
    instrumental = not mots or mots <= ONOMATOPEES
    return {
        "brute": feuille[:FEUILLE_MAX],
        "instrumental": instrumental,
        # Rien que des « ooh » et des « ah » : pas de paroles, mais des vocalises.
        "vocalises": bool(mots - {"instrumental"}) and instrumental,
        "sections": [] if instrumental else sections,
        "texte": "" if instrumental else texte,
    }


def _normaliser(mot: str) -> str:
    return "".join(_MOT.findall(mot.lower().replace("’", "'")))


def _sans_boucle(phrase: str) -> str:
    """Phrase sans le même mot répété plus de `BOUCLE_MAX` fois de suite."""
    mots = phrase.split()
    gardes: list[str] = []
    for mot in mots:
        if len(gardes) < BOUCLE_MAX or {_normaliser(m) for m in gardes[-BOUCLE_MAX:]} != {_normaliser(mot)}:
            gardes.append(mot)
    return " ".join(gardes)


def _repartir(nombre: int, debut: float, fin: float, plages: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """`nombre` mots répartis également sur le temps chanté de [debut, fin] (sur tout l'intervalle s'il n'y en a
    pas) : mots que la transcription a manqués, ou mal entendus, entre deux mots qu'elle a bien placés."""
    morceaux = [(max(a, debut), min(b, fin)) for a, b in plages if min(b, fin) > max(a, debut)] or [(debut, fin)]
    total = sum(b - a for a, b in morceaux)
    if nombre == 0:
        return []
    if total <= 0:
        return [(debut, fin)] * nombre

    def instant(t: float) -> float:
        for a, b in morceaux:
            if t <= b - a:
                return a + t
            t -= b - a
        return morceaux[-1][1]

    pas = total / nombre
    return [(round(instant(i * pas), 3), round(instant((i + 1) * pas), 3)) for i in range(nombre)]


def recaler_paroles(
    mots: list[dict[str, Any]], feuille: dict[str, Any], plages: list[tuple[float, float]], langue: str | None
) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
    """Lignes de la feuille d'un captioner, horodatées par les mots de la transcription (`mots` : `{"mot", "debut",
    "fin"}`, dans l'ordre) : les mots communs gardent leur temps, ceux que la transcription a mal entendus prennent
    l'intervalle des mots qu'ils remplacent, ceux qu'elle a manqués se répartissent sur le temps chanté entre leurs
    voisins ; les mots qu'elle a inventés disparaissent. None si trop peu de mots concordent (`RECALAGE_MIN`)."""
    from difflib import SequenceMatcher

    phrases = [phrase for section in feuille.get("sections") or [] for phrase in section["phrases"]]
    feuille_mots = [(texte, i) for i, phrase in enumerate(phrases) for texte in phrase.split()]
    cles_feuille = [_normaliser(texte) for texte, _ in feuille_mots]
    cles_transcription = [_normaliser(m["mot"]) for m in mots]
    if not mots or not feuille_mots:
        return None
    correspondance = SequenceMatcher(None, cles_transcription, cles_feuille, autojunk=False)
    communs = sum(bloc.size for bloc in correspondance.get_matching_blocks())
    if communs < RECALAGE_MIN * len(mots):
        return None
    debut_chant = plages[0][0] if plages else mots[0]["debut"]
    fin_chant = plages[-1][1] if plages else mots[-1]["fin"]
    instants: list[tuple[float, float]] = [(0.0, 0.0)] * len(feuille_mots)
    for operation, i1, i2, j1, j2 in correspondance.get_opcodes():
        if operation == "equal":
            for k in range(j2 - j1):
                instants[j1 + k] = (mots[i1 + k]["debut"], mots[i1 + k]["fin"])
        elif operation in ("replace", "insert"):
            if operation == "replace":
                debut, fin = mots[i1]["debut"], mots[i2 - 1]["fin"]
            else:
                debut = mots[i1 - 1]["fin"] if i1 > 0 else debut_chant
                fin = mots[i1]["debut"] if i1 < len(mots) else fin_chant
            instants[j1:j2] = _repartir(j2 - j1, debut, max(debut, fin), plages)
    lignes = []
    for i, phrase in enumerate(phrases):
        indices = [k for k, (_, n) in enumerate(feuille_mots) if n == i]
        lignes.append(
            {
                "debut": instants[indices[0]][0],
                "fin": instants[indices[-1]][1],
                "texte": phrase,
                "syllabes": sum(syllabes(feuille_mots[k][0], langue) for k in indices),
            }
        )
    return lignes, {"mots_communs": communs, "taux": round(communs / len(mots), 3)}


def resumer_fiche(fiche: dict[str, Any]) -> dict[str, Any]:
    """Résumé court d'une fiche, pour les listes."""
    paroles = fiche.get("paroles") or {}
    return {
        "duree_s": fiche["source"]["duree_s"],
        "bpm": fiche["tempo"]["bpm"],
        "mesure": fiche["tempo"]["mesure"],
        "tonalite": fiche["tonalite"]["nom"],
        "structure": fiche["structure_suno"],
        "voix": fiche["voix"]["presente"],
        "langue": paroles.get("langue"),
        "paroles_attendues": fiche.get("paroles_attendues", False),
        "vocabulaire_suno": fiche["vocabulaire_suno"],
        "description": (fiche.get("description") or {}).get("modele"),
    }
