"""Prompt Suno tiré d'une fiche d'écoute : rédaction d'un brouillon, validation déterministe, comparaison d'une prise.

Le brouillon reprend ce que la fiche mesure (tempo, tonalité, voix, production, puis genres, ambiances et instruments
quand ils sont étiquetés), la structure en balises Suno avec ce qui joue dans chaque section, les styles à exclure et
les curseurs conseillés. Les paroles ne sont jamais recopiées : la transcription ne sert que de gabarit (lignes et
syllabes par section) à qui écrira des paroles nouvelles, Claude par MCP ou un modèle local.

La validation applique les limites de Suno v6 (guides tiers concordants, à recaler sur les compteurs de l'interface),
refuse les noms d'artistes et les paroles recopiées de la référence, et signale les balises inconnues comme les
indications de production que Suno chanterait.

La comparaison mesure l'écart d'une prise Suno (analysée comme un autre morceau) à sa référence : tempo, tonalité,
mesure, forme, voix, genres, ambiances, instruments, mixage et similarité de style (plongements Discogs-EffNet), en tire
un score et des suggestions, et corrige la proposition qui a produit la prise. Fonctions pures.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Any

from sequences.domaine.ecoute import (
    CLAP_ECART,
    CLAP_SEUIL,
    FAMILLES_GENRES,
    FAMILLES_TIMBRES,
    GENRE_NET,
    INSTRUMENTS_CAPTIONER,
    SECTIONS,
    SOLOS,
    VOTES_MIN,
    classe,
    essais_description,
    familles_par_essai,
    mots_tempo,
    sans_doublons,
    termes_description,
    termes_section,
    vocalises_fiche,
)

LIMITE_STYLE = 1000
LIMITE_EXCLURE = 1000
LIMITE_PAROLES = 5000
# Paroles recopiées : six mots consécutifs identiques à la transcription de la référence.
COPIE_MOTS = 6
# Réglages avancés de Suno v6 (guides tiers, à recaler sur des prises) : Weirdness règle l'exploration, Style Influence
# la fidélité au Style, Variety la réécriture du Style par Suno avant la génération (0 le garde tel quel, ce que veut
# une reprise). `reglages` les adapte au morceau.
CURSEURS_CONSEILLES = {"weirdness": 35, "style_influence": 70, "variety": 0}
CURSEURS = tuple(CURSEURS_CONSEILLES)
GENRES_VOIX = ("male", "female")
NOMS_FAMILLES = {
    "electronique": "électronique",
    "rock": "rock",
    "acoustique": "acoustique",
    "urbain": "urbain",
    "groove": "groove",
    "orchestral": "orchestral",
}
# Une famille de genres compte pour un hybride quand au moins deux textes du captioner la citent. Avec les trois essais
# de Music Flamingo, elle compte pour un essai s'il la cite dans deux de ses textes, et le morceau est hybride quand
# `VOTES_MIN` essais au moins y voient deux familles.
CITATIONS_FAMILLE = 2
# Instruments que Suno ajoute volontiers et qu'on écarte quand ni Essentia ni le captioner ne les entendent :
# (terme Suno, étiquettes d'Essentia, motif dans la description du captioner).
INSTRUMENTS_A_EXCLURE: tuple[tuple[str, frozenset[str], str], ...] = (
    ("piano", frozenset({"piano", "electricpiano", "rhodes", "keyboard"}), r"piano|keys|keyboards?|rhodes"),
    # « guitar » d'Essentia ne dit pas laquelle : il garde la guitare acoustique.
    ("acoustic guitar", frozenset({"acousticguitar", "classicalguitar", "guitar"}), r"acoustic guitars?|nylon"),
    ("strings", frozenset({"strings", "violin", "viola", "cello", "orchestra"}), r"strings?|violins?|cellos?|orchestr"),
    ("saxophone", frozenset({"saxophone"}), r"sax"),
    ("brass", frozenset({"brass", "trumpet", "trombone", "horn"}), r"brass|trumpets?|horns?|trombones?"),
)
EXCLUSIONS_MAX = 4
NOMS_DESCRIPTEURS = {
    "acestep": "ACE-Step Captioner",
    "music_flamingo": "Music Flamingo",
}

# Balises de section et de voix reconnues par Suno (forme de base, sans numéro ni description après « : »).
BALISES_SECTIONS = frozenset(
    {
        "intro",
        "verse",
        "pre-chorus",
        "prechorus",
        "chorus",
        "post-chorus",
        "hook",
        "refrain",
        "bridge",
        "interlude",
        "instrumental",
        "instrumental break",
        "break",
        "breakdown",
        "build",
        "build-up",
        "buildup",
        "drop",
        "solo",
        "outro",
        "end",
        "ending",
        "fade out",
        "fade in",
        "spoken word",
        "chant",
    }
)
BALISES_VOIX = frozenset(
    {
        "male vocal",
        "male vocals",
        "female vocal",
        "female vocals",
        "duet",
        "choir",
        "harmonies",
        "backing vocals",
        "whisper",
        "whispered",
        "spoken",
        "rap",
        "ad-lib",
        "ad-libs",
        "a cappella",
    }
)
_MOTS_PRODUCTION = re.compile(
    r"\b(guitar|drums?|bass|synths?|piano|keys|strings|beat|instrumental|solo|fade|tempo|bpm|reverb|riff|"
    r"production|mix|percussion|orchestra|808|kick|snare|hi-?hats?)\b",
    re.IGNORECASE,
)
_RENVOI_ARTISTE = re.compile(
    r"\b(in the style of|style of|sounds? like|inspired by|à la manière de|dans le style de|façon)\s+[A-Z]",
)
# Artistes très souvent cités dans les prompts : Suno refuse leurs noms. La fiche et l'appelant en ajoutent d'autres.
ARTISTES_COURANTS = frozenset(
    nom.lower()
    for nom in (
        "Taylor Swift",
        "Beyoncé",
        "Beyonce",
        "Drake",
        "Ed Sheeran",
        "Adele",
        "Billie Eilish",
        "The Weeknd",
        "Ariana Grande",
        "Rihanna",
        "Bruno Mars",
        "Lady Gaga",
        "Dua Lipa",
        "Harry Styles",
        "Olivia Rodrigo",
        "Justin Bieber",
        "Eminem",
        "Kanye West",
        "Kendrick Lamar",
        "Travis Scott",
        "Post Malone",
        "Coldplay",
        "Imagine Dragons",
        "Linkin Park",
        "Metallica",
        "Nirvana",
        "Foo Fighters",
        "Queen",
        "The Beatles",
        "Beatles",
        "Rolling Stones",
        "Led Zeppelin",
        "Pink Floyd",
        "Radiohead",
        "Arctic Monkeys",
        "Michael Jackson",
        "Madonna",
        "Prince",
        "David Bowie",
        "Elvis Presley",
        "Bob Dylan",
        "Johnny Cash",
        "Frank Sinatra",
        "Elton John",
        "Whitney Houston",
        "Mariah Carey",
        "Celine Dion",
        "Stromae",
        "Daft Punk",
        "Justice",
        "Aya Nakamura",
        "Indila",
        "Zaz",
        "Édith Piaf",
        "Edith Piaf",
        "Jacques Brel",
        "Serge Gainsbourg",
        "Johnny Hallyday",
        "Christine and the Queens",
        "Angèle",
        "Orelsan",
        "PNL",
        "Jul",
        "Ninho",
        "Avicii",
        "David Guetta",
        "Calvin Harris",
        "Skrillex",
        "Deadmau5",
        "Martin Garrix",
        "Marshmello",
        "Tiësto",
        "Tiesto",
        "Hans Zimmer",
        "John Williams",
        "Ludovico Einaudi",
        "Lana Del Rey",
        "Lorde",
        "Sia",
        "Shakira",
        "Bad Bunny",
        "J Balvin",
        "Rosalía",
        "Rosalia",
        "BTS",
        "Blackpink",
        "Twenty One Pilots",
        "Green Day",
        "Blink-182",
        "Paramore",
        "Muse",
        "U2",
        "AC/DC",
        "Guns N' Roses",
        "Bon Jovi",
        "Red Hot Chili Peppers",
        "System of a Down",
        "Slipknot",
        "Iron Maiden",
        "Black Sabbath",
        "Rammstein",
        "Gorillaz",
        "Tame Impala",
        "The Killers",
        "Oasis",
        "Blur",
        "The Cure",
        "Depeche Mode",
        "Kraftwerk",
        "Bob Marley",
        "Stevie Wonder",
        "Marvin Gaye",
        "Aretha Franklin",
        "Ray Charles",
        "Miles Davis",
        "John Coltrane",
        "Louis Armstrong",
        "Norah Jones",
        "Amy Winehouse",
        "Frank Ocean",
        "SZA",
        "Doja Cat",
        "Nicki Minaj",
        "Cardi B",
        "Megan Thee Stallion",
        "Snoop Dogg",
        "Dr. Dre",
        "Tupac",
        "2Pac",
        "The Notorious B.I.G.",
        "Jay-Z",
        "Nas",
        "Lil Wayne",
        "Future",
        "Metro Boomin",
        "Juice WRLD",
        "XXXTentacion",
        "Mac Miller",
        "Tyler, the Creator",
        "Childish Gambino",
        "Sabrina Carpenter",
        "Chappell Roan",
        "Hozier",
        "Mumford & Sons",
        "Florence + The Machine",
        "Bon Iver",
        "Phoebe Bridgers",
        "Fleetwood Mac",
        "ABBA",
        "Bee Gees",
        "Nina Simone",
        "Joni Mitchell",
        "Dolly Parton",
        "Shania Twain",
        "Luke Combs",
        "Morgan Wallen",
        "Chris Stapleton",
    )
)
# Noms d'artistes qui sont aussi des mots courants.
ARTISTES_MOTS_COURANTS = frozenset(
    {"queen", "prince", "justice", "muse", "future", "nas", "jul", "blur", "oasis", "madonna", "sia", "drake"}
)


def _normaliser(texte: str) -> str:
    sans_accent = unicodedata.normalize("NFKD", texte).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", sans_accent.lower())).strip()


def _mots(texte: str) -> list[str]:
    return _normaliser(texte).split()


# --- Rédaction ------------------------------------------------------------------------------------------------------


# Ce qu'une balise de section reprend de la description du captioner : deux instruments et une ambiance, en mots
# courts, sans nom de genre (il déteint sur tout le morceau ; les genres restent dans le Style). Entre crochets, Suno
# le lit comme une indication et ne le chante pas ; au-delà d'une dizaine de mots, il s'y perd (guides concordants,
# rapport « Maîtriser Suno en texte seul », 4 novembre 2026).
BALISE_INSTRUMENTS = 2
BALISE_AMBIANCES = 1
BALISE_MAX = 100
# Pistes séparées, en mots Suno, pour dire ce qui entre et ce qui sort d'une section à l'autre.
# Guitare et piano ne sont séparés que pour une fiche récente : une fiche ancienne n'a pas ces pistes, rien n'en dit.
PISTES_SUNO = {"batterie": "drums", "basse": "bass", "voix": "vocals", "guitare": "guitar", "piano": "piano"}
PLURIELS = frozenset({"drums", "vocals"})
# Écart de niveau (dB) d'une section à la précédente qui fait dire « builds » ou « strips back ».
ECART_ENERGIE_DB = 3.0
# Vocalises écrites sous les balises : Suno chante ce qui n'est pas entre crochets.
LIGNE_VOCALISES = "Ooh, ooh, ah"


def _sections_decrites(section: dict[str, Any], fiche: dict[str, Any]) -> list[list[dict[str, Any]]]:
    """Sections que le captioner décrit et qui recouvrent celle-ci, une liste par essai de Music Flamingo (trois
    essais : `essais_description`) ; une seule liste, celle de la description, sans essais."""
    description = fiche.get("description") or {}
    essais = essais_description(description)
    groupes = [e["sections"] for e in essais] if essais else [description.get("sections") or []]
    return [
        [d for d in decrites if min(section["fin"], d["fin"]) - max(section["debut"], d["debut"]) > 0]
        for decrites in groupes
    ]


# Timbres de voix que CLAP croit entendre quand une voix (chant ou vocalises) fuit dans les autres pistes : VHS Dreams
# ’88 (6 novembre 2026), vocalises féminines prises pour « vocoder vocals » sur la piste autres. La voix est déjà
# décrite par la fiche ; ces timbres ne sont repris que pour un morceau sans voix.
TIMBRES_VOCAUX = frozenset({"vocoder vocals", "vocal chops"})
# Un terme de solo (« lead guitar solo ») demanderait un solo sur tout le morceau : il reste dans ses balises.
_SOLO = re.compile(r"\bsolo\b")


def _voix_entendue(fiche: dict[str, Any]) -> bool:
    voix = fiche.get("voix") or {}
    return bool(voix.get("presente") or voix.get("vocalises"))


def _timbre_section(section: dict[str, Any], fiche: dict[str, Any]) -> str | None:
    """Timbre de CLAP le plus net de la section (`section["timbres"]`, fiche récente), sans timbre de voix quand le
    morceau a une voix ; None sans mesure."""
    voix = _voix_entendue(fiche)
    timbres = [t for t in section.get("timbres") or [] if not (voix and t["terme"] in TIMBRES_VOCAUX)]
    return max(timbres, key=lambda t: t["similarite"])["terme"] if timbres else None


def _termes_captioner_section(section: dict[str, Any], fiche: dict[str, Any]) -> list[str]:
    """Instruments et ambiances que le captioner entend dans les sections qu'il décrit et qui recouvrent celle-ci (une
    section fusionnée en couvre plusieurs) : les plus cités d'abord, puis, au plus, le timbre le plus net que CLAP
    mesure dans la section. Avec les trois essais de Music Flamingo, un terme n'est repris que si `VOTES_MIN` essais au
    moins le disent. Le genre n'est jamais repris (il déteint sur tout le morceau ; le pont rock d'un morceau
    synthwave reste dans le Style)."""
    groupes = _sections_decrites(section, fiche)
    votes_min = VOTES_MIN if len(groupes) > 1 else 1
    comptes: dict[str, Counter[str]] = {"instruments": Counter(), "genres": Counter(), "ambiances": Counter()}
    votes: dict[str, Counter[str]] = {rubrique: Counter() for rubrique in comptes}
    premiers: dict[str, int] = {}
    for essai, decrites in enumerate(groupes):
        vus: dict[str, set[str]] = {rubrique: set() for rubrique in comptes}
        for rang, decrite in enumerate(decrites):
            for rubrique, termes in termes_section(decrite["texte"]).items():
                for position, terme in enumerate(termes):
                    comptes[rubrique][terme] += 1
                    vus[rubrique].add(terme)
                    premiers.setdefault(terme, essai * 10_000 + rang * 100 + position)
        for rubrique, termes in vus.items():
            votes[rubrique].update(termes)
    choisis: list[str] = []
    for rubrique, nombre in (("instruments", BALISE_INSTRUMENTS), ("ambiances", BALISE_AMBIANCES)):
        termes = sorted(
            (t for t in comptes[rubrique] if votes[rubrique][t] >= votes_min),
            key=lambda t: (-comptes[rubrique][t], premiers[t]),
        )
        if rubrique == "instruments":
            termes = _un_par_famille(termes)
            if section["etiquette"] == "solo" and termes and not NOMS_ACCROCHE.search(termes[0]):
                # Le soliste mène : « distorted electric guitar lead ».
                termes[0] = f"{termes[0]} lead"
        choisis += termes[:nombre]
    timbre = _timbre_section(section, fiche)
    # Un timbre déjà dit par une balise ne se répète pas (« distorted electric guitar » deux fois).
    if timbre and not any(re.search(rf"(?<!\w){re.escape(timbre)}(?!\w)", terme) for terme in choisis):
        choisis.append(timbre)
    return choisis


# Une boucle d'au moins trois accords différents passe dans le Style (« D-F#m-E chord progression ») : Suno ne la
# suit pas forcément, l'essai le dira.
ACCORDS_MIN = 3
BEMOLS = {"C#": "Db", "D#": "Eb", "F#": "Gb", "G#": "Ab", "A#": "Bb"}
# Tonalités qui s'écrivent avec des bémols (tonique telle que la fiche la nomme, en dièses).
TONALITES_BEMOLS = {
    *((t, "major") for t in ("F", "A#", "D#", "G#", "C#")),
    *((t, "minor") for t in ("D", "G", "C", "F", "A#", "D#")),
}


def progression_accords(fiche: dict[str, Any]) -> str | None:
    """Boucle d'accords dominante de la fiche en noms courts (« F#:min » → « F#m », en bémols dans une tonalité à
    bémols : « D# » → « Eb » en sol mineur), répétitions et retour au premier accord retirés, commencée sur l'accord
    de la tonique s'il y est ; None si elle compte moins de `ACCORDS_MIN` accords différents."""
    tonalite = fiche.get("tonalite") or {}
    bemols = (tonalite.get("tonique"), tonalite.get("mode")) in TONALITES_BEMOLS
    noms: list[str] = []
    for accord in (fiche.get("accords") or {}).get("boucle") or []:
        racine, _, qualite = accord.partition(":")
        if not racine or racine == "N":
            continue
        nom = (BEMOLS.get(racine, racine) if bemols else racine) + ("m" if qualite.startswith("min") else "")
        if not noms or noms[-1] != nom:
            noms.append(nom)
    if len(noms) > 1 and noms[-1] == noms[0]:
        noms.pop()
    if len(set(noms)) < ACCORDS_MIN:
        return None
    tonique = tonalite.get("tonique")
    tonique = (BEMOLS.get(tonique, tonique) if bemols else tonique) or ""
    tonique += "m" if tonalite.get("mode") == "minor" else ""
    if tonique in noms:
        debut = noms.index(tonique)
        noms = noms[debut:] + noms[:debut]
    return f"{'-'.join(noms)} chord progression"


# Rubriques de timbre de la fiche de son, l'instrument du Style qu'elles qualifient et le nom à donner à un adjectif
# seul (Music Flamingo répond souvent « Drums: punchy », sans nom).
TIMBRES = {
    "batterie": (re.compile(r"drum|snare|kick|hats?\b|percussion|808|909"), "drums"),
    "basse": (re.compile(r"bass"), "bass"),
    "lead": (re.compile(r"lead|arpegg|melod"), "synth lead"),
    "nappes": (re.compile(r"pad|keys|piano|organ|strings"), "pads"),
    "guitare": (re.compile(r"guitar"), "guitar"),
}
_NOM_INSTRUMENT = re.compile(
    r"drum|snare|kick|hats?\b|percussion|808|909|bass|lead|synth|arpegg|pad|keys|piano|organ|guitar|strings"
)
NOMS_ACCROCHE = re.compile(r"hook|melod|riff|arpegg|motif|lead|line")
# Époques gardées : celles d'un son rétro. Music Flamingo dit parfois « modern edm, 2010s-2020s » d'une synthwave,
# ce qui pousserait Suno à l'opposé.
EPOQUES_RETRO = re.compile(r"\b(?:19[5-9]0s|[5-9]0s|eighties|nineties|retro|vintage|outrun|vhs|analog)\b")


# Style resserré (rapport « Maîtriser Suno en texte seul ») : deux ou trois genres, l'époque, tempo et tonalité dans
# les premiers mots, deux ambiances, trois effets au plus.
GENRES_STYLE = 3
AMBIANCES_STYLE = 2
EFFETS_STYLE = 3
GENRES_RETRO = re.compile(r"synthwave|retrowave|outrun|chillwave|vaporwave|darksynth|dreamwave")
# Genres d'EDM actuelle : à côté d'un genre rétro, un seul, dit comme une énergie (« progressive trance energy »).
GENRES_EDM = re.compile(r"progressive (?:trance|house)|trance|house|edm|big room|techno|dubstep")
# Genres chantés : ils tirent vers des paroles, écartés d'un instrumental ou d'un morceau à vocalises.
GENRES_CHANTES = frozenset(
    {"synth-pop", "electropop", "pop", "dream pop", "indie pop", "pop rock", "singer-songwriter"}
)
# Une guitare présente sur moins de 30 % de la durée (intro, pont, solo) reste dans ses balises, pas dans le Style :
# sinon Suno la met partout.
GUITARE_EPISODIQUE = 0.3
# Même règle pour le piano, qui ne se mesure que sur la piste séparée (une fiche ancienne n'a pas de piste piano, et son
# piano n'a jamais été écarté du Style).
PIANO_EPISODIQUE = 0.3


def genres_style(genres: list[str], *, chante: bool) -> list[str]:
    """Genres du Style : sans genres chantés pour un morceau sans paroles ; à côté d'un genre rétro, une seule EDM
    actuelle, dite « … energy » ; `GENRES_STYLE` au plus."""
    retenus = [g for g in sans_doublons(genres) if chante or g not in GENRES_CHANTES]
    if any(GENRES_RETRO.search(g) for g in retenus):
        edm = [g for g in retenus if GENRES_EDM.search(g)]
        retenus = [g for g in retenus if not GENRES_EDM.search(g)][: GENRES_STYLE - bool(edm)]
        retenus += [f"{edm[0]} energy"] if edm else []
    return retenus[:GENRES_STYLE]


def part_piste(fiche: dict[str, Any], piste: str) -> float | None:
    """Part de la durée du morceau où la piste séparée `piste` (« guitare », « piano ») joue, c'est-à-dire des sections
    où elle est active (`SEUIL_PISTE_DB`) ; None si la fiche ne mesure pas cette piste (fiche ancienne)."""
    if piste not in (fiche.get("pistes") or {}):
        return None
    sections = fiche.get("sections") or []
    total = sum(s["fin"] - s["debut"] for s in sections)
    if not total:
        return None
    return sum(s["fin"] - s["debut"] for s in sections if piste in (s.get("pistes") or [])) / total


def part_guitare(fiche: dict[str, Any]) -> float | None:
    """Part de la durée où une guitare joue : celle de la piste séparée `guitare` quand la fiche la mesure, sinon (fiche
    ancienne) la part de la durée décrite par le captioner où il nomme une guitare ; None sans l'une ni l'autre."""
    mesuree = part_piste(fiche, "guitare")
    if mesuree is not None:
        return mesuree
    sections = (fiche.get("description") or {}).get("sections") or []
    total = sum(s["fin"] - s["debut"] for s in sections)
    if not total:
        return None
    avec = sum(
        s["fin"] - s["debut"] for s in sections if any("guitar" in i for i in termes_section(s["texte"])["instruments"])
    )
    return avec / total


def part_piano(fiche: dict[str, Any]) -> float | None:
    """Part de la durée où la piste séparée `piano` joue ; None pour une fiche qui ne la mesure pas."""
    return part_piste(fiche, "piano")


def progression_mots(fiche: dict[str, Any]) -> str | None:
    """Boucle d'accords en degrés, mode compris (« major-key IV-vi-V progression ») : les noms d'accords en lettres
    seraient ignorés ou chantés selon les guides ; les degrés disent la couleur sans figer la tonalité."""
    tonalite = fiche.get("tonalite") or {}
    degres: list[str] = []
    for degre in (fiche.get("accords") or {}).get("boucle_degres") or []:
        if degre and (not degres or degres[-1] != degre):
            degres.append(degre)
    if len(degres) > 1 and degres[-1] == degres[0]:
        degres.pop()
    if len(set(degres)) < ACCORDS_MIN:
        return None
    tonique = next((i for i, d in enumerate(degres) if d.upper() == "I"), 0)
    degres = degres[tonique:] + degres[:tonique]
    mode = "minor" if tonalite.get("mode") == "minor" else "major"
    return f"{mode}-key {'-'.join(degres)} progression"


def timbres_qualifies(instruments: list[str], son: dict[str, list[str]]) -> list[str]:
    """Instruments du Style précisés par la fiche de son : un tag complet qui contient l'instrument le remplace
    (« side-chained synth bass » pour « synth bass »), sinon son premier adjectif le qualifie (« punchy electronic
    drums »). Les tags complets d'une rubrique sans instrument du Style suivent ; un adjectif seul y prend le nom de
    sa rubrique (« lush pads »)."""
    resultat: list[str] = []
    servies: set[str] = set()
    for instrument in instruments:
        rubrique = next((r for r, (motif, _) in TIMBRES.items() if motif.search(instrument)), None)
        tags = son.get(rubrique, []) if rubrique else []
        complet = next((t for t in tags if _NOM_INSTRUMENT.search(t) and instrument in t), None)
        adjectif = next((t for t in tags if not _NOM_INSTRUMENT.search(t) and t not in instrument), None)
        resultat.append(complet or (f"{adjectif} {instrument}" if adjectif else instrument))
        if rubrique:
            servies.add(rubrique)
    for rubrique, (_, nom) in TIMBRES.items():
        tags = son.get(rubrique, [])
        if rubrique in servies or not tags:
            continue
        complet = next((t for t in tags if _NOM_INSTRUMENT.search(t)), None)
        resultat.append(complet or f"{tags[0]} {nom}")
    return sans_doublons(resultat)


# Famille d'un instrument du Style (nom Suno ou d'Essentia), dans l'ordre : la basse avant la guitare et la batterie
# (« bass guitar », « 808 bass » sont des basses).
_FAMILLES_INSTRUMENT = (
    (re.compile(r"bass"), "basse"),
    (re.compile(r"guitar"), "guitare"),
    (re.compile(r"drum|snare|kick|hats?\b|percussion|808|909|beat"), "batterie"),
    (re.compile(r"piano|keys|organ|rhodes|clavinet"), "claviers"),
    (re.compile(r"sax|brass|horn|trumpet|trombone|flute"), "vents"),
    (re.compile(r"synth|pad|lead|arpegg"), "synthe"),
)
# Un timbre acoustique ne qualifie pas un instrument électrique, ni l'inverse (« live drum kit » pour « electronic
# drums »).
_ACOUSTIQUE = re.compile(r"acoustic|grand|live|brush")
_ELECTRIQUE = re.compile(r"electric|electronic|distorted|clean|synth|machine|808|909|80s|sawtooth|square|pluck|sub\b")


def _cle_timbre(texte: str, famille: str | None) -> str | None:
    """Famille d'un timbre ou d'un instrument, distinguant les nappes des autres synthés et l'orgue du piano."""
    if famille == "synthe" and "pad" in texte:
        return "nappes"
    if famille == "claviers" and "organ" in texte:
        return "orgue"
    return famille


def _cle_instrument(instrument: str) -> str | None:
    famille = next((nom for motif, nom in _FAMILLES_INSTRUMENT if motif.search(instrument)), None)
    return _cle_timbre(instrument, famille)


def _compatibles(instrument: str, timbre: str) -> bool:
    return not (
        (_ACOUSTIQUE.search(instrument) and _ELECTRIQUE.search(timbre))
        or (_ELECTRIQUE.search(instrument) and _ACOUSTIQUE.search(timbre))
    )


def _tete(terme: str) -> str:
    """Dernier mot d'un terme, au singulier : ce que le terme nomme (« synth bass », « synth pads » → « pad »)."""
    return terme.split()[-1].removesuffix("s")


def timbres_mesures(instruments: list[str], clap: dict[str, Any] | None, *, voix: bool = False) -> list[str]:
    """Instruments du Style qualifiés par les timbres que CLAP entend sur les pistes séparées (`clap["pistes"]` de la
    fiche) : devant chaque instrument, le timbre retenu le plus net de sa famille, un timbre pour un seul instrument.
    Un timbre qui nomme la même chose que l'instrument le remplace (« side-chained synth bass » pour « synth bass »
    ou « deep synth bass », « sawtooth lead » pour « synth leads ») ; un autre le précède (« gated reverb snare »
    devant « electronic drums »). Un timbre acoustique ne qualifie pas un instrument électrique, ni l'inverse. Sans
    mesure, les instruments tels quels. Avec `voix`, les timbres de voix (`TIMBRES_VOCAUX`) sont écartés."""
    candidats: dict[str, float] = {}
    for rubriques in ((clap or {}).get("pistes") or {}).values():
        for timbre in (rubriques or {}).get("timbres") or []:
            if timbre["terme"] in FAMILLES_TIMBRES and not (voix and timbre["terme"] in TIMBRES_VOCAUX):
                candidats[timbre["terme"]] = max(candidats.get(timbre["terme"], 0.0), timbre["similarite"])
    if not candidats:
        return instruments
    classes = sorted(candidats, key=lambda t: -candidats[t])
    employes: set[str] = set()
    resultat: list[str] = []
    for instrument in instruments:
        cle = _cle_instrument(instrument)
        choix = next(
            (
                t
                for t in classes
                if cle
                and t not in employes
                and _cle_timbre(t, FAMILLES_TIMBRES[t]) == cle
                and _compatibles(instrument, t)
            ),
            None,
        )
        if choix:
            employes.add(choix)
            resultat.append(choix)
            if _tete(choix) == _tete(instrument):
                continue
        resultat.append(instrument)
    return sans_doublons(resultat)


def _un_par_famille(termes: list[str]) -> list[str]:
    """Un instrument par famille, à la place de la plus citée, sous son terme le plus précis (« distorted electric
    guitar » plutôt que « electric guitar » quand des sections fusionnées disent l'un et l'autre)."""
    familles = {terme: famille for _, terme, famille in INSTRUMENTS_CAPTIONER}
    precision = {terme: rang for rang, (_, terme, _) in enumerate(INSTRUMENTS_CAPTIONER)}
    retenus: dict[str, str] = {}
    for terme in termes:
        famille = familles.get(terme, terme)
        if famille not in retenus or precision.get(terme, 99) < precision.get(retenus[famille], 99):
            retenus[famille] = terme
    ordre = list(dict.fromkeys(familles.get(t, t) for t in termes))
    return [retenus[f] for f in ordre]


def _description_section(
    section: dict[str, Any], fiche: dict[str, Any], precedente: dict[str, Any] | None = None
) -> str:
    """Ce qui caractérise une section, en instructions d'arrangement plutôt qu'en humeurs : longueur en mesures,
    vocalises, ce qui entre ou sort par rapport à la section précédente (« drums enter », « bass drops out »), énergie,
    puis deux instruments et une ambiance entendus par le captioner, `BALISE_MAX` caractères au plus."""
    pistes = set(section.get("pistes") or [])
    # La longueur en mesures aide Suno à tenir la forme du morceau.
    mots: list[str] = [f"{section['mesures']} bars"] if section.get("mesures") else []
    if fiche["voix"].get("vocalises") and "voix" in pistes:
        mots.append("wordless vocals")
    if pistes == {"voix"}:
        mots.append("a cappella")
    elif precedente is None:
        if "batterie" not in pistes and fiche.get("pistes", {}).get("batterie", -99) > -25:
            mots.append("no drums")
        if "basse" not in pistes and fiche.get("pistes", {}).get("basse", -99) > -25:
            mots.append("no bass")
    else:
        avant = set(precedente.get("pistes") or [])
        entrent = [PISTES_SUNO[p] for p in PISTES_SUNO if p in pistes - avant and p != "voix"]
        sortent = [PISTES_SUNO[p] for p in PISTES_SUNO if p in avant - pistes and p != "voix"]
        # « bass enters », mais « drums enter » : accord du verbe avec le nom.
        if entrent:
            seul = len(entrent) == 1 and entrent[0] not in PLURIELS
            mots.append(f"{' and '.join(entrent)} {'enters' if seul else 'enter'}")
        if sortent:
            seul = len(sortent) == 1 and sortent[0] not in PLURIELS
            mots.append(f"{' and '.join(sortent)} {'drops' if seul else 'drop'} out")
    niveau, avant_niveau = section.get("niveau_db"), (precedente or {}).get("niveau_db")
    if niveau is not None and avant_niveau is not None and niveau - avant_niveau >= ECART_ENERGIE_DB:
        mots.append("builds")
    elif niveau is not None and avant_niveau is not None and avant_niveau - niveau >= ECART_ENERGIE_DB:
        mots.append("strips back")
    elif niveau is not None and niveau >= 2:
        mots.append("full energy")
    elif niveau is not None and niveau <= -5:
        mots.append("soft")
    retenus: list[str] = []
    for mot in [*mots, *_termes_captioner_section(section, fiche)]:
        if mot not in retenus and len(", ".join([*retenus, mot])) <= BALISE_MAX:
            retenus.append(mot)
    return ", ".join(retenus)


def _sections_suno(fiche: dict[str, Any]) -> list[dict[str, Any]]:
    """Sections consécutives de même étiquette fusionnées ; numéro ajouté quand une étiquette revient."""
    fusion: list[dict[str, Any]] = []
    for section in fiche["sections"]:
        if fusion and fusion[-1]["etiquette"] == section["etiquette"]:
            precedente = fusion[-1]
            precedente["fin"] = section["fin"]
            precedente["paroles"] = precedente["paroles"] + section["paroles"]
            precedente["mesures"] += section["mesures"]
            precedente["chantee"] = precedente["chantee"] or section["chantee"]
            precedente["pistes"] = sorted(set(precedente["pistes"]) | set(section["pistes"]))
            if "timbres" in section or "timbres" in precedente:
                # Section fusionnée : timbres de CLAP de toutes ses parties, le plus net d'abord.
                meilleurs: dict[str, dict[str, Any]] = {}
                for t in [*precedente.get("timbres", []), *section.get("timbres", [])]:
                    if t["terme"] not in meilleurs or t["similarite"] > meilleurs[t["terme"]]["similarite"]:
                        meilleurs[t["terme"]] = t
                precedente["timbres"] = sorted(meilleurs.values(), key=lambda t: -t["similarite"])
            continue
        fusion.append(
            {
                **section,
                "paroles": list(section["paroles"]),
                "pistes": list(section["pistes"]),
                **({"timbres": list(section["timbres"])} if "timbres" in section else {}),
            }
        )
    comptes: dict[str, int] = {}
    for section in fusion:
        comptes[section["etiquette"]] = comptes.get(section["etiquette"], 0) + 1
    vus: dict[str, int] = {}
    for section in fusion:
        base = section["balise_suno"][1:-1]
        if section["etiquette"] == "solo":
            # « [Guitar Solo] » quand l'instrument dominant est connu : celui que nomme le captioner d'abord, qui l'a
            # entendu, puis celui d'Essentia.
            solistes = [section["soliste"]] if section.get("soliste") else []
            solistes += [SOLOS[i["etiquette"]] for i in section.get("instruments") or [] if i["etiquette"] in SOLOS]
            base = f"{solistes[0]} Solo" if solistes else base
        vus[section["etiquette"]] = vus.get(section["etiquette"], 0) + 1
        if comptes[section["etiquette"]] > 1 and section["etiquette"] in ("verse", "chorus", "bridge"):
            base = f"{base} {vus[section['etiquette']]}"
        section["base"] = base
    for indice, section in enumerate(fusion):
        description = _description_section(section, fiche, fusion[indice - 1] if indice else None)
        section["balise"] = f"[{section['base']}: {description}]" if description else f"[{section['base']}]"
    return fusion


def _meme_genre(a: str, b: str) -> bool:
    """Deux genres qui se recouvrent : identiques, ou l'un contenu dans l'autre (« synth-pop » et « pop »)."""
    return any(re.search(rf"(?<!\w){re.escape(x)}(?!\w)", y) for x, y in ((a, b), (b, a)))


def _sources_genres(fiche: dict[str, Any]) -> dict[str, list[str]]:
    """Genres que propose chaque source : le style d'Essentia s'il est net, CLAP, le captioner."""
    sources: dict[str, list[str]] = {}
    premier = ((fiche.get("etiquettes") or {}).get("genres") or [None])[0]
    if premier and premier["probabilite"] >= GENRE_NET:
        sources["Essentia"] = [premier["style"].lower()]
    # Genres de CLAP retenus comme pour le vocabulaire (`resumer_clap`) : la fiche ne garde que les cinq premiers.
    classes = (fiche.get("clap") or {}).get("genres") or []
    haut = classes[0]["similarite"] if classes else 0
    clap = [
        c["terme"]
        for c in classes[:3]
        if c["similarite"] >= CLAP_SEUIL["genres"] and c["similarite"] >= haut - CLAP_ECART["genres"]
    ]
    if clap:
        sources["CLAP"] = clap
    description = fiche.get("description") or {}
    termes = description.get("termes")
    if termes is None and description.get("modele") == "music_flamingo":
        # Fiche antérieure aux termes du captioner : ils se relisent dans sa description.
        termes = termes_description(description)
    termes = (termes or {}).get("genres") or []
    if termes:
        sources[NOMS_DESCRIPTEURS.get(description.get("modele"), "captioner")] = termes
    return sources


def reglages(fiche: dict[str, Any]) -> dict[str, Any]:
    """Weirdness, Style Influence et Variety adaptés au morceau, avec leurs raisons. Règles de départ, à recaler sur
    des prises :

    - hybride (deux familles de genres citées chacune au moins deux fois par les textes du captioner et le style net
      d'Essentia, synthwave et metal ; avec les trois essais de Music Flamingo, deux familles dans au moins deux
      essais sur trois) :
      Weirdness 45 pour que Suno ose le mélange, Style Influence 80 pour qu'il en garde les deux moitiés ;
    - genre net (deux sources au moins s'accordent) : Weirdness 30, Style Influence 75 ;
    - genre incertain (aucun genre dans le Style) : Weirdness 40, Style Influence 60, Variety 15, Suno complétant le
      Style ;
    - sinon les valeurs conseillées (35, 70). Variety reste à 0 dès que le Style est établi."""
    curseurs = dict(CURSEURS_CONSEILLES)
    sources = _sources_genres(fiche)
    # Le style net d'Essentia compte comme une citation de plus de sa famille (Faded Frames : synthwave d'Essentia,
    # house d'un seul texte du captioner, et un long solo de guitare rock).
    par_essai = []
    for comptes in familles_par_essai(fiche.get("description")):
        for style in sources.get("Essentia", []):
            if style in FAMILLES_GENRES:
                comptes[FAMILLES_GENRES[style]] = comptes.get(FAMILLES_GENRES[style], 0) + 1
        par_essai.append(comptes)
    votes_min = VOTES_MIN if len(par_essai) > 1 else 1
    citees = [{f for f, n in comptes.items() if n >= CITATIONS_FAMILLE} for comptes in par_essai]
    hybrides = [familles for familles in citees if len(familles) >= 2]
    ordre = list(dict.fromkeys(f for comptes in par_essai for f in comptes))
    total = {f: sum(comptes.get(f, 0) for comptes in par_essai) for f in ordre}
    if len(hybrides) >= votes_min:
        # Hybride : les familles des essais qui y voient un mélange.
        retenues = {f for familles in hybrides for f in familles}
    else:
        votes = Counter(f for familles in citees for f in familles)
        retenues = {f for f, n in votes.items() if n >= votes_min}
    # Les plus citées d'abord, à égalité dans l'ordre où le captioner les cite.
    familles = sorted((f for f in ordre if f in retenues), key=lambda f: -total[f])
    accords = sorted(
        {
            nom
            for nom, genres in sources.items()
            for autre, autres in sources.items()
            if autre != nom and any(_meme_genre(g, h) for g in genres for h in autres)
        }
    )
    if len(familles) >= 2:
        curseurs |= {"weirdness": 45, "style_influence": 80}
        noms = " et ".join(NOMS_FAMILLES[f] for f in familles)
        raison = (
            f"Morceau hybride ({noms}, selon le captioner et Essentia) : Weirdness 45 pour que Suno ose le mélange, "
            "Style Influence 80 pour qu'il en garde les deux moitiés."
        )
        if len(par_essai) > 1:
            raison += f" Deux familles vues par au moins {VOTES_MIN} passages de Music Flamingo sur {len(par_essai)}."
    elif len(accords) >= 2:
        curseurs |= {"weirdness": 30, "style_influence": 75}
        raison = (
            f"Genre net ({', '.join(accords)} s'accordent) : Weirdness 30 et Style Influence 75 tiennent Suno "
            "près du Style."
        )
    elif not fiche["vocabulaire_suno"].get("genres"):
        curseurs |= {"weirdness": 40, "style_influence": 60, "variety": 15}
        raison = "Genre incertain : Style Influence 60 et Variety 15 laissent Suno compléter un Style peu sûr."
    else:
        raison = (
            "Genre proposé sans accord net entre les sources : curseurs conseillés (Weirdness 35, Style Influence 70)."
        )
    if curseurs["variety"] == 0:
        raison += " Variety 0 : Suno garde les balises du Style telles quelles, ce que veut une reprise."
    return {"curseurs": curseurs, "raison": raison, "familles": familles, "sources_genres": sources}


def exclusions_instruments(fiche: dict[str, Any]) -> list[str]:
    """Instruments de `INSTRUMENTS_A_EXCLURE` que ni Essentia ni le captioner n'entendent, quatre au plus. Sans
    description du captioner, aucun : Essentia seul ne suffit pas à dire qu'un instrument manque."""
    description = fiche.get("description") or {}
    if not description.get("texte"):
        return []
    texte = description["texte"].lower()
    entendus = {i["etiquette"] for i in (fiche.get("etiquettes") or {}).get("instruments") or []}
    absents = [
        terme
        for terme, etiquettes, motif in INSTRUMENTS_A_EXCLURE
        if not entendus & etiquettes and not re.search(rf"(?<!\w)(?:{motif})", texte)
    ]
    return absents[:EXCLUSIONS_MAX]


def rediger(
    fiche: dict[str, Any],
    *,
    intention: str | None = None,
    voix: str | None = None,
) -> dict[str, Any]:
    """Brouillon de proposition Suno à partir d'une fiche : Style, balises de paroles, Exclude, curseurs, et gabarit des
    paroles à écrire (lignes et syllabes de chaque section chantée). `voix` (« male », « female ») remplace le genre
    estimé de la voix ; `intention` est rappelée dans les consignes."""
    vocabulaire = fiche["vocabulaire_suno"]
    description = fiche.get("description") or {}
    if description.get("modele") == "music_flamingo" and description.get("passages"):
        # Instruments relus dans la description : une fiche garde ceux du jour de son analyse.
        relus = termes_description(description)["instruments"]
        if len(relus) >= 3:
            vocabulaire = {**vocabulaire, "instruments": relus}
    trouvees = vocalises_fiche(fiche)
    # Les sections en ont besoin aussi (fiche antérieure : vocalises recalculées).
    fiche = {**fiche, "voix": {**fiche["voix"], "vocalises": trouvees}}
    voix_fiche = fiche["voix"]
    genre_voix = voix or voix_fiche.get("voix_probable") or (trouvees or {}).get("genre")
    genre_mot = {"male": "male", "masculine": "male", "female": "female", "feminine": "female"}.get(genre_voix or "")
    if trouvees:
        mots_voix = [f"wordless {genre_mot} vocals" if genre_mot else "wordless vocals"]
    else:
        mots_voix = [m for m in vocabulaire["voix"] if m not in ("male vocals", "female vocals")]
        if genre_mot:
            mots_voix.insert(0, f"{genre_mot} vocals")
    instrumental = not voix_fiche.get("presente") and not trouvees
    # Fiche de son de Music Flamingo (époque, timbres, effets, accroche) : ce que Suno entendrait dans l'audio.
    son = (fiche.get("description") or {}).get("son") or {}
    genres = genres_style(
        [*vocabulaire.get("genres", []), *son.get("genres", [])], chante=bool(voix_fiche.get("presente"))
    )
    epoques = [e for e in son.get("epoque", []) if EPOQUES_RETRO.search(e)][:2]
    if not epoques and any(GENRES_RETRO.search(g) for g in genres):
        epoques = ["80s"]
    # La fiche de son précise les instruments, puis les timbres que CLAP mesure sur les pistes séparées passent devant :
    # ce qu'on a mesuré l'emporte sur ce qu'on a décrit.
    instruments = timbres_mesures(
        timbres_qualifies(vocabulaire.get("instruments", []), son), fiche.get("clap"), voix=_voix_entendue(fiche)
    )
    instruments = [i for i in instruments if not _SOLO.search(i)]
    # Guitare et piano brefs (intro, pont, solo) restent dans leurs balises, pas dans le Style.
    guitare, piano = part_guitare(fiche), part_piano(fiche)
    if guitare is not None and guitare < GUITARE_EPISODIQUE:
        instruments = [i for i in instruments if "guitar" not in i]
    if piano is not None and piano < PIANO_EPISODIQUE:
        instruments = [i for i in instruments if "piano" not in i]
    # Genre et époque d'abord, puis tempo et tonalité (dans les 250 premiers caractères), l'ambiance, les timbres, la
    # voix, la couleur harmonique et le mixage.
    morceaux = [
        *genres,
        *epoques,
        vocabulaire.get("tempo"),
        vocabulaire.get("tonalite"),
        *sans_doublons([*son.get("ambiances", []), *vocabulaire.get("ambiances", [])])[:AMBIANCES_STYLE],
        *instruments,
        *[a if NOMS_ACCROCHE.search(a) else f"{a} hook" for a in son.get("accroche", [])[:1]],
        *(["instrumental"] if instrumental else mots_voix),
        progression_mots(fiche),
        *sans_doublons([*son.get("effets", []), *vocabulaire.get("production", [])])[:EFFETS_STYLE],
    ]
    style = _borner(", ".join(dict.fromkeys(m for m in morceaux if m)), LIMITE_STYLE)

    exclure = []
    if instrumental:
        # Recette instrumentale : bouton Instrumental activé, balises seules, voix et chœurs écartés.
        exclure.append("vocals, singing, choir")
    elif trouvees:
        # Des vocalises, pas de paroles : on écarte les mots, pas la voix.
        exclure.append("lyrics, spoken word")
    if not instrumental and genre_mot:
        exclure.append("female vocals" if genre_mot == "male" else "male vocals")
    # Instruments que personne n'entend : à exclure seulement après écoute, « pas détecté » n'est pas « absent ».
    possibles = exclusions_instruments(fiche)
    # Vocal Gender de Suno : la voix estimée (ou imposée), rien pour un instrumental.
    vocal_gender = None if instrumental else genre_mot
    reglage = reglages(fiche)

    sections = _sections_suno(fiche)
    # Recette à vocalises : bouton Instrumental désactivé, de vraies lignes « Ooh, ah » sous les sections où la voix
    # séparée joue ; si elle ne joue nettement nulle part, sous les refrains.
    avec_vocalises = set()
    if trouvees:
        avec_vocalises = {i for i, s in enumerate(sections) if "voix" in (s.get("pistes") or [])} or {
            i for i, s in enumerate(sections) if s["etiquette"] == "chorus"
        }
    lignes_paroles, gabarit = [], []
    for indice, section in enumerate(sections):
        lignes_paroles.append(section["balise"])
        if indice in avec_vocalises:
            lignes_paroles.append(LIGNE_VOCALISES)
        if section["paroles"]:
            gabarit.append(
                {
                    "balise": section["balise"],
                    "lignes": len(section["paroles"]),
                    "syllabes": [ligne.get("syllabes") for ligne in section["paroles"]],
                    "duree_s": round(section["fin"] - section["debut"], 1),
                }
            )
        lignes_paroles.append("")
    # [End] après la dernière section limite les fins abruptes ou les reprises.
    lignes_paroles.append("[End]")
    paroles = "\n".join(lignes_paroles).strip()
    consignes = [
        "Écrire des paroles nouvelles : la transcription de la référence ne sert que de gabarit (nombre de lignes et "
        "de syllabes par section), jamais de texte à reprendre.",
        "Garder les balises dans l'ordre, une balise par ligne, les paroles chantées en dessous.",
        "Aucun nom d'artiste, ni dans Style ni dans les paroles : décrire le genre, l'époque, la voix et la "
        "production.",
        "Placer en tête de Style le genre et l'époque, puis tempo et tonalité, l'ambiance, les timbres, la voix, la "
        "production : les premiers mots pèsent le plus.",
        "Réglages Suno : modèle v6 (pas v6-wild), mode Custom, Variety à 0, ni baguette magique ni Personnaliser ; "
        + (
            "bouton Instrumental activé (balises seules) ; "
            if instrumental
            else "bouton Instrumental désactivé (les vocalises sont écrites sous leurs balises) ; "
            if trouvees
            else "bouton Instrumental désactivé ; "
        )
        + "Durée en Custom sur la durée d'origine (Suno s'en écarte de quelques secondes) ; Max Mode pour la prise "
        "finale seulement.",
    ]
    if not vocabulaire.get("genres"):
        etiquettes = fiche.get("etiquettes") or {}
        candidats = ", ".join(g["style"] for g in etiquettes.get("genres") or [])
        consignes.append(
            "Genre non établi avec assurance"
            + (f" (Essentia hésite : {candidats})" if candidats else " (morceau non étiqueté)")
            + " : préciser le genre et l'époque en tête de Style."
        )
    if fiche.get("paroles_attendues"):
        consignes.append(
            "Les paroles de la référence ne sont pas encore transcrites (Parakeet v3, par la gestion) : le gabarit "
            "des lignes et des syllabes viendra avec elles."
        )
    description = fiche.get("description")
    if description:
        consignes.append(
            f"Description du morceau ({NOMS_DESCRIPTEURS.get(description['modele'], description['modele'])}) : en "
            "tirer les timbres, la production et l'évolution des sections absents du Style (instruments précis, "
            "texture de la voix), en mots courts, sans la recopier ; elle peut se tromper sur le tempo et la tonalité, "
            "mesurés ailleurs."
        )
    if trouvees:
        consignes.append(
            "Vocalises sans paroles entendues (voix séparée audible, CLAP) mais aucune ligne chantée : Style et "
            "balises les demandent (« wordless vocals »), Exclude écarte les paroles. Préciser dans les balises les "
            "sections où elles reviennent si l'écoute les situe mieux que la voix séparée."
        )
    accords = progression_accords(fiche)
    if accords:
        consignes.append(
            f"Accords mesurés : {accords.removesuffix(' chord progression')}. Le Style en donne les degrés : en "
            "lettres, les accords seraient ignorés ou chantés (guides), à n'essayer qu'en test."
        )
    if possibles:
        consignes.append(
            f"Instruments que ni Essentia ni le captioner n'entendent : {', '.join(possibles)}. À ajouter à Exclude "
            "seulement si l'écoute confirme qu'ils manquent."
        )
    if intention:
        consignes.append(f"Intention : {intention}")
    langue = (fiche.get("paroles") or {}).get("langue")
    return {
        "style": style[:LIMITE_STYLE],
        "paroles": paroles[:LIMITE_PAROLES],
        "exclure": ", ".join(exclure),
        "genre_voix": vocal_gender,
        "curseurs": reglage["curseurs"],
        "raison_curseurs": reglage["raison"],
        "gabarit": gabarit,
        "langue_reference": langue,
        "instrumental": instrumental,
        "bouton_instrumental": instrumental,
        "vocalises": trouvees,
        "exclusions_possibles": possibles,
        "description": description["texte"] if description else None,
        "consignes": consignes,
    }


# --- Validation ---------------------------------------------------------------------------------------------------


def _base_balise(contenu: str) -> str:
    base = contenu.split(":", 1)[0].strip().lower()
    return re.sub(r"\s*\d+$", "", base).strip()


def balise_reconnue(contenu: str) -> bool:
    base = _base_balise(contenu)
    return (
        base in BALISES_SECTIONS
        or base in BALISES_VOIX
        or base.endswith(" solo")
        or base.startswith("production")
        or base.startswith(("verse ", "chorus "))
    )


def _noms_artistes(texte: str, interdits: set[str], *, paroles: bool = False) -> list[str]:
    """Noms interdits présents dans le texte. Un nom qui est aussi un mot courant (« Queen », « Future ») n'est relevé
    qu'avec sa majuscule, et jamais dans les paroles, où il garde son sens ordinaire."""
    normal = f" {_normaliser(texte)} "
    trouves = set()
    for nom in interdits:
        if not nom:
            continue
        if nom in ARTISTES_MOTS_COURANTS:
            if not paroles and re.search(rf"(?<!\w){re.escape(nom.title())}(?!\w)", texte):
                trouves.add(nom)
        elif f" {_normaliser(nom)} " in normal:
            trouves.add(nom)
    return sorted(trouves)


def _copie(paroles: str, reference: str) -> str | None:
    """Première suite de `COPIE_MOTS` mots identique à la référence, sinon None (balises ignorées)."""
    chantees = re.sub(r"\[[^\]]*\]", " ", paroles)
    mots, mots_reference = _mots(chantees), _mots(reference)
    if len(mots) < COPIE_MOTS or len(mots_reference) < COPIE_MOTS:
        return None
    suites = {tuple(mots_reference[i : i + COPIE_MOTS]) for i in range(len(mots_reference) - COPIE_MOTS + 1)}
    for i in range(len(mots) - COPIE_MOTS + 1):
        if tuple(mots[i : i + COPIE_MOTS]) in suites:
            return " ".join(mots[i : i + COPIE_MOTS])
    return None


def valider(
    *,
    style: str,
    paroles: str = "",
    exclure: str = "",
    weirdness: int | None = None,
    style_influence: int | None = None,
    variety: int | None = None,
    genre_voix: str | None = None,
    noms_interdits: list[str] | None = None,
    paroles_reference: str | None = None,
) -> dict[str, Any]:
    """Contrôle déterministe d'une proposition Suno : erreurs bloquantes et avertissements, avec les compteurs."""
    erreurs: list[dict[str, Any]] = []
    avertissements: list[dict[str, Any]] = []

    def erreur(code: str, message: str, **details: Any) -> None:
        erreurs.append({"code": code, "message": message, "details": details})

    def avertir(code: str, message: str, **details: Any) -> None:
        avertissements.append({"code": code, "message": message, "details": details})

    for champ, texte, limite in (
        ("style", style, LIMITE_STYLE),
        ("paroles", paroles, LIMITE_PAROLES),
        ("exclure", exclure, LIMITE_EXCLURE),
    ):
        if len(texte) > limite:
            erreur("trop_long", f"Le champ {champ} dépasse {limite} caractères.", champ=champ, longueur=len(texte))
    if not style.strip():
        erreur("style_vide", "Le champ Style est vide.")

    interdits = ARTISTES_COURANTS | {nom.lower() for nom in noms_interdits or [] if nom.strip()}
    for champ, texte in (("style", style), ("paroles", paroles), ("exclure", exclure)):
        trouves = _noms_artistes(texte, interdits, paroles=champ == "paroles")
        if trouves:
            erreur("nom_artiste", "Suno refuse les noms d'artistes : décrivez leur style.", champ=champ, noms=trouves)
        renvoi = _RENVOI_ARTISTE.search(texte)
        if renvoi and champ != "exclure":
            avertir(
                "renvoi_artiste",
                "Formule qui renvoie à un artiste : décrire le style plutôt.",
                champ=champ,
                extrait=texte[renvoi.start() : renvoi.end() + 30],
            )

    negations = re.findall(r"\b(no|without|not|sans)\s+([a-z][\w -]{2,30})", style, flags=re.IGNORECASE)
    if negations:
        avertir(
            "negation_dans_style",
            "Les négations vont dans Exclude : écrites dans Style, elles ajoutent ce qu'elles nient.",
            extraits=[" ".join(n).strip() for n in negations],
        )

    lignes = [ligne.strip() for ligne in paroles.replace("\r\n", "\n").split("\n")]
    balises, inconnues, chantees = [], [], 0
    for ligne in lignes:
        if not ligne:
            continue
        balise = re.fullmatch(r"\[([^\[\]]+)\]", ligne)
        if balise:
            balises.append(balise.group(1))
            if not balise_reconnue(balise.group(1)):
                inconnues.append(balise.group(1))
            continue
        if "[" in ligne or "]" in ligne:
            avertir("balise_dans_une_ligne", "Une balise doit occuper sa propre ligne.", ligne=ligne[:120])
        chantees += 1
        for parenthese in re.findall(r"\(([^)]*)\)", ligne):
            if _MOTS_PRODUCTION.search(parenthese) and not parenthese.lower().startswith("production"):
                avertir(
                    "indication_chantee",
                    "Suno chante le texte entre parenthèses : une indication de production va entre crochets, ou "
                    "commence par « Production: ».",
                    texte=parenthese[:120],
                )
        if len(ligne) > 120:
            avertir("ligne_longue", "Ligne de plus de 120 caractères : Suno la découpe mal.", ligne=ligne[:60] + "…")
    if paroles.strip():
        premiere = next(ligne for ligne in lignes if ligne)
        if not re.fullmatch(r"\[[^\[\]]+\]", premiere):
            avertir("paroles_sans_balise_initiale", "Les paroles devraient commencer par une balise de section.")
        if not any(_base_balise(b) in BALISES_SECTIONS or _base_balise(b).endswith(" solo") for b in balises):
            avertir("aucune_section", "Aucune balise de section reconnue ([Verse], [Chorus]…).")
    if inconnues:
        avertir("balise_inconnue", "Balises que Suno ne connaît pas forcément.", balises=inconnues)
    if paroles_reference:
        copie = _copie(paroles, paroles_reference)
        if copie:
            erreur(
                "paroles_copiees",
                f"Les paroles reprennent {COPIE_MOTS} mots de suite de la référence : Suno refuse les paroles "
                "protégées, écrivez un texte nouveau.",
                extrait=copie,
            )
    for nom, valeur in (("weirdness", weirdness), ("style_influence", style_influence), ("variety", variety)):
        if valeur is not None and not 0 <= valeur <= 100:
            erreur("curseur_hors_bornes", f"Le curseur {nom} va de 0 à 100.", curseur=nom, valeur=valeur)
    if genre_voix is not None and genre_voix not in GENRES_VOIX:
        erreur("genre_voix_invalide", "Vocal Gender vaut « male » ou « female » (ou rien).", genre_voix=genre_voix)
    elif genre_voix is not None:
        autre = "female" if genre_voix == "male" else "male"
        if re.search(rf"(?<![\w-]){autre} vocals?\b", style, flags=re.IGNORECASE):
            avertir(
                "voix_contradictoire",
                f"Vocal Gender vaut {genre_voix}, mais le Style demande « {autre} vocals ».",
                genre_voix=genre_voix,
            )
    return {
        "valide": not erreurs,
        "erreurs": erreurs,
        "avertissements": avertissements,
        "compteurs": {
            "style": len(style),
            "paroles": len(paroles),
            "exclure": len(exclure),
            "lignes_chantees": chantees,
            "balises": len(balises),
        },
        "limites": {"style": LIMITE_STYLE, "paroles": LIMITE_PAROLES, "exclure": LIMITE_EXCLURE},
    }


# --- Comparaison d'une prise Suno à sa référence ---------------------------------------------------------------------

# Un tempo est à corriger au-delà de 4 % d'écart ; un volume au-delà de 3 LU, une brillance au-delà de 4 dB.
ECART_TEMPO = 0.04
ECART_VOLUME_LU = 3.0
ECART_BRILLANCE_DB = 4.0
# Sous ce score (0 à 100), les curseurs conseillés serrent la prise sur le Style : Style Influence +10, Weirdness -10.
SCORE_RESSERRER = 60
_TEMPO_STYLE = re.compile(r"\b\d{2,3}\s*BPM\b", re.IGNORECASE)
_TONALITE_STYLE = re.compile(r"\b[A-G][#b]?\s+(?:major|minor)\b", re.IGNORECASE)


def _suite(fiche: dict[str, Any]) -> list[str]:
    """Étiquettes des sections, répétitions consécutives fusionnées : la forme du morceau."""
    suite: list[str] = []
    for section in fiche.get("sections", []):
        if not suite or suite[-1] != section["etiquette"]:
            suite.append(section["etiquette"])
    return suite


def _levenshtein(a: list[str], b: list[str]) -> int:
    precedente = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        courante = [i]
        for j, y in enumerate(b, 1):
            courante.append(min(precedente[j] + 1, courante[j - 1] + 1, precedente[j - 1] + (x != y)))
        precedente = courante
    return precedente[-1]


def _cosinus(a: list[float] | None, b: list[float] | None) -> float | None:
    if not a or not b or len(a) != len(b):
        return None
    produit = sum(x * y for x, y in zip(a, b, strict=True))
    normes = (sum(x * x for x in a) ** 0.5) * (sum(y * y for y in b) ** 0.5)
    return round(produit / normes, 4) if normes else None


def _quintes(a: int, b: int) -> int:
    """Distance sur le cycle des quintes entre deux toniques (0 à 6)."""
    ecart = (a * 7 - b * 7) % 12
    return min(ecart, 12 - ecart)


def _ajouter_mots(texte: str, mots: list[str], *, en_tete: bool) -> str:
    morceaux = [m.strip() for m in texte.split(",") if m.strip()]
    presents = {m.lower() for m in morceaux}
    nouveaux = list(dict.fromkeys(m for m in mots if m.lower() not in presents))
    return ", ".join([*nouveaux, *morceaux] if en_tete else [*morceaux, *nouveaux])


def _borner(texte: str, limite: int) -> str:
    """Coupe à la dernière virgule avant la limite : Suno lit d'abord les premiers mots."""
    if len(texte) <= limite:
        return texte
    return texte[:limite].rsplit(",", 1)[0].strip()


def comparer(
    reference: dict[str, Any], prise: dict[str, Any], proposition: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Écarts entre une prise Suno et le morceau qu'elle imite (deux fiches d'écoute), score de 0 à 100, suggestions
    pour Style, Exclude, paroles et curseurs, et, si la proposition qui a produit la prise est donnée, cette proposition
    corrigée et validée."""
    ecarts: dict[str, Any] = {}
    suggestions: list[dict[str, str]] = []
    notes: dict[str, float] = {}

    def suggerer(champ: str, action: str, texte: str, raison: str) -> None:
        suggestions.append({"champ": champ, "action": action, "texte": texte, "raison": raison})

    # Tempo : un double ou une moitié est la même pulsation comptée autrement, pas une erreur.
    bpm_r, bpm_p = reference["tempo"].get("bpm"), prise["tempo"].get("bpm")
    if bpm_r and bpm_p:
        rapport = bpm_p / bpm_r
        relation = "double" if abs(rapport - 2) < 0.08 else "moitie" if abs(rapport - 0.5) < 0.02 else None
        ecart = abs(bpm_p - bpm_r) / bpm_r
        ecarts["tempo"] = {"reference": bpm_r, "prise": bpm_p, "ecart_pct": round(100 * (bpm_p - bpm_r) / bpm_r, 1)}
        if relation:
            ecarts["tempo"]["relation"] = relation
        notes["tempo"] = 1.0 if relation else max(0.0, 1 - ecart / 0.2)
        if ecart > ECART_TEMPO and not relation:
            suggerer(
                "style",
                "preciser",
                mots_tempo(bpm_r, reference["tempo"].get("mesure")) or f"{round(bpm_r)} BPM",
                f"la prise tourne à {round(bpm_p)} BPM, la référence à {round(bpm_r)}",
            )
    # Tonalité et mode ; la relative (même armure) compte à moitié.
    t_r, t_p = reference["tonalite"], prise["tonalite"]
    tonique_r, tonique_p = classe(t_r["tonique"]), classe(t_p["tonique"])
    identique = (tonique_r, t_r["mode"]) == (tonique_p, t_p["mode"])
    relative = t_r["mode"] != t_p["mode"] and tonique_p == (tonique_r + (9 if t_r["mode"] == "major" else 3)) % 12
    ecarts["tonalite"] = {
        "reference": t_r["suno"],
        "prise": t_p["suno"],
        "identique": identique,
        "relative": relative,
        "quintes": _quintes(tonique_r, tonique_p),
    }
    notes["tonalite"] = 1.0 if identique else 0.7 if relative else max(0.0, 1 - _quintes(tonique_r, tonique_p) / 6)
    if not identique:
        suggerer("style", "preciser", t_r["suno"], f"la prise est en {t_p['suno']}")
    # Mesure.
    m_r, m_p = reference["tempo"].get("mesure"), prise["tempo"].get("mesure")
    if m_r and m_p and m_r != m_p:
        ecarts["mesure"] = {"reference": m_r, "prise": m_p}
        suggerer("style", "ajouter", f"{m_r} time", f"la prise est en {m_p}")
    # Structure : forme (distance d'édition) et nombre de sections de chaque sorte.
    forme_r, forme_p = _suite(reference), _suite(prise)
    similarite = 1 - _levenshtein(forme_r, forme_p) / max(len(forme_r), len(forme_p), 1)
    ecarts["structure"] = {"reference": forme_r, "prise": forme_p, "similarite": round(similarite, 3)}
    notes["structure"] = similarite
    for etiquette in dict.fromkeys(forme_r + forme_p):
        n_r, n_p = forme_r.count(etiquette), forme_p.count(etiquette)
        balise = SECTIONS.get(etiquette, (etiquette, f"[{etiquette.title()}]"))[1]
        if n_r > n_p:
            suggerer("paroles", "ajouter", balise, f"la référence en compte {n_r}, la prise {n_p}")
        elif n_p > n_r:
            suggerer("paroles", "retirer", balise, f"la prise en compte {n_p}, la référence {n_r}")
    # Voix : présence et genre.
    v_r, v_p = reference["voix"], prise["voix"]
    if v_r.get("presente") and not v_p.get("presente"):
        suggerer("style", "retirer", "instrumental", "la référence est chantée, la prise instrumentale")
    elif v_p.get("presente") and not v_r.get("presente"):
        suggerer("exclure", "ajouter", "vocals", "la référence est instrumentale, la prise chantée")
    genre_r, genre_p = v_r.get("voix_probable"), v_p.get("voix_probable")
    if genre_r and genre_p and genre_r != genre_p:
        voulue, autre = ("male vocals", "female vocals") if genre_r == "masculine" else ("female vocals", "male vocals")
        ecarts["voix"] = {"reference": genre_r, "prise": genre_p}
        suggerer("style", "ajouter", voulue, "la voix de la prise n'est pas celle de la référence")
        suggerer("exclure", "ajouter", autre, "écarter la voix entendue dans la prise")
    # Genres, ambiances, instruments étiquetés.
    for rubrique in ("genres", "ambiances", "instruments"):
        mots_r = reference["vocabulaire_suno"].get(rubrique) or []
        mots_p = prise["vocabulaire_suno"].get(rubrique) or []
        if not mots_r:
            continue
        manquants = [m for m in mots_r if m not in mots_p]
        en_trop = [m for m in mots_p if m not in mots_r]
        ecarts[rubrique] = {"reference": mots_r, "prise": mots_p, "manquants": manquants, "en_trop": en_trop}
        notes[rubrique] = len(set(mots_r) & set(mots_p)) / len(set(mots_r) | set(mots_p))
        for mot in manquants:
            suggerer("style", "ajouter", mot, f"{rubrique} : présent dans la référence, absent de la prise")
        if rubrique != "ambiances":
            for mot in en_trop:
                suggerer("exclure", "ajouter", mot, f"{rubrique} : présent dans la prise, absent de la référence")
    # Mixage : volume perçu et brillance.
    x_r, x_p = reference["mixage"], prise["mixage"]
    if x_r.get("lufs_integre") is not None and x_p.get("lufs_integre") is not None:
        ecart_lu = x_p["lufs_integre"] - x_r["lufs_integre"]
        ecarts["volume_lu"] = round(ecart_lu, 1)
        if abs(ecart_lu) > ECART_VOLUME_LU:
            texte = "dynamic, natural-sounding production" if ecart_lu > 0 else "loud, compressed modern master"
            plus = "forte" if ecart_lu > 0 else "faible"
            suggerer("style", "ajouter", texte, f"la prise est plus {plus} de {abs(round(ecart_lu, 1))} LU")
    if x_r.get("brillance_db") is not None and x_p.get("brillance_db") is not None:
        ecart_db = x_p["brillance_db"] - x_r["brillance_db"]
        ecarts["brillance_db"] = round(ecart_db, 1)
        if abs(ecart_db) > ECART_BRILLANCE_DB:
            texte = "warm, darker mix" if ecart_db > 0 else "bright, crisp mix"
            suggerer("style", "ajouter", texte, "la prise est plus " + ("brillante" if ecart_db > 0 else "sombre"))
    # Similarité de style : plongements moyens de CLAP, à défaut de Discogs-EffNet (cosinus ; 0,95 et plus : même
    # famille de son).
    for rubrique in ("clap", "etiquettes"):
        cosinus = _cosinus(
            (reference.get(rubrique) or {}).get("plongement"), (prise.get(rubrique) or {}).get("plongement")
        )
        if cosinus is not None:
            ecarts["similarite_style"] = cosinus
            ecarts["similarite_source"] = "clap" if rubrique == "clap" else "discogs_effnet"
            notes["style"] = min(1.0, max(0.0, (cosinus - 0.5) / 0.45))
            break
    score = round(100 * sum(notes.values()) / len(notes)) if notes else None
    resultat: dict[str, Any] = {
        "score": score,
        "notes": {nom: round(valeur, 3) for nom, valeur in notes.items()},
        "ecarts": ecarts,
        "suggestions": suggestions,
    }
    if proposition is not None:
        resultat["proposition_corrigee"] = corriger(proposition, suggestions, score)
    return resultat


def corriger(proposition: dict[str, Any], suggestions: list[dict[str, str]], score: int | None) -> dict[str, Any]:
    """Applique les suggestions d'une comparaison à la proposition qui a produit la prise : mots ajoutés en tête du
    Style (ils pèsent le plus), tempo et tonalité remplacés, mots retirés, Exclude complété, curseurs resserrés sous
    `SCORE_RESSERRER`. Les balises de paroles restent à placer à la main : elles sont rendues à part."""
    style, exclure = proposition.get("style") or "", proposition.get("exclure") or ""
    for suggestion in suggestions:
        if suggestion["champ"] != "style":
            continue
        texte = suggestion["texte"]
        if suggestion["action"] == "preciser":
            motif = _TEMPO_STYLE if _TEMPO_STYLE.search(texte) else _TONALITE_STYLE
            if motif.search(style):
                # Seule la valeur change (« 120 BPM » → « 92 BPM ») ; l'allure éventuelle reste à sa place.
                style = motif.sub(motif.search(texte).group(0), style, count=1)
            else:
                style = _ajouter_mots(style, [texte], en_tete=False)
        elif suggestion["action"] == "retirer":
            style = ", ".join(m.strip() for m in style.split(",") if m.strip() and m.strip().lower() != texte.lower())
    ajouts = [s["texte"] for s in suggestions if s["champ"] == "style" and s["action"] == "ajouter"]
    style = _borner(_ajouter_mots(style, ajouts, en_tete=True), LIMITE_STYLE)
    retraits = [s["texte"] for s in suggestions if s["champ"] == "exclure"]
    exclure = _borner(_ajouter_mots(exclure, retraits, en_tete=False), LIMITE_EXCLURE)
    weirdness, influence = proposition.get("weirdness"), proposition.get("style_influence")
    variety, genre_voix = proposition.get("variety"), proposition.get("genre_voix")
    if score is not None and score < SCORE_RESSERRER:
        weirdness = max(0, (CURSEURS_CONSEILLES["weirdness"] if weirdness is None else weirdness) - 10)
        influence = min(100, (CURSEURS_CONSEILLES["style_influence"] if influence is None else influence) + 10)
        # Une prise éloignée : Suno ne réécrit plus le Style.
        variety = 0
    # La voix de la prise n'est pas celle de la référence : Vocal Gender prend celle que le Style demande désormais.
    for ajout in ajouts:
        if ajout in ("male vocals", "female vocals"):
            genre_voix = ajout.split()[0]
    paroles = proposition.get("paroles") or ""
    return {
        "style": style,
        "paroles": paroles,
        "exclure": exclure,
        "weirdness": weirdness,
        "style_influence": influence,
        "variety": variety,
        "genre_voix": genre_voix,
        "balises_a_revoir": [s for s in suggestions if s["champ"] == "paroles"],
        "validation": valider(
            style=style,
            paroles=paroles,
            exclure=exclure,
            weirdness=weirdness,
            style_influence=influence,
            variety=variety,
            genre_voix=genre_voix,
        ),
    }
