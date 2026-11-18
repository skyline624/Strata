"""Exécute les étapes du pilote sur la carte attribuée, puis prépare la fiche Suno."""
import argparse
import json
import subprocess
import sys
import tomllib
from pathlib import Path

from sequences.domaine.ecoute import VOCABULAIRE_CLAP, construire_fiche
from sequences.redaction.suno import rediger


def analyse(audio, dossier, manifest, modeles, nom, lyrics=False):
    with manifest.open("rb") as source:
        roles = tomllib.load(source)["fichiers"]
    chemins = {k: modeles / f["repertoire"] / f["nom"] for k, f in roles.items()}
    def chemin(role):
        return str(chemins[role])
    tetes = ["genre", "ambiance", "instrument", "genre_voix", "voix_instrumental", "dansabilite"]
    poids = {
        **{k: chemin(k) for k in ("roformer_voix", "htdemucs", "htdemucs_6s")},
        "allin1": [chemin(k) for k in sorted(roles) if k.startswith("allin1_")],
        "clap": {"modele": chemin("clap_musique"), "roberta": str(chemins["roberta_config"].parent)},
        "essentia": {"effnet": chemin("essentia_effnet"), "tetes": {
            nom: {"modele": chemin("essentia_" + nom), "classes": chemin("essentia_" + nom + "_classes")}
            for nom in tetes}},
    }
    dossier.mkdir(parents=True, exist_ok=True)
    description = None
    if lyrics:
        with manifest.with_name("ecoute_music_flamingo.toml").open("rb") as source:
            role = tomllib.load(source)["fichiers"]["music_flamingo_config"]
        description = {"modele": "music_flamingo", "dossier": str(modeles / role["repertoire"])}
    (dossier / "etape.json").write_text(json.dumps({"audio": str(audio), "poids": poids,
        "vocabulaire_clap": VOCABULAIRE_CLAP, "description": description}), encoding="utf-8")
    for stage in (("separation", "analyse", "description") if lyrics else ("separation", "analyse")):
        subprocess.run([sys.executable, "-s", str(Path(__file__).with_name("ecoute_etape.py")),
                        stage, "--dossier", str(dossier)], check=True)
    def resultat(stage):
        return json.loads((dossier / (stage + ".json")).read_text(encoding="utf-8"))
    fiche = construire_fiche(source={"nom": nom}, separation=resultat("separation"), analyse=resultat("analyse"),
                             description=resultat("description") if lyrics else None)
    (dossier / "result.json").write_text(json.dumps({"fiche": fiche, "proposition": rediger(fiche),
        "lyrics": resultat("description").get("paroles", "") if lyrics else ""}), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("dossier", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("modeles", type=Path)
    parser.add_argument("nom")
    parser.add_argument("--lyrics", action="store_true")
    args = parser.parse_args()
    analyse(args.audio, args.dossier, args.manifest, args.modeles, args.nom, args.lyrics)
