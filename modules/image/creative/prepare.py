import json
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any
PROGRESSION = "progression.json"
CANDIDATS = "candidats.json"

def _ecrire(chemin: Path, contenu: Any) -> None:
    temporaire = chemin.with_name(f".{chemin.name}")
    temporaire.write_text(json.dumps(contenu, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    temporaire.replace(chemin)

def _progression(dossier: Path, pas: int, total: int) -> None:
    _ecrire(dossier / PROGRESSION, {"pas": pas, "total": max(total, 1)})

def analyser(dossier: Path, demande: dict[str, Any]) -> dict[str, Any]:
    from balayage import (
        OptionsBalayage,
        balayer_image,
        balayer_video,
        empreintes_references,
    )
    from visages import DetecteurOpenCV, regrouper, selection_variee

    options = OptionsBalayage(**demande.get("options", {}))
    options.valider()
    detecteur = DetecteurOpenCV(Path(demande["modeles_visages"]), tuiles=demande.get("tuiles", True))
    references = empreintes_references([Path(chemin) for chemin in demande["references"]], detecteur)
    sortie = dossier / "visages"
    candidats, couvertures = [], []
    sources = demande["sources"]
    for indice, source in enumerate(sources):
        chemin = Path(source["chemin"])
        if source["type"] == "image":
            candidats += balayer_image(source["id"], chemin, references, sortie / source["id"], options, detecteur)
            couvertures.append({"source_id": source["id"], "type": "image"})
        else:
            trouves, couverture = balayer_video(
                source["id"], chemin, references, sortie / source["id"], options, detecteur
            )
            candidats += trouves
            couvertures.append(couverture)
        _progression(dossier, indice + 1, len(sources))
    groupes = regrouper([candidat.empreinte for candidat in candidats], options.seuil_reconnu)
    candidats = [replace(candidat, groupe=groupe) for candidat, groupe in zip(candidats, groupes, strict=True)]
    candidats = selection_variee(candidats, demande.get("selection_max", 100))
    tailles: dict[int, int] = {}
    for candidat in candidats:
        tailles[candidat.groupe] = tailles.get(candidat.groupe, 0) + 1
    resultat = {
        "candidats": [asdict(candidat) for candidat in candidats],
        "couvertures": couvertures,
        "groupes": [{"groupe": groupe, "visages": nombre} for groupe, nombre in sorted(tailles.items())],
        "avec_references": bool(references),
        "detecteur": detecteur.provenance(),
    }
    _ecrire(dossier / CANDIDATS, resultat)
    return {"candidats": len(candidats), "sources": len(sources), "groupes": len(tailles)}

if __name__ == "__main__":
    work = Path(sys.argv[1])
    analyser(work, json.loads((work / "request.json").read_text(encoding="utf-8")))
