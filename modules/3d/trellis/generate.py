import argparse
import json
from pathlib import Path
import tomllib

import trellis2_etape as pilote


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--mesh", type=Path)
    parser.add_argument("--parametres", type=Path, help="JSON qui remplace les réglages par défaut de l'étape")
    args = parser.parse_args()
    with args.manifest.open("rb") as source:
        manifest = tomllib.load(source)
    def file(role):
        item = manifest["fichiers"][role]
        return args.weights / item["repertoire"] / item["nom"]
    common = manifest["communs"]
    models = pilote.MODELES_TEXTURAGE if args.mesh else pilote.MODELES_PAR_RESOLUTION
    reglages = {
        "resolution": "512", "graine": 42, "decimation": 100000, "taille_texture": 1024, "retirer_fond": True,
        "autres_vues": {}, "symetrique": False,
    }
    if args.parametres:
        demandes = json.loads(args.parametres.read_text("utf-8"))
        inconnus = sorted(set(demandes) - set(reglages))
        if inconnus:
            parser.error(f"réglages inconnus : {', '.join(inconnus)}")
        reglages.update(demandes)
    if reglages["resolution"] not in models:
        parser.error(f"résolution inconnue : {reglages['resolution']}")
    config = {
        **reglages,
        "mode": "texturage" if args.mesh else "image",
        "image": str(args.image), "maillage": str(args.mesh) if args.mesh else None,
        "modeles": {key: str(file(manifest["modeles"][key]).with_suffix("")) for key in models[reglages["resolution"]]},
        "pipeline_amont": str(file(common["pipeline_texturage" if args.mesh else "pipeline"])),
        "detourage": str(file(common["detourage"][0]).parent),
        "encodeur_image": str(file(common["encodeur_image"][0]).parent),
    }
    args.work.mkdir(parents=True, exist_ok=True)
    pilote.ecrire_json(args.work / pilote.ETAPE, config)
    return pilote.main(["--dossier", str(args.work)])


if __name__ == "__main__":
    raise SystemExit(main())
