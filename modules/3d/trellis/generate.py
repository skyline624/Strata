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
    args = parser.parse_args()
    with args.manifest.open("rb") as source:
        manifest = tomllib.load(source)
    def file(role):
        item = manifest["fichiers"][role]
        return args.weights / item["repertoire"] / item["nom"]
    common = manifest["communs"]
    models = pilote.MODELES_TEXTURAGE if args.mesh else pilote.MODELES_PAR_RESOLUTION
    config = {
        "mode": "texturage" if args.mesh else "image", "resolution": "512",
        "graine": 42, "decimation": 100000, "taille_texture": 1024, "retirer_fond": True,
        "image": str(args.image), "maillage": str(args.mesh) if args.mesh else None,
        "autres_vues": {}, "symetrique": False,
        "modeles": {key: str(file(manifest["modeles"][key]).with_suffix("")) for key in models["512"]},
        "pipeline_amont": str(file(common["pipeline_texturage" if args.mesh else "pipeline"])),
        "detourage": str(file(common["detourage"][0]).parent),
        "encodeur_image": str(file(common["encodeur_image"][0]).parent),
    }
    args.work.mkdir(parents=True, exist_ok=True)
    pilote.ecrire_json(args.work / pilote.ETAPE, config)
    return pilote.main(["--dossier", str(args.work)])


if __name__ == "__main__":
    raise SystemExit(main())
