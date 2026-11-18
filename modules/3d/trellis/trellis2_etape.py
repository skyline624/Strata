"""Pilote TRELLIS.2 : une image → un modèle 3D texturé (GLB), ou un maillage texturé d'après une image, dans un
processus neuf.

    <environnement trellis2>/bin/python -m sequences.moteurs.trellis2_etape --dossier runtime/taches/<id>

Exécuté par l'environnement séparé de TRELLIS.2 (torch 2.8, extensions CUDA compilées) : ce fichier
n'importe que la bibliothèque standard au chargement, puis torch, trellis2 et o_voxel dans les fonctions.
Le module `sequences.modules.trois_d` l'importe pour partager ses constantes, sans rien charger de lourd.

Le dossier contient `etape.json` (demande et chemins absolus des poids, écrit par l'exécuteur) ; son champ `mode`
vaut `texturage` pour texturer un maillage existant (`Trellis2TexturingPipeline`), sinon l'image devient un modèle.
Le pilote écrit `pipeline.json` (configuration exacte, entièrement locale), `apercu.png` (image conditionnant la
génération, fond retiré), `modele.glb`, `progression.json` et `mesures-generation.json` ; en cas d'échec,
`erreur.json` (erreur structurée) avant un code de sortie non nul. Chaque sortie est écrite dans un fichier
temporaire puis renommée. Une seule génération par processus : TRELLIS.2 ne rend pas toute sa mémoire.

Mémoire : seuls les modèles de la résolution demandée sont chargés (environ 14 Go pour 1024_cascade), tous
sur le GPU où ils restent jusqu'au décodage (`low_vram` désactivé : la RAM ne garde que le maillage) ; les
intermédiaires sont libérés entre les étapes. Mesuré en 1024_cascade : 18,7 Go de VRAM, 15,7 Go de RAM au
chargement, contre 4 Go et 21,5 Go quand les modèles attendaient en RAM.

Texturage : quatre modèles seulement (encodeur de forme, flux et décodeur de texture, à 512 ou 1024), tous sur le
GPU ; la VRAM n'en a pas été mesurée. Le maillage garde sa topologie (aucune décimation) : ses faces sont
dépliées de nouveau (CuMesh), puis le résultat est centré et ramené à une boîte de côté 1. Le maillage d'entrée est
lu en Y vers le haut, comme un GLB (convention des exports de TRELLIS.2).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

ETAPE = "etape.json"
CONFIGURATION = "pipeline.json"
SORTIE_GLB = "modele.glb"
APERCU = "apercu.png"
PROGRESSION = "progression.json"
MESURES = "mesures-generation.json"

# Modèles chargés pour chaque type de pipeline de TRELLIS.2 (les autres ne quittent pas le disque).
_COMMUNS = ("sparse_structure_flow_model", "sparse_structure_decoder", "shape_slat_decoder", "tex_slat_decoder")
MODELES_PAR_RESOLUTION: dict[str, tuple[str, ...]] = {
    "512": (*_COMMUNS, "shape_slat_flow_model_512", "tex_slat_flow_model_512"),
    "1024": (*_COMMUNS, "shape_slat_flow_model_1024", "tex_slat_flow_model_1024"),
    "1024_cascade": (*_COMMUNS, "shape_slat_flow_model_512", "shape_slat_flow_model_1024", "tex_slat_flow_model_1024"),
    "1536_cascade": (*_COMMUNS, "shape_slat_flow_model_512", "shape_slat_flow_model_1024", "tex_slat_flow_model_1024"),
}
# Résolution de la structure creuse échantillonnée, puis résolution cible de la cascade.
_STRUCTURE = {"512": 32, "1024": 64, "1024_cascade": 32, "1536_cascade": 32}
_CASCADE = {"1024_cascade": 1024, "1536_cascade": 1536}
# Borne de jetons de la cascade (valeur amont) : au-delà, la résolution est réduite par paliers de 128.
JETONS_MAX = 49152
# Limite de nvdiffrast pour la cuisson des textures.
FACES_MAX = 16_777_216
ETAPES = ("chargement", "preparation", "conditionnement", "structure", "forme", "texture", "decodage", "export")

# Texturage d'un maillage existant : modèles chargés (`texturing_pipeline.json`) selon la résolution, étapes, limite.
_TEXTURAGE = ("shape_slat_encoder", "tex_slat_decoder")
MODELES_TEXTURAGE: dict[str, tuple[str, ...]] = {
    "512": (*_TEXTURAGE, "tex_slat_flow_model_512"),
    "1024": (*_TEXTURAGE, "tex_slat_flow_model_1024"),
}
ETAPES_TEXTURAGE = ("chargement", "preparation", "conditionnement", "encodage", "texture", "decodage", "export")
# Faces du maillage d'entrée : le plus gros que le studio produise (cible de simplification maximale). Au-delà, le
# dépliage UV et la grille de voxels ne sont plus garantis ; valeur prudente, non mesurée.
FACES_ENTREE_MAX = 1_000_000
FORMATS_MAILLAGE = (".glb", ".ply", ".obj")

VARIABLES = {
    "ATTN_BACKEND": "flash_attn",
    "SPARSE_ATTN_BACKEND": "flash_attn",
    "SPARSE_CONV_BACKEND": "flex_gemm",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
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


def ecrire_json(chemin: Path, contenu: dict) -> None:
    temporaire = chemin.with_name(f".{chemin.name}.partiel")
    temporaire.write_text(json.dumps(contenu, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    temporaire.replace(chemin)


def configuration_pipeline(etape: dict, dossier: Path) -> dict:
    """Configuration TRELLIS.2 entièrement locale, dérivée du `pipeline.json` amont épinglé (ou, pour le texturage,
    de `texturing_pipeline.json`).

    Les modèles sont désignés relativement au dossier de la tâche (TRELLIS.2 les cherche sous
    `<dossier>/<chemin>`), le détourage et l'encodeur d'image par leur dossier local : aucun accès réseau.
    """
    texturage = etape.get("mode") == "texturage"
    amont = json.loads(Path(etape["pipeline_amont"]).read_text("utf-8"))["args"]
    cles = (MODELES_TEXTURAGE if texturage else MODELES_PAR_RESOLUTION)[etape["resolution"]]
    args = {
        **amont,
        "models": {cle: os.path.relpath(etape["modeles"][cle], dossier) for cle in cles},
        "image_cond_model": {**amont["image_cond_model"], "args": {"model_name": etape["encodeur_image"]}},
        "rembg_model": {"name": "BiRefNet", "args": {"model_name": etape["detourage"]}},
        "low_vram": False,
    }
    if texturage:
        return {"name": "Trellis2TexturingPipeline", "args": args}
    return {"name": "Trellis2ImageTo3DPipeline", "args": {**args, "default_pipeline_type": etape["resolution"]}}


class Suivi:
    """Progression par étape et mesures (durées, pics de VRAM et de RAM)."""

    def __init__(self, dossier: Path, etapes: tuple[str, ...] = ETAPES) -> None:
        self._dossier = dossier
        self._etapes = etapes
        self._debut = time.monotonic()
        self._courante: str | None = None
        self._depuis = self._debut
        self.mesures: dict[str, Any] = {"etapes": {}}

    def etape(self, nom: str) -> None:
        self._clore()
        self._courante, self._depuis = nom, time.monotonic()
        pas = self._etapes.index(nom)
        ecrire_json(self._dossier / PROGRESSION, {"pas": pas, "total": len(self._etapes), "etape": nom})

    def _clore(self) -> None:
        if self._courante is None:
            return
        import resource

        import torch

        mesure = {
            "duree_s": round(time.monotonic() - self._depuis, 2),
            "rss_max_mio": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
        }
        if torch.cuda.is_available():
            mesure["vram_pic_mio"] = torch.cuda.max_memory_allocated() // 2**20
            mesure["vram_reservee_pic_mio"] = torch.cuda.max_memory_reserved() // 2**20
            torch.cuda.reset_peak_memory_stats()
        self.mesures["etapes"][self._courante] = mesure
        self._courante = None

    def terminer(self) -> dict[str, Any]:
        self._clore()
        ecrire_json(self._dossier / PROGRESSION, {"pas": len(self._etapes), "total": len(self._etapes), "etape": "fin"})
        self.mesures["duree_s"] = round(time.monotonic() - self._debut, 2)
        return self.mesures


def _liberer() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def retirer_modeles_d_echantillonnage(modeles: dict) -> None:
    """Retire du pipeline les modèles d'échantillonnage (`*_flow_model*`) : seuls les décodeurs servent ensuite.

    Le décodeur de texture est l'étape la plus gourmande ; avec les modèles d'échantillonnage encore sur la carte,
    il faisait décrocher le pilote CUDA sous WSL (« device not ready »). Sans eux, la carte n'occupe plus que
    5,3 Gio au début du décodage (essai du 5 octobre 2026).
    """
    for cle in [cle for cle in modeles if "flow_model" in cle]:
        del modeles[cle]


# --- Plusieurs vues -----------------------------------------------------------------------------------------
#
# À chaque pas des trois échantillonnages (structure, forme, texture), le modèle est évalué une fois par vue, puis
# les prédictions sont mélangées voxel par voxel : chaque voxel suit surtout la vue tournée vers lui. Méthode du
# FlowEulerMultiViewSampler de visualbruno/ComfyUI-Trellis2 (licence MIT, © 2025 visualbruno), réécrite ici sans
# ses réglages empiriques.

TEMPERATURE_VUES = 2.0


class Vues:
    """Conditions de plusieurs vues ({nom: {"cond", "neg_cond"}}), passées à la place d'une condition unique."""

    def __init__(self, conditions: dict) -> None:
        self.conditions = conditions


def orientation_des_vues(voxels) -> dict[str, tuple[int, int, int]]:
    """Direction de chaque vue dans la grille de TRELLIS.2, mesurée sur une structure tirée de la seule face.

    Le haut est +z. La longueur est le plus long des axes x et y ; l'avant en est l'extrémité la plus basse (capot,
    museau), l'arrière la plus haute (à hauteur égale, l'avant est vers +axe). Le flanc gauche s'en déduit :
    haut × avant.
    """
    points = [tuple(point) for point in voxels]
    etendues = [max(p[axe] for p in points) - min(p[axe] for p in points) for axe in (0, 1)]
    axe = 0 if etendues[0] > etendues[1] else 1
    debut, fin = min(p[axe] for p in points), max(p[axe] for p in points)
    quart = (fin - debut) / 4
    haut_debut = max(p[2] for p in points if p[axe] <= debut + quart)
    haut_fin = max(p[2] for p in points if p[axe] >= fin - quart)
    avant = [0, 0, 0]
    avant[axe] = -1 if haut_debut < haut_fin else 1
    face = tuple(avant)
    gauche = (-face[1], face[0], 0)
    return {
        "face": face,
        "arriere": tuple(-v for v in face),
        "gauche": gauche,
        "droite": tuple(-v for v in gauche),
    }


def poids_des_vues(positions, directions, temperature: float = TEMPERATURE_VUES):
    """Poids (positions × vues) : softmax de l'alignement de chaque position, ramenée dans [-1, 1], sur chaque vue."""
    import torch

    sens = torch.tensor(directions, dtype=positions.dtype, device=positions.device)
    return torch.softmax(temperature * positions @ sens.T, dim=1)


def melanger_les_vues(echantillonneur, directions: dict) -> None:
    """Fait évaluer le modèle par vue à chaque pas, puis mélanger ; une condition simple passe telle quelle."""
    import torch

    origine = echantillonneur._inference_model

    def inference(model, x_t, t, cond=None, **kwargs):
        if not isinstance(cond, Vues):
            return origine(model, x_t, t, cond, **kwargs)
        kwargs.pop("neg_cond", None)
        noms = list(cond.conditions)
        predictions = [
            origine(model, x_t, t, cond.conditions[nom]["cond"], neg_cond=cond.conditions[nom]["neg_cond"], **kwargs)
            for nom in noms
        ]
        sens = [directions[nom] for nom in noms]
        if hasattr(x_t, "coords"):
            # Voxels creux : position relative à la boîte englobante de l'objet.
            coords = x_t.coords[:, 1:].float()
            mini, maxi = coords.min(0).values, coords.max(0).values
            poids = poids_des_vues((coords - (mini + maxi) / 2) / ((maxi - mini) / 2).clamp_min(1), sens)
            feats = sum(p.feats * poids[:, i : i + 1].to(p.feats.dtype) for i, p in enumerate(predictions))
            return predictions[0].replace(feats)
        # Grille dense (structure) : position dans la grille entière.
        d, h, w = x_t.shape[2:]
        axes = [torch.linspace(-1, 1, n, device=x_t.device) for n in (d, h, w)]
        grille = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        poids = poids_des_vues(grille, sens).T.reshape(len(noms), 1, 1, d, h, w)
        return sum(p * poids[i].to(p.dtype) for i, p in enumerate(predictions))

    echantillonneur._inference_model = inference


def completer_par_symetrie(vues: dict) -> dict:
    """Crée en miroir le flanc manquant d'un objet symétrique : son flanc gauche vu en miroir est son flanc droit."""
    from PIL import ImageOps

    completes = dict(vues)
    for donne, manquant in (("gauche", "droite"), ("droite", "gauche")):
        if donne in vues and manquant not in vues:
            completes[manquant] = ImageOps.mirror(vues[donne])
    return completes


def _preparer(pipeline, image, retirer_fond: bool):
    """Image prête pour TRELLIS.2 : détourée (BiRefNet), ou telle quelle en RVB."""
    return pipeline.preprocess_image(sans_fausse_transparence(image)) if retirer_fond else image.convert("RGB")


def _charger_image(chemin: str):
    from PIL import Image

    with Image.open(chemin) as image:
        image.load()
        return image.copy()


# Seuil du masque d'objet de TRELLIS.2 (preprocess_image), et part minimale de pixels sous ce seuil pour qu'un
# canal alpha soit un vrai détourage.
SEUIL_ALPHA_OBJET = 0.8 * 255
PART_TRANSPARENTE_MIN = 0.01


def sans_fausse_transparence(image):
    """Ramène en RVB un RGBA dont l'alpha n'est pas un détourage, pour qu'il passe par BiRefNet.

    TRELLIS.2 utilise tel quel tout alpha qui n'est pas uniformément opaque. Or un RGBA quasi opaque (celui de
    Qwen-Image va de 253 à 255) garde alors son fond, reconstruit en plancher sous l'objet.
    """
    if image.mode != "RGBA":
        return image
    import numpy as np

    alpha = np.asarray(image.getchannel("A"))
    if (alpha < SEUIL_ALPHA_OBJET).mean() >= PART_TRANSPARENTE_MIN:
        return image
    return image.convert("RGB")


def generer(dossier: Path) -> dict[str, Any]:
    """Enchaîne les étapes de `Trellis2ImageTo3DPipeline.run`, en libérant la mémoire entre chacune."""
    etape = json.loads((dossier / ETAPE).read_text("utf-8"))
    resolution = etape["resolution"]
    if resolution not in MODELES_PAR_RESOLUTION:
        raise ErreurEtape("resolution_invalide", "Type de pipeline inconnu.", details={"resolution": resolution})
    for nom, valeur in VARIABLES.items():
        os.environ.setdefault(nom, valeur)
    suivi = Suivi(dossier)

    suivi.etape("chargement")
    try:
        import o_voxel
        import torch
        from trellis2.pipelines import Trellis2ImageTo3DPipeline
    except ImportError as erreur:
        raise ErreurEtape(
            "environnement_trellis2_incomplet",
            "L'environnement de TRELLIS.2 est incomplet.",
            details={"module": getattr(erreur, "name", None), "message": str(erreur)},
            action="executer_scripts_installer_trellis2",
        ) from erreur
    if not torch.cuda.is_available():
        raise ErreurEtape("gpu_indisponible", "Aucune carte graphique CUDA n'est disponible.", reessayable=True)
    ecrire_json(dossier / CONFIGURATION, configuration_pipeline(etape, dossier))
    pipeline = Trellis2ImageTo3DPipeline.from_pretrained(str(dossier), CONFIGURATION)
    pipeline.cuda()  # tous les modèles montent sur le GPU et y restent jusqu'au décodage
    image = _charger_image(etape["image"])
    autres = {nom: _charger_image(chemin) for nom, chemin in etape.get("autres_vues", {}).items()}
    if etape.get("symetrique"):
        autres = completer_par_symetrie(autres)

    with torch.no_grad():
        suivi.etape("preparation")
        image = _preparer(pipeline, image, etape["retirer_fond"])
        autres = {nom: _preparer(pipeline, vue, etape["retirer_fond"]) for nom, vue in autres.items()}
        apercu_temporaire = dossier / f".{APERCU}.partiel"
        image.save(apercu_temporaire, format="PNG")
        apercu_temporaire.replace(dossier / APERCU)

        suivi.etape("conditionnement")
        torch.manual_seed(etape["graine"])
        cond_512 = pipeline.get_cond([image], 512)
        cond_1024 = pipeline.get_cond([image], 1024) if resolution != "512" else None
        conds_512 = {nom: pipeline.get_cond([vue], 512) for nom, vue in autres.items()}
        conds_1024 = {nom: pipeline.get_cond([vue], 1024) for nom, vue in autres.items()} if cond_1024 else {}
        _liberer()

        suivi.etape("structure")
        if autres:
            # L'orientation de l'objet dans la grille se mesure sur une structure tirée de la seule face.
            seule = pipeline.sample_sparse_structure(cond_512, _STRUCTURE[resolution], 1, {})
            directions = orientation_des_vues(seule[:, 1:].tolist())
            suivi.mesures["vues"] = {"noms": ["face", *autres], "directions": directions}
            del seule
            for echantillonneur in (
                pipeline.sparse_structure_sampler,
                pipeline.shape_slat_sampler,
                pipeline.tex_slat_sampler,
            ):
                melanger_les_vues(echantillonneur, directions)
            cond_512 = {"cond": Vues({"face": cond_512, **conds_512}), "neg_cond": None}
            if cond_1024 is not None:
                cond_1024 = {"cond": Vues({"face": cond_1024, **conds_1024}), "neg_cond": None}
        del conds_512, conds_1024
        coords = pipeline.sample_sparse_structure(cond_512, _STRUCTURE[resolution], 1, {})
        _liberer()

        suivi.etape("forme")
        modeles = pipeline.models
        if resolution in _CASCADE:
            forme, finale = pipeline.sample_shape_slat_cascade(
                cond_512,
                cond_1024,
                modeles["shape_slat_flow_model_512"],
                modeles["shape_slat_flow_model_1024"],
                512,
                _CASCADE[resolution],
                coords,
                {},
                JETONS_MAX,
            )
        else:
            cond = cond_512 if resolution == "512" else cond_1024
            forme = pipeline.sample_shape_slat(cond, modeles[f"shape_slat_flow_model_{resolution}"], coords, {})
            finale = int(resolution)
        cond_texture = cond_512 if resolution == "512" else cond_1024
        del coords, cond_512, cond_1024
        _liberer()

        suivi.etape("texture")
        texture_modele = modeles["tex_slat_flow_model_512" if resolution == "512" else "tex_slat_flow_model_1024"]
        texture = pipeline.sample_tex_slat(cond_texture, texture_modele, forme, {})
        del cond_texture, texture_modele
        retirer_modeles_d_echantillonnage(modeles)
        _liberer()

        suivi.etape("decodage")
        maillage = pipeline.decode_latent(forme, texture, finale)[0]
        del forme, texture
        disposition = pipeline.pbr_attr_layout
        # Les décodeurs (plusieurs Gio de RAM) ne servent plus : l'export n'a besoin que du maillage.
        del pipeline, modeles
        _liberer()
        maillage.simplify(FACES_MAX)
        suivi.mesures["resolution_effective"] = finale
        suivi.mesures["maillage_brut"] = {"sommets": len(maillage.vertices), "faces": len(maillage.faces)}

        suivi.etape("export")
        glb = o_voxel.postprocess.to_glb(
            vertices=maillage.vertices,
            faces=maillage.faces,
            attr_volume=maillage.attrs,
            coords=maillage.coords,
            attr_layout=disposition,
            grid_size=finale,
            aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            decimation_target=etape["decimation"],
            texture_size=etape["taille_texture"],
            remesh=True,
            remesh_band=1,
            remesh_project=0,
        )
        temporaire = dossier / f".{SORTIE_GLB}.partiel"
        glb.export(str(temporaire), file_type="glb", extension_webp=True)
        temporaire.replace(dossier / SORTIE_GLB)
    return suivi.terminer()


def charger_maillage(chemin: str) -> tuple[Any, dict[str, int]]:
    """Maillage d'entrée en une seule géométrie, sans fusion de sommets ; refuse l'illisible, le vide, le trop dense."""
    import numpy as np
    import trimesh

    try:
        maillage = trimesh.load(chemin, force="mesh", process=False)
    except Exception as erreur:  # noqa: BLE001 - tout format ou contenu non pris en charge par trimesh
        raise ErreurEtape(
            "maillage_illisible",
            "Ce maillage ne peut pas être lu (GLB compressé Draco ou meshopt, fichier tronqué ou invalide).",
            details={"message": str(erreur)},
            action="exporter_le_maillage_sans_compression",
        ) from erreur
    sommets, faces = len(getattr(maillage, "vertices", ())), len(getattr(maillage, "faces", ()))
    if not faces or not np.isfinite(maillage.vertices).all() or not (np.ptp(maillage.vertices, axis=0) > 0).any():
        raise ErreurEtape(
            "maillage_vide",
            "Ce maillage n'a aucune face utilisable (nuage de points, géométrie nulle ou coordonnées invalides).",
            details={"sommets": sommets, "faces": faces},
            action="fournir_un_maillage_avec_des_faces",
        )
    if faces > FACES_ENTREE_MAX:
        raise ErreurEtape(
            "maillage_trop_dense",
            f"Ce maillage a {faces} faces ; la limite est de {FACES_ENTREE_MAX} (le maillage n'est pas simplifié).",
            details={"faces": faces, "faces_max": FACES_ENTREE_MAX},
            action="simplifier_le_maillage",
        )
    return maillage, {"sommets": sommets, "faces": faces}


def texturer(dossier: Path) -> dict[str, Any]:
    """Enchaîne les étapes de `Trellis2TexturingPipeline.run`, en libérant la mémoire entre chacune."""
    etape = json.loads((dossier / ETAPE).read_text("utf-8"))
    resolution = etape["resolution"]
    if resolution not in MODELES_TEXTURAGE:
        raise ErreurEtape(
            "resolution_invalide",
            "Le texturage se fait à 512 ou 1024.",
            details={"resolution": resolution, "acceptees": list(MODELES_TEXTURAGE)},
        )
    for nom, valeur in VARIABLES.items():
        os.environ.setdefault(nom, valeur)
    suivi = Suivi(dossier, ETAPES_TEXTURAGE)

    suivi.etape("chargement")
    try:
        import torch
        from trellis2.pipelines import Trellis2TexturingPipeline
    except ImportError as erreur:
        raise ErreurEtape(
            "environnement_trellis2_incomplet",
            "L'environnement de TRELLIS.2 est incomplet.",
            details={"module": getattr(erreur, "name", None), "message": str(erreur)},
            action="executer_scripts_installer_trellis2",
        ) from erreur
    if not torch.cuda.is_available():
        raise ErreurEtape("gpu_indisponible", "Aucune carte graphique CUDA n'est disponible.", reessayable=True)
    maillage, suivi.mesures["maillage_entree"] = charger_maillage(etape["maillage"])
    ecrire_json(dossier / CONFIGURATION, configuration_pipeline(etape, dossier))
    pipeline = Trellis2TexturingPipeline.from_pretrained(str(dossier), CONFIGURATION)
    pipeline.cuda()  # les quatre modèles montent sur le GPU et y restent jusqu'au décodage
    image = _charger_image(etape["image"])
    cote = int(resolution)

    with torch.no_grad():
        suivi.etape("preparation")
        image = _preparer(pipeline, image, etape["retirer_fond"])
        apercu_temporaire = dossier / f".{APERCU}.partiel"
        image.save(apercu_temporaire, format="PNG")
        apercu_temporaire.replace(dossier / APERCU)
        maillage = pipeline.preprocess_mesh(maillage)

        suivi.etape("conditionnement")
        torch.manual_seed(etape["graine"])
        cond = pipeline.get_cond([image], cote)
        _liberer()

        suivi.etape("encodage")
        forme = pipeline.encode_shape_slat(maillage, cote)
        _liberer()

        suivi.etape("texture")
        modele = pipeline.models[f"tex_slat_flow_model_{resolution}"]
        texture = pipeline.sample_tex_slat(cond, modele, forme)
        del cond, modele, forme
        retirer_modeles_d_echantillonnage(pipeline.models)
        _liberer()

        suivi.etape("decodage")
        voxels = pipeline.decode_tex_slat(texture)
        del texture
        # Seul le cuisage de la texture reste à faire : il n'a plus besoin des modèles.
        pipeline.models.clear()
        pipeline.image_cond_model = pipeline.rembg_model = None
        _liberer()

        suivi.etape("export")
        texture_finale = pipeline.postprocess_mesh(maillage, voxels, cote, etape["taille_texture"])
        suivi.mesures["resolution_effective"] = cote
        temporaire = dossier / f".{SORTIE_GLB}.partiel"
        texture_finale.export(str(temporaire), file_type="glb", extension_webp=True)
        temporaire.replace(dossier / SORTIE_GLB)
    return suivi.terminer()


def _erreur_inattendue(erreur: Exception, mode: str = "image") -> ErreurEtape:
    memoire = "out of memory" in str(erreur).lower() or type(erreur).__name__ == "OutOfMemoryError"
    if mode == "texturage":
        message = "ce maillage ou cette résolution" if memoire else "Le texturage TRELLIS.2 a échoué."
        action = "choisir_la_resolution_512_ou_un_maillage_plus_leger"
    else:
        message = "cette résolution" if memoire else "La génération TRELLIS.2 a échoué."
        action = "choisir_une_resolution_inferieure"
    return ErreurEtape(
        "memoire_gpu_insuffisante" if memoire else "etape_en_echec",
        f"La carte graphique manque de mémoire pour {message}." if memoire else message,
        details={"exception": type(erreur).__name__, "message": str(erreur), "trace": traceback.format_exc()},
        action=action if memoire else "consulter_le_journal",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dossier", type=Path, required=True)
    args = parser.parse_args(argv)
    mode = "image"
    try:
        mode = json.loads((args.dossier / ETAPE).read_text("utf-8")).get("mode", "image")
        mesures = (texturer if mode == "texturage" else generer)(args.dossier)
    except ErreurEtape as erreur:
        ecrire_json(args.dossier / "erreur.json", erreur.en_dict())
        return 2
    except Exception as erreur:  # noqa: BLE001 - tout échec d'étape doit laisser une erreur structurée
        ecrire_json(args.dossier / "erreur.json", _erreur_inattendue(erreur, mode).en_dict())
        return 1
    ecrire_json(args.dossier / MESURES, mesures)
    return 0


if __name__ == "__main__":
    sys.exit(main())
