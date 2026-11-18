"""Balayage des sources d'un LoRA : trouve les visages d'une personne dans des vidéos et des images.

Algorithme repris de studio-creation. Une sonde d'image toutes les 0,5 s détecte les coupes par
histogramme ; les visages sont cherchés toutes les 2 s, à chaque coupe, et plus finement juste après
un visage incertain. La lecture passe par FFmpeg, séquentiellement, sans retour en arrière.
"""

from __future__ import annotations

import hashlib
import math
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from erreurs import ErreurMetier
from medias import sonder
from visages import (
    SEUIL_RECONNU,
    CandidatBrut,
    Detecteur,
    ObservationVisage,
    SuiviPlan,
    empreinte_perceptuelle,
    identifier,
)

Progression = Callable[[dict[str, Any]], None]


@dataclass(frozen=True, slots=True)
class OptionsBalayage:
    type_sujet: Literal["reel", "jeu"] = "reel"
    debut_s: float = 0.0
    fin_s: float | None = None
    pas_sonde_s: float = 0.5
    pas_detection_s: float = 2.0
    seuil_coupe: float = 0.42
    visage_min_px: int = 64
    nettete_min: float = 30.0
    candidats_max: int = 500
    octets_max: int = 2 * 1024**3
    raffinements_max: int = 120
    duree_max_s: float = 4 * 3600
    largeur_lecture_max: int = 3840

    @property
    def seuil_reconnu(self) -> float:
        return SEUIL_RECONNU[self.type_sujet]

    def valider(self) -> None:
        if self.type_sujet not in SEUIL_RECONNU:
            raise ErreurMetier(
                "type_sujet_invalide", "Type de sujet inconnu.", details={"acceptes": list(SEUIL_RECONNU)}
            )
        if not (0.1 <= self.pas_sonde_s <= self.pas_detection_s <= 60) or self.debut_s < 0:
            raise ErreurMetier("options_balayage_invalides", "Intervalles de balayage invalides.")
        if self.fin_s is not None and self.fin_s <= self.debut_s:
            raise ErreurMetier("intervalle_invalide", "La fin doit suivre le début.")


def lire_image(chemin: Path):
    import cv2
    import numpy as np

    image = cv2.imdecode(np.fromfile(chemin, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ErreurMetier("image_illisible", "Image illisible.", details={"chemin": str(chemin)})
    return image


def empreintes_references(chemins: Sequence[Path], detecteur: Detecteur) -> list[tuple[float, ...]]:
    """Une référence doit montrer exactement un visage : c'est lui qui définit la personne."""
    empreintes = []
    for chemin in chemins:
        visages = detecteur.detecter(lire_image(chemin))
        if len(visages) != 1 or not visages[0].empreinte:
            raise ErreurMetier(
                "reference_un_visage",
                "Chaque image de référence doit montrer un seul visage, bien visible.",
                details={"chemin": str(chemin), "visages": len(visages)},
                action="choisir_une_autre_reference",
            )
        empreintes.append(visages[0].empreinte)
    return empreintes


class _Ecrivain:
    """Écrit les images retenues en PNG, sous un budget d'octets."""

    def __init__(self, sortie: Path, octets_max: int) -> None:
        sortie.mkdir(parents=True, exist_ok=True)
        self.sortie, self.octets_max, self.octets = sortie, octets_max, 0

    def ecrire(self, nom: str, image) -> Path | None:
        import cv2

        ok, code = cv2.imencode(".png", image)
        if not ok:
            raise ErreurMetier("encodage_image", "Encodage PNG impossible.")
        if self.octets + len(code) > self.octets_max:
            return None
        chemin = self.sortie / nom
        if not chemin.exists():
            chemin.write_bytes(code.tobytes())
            self.octets += len(code)
        return chemin


def _candidats_image(
    source_id: str,
    cle: str,
    instant_s: float,
    plan: int,
    image,
    visages: Sequence[ObservationVisage],
    pistes: Sequence[str | None],
    references: Sequence[tuple[float, ...]],
    options: OptionsBalayage,
    ecrivain: _Ecrivain,
) -> list[CandidatBrut]:
    import cv2

    hauteur, largeur = image.shape[:2]
    originale = ecrivain.ecrire(f"{cle}.png", image)
    if originale is None:
        return []
    phash = empreinte_perceptuelle(image)
    candidats = []
    for indice, visage in enumerate(visages):
        x, y, w, h = visage.boite
        recadre = image[y : y + h, x : x + w]
        if recadre.size == 0:
            continue
        apercu = ecrivain.ecrire(f"{cle}-visage-{indice}.png", recadre)
        if apercu is None:
            break
        gris = cv2.cvtColor(recadre, cv2.COLOR_BGR2GRAY)
        nettete, exposition = float(cv2.Laplacian(gris, cv2.CV_64F).var()), float(gris.mean())
        score, etat = identifier(visage, references, options.seuil_reconnu)
        raisons = []
        if min(w, h) < options.visage_min_px:
            raisons.append("visage_trop_petit")
        if nettete < options.nettete_min:
            raisons.append("flou")
        if not 15 <= exposition <= 245:
            raisons.append("exposition")
        if len(visages) > 1:
            raisons.append("plusieurs_visages_recadrer")
        candidats.append(
            CandidatBrut(
                id=f"{cle}-{indice}",
                source_id=source_id,
                image=str(originale),
                apercu=str(apercu),
                instant_s=instant_s,
                plan=plan,
                piste=pistes[indice],
                score=score,
                etat=etat,
                boite=visage.boite,
                nb_visages=len(visages),
                largeur=largeur,
                hauteur=hauteur,
                qualite={
                    "nettete": nettete,
                    "exposition": exposition,
                    "pose": visage.pose,
                    "confiance": visage.confiance,
                    "part_image": w * h / (largeur * hauteur),
                },
                phash=phash,
                empreinte=visage.empreinte,
                raisons=tuple(raisons),
            )
        )
    return candidats


def balayer_image(
    source_id: str,
    chemin: Path,
    references: Sequence[tuple[float, ...]],
    sortie: Path,
    options: OptionsBalayage,
    detecteur: Detecteur,
) -> list[CandidatBrut]:
    image = lire_image(chemin)
    visages = detecteur.detecter(image)
    cle = hashlib.sha256(f"{source_id}:image".encode()).hexdigest()[:24]
    return _candidats_image(
        source_id,
        cle,
        0.0,
        0,
        image,
        visages,
        [None] * len(visages),
        references,
        options,
        _Ecrivain(sortie, options.octets_max),
    )


def _images_video(chemin: Path, debut_s: float, fin_s: float, pas_s: float, largeur: int, hauteur: int):
    """Images BGR décodées par FFmpeg à la cadence de sonde, dans l'ordre, sans retour en arrière."""
    import numpy as np

    commande = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        f"{debut_s:.3f}",
        "-to",
        f"{fin_s:.3f}",
        "-i",
        str(chemin),
        "-vf",
        f"fps=1/{pas_s},scale={largeur}:{hauteur}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-",
    ]
    taille = largeur * hauteur * 3
    processus = subprocess.Popen(commande, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        while True:
            brut = processus.stdout.read(taille)
            if len(brut) < taille:
                break
            yield np.frombuffer(brut, np.uint8).reshape(hauteur, largeur, 3)
    finally:
        processus.stdout.close()
        processus.kill()
        processus.wait()


def balayer_video(
    source_id: str,
    chemin: Path,
    references: Sequence[tuple[float, ...]],
    sortie: Path,
    options: OptionsBalayage,
    detecteur: Detecteur,
    progression: Progression = lambda evenement: None,
) -> tuple[list[CandidatBrut], dict[str, Any]]:
    import cv2

    sonde = sonder(chemin)
    if sonde.largeur is None or sonde.hauteur is None:
        raise ErreurMetier("video_sans_image", "Cette source ne contient pas de vidéo.", details={"source": source_id})
    if sonde.duree_s > options.duree_max_s:
        raise ErreurMetier(
            "video_trop_longue", "La vidéo dépasse la durée maximale de balayage.", details={"duree_s": sonde.duree_s}
        )
    fin_s = min(sonde.duree_s, options.fin_s if options.fin_s is not None else sonde.duree_s)
    echelle = min(1.0, options.largeur_lecture_max / sonde.largeur)
    largeur, hauteur = math.floor(sonde.largeur * echelle / 2) * 2, math.floor(sonde.hauteur * echelle / 2) * 2
    ecrivain = _Ecrivain(sortie, options.octets_max)
    suivi, histogramme_precedent = SuiviPlan(), None
    candidats: list[CandidatBrut] = []
    plan = coupes = sondes = detections = raffinements = 0
    derniere_detection, raffiner_jusqu_a = -math.inf, -1.0
    limites: set[str] = set()
    for indice, image in enumerate(
        _images_video(chemin, options.debut_s, fin_s, options.pas_sonde_s, largeur, hauteur)
    ):
        instant = options.debut_s + indice * options.pas_sonde_s
        sondes += 1
        gris = cv2.cvtColor(cv2.resize(image, (160, 90)), cv2.COLOR_BGR2GRAY)
        histogramme = cv2.calcHist([gris], [0], None, [32], [0, 256])
        cv2.normalize(histogramme, histogramme)
        coupe = histogramme_precedent is not None and (
            cv2.compareHist(histogramme_precedent, histogramme, cv2.HISTCMP_BHATTACHARYYA) >= options.seuil_coupe
        )
        histogramme_precedent = histogramme
        if coupe:
            plan, coupes = plan + 1, coupes + 1
        raffinement = instant <= raffiner_jusqu_a and raffinements < options.raffinements_max
        if not (coupe or raffinement or instant - derniere_detection >= options.pas_detection_s - 1e-6):
            continue
        raffinements += int(raffinement)
        visages = detecteur.detecter(image)
        detections += 1
        derniere_detection = instant
        if not visages:
            continue
        pistes = suivi.attribuer(plan, visages)
        if len(candidats) >= options.candidats_max:
            limites.add("limite_candidats")
            continue
        cle = hashlib.sha256(f"{source_id}:{instant:.3f}".encode()).hexdigest()[:24]
        nouveaux = _candidats_image(
            source_id, cle, instant, plan, image, visages, pistes, references, options, ecrivain
        )
        if len(nouveaux) < len(visages):
            limites.add("limite_octets")
        candidats += nouveaux
        if references and any(candidat.etat == "incertain" for candidat in nouveaux) and not raffinement:
            raffiner_jusqu_a = instant + min(options.pas_detection_s, 1.0)
        progression({"source_id": source_id, "instant_s": instant, "duree_s": fin_s, "candidats": len(candidats)})
    couverture = {
        "source_id": source_id,
        "duree_s": sonde.duree_s,
        "intervalle": [options.debut_s, fin_s],
        "resolution_lue": [largeur, hauteur],
        "sondes": sondes,
        "detections": detections,
        "raffinements": raffinements,
        "plans": plan + 1,
        "coupes": coupes,
        "candidats": len(candidats),
        "octets": ecrivain.octets,
        "limites": sorted(limites),
    }
    return candidats, couverture
