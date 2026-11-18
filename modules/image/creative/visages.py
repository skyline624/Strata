"""Visages : détection YuNet, reconnaissance SFace (OpenCV, CPU), suivi, dédoublonnage et regroupement.

Porté de studio-creation (`identity_video.py`, `regrouper_visages.py`), dont les seuils sont repris.
Les scores sont des similarités cosinus, pas des probabilités : un visage de profil ou mal détecté n'est
jamais confirmé automatiquement, et le suivi dans un plan ne propage jamais une identité.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Protocol

from erreurs import ErreurMetier

EtatIdentite = Literal["reconnu", "incertain", "rejete"]
DETECTEUR = "face_detection_yunet_2023mar.onnx"
RECONNAISSANCE = "face_recognition_sface_2021dec.onnx"
# Point de fonctionnement SFace publié par OpenCV pour de vraies personnes ; 0,45 pour des personnages de jeu.
SEUIL_RECONNU = {"reel": 0.363, "jeu": 0.45}
SEUIL_INCERTAIN = 0.28


@dataclass(frozen=True, slots=True)
class ObservationVisage:
    boite: tuple[int, int, int, int]
    empreinte: tuple[float, ...]
    confiance: float
    pose: str = "inconnue"


class Detecteur(Protocol):
    def detecter(self, image: Any) -> Sequence[ObservationVisage]: ...


def cosinus(gauche: Sequence[float], droite: Sequence[float]) -> float:
    if len(gauche) != len(droite) or not gauche:
        return -1.0
    norme = math.sqrt(sum(x * x for x in gauche) * sum(x * x for x in droite))
    return sum(x * y for x, y in zip(gauche, droite, strict=True)) / norme if norme else -1.0


def identifier(
    visage: ObservationVisage, references: Sequence[Sequence[float]], seuil_reconnu: float
) -> tuple[float | None, EtatIdentite]:
    if not references or not visage.empreinte:
        return None, "incertain"
    score = max(cosinus(visage.empreinte, reference) for reference in references)
    etat: EtatIdentite = "reconnu" if score >= seuil_reconnu else "incertain" if score >= SEUIL_INCERTAIN else "rejete"
    if etat == "reconnu" and (visage.pose == "profil" or visage.confiance < 0.75):
        etat = "incertain"
    return score, etat


def recouvrement(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    x, y = max(a[0], b[0]), max(a[1], b[1])
    intersection = max(0, min(a[0] + a[2], b[0] + b[2]) - x) * max(0, min(a[1] + a[3], b[1] + b[3]) - y)
    return intersection / max(1, a[2] * a[3] + b[2] * b[3] - intersection)


class DetecteurOpenCV:
    """YuNet à trois échelles bornées, fusion géométrique, puis SFace sur les pixels natifs.

    Les gros plans dépassent la taille utile de YuNet même sous la largeur plafonnée : les passes à la
    moitié et au quart les rattrapent. En option, des tuiles à pleine résolution retrouvent les petits
    visages qu'une image réduite à 1280 px fait disparaître.
    """

    ECHELLES = (1.0, 0.5, 0.25)
    SEUIL_FUSION = 0.3
    PROPOSITIONS_MAX = 5000

    def __init__(self, dossier_modeles: Path, *, largeur_detection: int = 1280, tuiles: bool = False) -> None:
        self._dossier = dossier_modeles
        self._largeur = largeur_detection
        self._tuiles = tuiles
        self._modeles: tuple[Any, Any] | None = None

    def provenance(self) -> dict[str, Any]:
        return {
            "detecteur": DETECTEUR,
            "reconnaissance": RECONNAISSANCE,
            "largeur_detection": self._largeur,
            "echelles": list(self.ECHELLES),
            "tuiles_pleine_resolution": self._tuiles,
            "seuil_detection": 0.70,
        }

    def _charger(self):
        import cv2

        if self._modeles is None:
            detecteur, reconnaissance = self._dossier / DETECTEUR, self._dossier / RECONNAISSANCE
            if not detecteur.is_file() or not reconnaissance.is_file():
                raise ErreurMetier(
                    "modeles_visages_absents",
                    "Les modèles de visages YuNet et SFace sont introuvables.",
                    details={"dossier": str(self._dossier)},
                    action="installer_les_modeles_de_visages",
                )
            self._modeles = (
                cv2.FaceDetectorYN.create(str(detecteur), "", (320, 320), 0.70, 0.3, self.PROPOSITIONS_MAX),
                cv2.FaceRecognizerSF.create(str(reconnaissance), ""),
            )
        return self._modeles

    def _propositions(self, image, detecteur, decalage=(0, 0), echelles=ECHELLES, plafonner=True) -> list:
        import cv2
        import numpy as np

        hauteur, largeur = image.shape[:2]
        base = min(1.0, self._largeur / largeur) if plafonner else 1.0
        propositions, vues = [], set()
        for indice, facteur in enumerate(echelles):
            taille = (max(32, round(largeur * base * facteur)), max(32, round(hauteur * base * facteur)))
            if taille in vues:
                continue
            vues.add(taille)
            reduite = image if taille == (largeur, hauteur) else cv2.resize(image, taille, interpolation=cv2.INTER_AREA)
            detecteur.setInputSize(taille)
            _, visages = detecteur.detect(reduite)
            for visage in visages if visages is not None else ():
                if len(visage) != 15 or not np.isfinite(visage).all():
                    continue
                natif = np.array(visage, dtype=np.float32, copy=True)
                natif[[0, 2, 4, 6, 8, 10, 12]] /= taille[0] / largeur
                natif[[1, 3, 5, 7, 9, 11, 13]] /= taille[1] / hauteur
                natif[[0, 4, 6, 8, 10, 12]] += decalage[0]
                natif[[1, 5, 7, 9, 11, 13]] += decalage[1]
                x, y, w, h = (float(valeur) for valeur in natif[:4])
                if w > 0 and h > 0:
                    propositions.append(((round(x), round(y), round(w), round(h)), natif, indice))
        return propositions

    def detecter(self, image: Any) -> Sequence[ObservationVisage]:
        import numpy as np

        if image is None or image.ndim != 3 or image.shape[2] != 3:
            raise ErreurMetier("image_invalide", "Image illisible pour la détection de visages.")
        detecteur, reconnaissance = self._charger()
        hauteur, largeur = image.shape[:2]
        propositions = self._propositions(image, detecteur)
        if self._tuiles and largeur > self._largeur:
            # Tuiles 2 × 2 avec chevauchement, analysées sans réduction : visages petits ou lointains.
            pas_x, pas_y = largeur // 2, hauteur // 2
            marge_x, marge_y = largeur // 8, hauteur // 8
            for colonne in range(2):
                for ligne in range(2):
                    x0, y0 = max(0, colonne * pas_x - marge_x), max(0, ligne * pas_y - marge_y)
                    x1, y1 = min(largeur, (colonne + 1) * pas_x + marge_x), min(hauteur, (ligne + 1) * pas_y + marge_y)
                    tuile = np.ascontiguousarray(image[y0:y1, x0:x1])
                    propositions += self._propositions(tuile, detecteur, (x0, y0), (1.0,), plafonner=False)
        propositions.sort(key=lambda item: (-float(item[1][-1]), item[2], item[0]))
        uniques: list = []
        for proposition in propositions:
            if all(recouvrement(proposition[0], autre[0]) < self.SEUIL_FUSION for autre in uniques):
                uniques.append(proposition)
        resultat = []
        for boite, visage, _ in uniques:
            x, y, w, h = boite
            boite = (max(0, x), max(0, y), min(largeur, x + w) - max(0, x), min(hauteur, y + h) - max(0, y))
            if boite[2] <= 0 or boite[3] <= 0:
                continue
            vecteur = reconnaissance.feature(reconnaissance.alignCrop(image, visage)).flatten()
            norme = float(np.linalg.norm(vecteur))
            oeil_g, oeil_d, nez = visage[4:6], visage[6:8], visage[8:10]
            ecart = abs(float(nez[0] - (oeil_g[0] + oeil_d[0]) / 2)) / max(float(np.linalg.norm(oeil_g - oeil_d)), 1)
            pose = "profil" if ecart > 0.45 else "face" if ecart < 0.15 else "trois_quarts"
            empreinte = tuple(float(valeur) for valeur in vecteur / norme) if norme else ()
            resultat.append(ObservationVisage(boite, empreinte, float(visage[-1]), pose))
        return resultat


class SuiviPlan:
    """Association un pour un dans un plan, remise à zéro aux coupes, sans propagation d'identité."""

    def __init__(self) -> None:
        self._precedents: list[tuple[str, ObservationVisage]] = []
        self._plan = -1
        self._compteur = 0

    def attribuer(self, plan: int, visages: Sequence[ObservationVisage]) -> list[str]:
        if plan != self._plan:
            self._precedents, self._plan = [], plan
        disponibles = dict(self._precedents)
        pistes = []
        for visage in visages:
            proches = [
                (cosinus(visage.empreinte, precedent.empreinte), piste)
                for piste, precedent in disponibles.items()
                if recouvrement(visage.boite, precedent.boite) >= 0.15
            ]
            score, piste = max(proches, default=(-1.0, ""))
            if score >= 0.5:
                disponibles.pop(piste)
            else:
                self._compteur += 1
                piste = f"plan-{plan}-piste-{self._compteur}"
            pistes.append(piste)
        self._precedents = list(zip(pistes, visages, strict=True))
        return pistes


def empreinte_perceptuelle(image: Any) -> str:
    """pHash 64 bits (DCT 8 × 8 d'une réduction 32 × 32 en niveaux de gris)."""
    import cv2

    gris = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    frequences = cv2.dct(cv2.resize(gris, (32, 32)).astype("float32"))[:8, :8].flatten()
    mediane = sorted(float(valeur) for valeur in frequences[1:])[31]
    bits = sum(1 << indice for indice, valeur in enumerate(frequences) if valeur > mediane)
    return f"{bits:016x}"


@dataclass(frozen=True, slots=True)
class CandidatBrut:
    """Visage trouvé par le balayage, avant adoption dans le stockage."""

    id: str
    source_id: str
    image: str
    apercu: str
    instant_s: float
    plan: int
    piste: str | None
    score: float | None
    etat: EtatIdentite
    boite: tuple[int, int, int, int] | None
    nb_visages: int
    largeur: int
    hauteur: int
    qualite: dict[str, Any]
    phash: str
    empreinte: tuple[float, ...] = ()
    raisons: tuple[str, ...] = ()
    selectionne: bool = False
    groupe: int | None = field(default=None)


def selection_variee(candidats: Sequence[CandidatBrut], maximum: int, distance: int = 6) -> list[CandidatBrut]:
    """Tourniquet déterministe sur (source, plan, pose), les plus nets d'abord, sans quasi-doublons."""
    groupes: dict[tuple, list[CandidatBrut]] = {}
    mises_a_jour: dict[str, CandidatBrut] = {}
    for candidat in candidats:
        candidat = replace(
            candidat, raisons=tuple(r for r in candidat.raisons if r not in {"doublon_perceptuel", "limite_selection"})
        )
        if candidat.etat != "reconnu" or candidat.raisons:
            mises_a_jour[candidat.id] = replace(candidat, selectionne=False)
            continue
        groupes.setdefault((candidat.source_id, candidat.plan, candidat.qualite.get("pose", "inconnue")), []).append(
            candidat
        )
    for groupe in groupes.values():
        groupe.sort(key=lambda item: (-float(item.qualite.get("nettete", 0)), item.instant_s, item.id))
    retenus: list[CandidatBrut] = []
    while any(groupes.values()):
        for cle in sorted(groupes):
            if not groupes[cle]:
                continue
            candidat = groupes[cle].pop(0)
            doublon = any((int(candidat.phash, 16) ^ int(autre.phash, 16)).bit_count() <= distance for autre in retenus)
            raison = "doublon_perceptuel" if doublon else "limite_selection" if len(retenus) >= maximum else None
            mises_a_jour[candidat.id] = replace(
                candidat, selectionne=raison is None, raisons=(raison,) if raison else ()
            )
            if raison is None:
                retenus.append(candidat)
    return [mises_a_jour[candidat.id] for candidat in candidats]


def regrouper(empreintes: Sequence[Sequence[float]], seuil_reconnu: float) -> list[int]:
    """Groupes d'identités par liaison moyenne sur la distance cosinus ; le plus grand groupe reçoit 1."""
    if not empreintes:
        return []
    if len(empreintes) == 1:
        return [1]
    import numpy as np
    from scipy.cluster.hierarchy import fcluster, linkage

    matrice = np.asarray(empreintes, dtype=np.float64)
    etiquettes = fcluster(
        linkage(matrice, method="average", metric="cosine"), t=1 - seuil_reconnu, criterion="distance"
    )
    tailles: dict[int, int] = {}
    for etiquette in etiquettes:
        tailles[int(etiquette)] = tailles.get(int(etiquette), 0) + 1
    rang = {etiquette: indice + 1 for indice, etiquette in enumerate(sorted(tailles, key=lambda e: (-tailles[e], e)))}
    return [rang[int(etiquette)] for etiquette in etiquettes]
