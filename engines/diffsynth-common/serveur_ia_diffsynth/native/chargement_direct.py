"""Vendored from studio-sequences (French identifiers kept on purpose, see native/__init__.py).

Chargement des poids sur les cartes en lecture directe, recouvert par la copie (22/10).

Dans le conteneur du studio (plafond mémoire de 16 Gio), lire un fichier par le cache plafonne à ~0,9 Go/s ; la
lecture directe (O_DIRECT) atteint 1,8 Go/s. DiffSynth lit chaque tenseur par mmap, le recopie, puis le copie vers la
carte en bloquant : ~0,8-0,9 Go/s. Ici, un fil lit le fichier en lecture directe par blocs dans des tampons verrouillés
(pinned) ; chaque tenseur part vers sa carte au fil de l'eau (copie non bloquante, un flux CUDA par carte). Pendant ce
temps, les modules DiffSynth se montent dans l'ordre du fichier : DiskMap leur rend ces tenseurs déjà sur la carte.
Pipeline de génération H3 réparti : 23 s au lieu de 42, poids identiques octet par octet.

- `precharger(modules)` : autour d'un montage de modules (module, carte), dans l'ordre rendu par `ordonner`.
- `installer()` : branche aussi les montages de DiffSynth (`load_models_to_device`) sur ce chemin.
- L'avance de lecture est bornée à AVANCE_MAX octets prêts et pas encore pris : le pic de VRAM aussi.
- Repli : toute erreur de lecture (ou de préparation) renvoie au chemin d'origine de DiffSynth, tenseur par tenseur.
- `SERVEURIA_DIRECT_LOAD=0` revient au chemin d'origine.
- Fichier déjà dans le cache de pages pour plus de moitié (mincore, 20/11) : lu par le cache, sans O_DIRECT. Mesuré
  sur serveur-ia : 6,3 Go/s par le cache à chaud, 1,4 Go/s en direct et 0,86 Go/s par le cache à froid.
Les marqueurs des couches INT8 (U8, du JSON lu sur le CPU) restent en mémoire centrale.
"""

from __future__ import annotations

import json
import os
import struct
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import cache
from typing import Any

ALIGNEMENT = 4096
BLOC = 64 * 2**20
TAMPONS = 6
AVANCE_MAX = 2**30
EN_MEMOIRE_CENTRALE = frozenset({"U8"})
# Au-delà, la lecture par le cache bat O_DIRECT (équilibre vers 45 % avec les débits ci-dessus) et réchauffe le reste.
SEUIL_EN_CACHE = 0.5
_ARRET = object()


def actif() -> bool:
    return os.environ.get("SERVEURIA_DIRECT_LOAD", "1") != "0"


def _noter_usage(chemins: list[str]) -> None:
    """Hook of the old RAM reserve; the engine has none (the brain owns memory), so nothing to do."""


def part_en_cache(chemin: str) -> float:
    """Part du fichier présente dans le cache de pages (mincore) ; 0 quand on ne peut pas le savoir."""
    import ctypes
    import mmap

    try:
        taille = os.path.getsize(chemin)
        if taille == 0:
            return 0.0
        pages = (taille + mmap.PAGESIZE - 1) // mmap.PAGESIZE
        vecteur = (ctypes.c_ubyte * pages)()
        # Projection privée : une vue modifiable pour ctypes, sans lire ni toucher aucune page.
        with open(chemin, "rb") as f, mmap.mmap(f.fileno(), taille, access=mmap.ACCESS_COPY) as carte:
            vue = (ctypes.c_char * taille).from_buffer(carte)
            try:
                retour = ctypes.CDLL(None, use_errno=True).mincore(
                    ctypes.c_void_p(ctypes.addressof(vue)), ctypes.c_size_t(taille), vecteur
                )
            finally:
                del vue
        return 0.0 if retour != 0 else 1 - bytes(vecteur).count(0) / pages
    except Exception:  # noqa: BLE001 - sans réponse, la lecture directe d'avant
        return 0.0


def _en_reserve(chemin: str) -> bool:
    # shortcut: un fichier chassé du cache est relu en direct à chaque montage jusqu'au prochain démarrage du moteur
    # (seul le préchauffage le remet en cache) ; relancer un préchauffage en fond si ça arrive souvent.
    return part_en_cache(chemin) >= SEUIL_EN_CACHE


def _journal(evenement: dict) -> None:
    print(json.dumps(evenement, ensure_ascii=False), file=sys.stderr, flush=True)


@cache
def entete(chemin: str) -> tuple[int, dict[str, dict]]:
    """Début des données et description des tenseurs (dtype, forme, positions) d'un fichier safetensors."""
    with open(chemin, "rb") as f:
        taille = struct.unpack("<Q", f.read(8))[0]
        tete = json.loads(f.read(taille))
    tete.pop("__metadata__", None)
    return 8 + taille, tete


def _types():
    import torch

    return {
        "BF16": torch.bfloat16,
        "F16": torch.float16,
        "F32": torch.float32,
        "F64": torch.float64,
        "I8": torch.int8,
        "U8": torch.uint8,
        "I16": torch.int16,
        "I32": torch.int32,
        "I64": torch.int64,
        "BOOL": torch.bool,
        "F8_E4M3": torch.float8_e4m3fn,
        "F8_E5M2": torch.float8_e5m2,
    }


def _tampon_aligne(taille: int):
    import torch

    brut = torch.empty(taille + ALIGNEMENT, dtype=torch.uint8).pin_memory()
    decalage = (-brut.data_ptr()) % ALIGNEMENT
    return brut[decalage : decalage + taille]


class Prechargement:
    """Un fichier safetensors lu en direct : `cibles` = clé du fichier → appareil (torch.device, ou "cpu").

    `obtenir(cle)` rend le tenseur une fois sur sa carte, ou None si la lecture a échoué (au demandeur de le lire
    lui-même). Le fil de lecture s'arrête de lui-même quand AVANCE_MAX octets sont prêts sans avoir été pris, sauf si
    un demandeur attend un tenseur pas encore lu. Avec `precedent`, il ne commence qu'une fois ce fichier-là lu (ou
    dès qu'un demandeur attend l'un des siens) : un seul fichier lu à la fois, comme un seul tampon d'avance."""

    def __init__(
        self,
        chemin: str,
        cibles: dict[str, Any],
        *,
        bloc: int = BLOC,
        avance_max: int = AVANCE_MAX,
        precedent: Prechargement | None = None,
    ):
        self.chemin = chemin
        self.precedent = precedent
        self.fini = threading.Event()
        self.debut, tete = entete(chemin)
        self.infos = {cle: tete[cle] for cle in cibles if cle in tete}
        self.cibles = {
            cle: ("cpu" if self.infos[cle]["dtype"] in EN_MEMOIRE_CENTRALE else cibles[cle]) for cle in self.infos
        }
        self.bloc = bloc
        self.avance_max = avance_max
        self.prets: dict[str, tuple[Any, Any]] = {}
        self.octets_prets = 0
        self.demandes = 0
        self.condition = threading.Condition()
        self.erreur: BaseException | None = None
        self.arrete = False
        self.lus = 0
        self.debut_lecture = time.monotonic()
        self.fil = threading.Thread(target=self._lire, name="chargement-direct", daemon=True)
        self.fil.start()

    def __contains__(self, cle: str) -> bool:
        return cle in self.cibles

    def obtenir(self, cle: str):
        with self.condition:
            self.demandes += 1
            self.condition.notify_all()
            try:
                # Lecture finie sans cette clé (déjà prise une fois) : le demandeur la lira lui-même.
                while cle not in self.prets and self.erreur is None and not self.arrete and not self.fini.is_set():
                    self.condition.wait()
            finally:
                self.demandes -= 1
            if cle not in self.prets:
                return None
            tenseur, evenement = self.prets.pop(cle)
            self.octets_prets -= tenseur.numel() * tenseur.element_size()
            self.condition.notify_all()
        if evenement is not None:
            evenement.synchronize()
        return tenseur

    def arreter(self) -> None:
        with self.condition:
            self.arrete = True
            self.prets.clear()
            self.condition.notify_all()
        self.fil.join(timeout=30)

    def _lire(self) -> None:
        try:
            self._attendre_tour()
            self._lire_fichier()
        except BaseException as erreur:  # noqa: BLE001 - repli : les demandeurs liront eux-mêmes
            with self.condition:
                self.erreur = erreur
                self.condition.notify_all()
        finally:
            with self.condition:
                self.fini.set()
                self.condition.notify_all()

    def _attendre_tour(self) -> None:
        with self.condition:
            while (
                self.precedent is not None
                and not self.precedent.fini.is_set()
                and not self.demandes
                and not self.arrete
            ):
                self.condition.wait(timeout=0.05)

    def _attendre_place(self) -> None:
        with self.condition:
            while self.octets_prets > self.avance_max and not self.demandes and not self.arrete:
                self.condition.wait()

    def _lire_fichier(self) -> None:
        import torch

        types = _types()
        ordre = sorted(self.cibles, key=lambda cle: self.infos[cle]["data_offsets"][0])
        if not ordre or self.arrete:
            return
        flux: dict[Any, Any] = {}
        tampons = [_tampon_aligne(self.bloc) for _ in range(TAMPONS)]
        en_vol: list[list] = [[] for _ in range(TAMPONS)]
        position = self.debut + self.infos[ordre[0]]["data_offsets"][0]
        position -= position % ALIGNEMENT
        fin = self.debut + max(self.infos[cle]["data_offsets"][1] for cle in ordre)
        if _en_reserve(self.chemin):
            # Déjà dans le cache de pages : la lecture par le cache est une simple copie.
            fd = os.open(self.chemin, os.O_RDONLY)
        else:
            try:
                fd = os.open(self.chemin, os.O_RDONLY | os.O_DIRECT)
            except OSError:  # système de fichiers sans lecture directe : par le cache, toujours recouverte
                fd = os.open(self.chemin, os.O_RDONLY)
        indice, suivant = 0, 0
        en_cours: dict[str, Any] = {}
        try:
            while position < fin and suivant < len(ordre) and not self.arrete:
                self._attendre_place()
                tampon = tampons[indice]
                for evenement in en_vol[indice]:
                    evenement.synchronize()  # copies encore issues de ce tampon
                lu = os.preadv(fd, [memoryview(tampon.numpy())], position)
                if lu <= 0:
                    raise OSError(f"lecture courte dans {self.chemin}")
                self.lus += lu
                debut_bloc, fin_bloc = position - self.debut, position - self.debut + lu
                termines, cartes = [], set()
                while suivant < len(ordre):
                    cle = ordre[suivant]
                    a, b = self.infos[cle]["data_offsets"]
                    if a >= fin_bloc:
                        break
                    cible = self.cibles[cle]
                    if cle not in en_cours:
                        en_cours[cle] = torch.empty(b - a, dtype=torch.uint8, device=cible)
                        if cible != "cpu":
                            if cible not in flux:
                                flux[cible] = torch.cuda.Stream(device=cible)
                            # Mémoire tout juste rendue à l'allocateur : des calculs encore en attente sur le flux
                            # courant peuvent la lire (la coupe d'une couche entière qu'on vient de libérer, 27/10).
                            # La copie, sur son propre flux, attend qu'ils soient passés.
                            flux[cible].wait_stream(torch.cuda.current_stream(cible))
                    morceau = tampon[max(a, debut_bloc) - debut_bloc : min(b, fin_bloc) - debut_bloc]
                    destination = en_cours[cle][max(a, debut_bloc) - a : min(b, fin_bloc) - a]
                    if cible == "cpu":
                        destination.copy_(morceau)
                    else:
                        if cible not in flux:
                            flux[cible] = torch.cuda.Stream(device=cible)
                        with torch.cuda.stream(flux[cible]):
                            destination.copy_(morceau, non_blocking=True)
                        cartes.add(cible)
                    if b > fin_bloc:
                        break  # la suite au bloc suivant
                    termines.append(cle)
                    suivant += 1
                evenements = {}
                for cible in cartes:
                    evenement = torch.cuda.Event()
                    evenement.record(flux[cible])
                    evenements[cible] = evenement
                en_vol[indice] = list(evenements.values())
                with self.condition:
                    for cle in termines:
                        info = self.infos[cle]
                        brut = en_cours.pop(cle)
                        dtype = types[info["dtype"]]
                        tenseur = (
                            brut.view(dtype).reshape(info["shape"])
                            if brut.numel()
                            else torch.empty(info["shape"], dtype=dtype, device=brut.device)
                        )
                        cible = self.cibles[cle]
                        if cible != "cpu" and cible not in evenements:
                            # Fini par un bloc précédent sur cette carte : le dernier événement de son flux suffit.
                            evenement = torch.cuda.Event()
                            evenement.record(flux[cible])
                            evenements[cible] = evenement
                        self.prets[cle] = (tenseur, evenements.get(cible))
                        self.octets_prets += brut.numel()
                    self.condition.notify_all()
                position += lu
                indice = (indice + 1) % TAMPONS
        finally:
            os.close(fd)
            for liste in en_vol:
                for evenement in liste:
                    evenement.synchronize()


def _cles(module) -> list[str]:
    """Noms (côté modèle) des poids qu'un module DiffSynth lit sur le disque à son montage."""
    from diffsynth.core.vram.layers import AutoWrappedLinear, AutoWrappedModule, AutoWrappedQuantizedModule

    if isinstance(module, AutoWrappedQuantizedModule):
        return list(module._disk_required_keys())
    if isinstance(module, AutoWrappedLinear):
        return [module.name + ".weight"] + ([module.name + ".bias"] if module.bias is not None else [])
    if isinstance(module, AutoWrappedModule):
        return [module.param_name(nom) for nom in module.required_params]
    return []


def _emplacements(module) -> list[tuple[str, str]]:
    """(fichier, clé du fichier) de chaque poids du module."""
    carte_disque = getattr(module, "disk_map", None)
    if carte_disque is None:
        return []
    resultat = []
    for nom in _cles(module):
        cle = carte_disque.rename_dict.get(nom, nom) if carte_disque.rename_dict is not None else nom
        if cle in carte_disque.name_map:
            resultat.append((carte_disque.path[carte_disque.name_map[cle]], cle))
    return resultat


def ordonner(modules_et_cibles: list[tuple[Any, Any]]) -> list[tuple[Any, Any]]:
    """Les modules dans l'ordre de leurs poids dans les fichiers : la lecture séquentielle les sert à la suite."""

    def rang(paire):
        positions = [(chemin, entete(chemin)[1][cle]["data_offsets"][0]) for chemin, cle in _emplacements(paire[0])]
        return min(positions) if positions else ("", -1)

    return sorted(modules_et_cibles, key=rang)


@contextmanager
def servir(prechargements: dict[str, Prechargement]) -> Iterator[None]:
    """Pendant le bloc, DiskMap rend les tenseurs préchargés au lieu de les lire (repli : sa propre lecture)."""
    from diffsynth.core.vram.disk_map import DiskMap

    original = DiskMap.__getitem__

    def getitem(self, name):
        cle = self.rename_dict.get(name, name) if self.rename_dict is not None else name
        fichier = self.path[self.name_map[cle]] if cle in self.name_map else None
        prechargement = prechargements.get(fichier)
        if prechargement is not None and cle in prechargement:
            tenseur = prechargement.obtenir(cle)
            if tenseur is not None:
                return tenseur.to(self.torch_dtype) if self.torch_dtype is not None else tenseur
        return original(self, name)

    DiskMap.__getitem__ = getitem
    try:
        yield
    finally:
        DiskMap.__getitem__ = original


@contextmanager
def precharger(modules_et_cibles: list[tuple[Any, Any]]) -> Iterator[None]:
    """Autour du montage de ces modules (chacun sur sa carte) : leurs poids lus en direct et copiés au fil de l'eau.
    Monter les modules dans l'ordre de `ordonner`. Sans effet si le chemin direct est coupé ou ne peut démarrer."""
    prechargements: dict[str, Prechargement] = {}
    if actif():
        try:
            par_fichier: dict[str, dict[str, Any]] = {}
            for module, carte in modules_et_cibles:
                for chemin, cle in _emplacements(module):
                    par_fichier.setdefault(chemin, {})[cle] = carte
            _noter_usage(list(par_fichier))
            precedent = None
            for chemin, cibles in par_fichier.items():  # dans l'ordre du montage
                precedent = prechargements[chemin] = Prechargement(chemin, cibles, precedent=precedent)
        except Exception as erreur:  # noqa: BLE001 - repli : chemin d'origine
            _journal({"evenement": "chargement_direct_indisponible", "raison": f"{type(erreur).__name__}: {erreur}"})
            for prechargement in prechargements.values():
                prechargement.arreter()
            prechargements = {}
    debut = time.monotonic()
    try:
        if prechargements:
            with servir(prechargements):
                yield
        else:
            yield
    finally:
        for prechargement in prechargements.values():
            prechargement.arreter()
        if prechargements:
            lus = sum(p.lus for p in prechargements.values())
            duree = time.monotonic() - debut
            erreurs = [f"{type(p.erreur).__name__}: {p.erreur}" for p in prechargements.values() if p.erreur]
            _journal(
                {
                    "evenement": "chargement_direct",
                    "fichiers": len(prechargements),
                    "lus_gio": round(lus / 2**30, 2),
                    "duree_s": round(duree, 1),
                    "debit_go_s": round(lus / duree / 1e9, 2) if duree else None,
                    **({"replis": erreurs} if erreurs else {}),
                }
            )


def monter(modules_et_cibles: list[tuple[Any, Any]], monter_un: Callable[[Any, Any], None]) -> None:
    """Monte les modules dans l'ordre du fichier, par le chemin direct ; `monter_un(module, carte)` fait le montage."""
    ordonnes = ordonner(modules_et_cibles) if actif() else modules_et_cibles
    with precharger(ordonnes):
        for module, carte in ordonnes:
            monter_un(module, carte)


def installer() -> None:
    """Les montages de DiffSynth (`load_models_to_device`) passent par le chemin direct : les modules d'un modèle lus
    sur le disque et montés entiers sur une carte le sont dans l'ordre du fichier, avant le reste du montage."""
    import torch
    from diffsynth.core.vram.layers import AutoTorchModule
    from diffsynth.diffusion.base_pipeline import BasePipeline

    if getattr(BasePipeline.load_models_to_device, "_chargement_direct", False):
        return
    original = BasePipeline.load_models_to_device

    def load_models_to_device(self, model_names):
        if self.vram_management_enabled and actif():
            noms = [model_names] if isinstance(model_names, str) else list(model_names)
            # D'abord rendre les autres modèles, comme DiffSynth, pour que la VRAM soit libre avant la lecture.
            for nom, modele in self.named_children():
                if nom not in noms and getattr(modele, "vram_management_enabled", False):
                    if hasattr(modele, "offload"):
                        modele.offload()
                    else:
                        for module in modele.modules():
                            if hasattr(module, "offload"):
                                module.offload()
            getattr(torch, self.device_type).empty_cache()
            a_monter = []
            for nom in noms:
                modele = getattr(self, nom, None)
                if modele is None or not getattr(modele, "vram_management_enabled", False):
                    continue
                for module in modele.modules():
                    if (
                        isinstance(module, AutoTorchModule)
                        and getattr(module, "state", 1) < 1
                        and getattr(module, "disk_offload", False)
                        and module.offload_device == "disk"
                        and module.onload_device not in ("disk", "cpu")
                    ):
                        a_monter.append((module, torch.device(module.onload_device)))
            if a_monter:
                monter(a_monter, lambda module, _carte: module.onload())
        return original(self, model_names)

    load_models_to_device._chargement_direct = True
    BasePipeline.load_models_to_device = load_models_to_device
