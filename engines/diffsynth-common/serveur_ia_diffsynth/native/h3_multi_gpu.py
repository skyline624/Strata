"""Vendored from studio-sequences (French identifiers kept on purpose: this is battle-tested code, see native/__init__.py).

Placement H3 : blocs entiers sur deux GPU, VAE vidéo et audio séparés.

Les opérations DiffSynth restent natives. Seuls les poids et les entrées aux frontières
des blocs changent de carte ; aucune communication NCCL ni NVLink n'est nécessaire.
"""

from __future__ import annotations

import gc
import os
import platform
import subprocess
import weakref
from dataclasses import dataclass
from functools import wraps

from .memoire import GIO, MemoireInsuffisante

# auto : tensoriel si les deux cartes le permettent, sinon réparti, sinon natif ; reparti et tensoriel l'exigent.
MODES_H3 = ("auto", "mono", "reparti", "tensoriel")
CODE_REPLI_H3 = 75


class RepliH3Natif(RuntimeError):
    """Le worker doit réessayer en mono-GPU, après la sortie du processus CUDA."""


class RepartitionIndisponible(RuntimeError):
    """La structure du pipeline ne permet pas la répartition qualifiée."""


@dataclass(frozen=True, slots=True)
class CarteCuda:
    indice: int
    libre: int
    totale: int


@dataclass(frozen=True, slots=True)
class PlacementH3:
    principal: int
    secondaire: int
    coupure: int = 25
    # reparti : blocs 0-24 sur le principal, 25-49 sur le secondaire ; tensoriel : chaque bloc coupé en deux
    # (h3_tensoriel.TensorielH3).
    mode: str = "reparti"

    def en_dict(self) -> dict:
        return {
            "mode": self.mode,
            "gpu_principal": self.principal,
            "gpu_secondaire": self.secondaire,
            "coupure_blocs": self.coupure if self.mode == "reparti" else None,
            "vae_video": self.secondaire,
            "vae_audio": self.principal,
        }


def lire_gpu_h3(valeur: str | None) -> tuple[int, int] | None:
    if valeur is None or not valeur.strip():
        return None
    try:
        indices = tuple(int(part.strip()) for part in valeur.split(","))
        if len(indices) == 2 and min(indices) >= 0 and indices[0] != indices[1]:
            return indices
    except ValueError:
        pass
    raise ValueError("STUDIO_SEQUENCES_H3_GPU : deux indices CUDA distincts attendus, par exemple 1,0.")


def relever_cartes() -> list[CarteCuda]:
    """NVML par UUID : sous WSL, mem_get_info peut confondre les deux cartes."""
    import torch

    libres = {}
    try:
        resultat = subprocess.run(
            ["nvidia-smi", "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        for ligne in resultat.stdout.splitlines():
            uuid, libre = ligne.split(",")
            libres[uuid.strip().lower().removeprefix("gpu-")] = int(libre.strip()) * 1024**2
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    cartes = []
    for indice in range(torch.cuda.device_count()):
        proprietes = torch.cuda.get_device_properties(indice)
        if proprietes.major < 8:
            continue  # Les composants H3 résidents utilisent BF16 et les noyaux INT8 Ampere ou ultérieurs.
        uuid = str(getattr(proprietes, "uuid", "")).lower().removeprefix("gpu-")
        libre = libres.get(uuid)
        if libre is None:
            if "microsoft" in platform.release().lower():
                # En auto, une mesure ambiguë doit conserver le chemin mono-GPU.
                continue
            libre, _ = torch.cuda.mem_get_info(indice)
        cartes.append(CarteCuda(indice, libre, proprietes.total_memory))
    return cartes


def choisir_placement(
    cartes: list[CarteCuda],
    *,
    diffusion: int,
    video: int,
    audio: int,
    mode: str = "auto",
    gpu: tuple[int, int] | None = None,
    marge_vram: int = int(1.5 * GIO),
) -> PlacementH3 | None:
    """Budgets conservateurs pour les 50 blocs INT8 et les VAE BF16 de H3.

    Le groupe principal contient aussi le refiner et les projections : environ 54 %
    des poids du DiT (55 % réservés, 47 % pour le groupe secondaire).
    Les VAE officiels sont stockés en FP32, chargés en BF16.
    Une marge de calcul de 6 Gio par carte s'ajoute à la marge système.
    """
    if mode not in MODES_H3:
        raise ValueError(f"Placement H3 inconnu : {mode}")
    if mode == "mono":
        return None
    if gpu is not None:
        lire_gpu_h3(",".join(str(indice) for indice in gpu))
    carte_par_indice = {carte.indice: carte for carte in cartes}
    paires = (
        [gpu] if gpu is not None else [(a.indice, b.indice) for a in cartes for b in cartes if a.indice != b.indice]
    )
    # Tensoriel : les 50 blocs (86 % du fichier) moitié-moitié, le reste du DiT sur le principal ; plus les tampons
    # d'échange, compris dans la marge de calcul.
    budgets = {
        "tensoriel": (int(diffusion * 0.58), int(diffusion * 0.45)),
        "reparti": (int(diffusion * 0.55), int(diffusion * 0.47)),
    }
    essais = ("tensoriel", "reparti") if mode == "auto" else (mode,)
    for essai in essais:
        part_principal, part_secondaire = budgets[essai]
        budget_principal = part_principal + audio // 2 + 6 * GIO + marge_vram
        budget_secondaire = part_secondaire + video // 2 + 6 * GIO + marge_vram
        possibles = [
            PlacementH3(a, b, mode=essai)
            for a, b in paires
            if a in carte_par_indice
            and b in carte_par_indice
            and carte_par_indice[a].libre >= budget_principal
            and carte_par_indice[b].libre >= budget_secondaire
        ]
        if possibles:
            return max(possibles, key=lambda p: (carte_par_indice[p.principal].libre, p.principal))
    if mode != "auto":
        raise MemoireInsuffisante(
            f"H3 {'réparti' if mode == 'reparti' else mode} : deux GPU distincts doivent disposer d'au moins "
            f"{budget_principal / GIO:.1f} et {budget_secondaire / GIO:.1f} Gio libres "
            "(principal/audio, secondaire/vidéo). Utiliser H3_PLACEMENT=mono ou auto pour le chemin natif."
        )
    return None


def deplacer(valeur, appareil):
    """Déplace les tenseurs d'une structure sans changer les autres métadonnées."""
    import torch

    if torch.is_tensor(valeur):
        return valeur.to(appareil)
    if isinstance(valeur, tuple):
        return tuple(deplacer(v, appareil) for v in valeur)
    if isinstance(valeur, list):
        return [deplacer(v, appareil) for v in valeur]
    if isinstance(valeur, dict):
        return {k: deplacer(v, appareil) for k, v in valeur.items()}
    return valeur


def rendre_cache_fichiers(chemins):
    """Indication locale au noyau après les lectures terminées ; aucun fichier n'est modifié."""
    if hasattr(os, "posix_fadvise"):
        for chemin in chemins:
            try:
                with open(chemin, "rb") as fichier:
                    os.posix_fadvise(fichier.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass


# Encodeur Qwen3-VL de H3 (INT8 ConvRot, 25,3 Gio : plus qu'une carte). Seul, il tourne sur une carte et relit le reste
# de ses poids sur le disque à chaque passage (53 s et 36 Gio lus par vidéo, 22/10). Réparti : la vision et les
# plongements (2,56 Gio) sur la première carte, les 50 couches du langage (0,454 Gio chacune) partagées entre les deux,
# lus une fois par processus.
COUCHES_ENCODEUR_H3 = 50
FIXE_ENCODEUR_H3 = int(2.56 * GIO)
MARGE_CALCUL_ENCODEUR = 3 * GIO
# Les visuels « deepstack » de Qwen3-VL s'ajoutent après les couches 0 à 2 : elles restent sur la première carte.
COUCHES_MIN_PRINCIPAL = 4


@dataclass(frozen=True, slots=True)
class PlacementEncodeurH3:
    principal: int
    secondaire: int
    coupure: int  # couches [0, coupure) sur le principal

    def en_dict(self) -> dict:
        return {
            "mode": "reparti",
            "gpu_principal": self.principal,
            "gpu_secondaire": self.secondaire,
            "coupure_couches": self.coupure,
        }


def choisir_placement_encodeur(
    cartes: list[CarteCuda],
    *,
    encodeur: int,
    principal: int,
    mode: str = "auto",
    gpu: tuple[int, int] | None = None,
    marge_vram: int = int(1.5 * GIO),
) -> PlacementEncodeurH3 | None:
    """Deux cartes pour l'encodeur de H3, s'il le faut et si leur VRAM libre suffit ; None sinon (une carte).

    `principal` : la carte où tourne déjà l'étape (celle des VAE pour les références). Les couches sont réparties au
    prorata de la place de chaque carte, marge de calcul comprise."""
    if mode not in MODES_H3:
        raise ValueError(f"Placement H3 inconnu : {mode}")
    if mode == "mono":
        return None
    par_indice = {carte.indice: carte for carte in cartes}
    if gpu is None:
        autres = sorted((c for c in cartes if c.indice != principal), key=lambda c: c.libre, reverse=True)
        gpu = (principal, autres[0].indice) if autres else None
    if gpu is None or gpu[0] == gpu[1] or any(indice not in par_indice for indice in gpu):
        return None
    premiere, seconde = par_indice[gpu[0]], par_indice[gpu[1]]
    if premiere.libre >= encodeur + MARGE_CALCUL_ENCODEUR + marge_vram:
        return None  # il tient sur une carte
    par_couche = (encodeur - FIXE_ENCODEUR_H3) / COUCHES_ENCODEUR_H3
    place_premiere = premiere.libre - marge_vram - MARGE_CALCUL_ENCODEUR - FIXE_ENCODEUR_H3
    place_seconde = seconde.libre - marge_vram - MARGE_CALCUL_ENCODEUR
    maximum = min(int(place_premiere // par_couche), COUCHES_ENCODEUR_H3 - 1) if place_premiere > 0 else 0
    minimum = max(COUCHES_MIN_PRINCIPAL, COUCHES_ENCODEUR_H3 - int(max(0.0, place_seconde) // par_couche))
    if maximum < minimum:
        return None
    voulue = round(COUCHES_ENCODEUR_H3 * place_premiere / (place_premiere + place_seconde))
    return PlacementEncodeurH3(premiere.indice, seconde.indice, max(minimum, min(maximum, voulue)))


def placer_modules(modele, cible_de, sauf: set[int] | frozenset[int] = frozenset()) -> None:
    """Monte chaque module DiffSynth du modèle sur la carte `cible_de(module)`, depuis le disque, et l'y laisse. Les
    poids sont lus en direct et copiés au fil de l'eau (chargement_direct), dans l'ordre du fichier. `sauf` : identités
    des modules laissés sur le disque (le parallélisme tensoriel les coupe lui-même)."""
    from diffsynth.core.vram.layers import AutoTorchModule

    from . import chargement_direct

    mappings_cpu = {}
    modules = [(m, cible_de(m)) for m in modele.modules() if isinstance(m, AutoTorchModule) and id(m) not in sauf]
    chargement_direct.monter(modules, lambda module, cible: _monter_module(module, cible, mappings_cpu))


def _monter_module(module, cible, mappings_cpu: dict) -> None:
    """Un module résident sur `cible` : lu depuis le disque au montage, sans plafond de VRAM."""
    import torch
    from diffsynth.core.vram.disk_map import DiskMap

    ancien = getattr(module, "disk_map", None)
    if ancien is not None:
        if id(ancien) not in mappings_cpu:
            mapping = DiskMap(ancien.path, "cpu", torch_dtype=ancien.torch_dtype)
            mapping.rename_dict = ancien.rename_dict
            mappings_cpu[id(ancien)] = mapping
        module.disk_map = mappings_cpu[id(ancien)]
        module.onload_device = "disk"
    module.computation_device = str(cible)
    module.preparing_device = str(cible)
    module.vram_limit = None
    torch.cuda.set_device(cible)
    module.onload()
    module.preparing()


class RepartitionH3:
    """Résidence des poids et transferts aux frontières, limités à ce pipeline."""

    def __init__(self, pipe, placement: PlacementH3):
        import torch

        if len(pipe.dit.blocks) != 50:
            raise RepartitionIndisponible("La répartition H3 attend un diffuseur à 50 blocs.")
        self.principal = torch.device("cuda", placement.principal)
        self.secondaire = torch.device("cuda", placement.secondaire)
        self.placement = placement
        self.cache = {}
        self.crochets = []
        self.methodes_vae = []
        self.modele = weakref.ref(pipe.dit)
        self.pipeline = weakref.ref(pipe)
        self._placer(pipe.dit, diffusion=True)
        self._liberer_lectures_cpu(pipe.dit)
        self._placer(pipe.video_vae, appareil=self.secondaire)
        self._liberer_lectures_cpu(pipe.video_vae)
        self._placer(pipe.audio_vae, appareil=self.principal)
        self._liberer_lectures_cpu(pipe.audio_vae)
        self.crochets.append(pipe.dit.register_forward_pre_hook(self._debut))
        self.crochets.append(pipe.dit.register_forward_hook(self._fin, always_call=True))
        for indice, bloc in enumerate(pipe.dit.blocks):
            appareil = self.secondaire if indice >= placement.coupure else self.principal
            self.crochets.append(bloc.register_forward_pre_hook(self._crochet(appareil), with_kwargs=True))
        self.crochets.append(
            pipe.dit.final_layer.register_forward_pre_hook(self._crochet(self.principal), with_kwargs=True)
        )
        self._adapter_vae(pipe.video_vae, self.secondaire, "video")
        self._adapter_vae(pipe.audio_vae, self.principal, "audio")
        # Les trois composants restent résidents ; ne pas laisser DiffSynth les décharger entre les unités.
        pipe.load_models_to_device = self._garder_residents
        torch.cuda.set_device(self.principal)

    @staticmethod
    def _liberer_lectures_cpu(*modeles):
        """Les poids du composant sont sur GPU : rendre les pages CPU de son chargement.

        DiskMap clone les tenseurs CPU avant leur transfert. Rouvrir ses lecteurs
        supprime les anciens mappings tout en gardant un lecteur fonctionnel ; le
        conseil au noyau porte uniquement sur les fichiers de ces trois composants.
        Aucune éviction n'est effectuée pendant les pas de diffusion.
        """
        mappings, chemins = {}, set()
        for modele in modeles:
            for module in modele.modules():
                mapping = getattr(module, "disk_map", None)
                if mapping is not None:
                    mappings[id(mapping)] = mapping
        for mapping in mappings.values():
            chemins.update(mapping.path)
            mapping.files.clear()
            mapping.flush_files()
        gc.collect()
        rendre_cache_fichiers(chemins)

    def _placer(self, modele, *, appareil=None, diffusion=False):
        """Diffuseur : blocs avant la coupure sur le principal, les suivants sur le secondaire ; VAE sur `appareil`."""
        cibles = {}
        for nom, module in modele.named_modules():
            indice = int(nom.split(".")[1]) if diffusion and nom.startswith("blocks.") else -1
            cibles[id(module)] = appareil or (self.secondaire if indice >= self.placement.coupure else self.principal)
        placer_modules(modele, lambda module: cibles[id(module)])

    def placer_loras(self):
        """Les listes LoRA ne sont pas des paramètres torch : les déplacer explicitement une fois."""
        modele = self.modele()
        if modele is not None:
            for nom, module in modele.named_modules():
                indice = int(nom.split(".")[1]) if nom.startswith("blocks.") else -1
                cible = self.secondaire if indice >= self.placement.coupure else self.principal
                for attribut in ("lora_A_weights", "lora_B_weights"):
                    if hasattr(module, attribut):
                        setattr(module, attribut, [poids.to(cible) for poids in getattr(module, attribut)])

    def _garder_residents(self, model_names):
        pipe = self.pipeline()
        if any(
            nom not in {"dit", "video_vae", "audio_vae"} and getattr(pipe, nom, None) is not None for nom in model_names
        ):
            raise RepartitionIndisponible("Un composant H3 supplémentaire chargé impose le pipeline natif.")

    def _adapter_vae(self, modele, cible, type_vae):
        import torch

        principal = self.principal
        for operation in ("encode", "decode"):
            nom = f"{operation}_{type_vae}"
            original = getattr(modele, nom)
            if nom in modele.__dict__:
                raise RepartitionIndisponible(f"Le VAE possède déjà une surcharge de {nom}.")

            def envelopper(methode, encoder):
                @wraps(methode)
                def relocalisee(*args, **kwargs):
                    with torch.cuda.device(cible):
                        resultat = methode(*deplacer(args, cible), **deplacer(kwargs, cible))
                        return deplacer(resultat, principal) if encoder else resultat

                return relocalisee

            setattr(modele, nom, envelopper(original, operation == "encode"))
            self.methodes_vae.append((weakref.ref(modele), nom))

    def _debut(self, module, args):
        import torch

        self.cache.clear()
        torch.cuda.set_device(self.principal)

    def _fin(self, module, args, sortie):
        import torch

        self.cache.clear()
        torch.cuda.set_device(self.principal)

    def _copier(self, valeur, cible):
        import torch

        if torch.is_tensor(valeur):
            if valeur.device == cible:
                return valeur
            cle = (id(valeur), cible.index)
            if cle not in self.cache:
                # Conserver aussi la source : son identité Python ne doit pas être réutilisée pendant le pas.
                self.cache[cle] = (valeur, valeur.to(cible))
            return self.cache[cle][1]
        if isinstance(valeur, tuple):
            return tuple(self._copier(v, cible) for v in valeur)
        if isinstance(valeur, list):
            return [self._copier(v, cible) for v in valeur]
        if isinstance(valeur, dict):
            return {k: self._copier(v, cible) for k, v in valeur.items()}
        return valeur

    def _crochet(self, cible):
        def crochet(module, args, kwargs):
            import torch

            torch.cuda.set_device(cible)  # Les noyaux Triton utilisent aussi le périphérique courant.
            return self._copier(args, cible), self._copier(kwargs, cible)

        return crochet

    def fermer(self):
        self.cache.clear()
        for crochet in self.crochets:
            crochet.remove()
        self.crochets.clear()
        for reference, nom in self.methodes_vae:
            if (modele := reference()) is not None:
                delattr(modele, nom)
        self.methodes_vae.clear()


class RepartitionEncodeurH3(RepartitionH3):
    """L'encodeur de H3 résident sur deux cartes : vision, plongements et premières couches du langage sur la première,
    les suivantes sur la seconde. Les entrées d'une couche passent sur sa carte (copiées une fois par passage) ; la
    sortie revient sur le principal dans l'unité d'encodage de DiffSynth. À poser une fois les VAE rendus : l'encodeur
    reste ensuite résident pour toutes les demandes du processus."""

    def __init__(self, pipe, placement: PlacementEncodeurH3) -> None:
        import torch

        encodeur = pipe.text_encoder
        couches = getattr(getattr(getattr(encodeur, "model", None), "language_model", None), "layers", None)
        if couches is None or len(couches) != COUCHES_ENCODEUR_H3:
            raise RepartitionIndisponible("La répartition de l'encodeur H3 attend Qwen3-VL à 50 couches.")
        self.principal = torch.device("cuda", placement.principal)
        self.secondaire = torch.device("cuda", placement.secondaire)
        self.placement = placement
        self.cache = {}
        self.crochets = []
        self.methodes_vae = []
        self.pipeline = weakref.ref(pipe)
        cibles = {}
        for indice, couche in enumerate(couches):
            for module in couche.modules():
                cibles[id(module)] = self.secondaire if indice >= placement.coupure else self.principal
        placer_modules(encodeur, lambda module: cibles.get(id(module), self.principal))
        self._liberer_lectures_cpu(encodeur)
        self.crochets.append(encodeur.register_forward_pre_hook(self._debut))
        self.crochets.append(encodeur.register_forward_hook(self._fin, always_call=True))
        for indice, couche in enumerate(couches):
            cible = self.secondaire if indice >= placement.coupure else self.principal
            self.crochets.append(couche.register_forward_pre_hook(self._crochet(cible), with_kwargs=True))
        # Résident : DiffSynth ne doit plus le décharger (ni monter d'autre modèle) pendant l'encodage.
        pipe.load_models_to_device = self._garder_resident
        torch.cuda.set_device(self.principal)

    def _garder_resident(self, model_names):
        pipe = self.pipeline()
        noms = [model_names] if isinstance(model_names, str) else list(model_names)
        if any(nom != "text_encoder" and getattr(pipe, nom, None) is not None for nom in noms):
            raise RepartitionIndisponible("Un autre composant H3 chargé pendant l'encodage réparti.")

    def fermer(self):
        super().fermer()
        if (pipe := self.pipeline()) is not None:
            pipe.__dict__.pop("load_models_to_device", None)
