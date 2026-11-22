"""Vendored from studio-sequences (French identifiers kept on purpose, see native/__init__.py).

H3 en parallélisme tensoriel (26/10) : les deux cartes calculent chaque bloc du DiT en même temps.
En placement réparti (h3_multi_gpu.RepartitionH3), les blocs 0-24 sont sur une carte et 25-49 sur l'autre : elles
se relaient sans jamais calculer ensemble. Ici, chaque bloc est coupé en deux, à la manière de Megatron :
- attn.qkv_proj et mlp.fc1 sont coupés sur la sortie (têtes 0-27 / 28-55 ; moitié de la porte et de la valeur),
  attn.out_proj et mlp.fc2 sur l'entrée : chaque carte rend une somme partielle, que l'autre lui envoie ;
- normes et modulations sont refaites sur les deux cartes, le flux résiduel vit sur les deux ;
- la projection adaLN (petite) tourne sur la carte principale, ses six sorties sont copiées sur la seconde.
Un seul processus pilote les deux cartes : les lancements CUDA sont asynchrones, les cartes calculent ensemble, et le
pipeline DiffSynth (encodeur, VAE, LoRA, lots) reste le même. Sans P2P (GeForce), les sommes partielles passent par
deux tampons verrouillés en RAM, en morceaux, les deux sens à la fois : 27 ms pour 198 Mo (vidéo de 5 s), mieux que
NCCL sur cette machine (29 ms). Bloc H3 de 5 s : 343 ms sur une carte, 228 ms à deux (×1,5) ; le gain grandit avec
la durée (l'attention se partage sans échange).
Poids INT8 (comfy-kitchen, échelle par ligne, rotation ConvRot par groupes de l'entrée) : une coupe sur la sortie
garde ses lignes et leurs échelles ; une coupe sur l'entrée doit tomber sur un multiple du groupe de rotation. Le
calcul n'est pas identique au bit près au placement réparti (ordre des sommes, échelles des activations par moitié).
Toute structure inattendue lève RepartitionIndisponible avant toute modification : h3_diffsynth revient alors au
placement réparti.
"""

from __future__ import annotations

import dataclasses
import gc
import mmap
import threading
import types
import warnings
import weakref
from typing import Any

from . import chargement_direct
from .h3_multi_gpu import (
    PlacementH3,
    RepartitionH3,
    RepartitionIndisponible,
    _monter_module,
)

BLOCS_H3 = 50
MORCEAUX_ECHANGE = 4
# Tampon verrouillé du montage, par carte et en double : la plus grande moitié de couche (fc1, 77 Mo).
TAMPON_COUPE = 96 * 2**20
# Les quatre couches coupées de chaque bloc, et le sens de la coupe.
COUPES = {"attn.qkv_proj": "qkv", "attn.out_proj": "entree", "mlp.fc1": "porte", "mlp.fc2": "entree"}


def _interieur(module):
    """Le module torch sous une enveloppe DiffSynth (AutoWrappedModule), ou le module lui-même."""
    from diffsynth.core.vram.layers import AutoWrappedModule

    return module.module if isinstance(module, AutoWrappedModule) else module


def lignes_de_la_part(coupe: str, sorties: int, part: int, parts: int = 2) -> list[tuple[int, int]]:
    """Plages de lignes (sorties) gardées par la part `part`, pour une coupe sur la sortie.
    qkv : [q | k | v], chacun coupé par têtes ; porte : [porte | valeur], chacune coupée en deux."""
    tiers = {"qkv": 3, "porte": 2}[coupe]
    if sorties % (tiers * parts):
        raise RepartitionIndisponible(f"{sorties} sorties ne se coupent pas en {tiers} x {parts}.")
    morceau = sorties // tiers
    largeur = morceau // parts
    return [(t * morceau + part * largeur, t * morceau + (part + 1) * largeur) for t in range(tiers)]


def colonnes_de_la_part(entrees: int, part: int, parts: int = 2, groupe: int = 1) -> tuple[int, int]:
    """Plage d'entrées gardée par la part `part`, pour une coupe sur l'entrée ; elle tombe sur un multiple de `groupe`."""
    largeur = entrees // parts
    if entrees % parts or largeur % groupe:
        raise RepartitionIndisponible(f"{entrees} entrées ne se coupent pas en {parts} (groupe de {groupe}).")
    return part * largeur, (part + 1) * largeur


def _prendre_lignes(tenseur, plages):
    import torch

    return torch.cat([tenseur[a:b] for a, b in plages], dim=0).contiguous()


def couper_poids(poids, coupe: str, part: int):
    """La part `part` d'un poids [sorties, entrées] : tenseur ordinaire, ou QuantizedTensor INT8 de comfy-kitchen."""
    params = getattr(poids, "_params", None)
    sorties, entrees = poids.shape
    if params is None:
        if coupe == "entree":
            a, b = colonnes_de_la_part(entrees, part)
            return poids[:, a:b].contiguous()
        return _prendre_lignes(poids, lignes_de_la_part(coupe, sorties, part))
    from comfy_kitchen.tensor import QuantizedTensor

    if getattr(params, "transposed", False):
        raise RepartitionIndisponible("Poids INT8 transposé : coupe non prévue.")
    qdata, echelle = poids._qdata, params.scale
    if tuple(qdata.shape) != (sorties, entrees):
        raise RepartitionIndisponible(f"Poids INT8 de forme {tuple(qdata.shape)} inattendue.")
    par_ligne = getattr(echelle, "dim", lambda: 0)() == 2 and echelle.shape[0] == sorties
    if coupe == "entree":
        groupe = int(params.convrot_groupsize) if getattr(params, "convrot", False) else 1
        a, b = colonnes_de_la_part(entrees, part, groupe=groupe)
        qdata, forme = qdata[:, a:b].contiguous(), (sorties, b - a)
    else:
        plages = lignes_de_la_part(coupe, sorties, part)
        qdata = _prendre_lignes(qdata, plages)
        if par_ligne:
            echelle = _prendre_lignes(echelle, plages)
        forme = (qdata.shape[0], entrees)
    import torch

    return QuantizedTensor(qdata, poids._layout_cls,
                           dataclasses.replace(params, scale=echelle, orig_shape=torch.Size(forme)))


def couper_lora(lora_a, lora_b, coupe: str, part: int, sorties: int, entrees: int):
    """LoRA (A [r, entrées], B [sorties, r]) de la part : B coupé sur la sortie, A sur l'entrée."""
    if coupe == "entree":
        a, b = colonnes_de_la_part(entrees, part)
        return lora_a[:, a:b].contiguous(), lora_b
    return lora_a, _prendre_lignes(lora_b, lignes_de_la_part(coupe, sorties, part))


class Moitie:
    """Une couche coupée, résidente sur une carte : calcul INT8 (ou ordinaire) et LoRA ajoutés en place."""

    def __init__(self, poids, appareil, coupe: str, modele_lineaire=None) -> None:
        import torch

        self.appareil = appareil
        self.coupe = coupe
        self.loras: list[tuple[Any, Any]] = []
        if hasattr(poids, "_params"):
            from comfy_kitchen.tensor import QuantizedTensor

            params = dataclasses.replace(poids._params, scale=poids._params.scale.to(appareil))
            poids = QuantizedTensor(poids._qdata.to(appareil), poids._layout_cls, params)
            sorties, entrees = poids.shape
            lineaire = type(modele_lineaire)(entrees, sorties, False, layout=modele_lineaire.layout,
                                             compute_dtype=modele_lineaire.compute_dtype)
            lineaire.weight = torch.nn.Parameter(poids, requires_grad=False)
            self.lineaire = lineaire
        else:
            poids = poids.to(appareil)
            self.lineaire = lambda x, p=poids: torch.nn.functional.linear(x, p)

    def __call__(self, x):
        sortie = self.lineaire(x)
        if self.loras:
            entree, plate = x.reshape(-1, x.shape[-1]), sortie.view(-1, sortie.shape[-1])
            for lora_a, lora_b in self.loras:
                plate.addmm_(entree @ lora_a.T, lora_b.T)
        return sortie


class Echangeur:
    """Somme de deux partiels (un par carte) sur les deux cartes, par deux tampons verrouillés en RAM.
    Chaque morceau descend de sa carte pendant que le précédent monte sur l'autre ; les deux sens vont ensemble."""

    def __init__(self, appareils, morceaux: int = MORCEAUX_ECHANGE) -> None:
        import torch

        self.appareils = appareils
        self.morceaux = morceaux
        self.descente = [torch.cuda.Stream(a) for a in appareils]
        self.montee = [torch.cuda.Stream(a) for a in appareils]
        self.relais: list = [None, None]
        self.recus: list = [None, None]

    def _tampons(self, nombre: int, dtype) -> None:
        import torch

        if self.relais[0] is None or self.relais[0].numel() < nombre or self.relais[0].dtype != dtype:
            self.relais = [None, None]
            self.recus = [None, None]
            gc.collect()
            self.relais = [torch.empty(nombre, dtype=dtype).pin_memory() for _ in self.appareils]
            self.recus = [torch.empty(nombre, dtype=dtype, device=a) for a in self.appareils]

    def sommer(self, partiels: list) -> list:
        import torch

        nombre = partiels[0].numel()
        self._tampons(nombre, partiels[0].dtype)
        plats = [p.reshape(-1) for p in partiels]
        for d, appareil in enumerate(self.appareils):
            courant = torch.cuda.current_stream(appareil)
            self.descente[d].wait_stream(courant)
            self.montee[d].wait_stream(courant)
        for i in range(self.morceaux):
            a, b = i * nombre // self.morceaux, (i + 1) * nombre // self.morceaux
            descendus = []
            for d in (0, 1):
                with torch.cuda.stream(self.descente[d]):
                    self.relais[d][a:b].copy_(plats[d][a:b], non_blocking=True)
                    evenement = torch.cuda.Event()
                    evenement.record(self.descente[d])
                    descendus.append(evenement)
            for d in (0, 1):
                self.montee[d].wait_event(descendus[1 - d])
                with torch.cuda.stream(self.montee[d]):
                    self.recus[d][a:b].copy_(self.relais[1 - d][a:b], non_blocking=True)
        for d, appareil in enumerate(self.appareils):
            courant = torch.cuda.current_stream(appareil)
            courant.wait_stream(self.montee[d])
            courant.wait_stream(self.descente[d])
            with torch.cuda.device(appareil):
                plats[d].add_(self.recus[d][:nombre])
        return partiels


class Copieur:
    """Envoie sur sa carte la moitié d'un poids lu sur le processeur : copie dans un tampon verrouillé (deux par carte,
    en alternance), puis copie sans attente sur le flux de la carte. Un envoi depuis une mémoire ordinaire plafonnait
    à 2 Go/s (le pilote recopie par un petit tampon)."""

    def __init__(self, appareils, octets: int = TAMPON_COUPE) -> None:
        import torch

        self.appareils = appareils
        self.tampons = [[torch.empty(octets, dtype=torch.uint8).pin_memory() for _ in range(2)] for _ in appareils]
        self.flux = [torch.cuda.Stream(appareil) for appareil in appareils]
        self.envois: list[list] = [[None, None] for _ in appareils]
        self.tours = [0 for _ in appareils]

    def _envoyer(self, source, part: int, morceaux=None):
        """`source` (ou ses lignes `morceaux`) dans un tampon, puis vers la carte `part` ; rend le tenseur de la carte."""
        import torch

        lignes = sum(b - a for a, b in morceaux) if morceaux is not None else source.shape[0]
        forme = (lignes, *source.shape[1:])
        octets = int(torch.Size(forme).numel()) * source.element_size()
        tour = self.tours[part] % 2
        self.tours[part] += 1
        if self.envois[part][tour] is not None:
            self.envois[part][tour].synchronize()  # l'envoi qui lisait ce tampon est passé
        tampon = self.tampons[part][tour]
        if octets > tampon.numel():
            tampon = self.tampons[part][tour] = torch.empty(octets, dtype=torch.uint8).pin_memory()
        vue = tampon[:octets].view(source.dtype).view(forme)
        if morceaux is None:
            vue.copy_(source)
        else:
            debut = 0
            for a, b in morceaux:
                vue[debut:debut + b - a].copy_(source[a:b])
                debut += b - a
        destination = torch.empty(forme, dtype=source.dtype, device=self.appareils[part])
        with torch.cuda.stream(self.flux[part]):
            destination.copy_(vue, non_blocking=True)
            envoi = torch.cuda.Event()
            envoi.record(self.flux[part])
        self.envois[part][tour] = envoi
        return destination

    def couper(self, poids, coupe: str, part: int):
        """La part `part` d'un poids INT8 de comfy-kitchen, déjà sur sa carte (QuantizedTensor)."""
        import torch
        from comfy_kitchen.tensor import QuantizedTensor

        params = poids._params
        if getattr(params, "transposed", False):
            raise RepartitionIndisponible("Poids INT8 transposé : coupe non prévue.")
        qdata, echelle = poids._qdata, params.scale
        sorties, entrees = qdata.shape
        par_ligne = echelle.dim() == 2 and echelle.shape[0] == sorties
        if coupe == "entree":
            groupe = int(params.convrot_groupsize) if getattr(params, "convrot", False) else 1
            a, b = colonnes_de_la_part(entrees, part, groupe=groupe)
            donnees = self._envoyer(qdata[:, a:b], part)
        else:
            plages = lignes_de_la_part(coupe, sorties, part)
            donnees = self._envoyer(qdata, part, plages)
            if par_ligne:
                echelle = _prendre_lignes(echelle, plages)
        appareil = self.appareils[part]
        return QuantizedTensor(donnees, poids._layout_cls, dataclasses.replace(
            params, scale=echelle.to(appareil), orig_shape=torch.Size(tuple(donnees.shape))))

    def terminer(self) -> None:
        for flux in self.flux:
            flux.synchronize()
        self.tampons = []


class TensorielH3(RepartitionH3):
    """Le DiT de H3 coupé en deux sur `placement.principal` et `placement.secondaire` ; VAE comme en réparti."""

    def __init__(self, pipe, placement: PlacementH3) -> None:
        import torch
        from diffsynth.core.vram.layers import AutoTorchModule

        dit = pipe.dit
        self._verifier(dit)
        self.principal = torch.device("cuda", placement.principal)
        self.secondaire = torch.device("cuda", placement.secondaire)
        self.appareils = (self.principal, self.secondaire)
        self.placement = placement
        self.cache: dict = {}
        self.crochets: list = []
        self.methodes_vae: list = []
        self.formes: list[dict] = []
        self.modele = weakref.ref(dit)
        self.pipeline = weakref.ref(pipe)
        self._sortie = None
        self._bornes = None
        self.echangeur = Echangeur(self.appareils)
        # Le DiT sur la carte principale par le chargeur direct, sauf les couches coupées (86 % du fichier) : lues dans
        # le fichier projeté en mémoire (la réserve en RAM, ou le cache du noyau), chaque moitié copiée dans un tampon
        # verrouillé puis envoyée sans attendre sur sa carte (Copieur), dans l'ordre du fichier. 27/10 : 4,1 Go/s ;
        # avant, montées entières sur la principale puis coupées : 19,5 Gio en 16,4 s.
        self.moities = [{} for _ in dit.blocks]
        self._coupees = {id(_sous_module(bloc, nom)): (indice, nom, coupe)
                         for indice, bloc in enumerate(dit.blocks) for nom, coupe in COUPES.items()}
        lectures_cpu: dict = {}
        modules = [(m, self.principal) for m in dit.modules()
                   if isinstance(m, AutoTorchModule) and id(m) not in self._coupees]
        chargement_direct.monter(modules, lambda module, cible: _monter_module(module, cible, lectures_cpu))
        coupees = [(m, None) for m in dit.modules() if id(m) in self._coupees]
        copieur = Copieur(self.appareils)
        for couche, _ in chargement_direct.ordonner(coupees):
            self._monter_coupee(couche, lectures_cpu, copieur)
        copieur.terminer()
        manquantes = [(i, nom) for i, moities in enumerate(self.moities) for nom in COUPES if nom not in moities]
        if manquantes:
            raise RepartitionIndisponible(f"Couches coupées non montées : {manquantes[:3]}…")
        self.repliques = [self._repliquer(bloc) for bloc in dit.blocks]
        self._liberer_lectures_cpu(dit)
        self._placer(pipe.video_vae, appareil=self.secondaire)
        self._liberer_lectures_cpu(pipe.video_vae)
        self._placer(pipe.audio_vae, appareil=self.principal)
        self._liberer_lectures_cpu(pipe.audio_vae)
        self.crochets.append(dit.register_forward_pre_hook(self._debut))
        self.crochets.append(dit.register_forward_hook(self._fin, always_call=True))
        for indice, bloc in enumerate(dit.blocks):
            bloc.forward = types.MethodType(self._fabriquer_bloc(indice), bloc)
        self._adapter_vae(pipe.video_vae, self.secondaire, "video")
        self._adapter_vae(pipe.audio_vae, self.principal, "audio")
        pipe.load_models_to_device = self._garder_residents
        torch.cuda.set_device(self.principal)

    # --- Vérification et montage ----------------------------------------------------------------------------------

    @staticmethod
    def _verifier(dit) -> None:
        blocs = getattr(dit, "blocks", None)
        if blocs is None or len(blocs) != BLOCS_H3:
            raise RepartitionIndisponible("Le parallélisme tensoriel H3 attend un diffuseur à 50 blocs.")
        bloc = blocs[0]
        attn = getattr(bloc, "attn", None)
        if attn is None or getattr(attn.forward, "__func__", None) is None:
            raise RepartitionIndisponible("Bloc H3 sans attention reconnue.")
        if attn.forward.__func__.__name__ != "_comfy_attention_forward":
            raise RepartitionIndisponible("Seul le DiT H3 « comfy » ([q | k | v]) est coupé en tensoriel.")
        if attn.num_heads % 2:
            raise RepartitionIndisponible(f"{attn.num_heads} têtes ne se partagent pas en deux.")
        for nom in ("norm1", "norm2", "adaln_proj", "mlp"):
            if not hasattr(bloc, nom):
                raise RepartitionIndisponible(f"Bloc H3 sans {nom}.")

    def _monter_coupee(self, couche, lectures_cpu: dict, copieur: Copieur) -> None:
        """Coupe une couche lue dans le fichier projeté en mémoire ; chaque moitié part sur sa carte par le copieur."""
        import torch
        from diffsynth.core.vram.layers import AutoWrappedQuantizedModule

        indice, nom, coupe = self._coupees[id(couche)]
        if isinstance(couche, AutoWrappedQuantizedModule) and couche.disk_offload:
            modele = _couche_depuis_la_ram(couche)
            poids = modele.weight
            moities = [copieur.couper(poids, coupe, part) for part in range(len(self.appareils))]
        else:
            torch.cuda.set_device(self.principal)
            _monter_module(couche, self.principal, lectures_cpu)
            modele = _interieur(couche)
            poids = getattr(modele, "weight", None)
            if poids is None or poids.device.type == "meta":
                raise RepartitionIndisponible(f"Poids illisible pour {getattr(couche, 'name', nom)}.")
            poids = poids.detach()
            moities = [couper_poids(poids, coupe, part) for part in range(len(self.appareils))]
        self.moities[indice][nom] = [Moitie(moitie, appareil, coupe, modele)
                                     for moitie, appareil in zip(moities, self.appareils, strict=True)]
        del poids, modele
        _alleger(couche)

    def _repliquer(self, bloc) -> dict:
        """Poids des normes du bloc sur la seconde carte (la principale garde les modules d'origine)."""
        replique = {}
        for nom in ("norm1", "norm2", "attn.q_norm", "attn.k_norm"):
            norme = _interieur(_sous_module(bloc, nom))
            replique[nom] = (norme.weight.detach().to(self.secondaire), norme.eps)
        return replique

    def placer_loras(self):
        """LoRA chargés après le montage : ceux des couches coupées sont coupés aussi, les autres vont sur la principale."""
        import torch

        dit = self.modele()
        if dit is None:
            return
        coupees = set()
        for indice, bloc in enumerate(dit.blocks):
            for nom, coupe in COUPES.items():
                couche = _sous_module(bloc, nom)
                coupees.add(id(couche))
                paires = list(zip(getattr(couche, "lora_A_weights", []), getattr(couche, "lora_B_weights", []),
                                  strict=True))
                for part, moitie in enumerate(self.moities[indice][nom]):
                    moitie.loras = []
                    for lora_a, lora_b in paires:
                        a, b = couper_lora(lora_a, lora_b, coupe, part, couche.out_features, couche.in_features)
                        moitie.loras.append((a.to(moitie.appareil, torch.bfloat16),
                                             b.to(moitie.appareil, torch.bfloat16)))
                if paires:
                    couche.lora_A_weights.clear()
                    couche.lora_B_weights.clear()
        for module in dit.modules():
            if id(module) in coupees:
                continue
            for attribut in ("lora_A_weights", "lora_B_weights"):
                if hasattr(module, attribut):
                    setattr(module, attribut, [poids.to(self.principal) for poids in getattr(module, attribut)])

    # --- Calcul ---------------------------------------------------------------------------------------------------

    def _debut(self, module, args):
        super()._debut(module, args)
        self._sortie = None
        self._bornes = None

    def _fin(self, module, args, sortie):
        super()._fin(module, args, sortie)
        self._sortie = None
        self._bornes = None

    def _fabriquer_bloc(self, indice: int):
        tensoriel = self

        def forward(bloc, x, *, t_emb, combined_indices, rope_freqs, cu_seqlens, max_seqlen):
            return tensoriel._bloc(indice, bloc, x, t_emb, combined_indices, rope_freqs, cu_seqlens)

        return forward

    def _bloc(self, indice, bloc, x, t_emb, combined_indices, rope_freqs, cu_seqlens):
        import torch
        from diffsynth.models import minimax_h3_dit as h3

        principal, secondaire = self.appareils
        torch.cuda.set_device(principal)
        if self._bornes is None:
            self._bornes = cu_seqlens.tolist()  # une synchronisation par passage du DiT, pas par bloc
        modulations = [bloc.adaln_proj(t_emb)]
        # Les modulations sont propres au bloc : le cache les retiendrait pendant tout le pas.
        modulations.append(tuple(m.to(secondaire) for m in modulations[0]))
        indices = [combined_indices, self._copier(combined_indices, secondaire)]
        frequences = [rope_freqs, self._copier(rope_freqs, secondaire)]
        if self._sortie is not None and x is self._sortie[0]:
            flux = [x, self._sortie[1]]
        else:
            flux = [x, x.to(secondaire, non_blocking=True)]
        moities = self.moities[indice]
        replique = self.repliques[indice]
        attn = bloc.attn
        tetes, dim = attn.num_heads // 2, attn.head_dim

        def norme(part, nom, valeur):
            if part == 0:
                return _sous_module(bloc, nom)(valeur)
            poids, eps = replique[nom]
            return torch.nn.functional.rms_norm(valeur, (valeur.shape[-1],), poids, eps)

        partiels = [None, None]
        for part, appareil in enumerate(self.appareils):
            with torch.cuda.device(appareil):
                decalage, echelle = modulations[part][0], modulations[part][1]
                h = h3._modulate_scale_shift(norme(part, "norm1", flux[part]), decalage, echelle, indices[part])
                total = h.shape[0]
                qkv = moities["attn.qkv_proj"][part](h).view(total, 3, tetes, dim)
                q = norme(part, "attn.q_norm", qkv[:, 0])
                k = norme(part, "attn.k_norm", qkv[:, 1])
                v = qkv[:, 2]
                if frequences[part] is not None:
                    q = h3._apply_rope(q, frequences[part])
                    k = h3._apply_rope(k, frequences[part])
                sortie = torch.empty_like(q)
                for debut, fin in zip(self._bornes[:-1], self._bornes[1:], strict=True):
                    if fin == debut:
                        continue
                    morceaux = [t[debut:fin].transpose(0, 1).unsqueeze(0) for t in (q, k, v)]
                    sortie[debut:fin] = h3.attention_forward(*morceaux, scale=attn.softmax_scale).squeeze(0).transpose(0, 1)
                    del morceaux
                partiels[part] = moities["attn.out_proj"][part](sortie.reshape(total, tetes * dim))
                del h, qkv, q, k, v, sortie
        partiels = self.echangeur.sommer(partiels)
        for part, appareil in enumerate(self.appareils):
            with torch.cuda.device(appareil):
                porte = modulations[part][2]
                flux[part] = h3._modulate_gate(flux[part], porte, partiels[part], indices[part])
                h = h3._modulate_scale_shift(norme(part, "norm2", flux[part]), modulations[part][3],
                                             modulations[part][4], indices[part])
                porte_mlp, valeur = moities["mlp.fc1"][part](h).chunk(2, dim=-1)
                activation = torch.nn.functional.silu(porte_mlp)
                activation.mul_(valeur)
                del h, porte_mlp, valeur
                partiels[part] = moities["mlp.fc2"][part](activation)
                del activation
        partiels = self.echangeur.sommer(partiels)
        for part, appareil in enumerate(self.appareils):
            with torch.cuda.device(appareil):
                flux[part] = h3._modulate_gate(flux[part], modulations[part][5], partiels[part], indices[part])
        torch.cuda.set_device(principal)
        self._sortie = (flux[0], flux[1])
        return flux[0]

    def fermer(self):
        dit = self.modele()
        if dit is not None:
            for bloc in dit.blocks:
                bloc.__dict__.pop("forward", None)
        self._sortie = None
        self.moities = []
        self.repliques = []
        super().fermer()


def _sous_module(bloc, nom: str):
    module = bloc
    for morceau in nom.split("."):
        module = getattr(module, morceau)
    return module


_PROJECTIONS: dict = {}
_VERROU_PROJECTIONS = threading.Lock()


def _tenseur_projete(chemin: str, cle: str):
    """Tenseur d'un fichier safetensors, vu sans copie dans le fichier projeté en mémoire (lecture seule)."""
    import numpy
    import torch

    from .chargement_direct import _types, entete

    with _VERROU_PROJECTIONS:
        if chemin not in _PROJECTIONS:
            with open(chemin, "rb") as fichier:
                _PROJECTIONS[chemin] = mmap.mmap(fichier.fileno(), 0, access=mmap.ACCESS_READ)
        projection = _PROJECTIONS[chemin]
    debut, tete = entete(chemin)
    info = tete[cle]
    a, b = info["data_offsets"]
    octets = numpy.frombuffer(projection, dtype=numpy.uint8, count=b - a, offset=debut + a)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # lecture seule : seules des copies en sortent
        brut = torch.from_numpy(octets)
    return brut.view(_types()[info["dtype"]]).reshape(info["shape"]) if b > a else brut


def _couche_depuis_la_ram(couche):
    """La couche INT8 entière sur le processeur, rebâtie par DiffSynth à partir des tenseurs du fichier (vus sans copie),
    comme son _load_from_disk mais sans l'envoyer sur une carte."""
    carte = couche.disk_map
    etat = {}
    for nom in couche._disk_required_keys():
        cle = carte.rename_dict.get(nom, nom) if carte.rename_dict is not None else nom
        etat[nom] = _tenseur_projete(carte.path[carte.name_map[cle]], cle)
    reconstruit = couche.quantize.unflatten_state_dict(etat, couche.metadata or {})
    prefixe = couche.name + "."
    coquille = couche.quantize.build_quantized_shell(couche.module, couche.computation_dtype, layer_name=couche.name)
    coquille.load_state_dict({cle[len(prefixe):]: valeur for cle, valeur in reconstruit.items()}, assign=True)
    return coquille


def _alleger(couche) -> None:
    """La couche d'origine ne calcule plus (ses moitiés la remplacent) : rendre ses poids lus sur le CPU."""
    from diffsynth.core.vram.layers import AutoWrappedQuantizedModule

    if isinstance(couche, AutoWrappedQuantizedModule) and couche.disk_offload:
        couche.module = couche.quantize.build_quantized_shell(couche.module, couche.computation_dtype,
                                                             layer_name=couche.name)
        couche.state = 0
