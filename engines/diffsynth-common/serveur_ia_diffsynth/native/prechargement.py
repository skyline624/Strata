"""Vendored from studio-sequences (French identifiers kept on purpose, see native/__init__.py).

Préchargement des couches du DiT relues depuis la RAM, pendant le calcul des couches précédentes.

DiffSynth relit une couche restée en RAM à chaque appel : copie profonde sur le CPU, puis envoi au GPU, à
2,2 Gio/s sous WSL. Pour les 19,5 Gio du DiT de H3, cela fait 9 s par pas de diffusion (mesure du 3 octobre
2026). Les couches sont appelées dans le même ordre à chaque pas : le premier pas apprend cet ordre, puis un fil
d'exécution prépare les couches à venir sur un flux CUDA séparé pendant que le GPU calcule (un bloc calcule
environ 1,6 s, sa copie en prend 0,17). Une couche imprévue, ou dont la copie échoue, passe par le chemin
d'origine.
"""

from __future__ import annotations

import copy
import weakref
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

# Couches d'avance : deux blocs du DiT de H3 (quatre couches par bloc), environ 0,8 Go de VRAM.
PROFONDEUR = 8


class Prechargeur:
    """Sert les couches dans l'ordre appris au premier pas, en lançant la copie des suivantes.

    Les couches ne sont tenues que par des références faibles : quand le pipeline est supprimé en fin d'étape,
    ses couches (LoRA compris) et leurs copies préchargées sont rendues avec lui.
    """

    def __init__(self, transport, profondeur: int = PROFONDEUR, a_precharger: Callable[[Any], bool] | None = None):
        self._transport = transport
        self._profondeur = profondeur
        self._a_precharger = a_precharger or (lambda _couche: True)
        self._vues: list[weakref.ref] = []
        self._vues_ensemble: weakref.WeakSet = weakref.WeakSet()
        self._ordre: list[weakref.ref] | None = None
        self._position: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
        self._attente: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()

    @property
    def en_cours(self) -> int:
        return len(self._attente)

    def module(self, couche, direct: Callable[[], Any]):
        """Module prêt pour le calcul : la copie préchargée de cette couche, sinon `direct()`."""
        futur = self._attente.pop(couche, None)
        self._apprendre(couche)
        if couche in self._position:
            self._planifier(self._position[couche])
        if futur is not None:
            try:
                return self._transport.recevoir(futur.result())
            except Exception:  # noqa: BLE001 - une copie en échec laisse le chemin d'origine faire le travail
                pass
        return direct()

    def _apprendre(self, couche) -> None:
        if self._ordre is not None:
            return
        if couche in self._vues_ensemble:
            # Retour d'une couche déjà vue : un pas complet est passé, l'ordre est connu.
            self._ordre = self._vues
            for indice, reference in enumerate(self._ordre):
                if (vue := reference()) is not None:
                    self._position[vue] = indice
        else:
            self._vues.append(weakref.ref(couche))
            self._vues_ensemble.add(couche)

    def _planifier(self, indice: int) -> None:
        nombre = len(self._ordre)
        fenetre = [self._ordre[(indice + pas) % nombre]() for pas in range(1, min(self._profondeur, nombre - 1) + 1)]
        fenetre = [couche for couche in fenetre if couche is not None]
        for couche in [couche for couche in list(self._attente.keys()) if all(couche is not f for f in fenetre)]:
            del self._attente[couche]  # ordre changé : copie abandonnée, sa mémoire est rendue
        for couche in fenetre:
            if couche not in self._attente and self._a_precharger(couche):
                self._attente[couche] = self._transport.lancer(couche)


class TransportCuda:
    """Copie d'une couche sur un flux CUDA séparé, dans un fil d'exécution : le GPU calcule pendant l'envoi."""

    def __init__(self):
        self._executeur = ThreadPoolExecutor(max_workers=1, thread_name_prefix="prechargement")
        self._flux = None

    def lancer(self, couche) -> Future:
        return self._executeur.submit(self._copier, couche)

    def _copier(self, couche):
        import torch

        if self._flux is None:
            self._flux = torch.cuda.Stream()
        with torch.cuda.stream(self._flux):
            module = copy.deepcopy(couche.module).to(device=couche.computation_device, non_blocking=True)
            fin = torch.cuda.Event()
            fin.record(self._flux)
        return module, fin

    def recevoir(self, resultat):
        """Rend le module utilisable sur le flux courant (attente de la copie, mémoire suivie par ce flux)."""
        import torch

        module, fin = resultat
        flux = torch.cuda.current_stream()
        flux.wait_event(fin)
        for tenseur in tenseurs(module):
            tenseur.record_stream(flux)
        return module


def tenseurs(module) -> Iterator:
    """Tenseurs réels d'un module, y compris ceux des sous-classes (`QuantizedTensor` : données INT8 et échelles)."""
    for tenseur in [*module.parameters(), *module.buffers()]:
        yield from _interieurs(tenseur)


def _interieurs(tenseur) -> Iterator:
    if hasattr(type(tenseur), "__tensor_flatten__"):
        noms, _contexte = tenseur.__tensor_flatten__()
        for nom in noms:
            yield from _interieurs(getattr(tenseur, nom))
    else:
        yield tenseur


def installer(profondeur: int = PROFONDEUR) -> None:
    """Précharge, pour tout le processus, les couches quantifiées que DiffSynth relit depuis la RAM."""
    from diffsynth.core.vram.layers import AutoWrappedQuantizedModule

    if getattr(AutoWrappedQuantizedModule.computation_module, "prechargement", False):
        return
    origine = AutoWrappedQuantizedModule.computation_module

    def relue_depuis_la_ram(couche) -> bool:
        lieu = couche.preparing_device if couche.state == 2 else couche.onload_device
        return lieu != couche.computation_device and lieu != "disk"

    prechargeur = Prechargeur(TransportCuda(), profondeur, a_precharger=relue_depuis_la_ram)

    def computation_module(self):
        if not relue_depuis_la_ram(self):
            return origine(self)
        return prechargeur.module(self, lambda: origine(self))

    computation_module.prechargement = True
    AutoWrappedQuantizedModule.computation_module = computation_module
