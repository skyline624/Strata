"""Vendored from studio-sequences (French identifiers kept on purpose, see native/__init__.py).

Placement LTX-2.5 sur deux GPU : DiT réparti par blocs pendant la diffusion, tuiles du VAE vidéo au décodage.

Diffusion : même principe que la répartition H3 (h3_multi_gpu). Les opérations DiffSynth restent natives, seuls les
poids et les entrées aux frontières des blocs changent de carte. Les 48 blocs calculent l'un après l'autre : la
seconde carte n'ajoute pas de puissance de calcul, elle donne la VRAM qui évite de remonter le DiT par morceaux à
chaque pas ; l'encodeur VAE et le suréchantillonneur restent sur la première.

Décodage : chaque carte garde une copie du décodeur vidéo et les tuiles, indépendantes, se partagent entre elles.
Les deux cartes calculent en même temps : c'est un gain de calcul.
"""

from __future__ import annotations

import dataclasses
import queue
import time
import weakref
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass

from .h3_multi_gpu import CarteCuda, RepartitionH3, RepartitionIndisponible, placer_modules
from .memoire import GIO, MemoireInsuffisante

MODES_LTX = ("mono", "auto", "reparti")
BLOCS_LTX = 48
# Part des poids du DiT réservée sur chaque carte : 24 blocs chacune, le principal porte aussi les projections
# d'entrée, les normalisations de sortie et les tables d'échelle (à recaler sur les mesures).
PART_PRINCIPAL = 0.53
PART_SECONDAIRE = 0.49
MARGE_CALCUL = 6 * GIO
# Résidents sur le principal avec le DiT ; l'encodeur audio ne sert qu'à reprendre le son d'une vidéo de base (retake).
ANNEXES_LTX = ("video_vae_encoder", "upsampler", "audio_vae_encoder")


@dataclass(frozen=True, slots=True)
class PlacementLTX:
    principal: int
    secondaire: int
    coupure: int = BLOCS_LTX // 2

    def en_dict(self) -> dict:
        return {
            "mode": "reparti",
            "gpu_principal": self.principal,
            "gpu_secondaire": self.secondaire,
            "coupure_blocs": self.coupure,
            "annexes": self.principal,
        }


def lire_gpu_ltx(valeur: str | None) -> tuple[int, int] | None:
    if valeur is None or not valeur.strip():
        return None
    try:
        indices = tuple(int(part.strip()) for part in valeur.split(","))
        if len(indices) == 2 and min(indices) >= 0 and indices[0] != indices[1]:
            return indices
    except ValueError:
        pass
    raise ValueError("STUDIO_SEQUENCES_LTX_GPU : deux indices CUDA distincts attendus, par exemple 0,1.")


def choisir_placement_ltx(
    cartes: list[CarteCuda],
    *,
    diffusion: int,
    annexes: int,
    mode: str = "auto",
    gpu: tuple[int, int] | None = None,
    marge_vram: int = int(1.5 * GIO),
) -> PlacementLTX | None:
    """Deux cartes assez libres pour garder tout le DiT ; le principal (le plus libre) porte aussi les annexes.

    `annexes` : encodeur VAE vidéo et suréchantillonneur (et encodeur audio d'une vidéo de base), résidents avec le
    DiT pendant les deux passages. Le plafond STUDIO_SEQUENCES_LTX_VRAM ne s'applique qu'au chemin sur un seul GPU :
    ici, chaque carte est jugée sur sa VRAM libre.
    """
    if mode not in MODES_LTX:
        raise ValueError(f"Placement LTX inconnu : {mode}")
    if mode == "mono":
        return None
    libres = {carte.indice: carte.libre for carte in cartes}
    budget_principal = int(diffusion * PART_PRINCIPAL) + annexes + MARGE_CALCUL + marge_vram
    budget_secondaire = int(diffusion * PART_SECONDAIRE) + MARGE_CALCUL + marge_vram
    paires = [gpu] if gpu is not None else [(a, b) for a in libres for b in libres if a != b]
    possibles = [
        PlacementLTX(a, b)
        for a, b in paires
        if a in libres and b in libres and libres[a] >= budget_principal and libres[b] >= budget_secondaire
    ]
    if possibles:
        return max(possibles, key=lambda p: (libres[p.principal], p.principal))
    if mode == "reparti":
        raise MemoireInsuffisante(
            "LTX réparti : deux GPU distincts doivent disposer d'au moins "
            f"{budget_principal / GIO:.1f} et {budget_secondaire / GIO:.1f} Gio libres."
        )
    return None


class RepartitionLTX:
    """Résidence des poids et transferts aux frontières des blocs, limités à ce pipeline."""

    def __init__(self, pipe, placement: PlacementLTX):
        import torch

        blocs = pipe.dit.transformer_blocks
        if len(blocs) != BLOCS_LTX:
            raise RepartitionIndisponible(f"La répartition LTX attend un DiT à {BLOCS_LTX} blocs.")
        self.principal = torch.device("cuda", placement.principal)
        self.secondaire = torch.device("cuda", placement.secondaire)
        self.placement = placement
        self.cache = {}
        self.crochets = []
        self.pipeline = weakref.ref(pipe)
        self._placer(pipe.dit, self._cible)
        RepartitionH3._liberer_lectures_cpu(pipe.dit)
        for nom in ANNEXES_LTX:
            if (modele := getattr(pipe, nom, None)) is not None:
                self._placer(modele, lambda _nom: self.principal)
                RepartitionH3._liberer_lectures_cpu(modele)
        self.crochets.append(pipe.dit.register_forward_pre_hook(self._vider))
        self.crochets.append(pipe.dit.register_forward_hook(self._fin, always_call=True))
        for indice, bloc in enumerate(blocs):
            cible = self.secondaire if indice >= placement.coupure else self.principal
            self.crochets.append(bloc.register_forward_pre_hook(self._crochet(cible), with_kwargs=True))
        # Les sorties du dernier bloc reviennent sur le principal, où vivent les normalisations et projections finales.
        self.crochets.append(blocs[-1].register_forward_hook(self._retour))
        # Tout reste résident : DiffSynth ne doit rien décharger entre les unités.
        pipe.load_models_to_device = self._garder_residents
        torch.cuda.set_device(self.principal)

    def _cible(self, nom: str):
        if nom.startswith("transformer_blocks."):
            return self.secondaire if int(nom.split(".")[1]) >= self.placement.coupure else self.principal
        return self.principal

    def placer_loras(self):
        """Les listes LoRA ne sont pas des paramètres torch : chacune rejoint la carte de son bloc, une fois."""
        pipe = self.pipeline()
        if pipe is None:
            return
        for nom, module in pipe.dit.named_modules():
            cible = self._cible(nom)
            for attribut in ("lora_A_weights", "lora_B_weights"):
                if hasattr(module, attribut):
                    setattr(module, attribut, [poids.to(cible) for poids in getattr(module, attribut)])

    @staticmethod
    def _placer(modele, cible_de):
        """Chaque module sur la carte `cible_de(nom)`, lu en direct (h3_multi_gpu.placer_modules)."""
        cibles = {id(module): cible_de(nom) for nom, module in modele.named_modules()}
        placer_modules(modele, lambda module: cibles[id(module)])

    def _garder_residents(self, model_names):
        pipe = self.pipeline()
        residents = {"dit", *ANNEXES_LTX}
        # Une chaîne seule (« video_vae_encoder ») est aussi acceptée par DiffSynth : la traiter comme un nom.
        noms = [model_names] if isinstance(model_names, str) else list(model_names)
        if any(nom not in residents and getattr(pipe, nom, None) is not None for nom in noms):
            raise RepartitionIndisponible("Un composant LTX supplémentaire chargé impose le chemin sur un seul GPU.")

    def _vider(self, module, args):
        import torch

        self.cache.clear()
        torch.cuda.set_device(self.principal)

    def _fin(self, module, args, sortie):
        self._vider(module, args)

    def _copier(self, valeur, cible):
        """Copie vers `cible`, une fois par tenseur et par passage du DiT (contexte et positions sont partagés)."""
        import torch

        if torch.is_tensor(valeur):
            if valeur.device == cible:
                return valeur
            cle = (id(valeur), cible.index)
            if cle not in self.cache:
                # Garder aussi la source : son identité Python ne doit pas être réutilisée pendant le passage.
                self.cache[cle] = (valeur, valeur.to(cible))
            return self.cache[cle][1]
        if dataclasses.is_dataclass(valeur) and not isinstance(valeur, type):
            # TransformerArgs (figé) : nouvelle instance aux tenseurs déplacés, les autres champs inchangés.
            champs = {
                champ.name: self._copier(getattr(valeur, champ.name), cible) for champ in dataclasses.fields(valeur)
            }
            return dataclasses.replace(valeur, **champs)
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

    def _retour(self, module, args, sortie):
        import torch

        torch.cuda.set_device(self.principal)
        return self._copier(sortie, self.principal)

    def fermer(self):
        self.cache.clear()
        for crochet in self.crochets:
            crochet.remove()
        self.crochets.clear()


# --- Décodage : tuiles du VAE vidéo partagées entre deux cartes ------------------------------------------------

# Calcul d'une tuile sur la seconde carte, en plus de la copie du décodeur : pic mesuré de 7,93 Gio en 1280×704 sur
# 6 s, copie comprise (17 octobre 2026). DiffSynth refuse les tuiles de 256 px demandées et garde son réglage
# automatique, 80 images sur 512×512 px, quelle que soit la vidéo : ce pic ne grandit pas avec elle.
MARGE_TUILES = int(7.5 * GIO)


@dataclass(frozen=True, slots=True)
class PlacementDecodage:
    principal: int
    secondaire: int

    def en_dict(self) -> dict:
        return {"mode": "tuiles", "gpu_principal": self.principal, "gpu_secondaire": self.secondaire}


def choisir_placement_decodage(
    cartes: list[CarteCuda],
    *,
    decodeur: int,
    marge_calcul: int,
    mode: str = "auto",
    gpu: tuple[int, int] | None = None,
    marge_vram: int = int(1.5 * GIO),
) -> PlacementDecodage | None:
    """Deux cartes pour les tuiles du VAE vidéo ; le principal (le plus libre) garde ce qu'il ferait seul.

    Le principal monte les modèles tour à tour, comme sur un seul GPU, avec la marge de calcul du décodage entier : les
    étapes en volume entier et le cumul des tuiles y restent. Le secondaire porte une copie du décodeur et une tuile.
    """
    if mode not in MODES_LTX:
        raise ValueError(f"Placement LTX inconnu : {mode}")
    if mode == "mono":
        return None
    libres = {carte.indice: carte.libre for carte in cartes}
    budget_principal = decodeur + marge_calcul + marge_vram
    budget_secondaire = decodeur + MARGE_TUILES + marge_vram
    paires = [gpu] if gpu is not None else [(a, b) for a in libres for b in libres if a != b]
    possibles = [
        PlacementDecodage(a, b)
        for a, b in paires
        if a in libres and b in libres and libres[a] >= budget_principal and libres[b] >= budget_secondaire
    ]
    if possibles:
        return max(possibles, key=lambda p: (libres[p.principal], p.principal))
    if mode == "reparti":
        raise MemoireInsuffisante(
            "Décodage LTX réparti : deux GPU distincts doivent disposer d'au moins "
            f"{budget_principal / GIO:.1f} et {budget_secondaire / GIO:.1f} Gio libres."
        )
    return None


def copier_vers(module, appareil):
    """Copie du module dont les paramètres et les tampons sont créés directement sur `appareil`."""
    import copy

    import torch

    memo = {
        id(p): torch.nn.Parameter(p.detach().to(appareil), requires_grad=p.requires_grad) for p in module.parameters()
    }
    memo |= {id(tampon): tampon.to(appareil) for tampon in module.buffers()}
    return copy.deepcopy(module, memo)


@dataclass(frozen=True, slots=True)
class _Tuile:
    entree: object
    bruit: object
    origine: bool
    fin: bool
    contenu: tuple
    dtype: object


class DecodageReparti:
    """Tuiles du décodeur vidéo LTX-2.5 calculées par une copie du décodeur par carte, dans un fil par carte.

    Seule la boucle d'un groupe temporel de DiffSynth (`_decode_temporal_group_isolated`) est remplacée. Le fil
    appelant découpe les entrées et tire le bruit de chaque tuile dans l'ordre de DiffSynth, puis cumule les tuiles
    dans ce même ordre : le rendu ne dépend pas de la carte qui a calculé chacune. Les étapes 1 à 3, en volume entier,
    restent sur le principal (le premier appareil, celui du décodeur).
    """

    def __init__(self, decodeur, appareils):
        import torch

        # DiffSynth enveloppe le décodeur entier (AutoWrappedModule) : les tuiles appellent le module intérieur.
        self.decodeur = getattr(decodeur, "module", decodeur)
        self.principal = torch.device(appareils[0])
        debut = time.monotonic()
        # Copier avant de remplacer la boucle : la copie garde la méthode de DiffSynth.
        self.copies = [(self.principal, self.decodeur)]
        self.copies += [(torch.device(a), copier_vers(self.decodeur, a)) for a in appareils[1:]]
        self.duree_copie_s = round(time.monotonic() - debut, 1)
        self.tuiles = [0] * len(self.copies)
        self.fils = ThreadPoolExecutor(len(self.copies), thread_name_prefix="tuiles-ltx")
        self.decodeur._decode_temporal_group_isolated = self._groupe

    def _groupe(
        self,
        tiles,
        feat_s4,
        content_s4_frames,
        x_t_init,
        timestep,
        full_video_shape,
        curr_temporal_slice,
        generator,
        *,
        complementary,
    ):
        """`DiffusionVideoDecoder._decode_temporal_group_isolated`, tuiles calculées par les fils des cartes."""
        import torch
        from diffsynth.models.ltx25_diffusion_video_vae import scale_by_masks_1d
        from tqdm import tqdm

        group_temporal_len = curr_temporal_slice.stop - curr_temporal_slice.start
        group_shape = full_video_shape._replace(frames=group_temporal_len)
        full_torch_shape = full_video_shape.to_torch_shape()
        accum_dtype = torch.float16 if feat_s4.dtype == torch.bfloat16 else feat_s4.dtype
        buffer = torch.zeros(group_shape.to_torch_shape(), device=feat_s4.device, dtype=accum_dtype)
        weights = None if complementary else torch.zeros_like(buffer)
        local_temporal_slice = slice(0, group_temporal_len)
        # Une tuile prête par fil au plus : le bruit d'avance reste borné.
        file = queue.Queue(maxsize=len(self.copies))
        travaux = [
            self.fils.submit(self._calculer, rang, file, timestep.to(appareil))
            for rang, (appareil, _) in enumerate(self.copies)
        ]
        futurs: list[Future | None] = []
        cumulees = 0
        barre = tqdm(total=len(tiles), desc="DiffVAE decode")

        def cumuler(attendre: bool) -> None:
            nonlocal cumulees
            while cumulees < len(futurs) and (attendre or futurs[cumulees].done()):
                pixel_tile = futurs[cumulees].result()
                tile = tiles[cumulees]
                masks = tuple(m.to(device=buffer.device, dtype=torch.float32) for m in tile.masks_1d)
                local_coords = (
                    tile.out_coords[0],
                    tile.out_coords[1],
                    local_temporal_slice,
                    tile.out_coords[3],
                    tile.out_coords[4],
                )
                buffer[local_coords] += scale_by_masks_1d(pixel_tile, masks)
                if weights is not None:
                    strength = torch.ones(pixel_tile.shape, device=buffer.device, dtype=buffer.dtype)
                    weights[local_coords] += scale_by_masks_1d(strength, masks)
                futurs[cumulees] = None
                cumulees += 1
                barre.update()

        try:
            for tile in tiles:
                futurs.append(Future())
                tuile = self._preparer(
                    tile, feat_s4, content_s4_frames, x_t_init, full_torch_shape, generator, buffer.dtype
                )
                file.put((tuile, futurs[-1]))
                cumuler(attendre=False)
            cumuler(attendre=True)
        finally:
            # Après une erreur, les tuiles encore en file ne servent plus.
            while True:
                try:
                    file.get_nowait()
                except queue.Empty:
                    break
            for _ in travaux:
                file.put(None)
            wait(travaux)
            barre.close()
        return buffer, weights

    def _preparer(self, tile, feat_s4, content_s4_frames, x_t_init, full_torch_shape, generator, dtype) -> _Tuile:
        """Entrées d'une tuile, comme DiffSynth ; le bruit est tiré ici, dans l'ordre des tuiles."""
        import torch
        from diffsynth.models.ltx25_diffusion_video_vae import (
            pixel_tile_shape,
            resize_axis,
            slice_stage4_tile,
            stage5_pixel_shape_from_stage4,
        )

        decodeur = self.decodeur
        feat_tile, is_origin, pad_trailing, content_thw = slice_stage4_tile(
            feat_s4, tile, content_frames=content_s4_frames
        )
        content_pixel_shape = pixel_tile_shape(full_torch_shape, tile.out_coords)
        stage5_f, stage5_h, stage5_w = stage5_pixel_shape_from_stage4(
            content_thw[0],
            content_thw[1],
            content_thw[2],
            upsample_stride=tuple(decodeur.upsamples[3].stride),
            patch_size=decodeur.patch_size,
            stage5_kernel_t=decodeur.stage5_kernel[0],
            drop_leading_frame=is_origin,
            pad_trailing=pad_trailing,
        )
        if x_t_init is None:
            # Reste sur l'appareil du générateur : chaque fil copie le bruit vers sa carte.
            x_t_tile_init = torch.randn(
                (content_pixel_shape[0], content_pixel_shape[1], stage5_f, stage5_h, stage5_w),
                dtype=feat_s4.dtype,
                generator=generator,
                device=generator.device if generator is not None else feat_s4.device,
            )
        else:
            x_t_tile_init = x_t_init[tile.out_coords]
            x_t_tile_init, _ = resize_axis(x_t_tile_init, 2, stage5_f, mode="repeat_last")
            x_t_tile_init, _ = resize_axis(x_t_tile_init, 3, stage5_h, mode="symmetric")
            x_t_tile_init, _ = resize_axis(x_t_tile_init, 4, stage5_w, mode="symmetric")
        return _Tuile(feat_tile, x_t_tile_init, is_origin, pad_trailing, tuple(content_pixel_shape), dtype)

    def _calculer(self, rang: int, file: queue.Queue, timestep) -> None:
        """Fil d'une carte : calcule les tuiles qu'il prend dans la file, jusqu'à la fin du groupe."""
        while (travail := file.get()) is not None:
            tuile, futur = travail
            try:
                futur.set_result(self._tuile(rang, tuile, timestep))
            except BaseException as erreur:  # noqa: BLE001 - relevée par le fil appelant, dans l'ordre des tuiles
                futur.set_exception(erreur)

    def _tuile(self, rang: int, tuile: _Tuile, timestep):
        import torch
        from diffsynth.models.ltx25_diffusion_video_vae import crop_pixels_to_content

        appareil, decodeur = self.copies[rang]
        if appareil.type == "cuda":
            torch.cuda.set_device(appareil)  # Le GPU courant, comme le mode sans gradient, vaut pour un seul fil.
        with torch.no_grad():
            pixel_tile = decodeur._decode_one_tile(
                tuile.entree.to(appareil),
                tuile.bruit.to(appareil),
                is_origin=tuile.origine,
                timestep=timestep,
                pad_trailing=tuile.fin,
            )
            pixel_tile = crop_pixels_to_content(pixel_tile, *tuile.contenu[2:]).to(tuile.dtype)
            self.tuiles[rang] += 1
            return pixel_tile.to(self.principal)

    def fermer(self) -> None:
        self.fils.shutdown()
        self.decodeur.__dict__.pop("_decode_temporal_group_isolated", None)
        del self.copies[1:]
