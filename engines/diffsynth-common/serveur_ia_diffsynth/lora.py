"""Hot-loading LoRA onto a DiffSynth DiT (any pipeline whose DiT is `pipe.dit`)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path


def apply_lora(pipe, path: Path, weight: float, *, normalize: Callable[[dict, float | None], dict] | None = None,
               alpha_of: Callable[[Path], float | None] | None = None, label: str = "DiT",
               load_device: str | None = None) -> None:
    """Load `path` onto the int8 DiT at strength `weight`; a LoRA that touches no layer raises ValueError.

    `normalize(state, alpha)` converts key names to the ones DiffSynth reads (H3: native.lora_state.normaliser_etat_lora);
    `alpha_of(path)` reads the global alpha of a lightx2v LoRA from the file header."""
    from diffsynth.core import LoRAHotLoadMixin, load_state_dict

    def patched_layers() -> int:
        return sum(len(m.lora_A_weights) for m in pipe.dit.modules() if isinstance(m, LoRAHotLoadMixin))

    before = patched_layers()
    state = load_state_dict(str(path), torch_dtype=pipe.torch_dtype, device=pipe.device if load_device is None else load_device)
    if normalize is not None:
        state = normalize(state, alpha_of(path) if alpha_of else None)
    pipe.load_lora(pipe.dit, state_dict=state, alpha=weight)
    if patched_layers() == before:
        raise ValueError(f"LoRA {path.name} matches no layer of the {label} (check its format)")
