"""Golden du sampler (jalon J5) : SandAI `FlowUniPCMultistepScheduler` + mélange CFG, sur des tenseurs aléatoires et des vitesses factices.

Usage (serveur, CPU, aucun GPU) : python sampler_golden.py [--sandai ../ref/sandai/inference/pipeline/sampler.py] [--out goldens/sampler.safetensors]
Le code SandAI est chargé tel quel : on découpe la classe du scheduler dans `sampler.py` et on l'exécute avec de petits remplaçants pour `diffusers`
(SchedulerMixin, ConfigMixin, register_to_config, SchedulerOutput, deprecate) : la classe n'utilise que ça (pas de `psm`, pas de data proxy).
Chaque cas c<j> : `steps`, `shift`, `scale` (CFG), `sigmas` [steps+1], `timesteps` [steps], `x0` [n], `vc` / `vu` [steps, n] (vitesses cond / uncond factices,
indépendantes de x), `x` [steps, n] = l'échantillon après chaque pas de `scheduler.step(vu + scale * (vc - vu), timestep, x)`.
`strata-magi2 test-sampler` refait la même chose en C++ et compare.
"""
from __future__ import annotations

import argparse
import dataclasses
import enum
import functools
import inspect
import math
import os
import sys
import types
from typing import Any, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

HERE = os.path.dirname(os.path.abspath(__file__))


def load_scheduler(path: str):
    src = open(path, encoding="utf-8").read()
    src = src[src.index("class FlowUniPCMultistepScheduler"):]
    src = src[: src.index("\n# ----")]  # the file ends with a second copy of the import header, after the class

    class ConfigMixin:
        def register_to_config(self, **kw):
            self.config.__dict__.update(kw)

    def register_to_config(init):
        sig = inspect.signature(init)

        @functools.wraps(init)
        def wrapper(self, *a, **k):
            b = sig.bind(self, *a, **k)
            b.apply_defaults()
            self.config = types.SimpleNamespace(**{n: v for n, v in b.arguments.items() if n != "self"})
            init(self, *a, **k)

        return wrapper

    class SchedulerMixin:
        pass

    @dataclasses.dataclass
    class SchedulerOutput:
        prev_sample: torch.Tensor

    ns: dict[str, Any] = dict(
        math=math, np=np, torch=torch, F=F, Any=Any, List=List, Optional=Optional, Tuple=Tuple, Union=Union,
        SchedulerMixin=SchedulerMixin, ConfigMixin=ConfigMixin, register_to_config=register_to_config, SchedulerOutput=SchedulerOutput,
        KarrasDiffusionSchedulers=enum.Enum("KarrasDiffusionSchedulers", "DDIMScheduler"), deprecate=lambda *a, **k: None,
        randn_tensor=None,
    )
    exec(compile(src, path, "exec"), ns)
    return ns["FlowUniPCMultistepScheduler"]


def run_case(Sched, steps: int, shift: float, scale: float, n: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    sch = Sched()  # défauts du constructeur (shift 1.0), puis set_timesteps comme inference_engine
    sch.set_timesteps(steps, shift=shift)
    x = torch.randn(1, n, generator=g)
    vc, vu = torch.randn(steps, 1, n, generator=g), torch.randn(steps, 1, n, generator=g) * 0.7
    xs, x0 = [], x.clone()
    sc = torch.tensor([scale], dtype=torch.float32)  # precalculate_cfg : torch.tensor([guidance_scale])
    for i, t in enumerate(sch.timesteps):
        v = vu[i] + sc * (vc[i] - vu[i])  # cfg_velocity : uncond + scale * (cond - uncond)
        x = sch.step(v, t, x, return_dict=False)[0]
        xs.append(x.clone())
    return {
        "steps": torch.tensor([steps], dtype=torch.int64), "shift": torch.tensor([shift], dtype=torch.float32), "scale": torch.tensor([scale], dtype=torch.float32),
        "sigmas": sch.sigmas.float().contiguous(), "timesteps": sch.timesteps.to(torch.int64).contiguous(),
        "x0": x0.reshape(-1).contiguous(), "vc": vc.reshape(steps, n).contiguous(), "vu": vu.reshape(steps, n).contiguous(), "x": torch.stack(xs).reshape(steps, n).contiguous(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sandai", default=os.path.join(HERE, "sandai", "inference", "pipeline", "sampler.py"))
    ap.add_argument("--out", default="goldens/sampler.safetensors")
    a = ap.parse_args()
    Sched = load_scheduler(a.sandai)
    cases = [(100, 7.0, 5.0, 4096), (100, 7.0, 7.0, 1024), (10, 5.0, 5.0, 1024), (2, 7.0, 5.0, 256), (1, 3.0, 5.0, 256)]
    out = {}
    for j, (steps, shift, scale, n) in enumerate(cases):
        for k, v in run_case(Sched, steps, shift, scale, n, 100 + j).items():
            out[f"c{j}_{k}"] = v
        ts = out[f"c{j}_timesteps"]
        print(f"c{j}: {steps} steps, shift {shift}, cfg {scale}, n={n}: timesteps {ts[:3].tolist()} ... {ts[-2:].tolist()}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    save_file(out, a.out)
    print("écrit", a.out)


if __name__ == "__main__":
    main()
