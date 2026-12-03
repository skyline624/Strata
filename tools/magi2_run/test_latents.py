"""CPU check of the latents `strata-magi2 generate` prepares (its --prepare-only mode: no CUDA call, no weights read) against SandAI's code.

For three clips (10 s at 896x512, 5 s at 896x512, 10 s at 448x256) and a fake text (7 cond and 5 uncond tokens):
  - the geometry (T, H, W, audio length) against Magi2InferenceEngine._resolve_lengths / evaluate (the same arithmetic, written out here);
  - the coordinates, the modality map and the token count of the cond branch against SandAI's own SingleData.coords_mapping / modality_mapping / total_token_num
    (inference/pipeline/preview_data_proxy.py, imported with stand-ins for unfoldNd and the pydantic config);
  - the layout of the video tokens against img2tokens (a 1x1x1 patch: [48, T, H, W] -> [(T H W), 48]);
  - the noise: mean and standard deviation of N(0, 1).  The numbers themselves are NOT SandAI's (torch's CUDA generator with seed 42): see the shortcut in ops_test.cu.

  CUDA_VISIBLE_DEVICES= python test_latents.py [--bin build-magi2/strata-magi2]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import types

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
import torch  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

ROOT = os.environ.get("MAGI2_ROOT", "/mnt/donnees/serveur-ia-dev/magi2")
D = os.environ.get("MAGI2_REPO", f"{ROOT}/strata-magi2")
sys.path.insert(0, f"{ROOT}/ref")   # sandai_check.py: SandAI's magi2_preview.py with the stubs of the J3-J5 checks


def sandai_modules():
    import sandai_check as sc   # noqa: F401  (installs the stubs, imports inference.model.magi2_preview)

    sys.modules["unfoldNd"] = types.ModuleType("unfoldNd")
    sys.modules["unfoldNd"].UnfoldNd = object
    sys.modules["inference.common.magi2_config"].DataProxyConfig = object
    from inference.pipeline import preview_data_proxy

    return preview_data_proxy


def resolve_lengths(seconds: float, fps=12.5, vae_stride=(8, 16, 16), audio_latent_fps=25.0):   # Magi2InferenceEngine._resolve_lengths
    frames = int(round(seconds * fps * 2))
    return (frames - 1) // vae_stride[0] + 1, int(round(seconds * audio_latent_fps))


def main():
    if torch.cuda.is_available():
        sys.exit("test_latents: a CUDA device is visible; run with CUDA_VISIBLE_DEVICES= (this check is CPU only)")
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=f"{D}/build-magi2/strata-magi2")
    a = ap.parse_args()
    pdp = sandai_modules()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", LD_LIBRARY_PATH=f"{D}/build-magi2/lib")
    index = f"{ROOT}/weights/magi2/diffusion_models/magi2_preview_int8_convrot.safetensors.index.json"
    with tempfile.TemporaryDirectory() as tmp:
        emb = os.path.join(tmp, "emb.safetensors")
        torch.manual_seed(0)
        cond, unc = torch.randn(7, 5120).bfloat16(), torch.randn(5, 5120).bfloat16()
        save_file({"cond": cond, "uncond": unc, "lens": torch.tensor([7, 5], dtype=torch.int64)}, emb)
        for seconds, w, h in [(10, 896, 512), (5, 896, 512), (10, 448, 256)]:
            out = os.path.join(tmp, "inputs.safetensors")
            subprocess.run([a.bin, "generate", index, emb, "--prepare-only", out, "--seconds", str(seconds), "--width", str(w), "--height", str(h), "--seed", "42"], check=True, env=env, stdout=subprocess.DEVNULL)
            t = load_file(out)
            T, H, W, na, nt, nu = (int(v) for v in t["geometry"].tolist())
            wantT, wantna = resolve_lengths(seconds)
            assert (T, H, W, na, nt, nu) == (wantT, h // 16, w // 16, wantna, 7, 5), (T, H, W, na)
            nv = T * H * W
            tokens = pdp.SingleData(video_x_t=t["tokens_video"], audio_x_t=t["audio"], audio_feat_len=na, txt_feat=cond.float(), txt_feat_len=7, t=T, h=H, w=W,
                                    patch_size=1, t_patch_size=1, spatial_rope_interpolation="extra", time_channel_dim=64)
            assert tokens.total_token_num == t["coords"].shape[0] == nv + na + 7
            assert torch.equal(tokens.coords_mapping, t["coords"]), "coordinates differ from SandAI's"
            assert torch.equal(tokens.modality_mapping.float(), t["modality"]), "modality map differs from SandAI's"
            assert torch.equal(t["tokens_video"], t["noise_video"].reshape(48, -1).T), "video token layout differs from img2tokens"
            assert t["noise_video"].shape == (48, T, H, W) and t["audio"].shape == (na, 64)
            stats = [(float(x.mean()), float(x.std())) for x in (t["noise_video"], t["audio"])]
            assert all(abs(m) < tol and abs(s - 1) < tol for (m, s), tol in zip(stats, (0.01, 0.05))), stats   # audio: only a few thousand values
            print(f"{seconds} s {w}x{h}: T={T} H={H} W={W} audio {na}, {t['coords'].shape[0]} tokens; coordinates, modality map, token layout identical to SandAI's; "
                  f"noise mean/std video {stats[0][0]:+.4f}/{stats[0][1]:.4f}, audio {stats[1][0]:+.4f}/{stats[1][1]:.4f}")
    print("latents: ok")


if __name__ == "__main__":
    main()
