"""CPU checks of decode.py (no GPU: refuses to run with a visible CUDA device).

  1. TurboVAED: SandAI's module built from the config in the safetensors metadata, the 80 tensors loaded strictly, a small latent decoded (fp32).
     Output shape and frame count, finite values, and the sliding window against one pass of the decoder over the whole latent (sanity of weights and code).
  2. Stable-Audio-Open VAE: the real weights loaded strictly into the structure rebuilt from decode.SA_OPEN, a small random latent decoded (shape, finite values,
     the 441/512 resampling length).
  3. mux: a few frames and a tone through ffmpeg, then ffmpeg -i on the result.

  CUDA_VISIBLE_DEVICES= python test_decode.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decode as dec  # noqa: E402

def rel(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm())


def test_turbo():
    torch.manual_seed(0)
    vae = dec.load_turbo(dec.TURBO, "cpu", torch.float32)
    print(f"  TurboVAED: {sum(p.numel() for p in vae.parameters()) / 1e6:.1f} M parameters, first_chunk {vae.first_chunk_size}, step {vae.step_size}, z_dim {vae.z_dim}")
    for T in (8, 16):
        z = torch.randn(48, T, 4, 4)
        frames = dec.decode_video(vae, z, "cpu", torch.float32)
        want = (T - 1) * 4 + 1
        print(f"  latent 48x{T}x4x4 -> {frames.shape} uint8 [{frames.min()}, {frames.max()}], expected {want} frames of 64x64")
        assert frames.shape == (want, 64, 64, 3), frames.shape
        with torch.inference_mode():
            zn = z[None] / vae.scale[1].view(1, 48, 1, 1, 1) + vae.scale[0].view(1, 48, 1, 1, 1)
            whole = vae.decoder(zn, is_first_chunk=True)   # no window
            win = vae.decode(z[None], output_offload=True)
        n = min(whole.shape[2], win.shape[2])
        print(f"  sliding window vs one pass: {tuple(win.shape)} vs {tuple(whole.shape)}; rel L2 on the first {n} frames {rel(win[:, :, :n], whole[:, :, :n]):.3e}")
    print("turbo VAE: ok")


AUDIO = os.environ.get("MAGI2_AUDIO", f"{dec.ROOT}/weights/stable-audio-open/stable-audio-open-1.0.safetensors")


def test_audio():
    from inference.pipeline.audio_decoder import resample_audio_sinc

    vae = dec.load_audio_vae(AUDIO, "cpu")   # strict: no missing and no unexpected key against the config rebuilt in decode.SA_OPEN
    print(f"  Oobleck VAE loaded strictly from {AUDIO}: encoder {sum(p.numel() for p in vae.encoder.parameters()) / 1e6:.1f} M, decoder {sum(p.numel() for p in vae.decoder.parameters()) / 1e6:.1f} M parameters")
    g = torch.Generator().manual_seed(0)
    z = torch.randn(8, 64, generator=g)   # [A, 64] as in the latents file
    wave, sr = dec.decode_audio(AUDIO, z, "cpu")
    print(f"  decode [8, 64] -> {wave.shape} at {sr} Hz; |x| max {abs(wave).max():.3f}, finite {bool(np.isfinite(wave).all())}")
    assert wave.shape == (int(8 * 2048 * 441 / 512), 2) and sr == 44100 and np.isfinite(wave).all()
    assert resample_audio_sinc(np.zeros((512000, 2)), 441 / 512).shape == (441000, 2)
    print("audio VAE: ok (250 latents -> 512000 samples at 51.2 kHz -> 441000 at 44.1 kHz)")


def test_mux():
    frames = (np.random.rand(8, 64, 64, 3) * 255).astype(np.uint8)
    t = np.arange(44100) / 44100
    tone = np.stack([np.sin(2 * np.pi * 440 * t)] * 2, axis=1) * 0.3
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "t.mp4")
        dec.mux(frames, tone, 44100, out)
        info = subprocess.run(["ffmpeg", "-hide_banner", "-i", out], capture_output=True, text=True).stderr
    lines = [l.strip() for l in info.splitlines() if "Stream" in l or "Duration" in l]
    print("  " + "\n  ".join(lines))
    assert any("Video: h264" in l and "12.50 fps" in l for l in lines) and any("Audio: aac" in l for l in lines)
    print("mux: ok")


if __name__ == "__main__":
    if torch.cuda.is_available():
        sys.exit("test_decode: a CUDA device is visible; run with CUDA_VISIBLE_DEVICES= (these checks are CPU only)")
    test_audio()
    test_mux()
    test_turbo()
