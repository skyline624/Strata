"""J6, step 3: the latents of `strata-magi2 generate` -> an mp4 with its sound.

What SandAI does (inference_engine.py decode_video / decode_audio / post_process, pipeline.py _save_video / _mux_audio, preview, no refiner):
  video: the TurboVAED decoder (TurboV3-Wan22 distilled, sliding window over the latent frames: 7 + 7 n) on the bf16 latent [1, 48, T, H, W],
         x * 0.5 + 0.5, clamped to [0, 1], * 255 and truncated to uint8, written at 12.5 fps.
  audio: Stable-Audio-Open's VAE decoder (fp32) on the audio latent [A, 64] transposed, the stereo waveform [samples, 2] resampled by 441/512
         (25 latents/s x 2048 samples = 51.2 kHz -> 44.1 kHz, scipy.signal.resample), muxed as AAC.
Both models are SandAI's own code, imported from $MAGI2_SANDAI (turbo_vaed.py needs diffusers' ConfigMixin / ModelMixin and magi_compiler, which are not
installed here: three small stand-ins below, and a CPU switch for the `device="cuda"` the file hard-codes).  The decoder weights and their config
(`config` in the safetensors metadata) come from vae/magi2_turbo_vae.safetensors.  The video decoder is released before the audio one is loaded.
The sliding window already bounds the memory (chunks go to the CPU: output_offload), so there is no spatial tiling; at 512 x 896 it is not needed.

  python decode.py <latents.safetensors> --out clip.mp4 --audio-model <stable-audio-open-1.0.safetensors | dir>
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import types

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

ROOT = os.environ.get("MAGI2_ROOT", "/mnt/donnees/serveur-ia-dev/magi2")
SANDAI = os.environ.get("MAGI2_SANDAI", f"{ROOT}/ref/sandai")
TURBO = f"{ROOT}/weights/magi2/vae/magi2_turbo_vae.safetensors"
FPS = 12.5   # EvaluationConfig.fps; the refiner would double it
sys.path.insert(0, SANDAI)


def _stub(name: str, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    m.__path__ = []
    sys.modules[name] = m


def load_turbo(path: str = TURBO, device: str = "cuda", dtype: torch.dtype = torch.bfloat16):
    """TurboVAED with the config and weights of the safetensors file (strict: every tensor of the file is used, none is missing)."""
    class ConfigMixin:   # diffusers' from_config, for a plain dict
        @classmethod
        def from_config(cls, config):
            return cls(**{k: v for k, v in config.items() if not k.startswith("_")})

    _stub("diffusers")
    _stub("diffusers.configuration_utils", ConfigMixin=ConfigMixin, register_to_config=lambda f: f)
    _stub("diffusers.models")
    _stub("diffusers.models.modeling_utils", ModelMixin=torch.nn.Module)
    _stub("magi_compiler")
    _stub("magi_compiler.api", magi_compile=lambda *a, **k: (lambda f: f))
    from inference.model.turbo_vaed import TurboVAED

    with safe_open(path, framework="pt") as f:
        config = json.loads(f.metadata()["config"])
    real_tensor = torch.tensor
    if not torch.cuda.is_available():   # TurboVAED.__init__ builds its mean / std with device="cuda"
        torch.tensor = lambda *a, device=None, **k: real_tensor(*a, device=("cpu" if device == "cuda" else device), **k)
    try:
        vae = TurboVAED.from_config(config)
    finally:
        torch.tensor = real_tensor
    vae.load_state_dict(load_file(path), strict=True)
    vae.mean, vae.std = vae.mean.to(device), vae.std.to(device)
    vae.scale = [vae.mean, 1.0 / vae.std]
    return vae.to(device, dtype=dtype).eval().requires_grad_(False)


@torch.inference_mode()
def decode_video(vae, latent: torch.Tensor, device: str, dtype: torch.dtype = torch.bfloat16) -> np.ndarray:
    """latent [48, T, H, W] fp32 -> uint8 [frames, H*16, W*16, 3] (decode_video of inference_engine.py)."""
    z = latent.to(device).to(dtype).unsqueeze(0)
    video = vae.decode(z, output_offload=True).float().mul(0.5).add(0.5).clamp(0, 1)
    return video.cpu().permute(0, 2, 3, 4, 1).mul(255).numpy().astype(np.uint8)[0]


# model.pretransform.config of stable-audio-open-1.0; the repackaged single file has no model_config.json.  Checked against the tensor shapes of
# stable-audio-open-1.0.safetensors (strict load, test_decode.py).
SA_OPEN = {
    "encoder": {"type": "oobleck", "requires_grad": False, "config": {"in_channels": 2, "channels": 128, "c_mults": [1, 2, 4, 8, 16], "strides": [2, 4, 4, 8, 8], "latent_dim": 128, "use_snake": True}},
    "decoder": {"type": "oobleck", "requires_grad": False, "config": {"out_channels": 2, "channels": 128, "c_mults": [1, 2, 4, 8, 16], "strides": [2, 4, 4, 8, 8], "latent_dim": 64, "use_snake": True, "final_tanh": False}},
    "bottleneck": {"type": "vae"}, "latent_dim": 64, "downsampling_ratio": 2048, "io_channels": 2,
}


def load_audio_vae(path: str, device: str):
    """The Oobleck VAE of SandAI's sa_audio_vae.py, from a .safetensors file or a dir holding model.safetensors (+ model_config.json when it has one).
    Only the `pretransform.model.*` tensors are read; the load is strict."""
    from inference.model.sa_audio_vae import create_model_from_config

    if os.path.isdir(path):
        cfg_path, path = os.path.join(path, "model_config.json"), os.path.join(path, "model.safetensors")
        cfg = json.load(open(cfg_path))["model"]["pretransform"]["config"] if os.path.exists(cfg_path) else SA_OPEN
    else:
        cfg = SA_OPEN
    vae = create_model_from_config({"model_type": "autoencoder", "sample_rate": 44100, "model": cfg})
    pre = "pretransform.model."
    with safe_open(path, framework="pt") as f:
        sd = {k[len(pre):]: f.get_tensor(k) for k in f.keys() if k.startswith(pre)}
    vae.load_state_dict(sd, strict=True)
    return vae.to(device).eval().requires_grad_(False)


@torch.inference_mode()
def decode_audio(path: str, latent: torch.Tensor, device: str):
    """latent [A, 64] -> (float64 [samples, 2] at 44.1 kHz, sample rate) (decode_audio of inference_engine.py; the rescale of SAAudioFeatureExtractor is mean 0, std 1)."""
    from inference.pipeline.audio_decoder import resample_audio_sinc

    vae = load_audio_vae(path, device)
    waveform = vae.decode(latent.to(device).float().T)
    return resample_audio_sinc(waveform.squeeze(0).T.cpu().numpy(), 441 / 512), vae.sample_rate


def mux(frames: np.ndarray, audio: np.ndarray | None, sample_rate: int, out: str):
    """One ffmpeg call: raw RGB frames on stdin, the wav, libx264 + AAC (SandAI: imageio quality 8, then -c:v copy -c:a aac)."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found")
    n, h, w, _ = frames.shape
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-framerate", str(FPS), "-i", "-"]
    with tempfile.TemporaryDirectory() as tmp:
        if audio is not None:
            import soundfile as sf

            wav = os.path.join(tmp, "audio.wav")
            sf.write(wav, audio, sample_rate)
            cmd += ["-i", wav, "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac"]
        # shortcut: crf 12 stands in for imageio's quality=8 (its exact crf was not looked up); raise it for smaller files
        cmd += ["-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", out]
        subprocess.run(cmd, input=frames.tobytes(), check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("latents")
    ap.add_argument("--out", required=True)
    ap.add_argument("--audio-model", default=None, help="stable-audio-open-1.0.safetensors, or a dir with model.safetensors (+ model_config.json); without it the clip is silent")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--vae", default=TURBO)
    a = ap.parse_args()
    t0 = time.time()
    with safe_open(a.latents, framework="pt") as f:
        video, audio = f.get_tensor("video"), f.get_tensor("audio")
    print(f"decode: latents video {tuple(video.shape)}, audio {tuple(audio.shape)}")
    vae = load_turbo(a.vae, a.device)
    frames = decode_video(vae, video, a.device)
    del vae
    if a.device.startswith("cuda"):
        torch.cuda.empty_cache()
    print(f"decode: video {frames.shape[0]} frames of {frames.shape[2]}x{frames.shape[1]} ({time.time() - t0:.0f} s)")
    wave, sr = (None, 44100) if a.audio_model is None else decode_audio(a.audio_model, audio, a.device)
    if wave is not None:
        print(f"decode: audio {wave.shape[0]} samples at {sr} Hz, {wave.shape[0] / sr:.2f} s ({time.time() - t0:.0f} s)")
    mux(frames, wave, sr, a.out)
    print(f"decode: {a.out}, {frames.shape[0] / FPS:.2f} s of video at {FPS} fps" + ("" if wave is not None else ", NO AUDIO (--audio-model not given)"))
    if a.device.startswith("cuda"):
        print(f"decode: peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


if __name__ == "__main__":
    main()
