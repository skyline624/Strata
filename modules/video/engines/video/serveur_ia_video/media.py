"""ffmpeg / ffprobe helpers: probing, frame and audio reads (ported from studio-sequences `medias.py`)."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp"})
VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".mkv", ".webm"})
AUDIO_EXTENSIONS = frozenset({".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"})


class MediaError(ValueError):
    """An input file cannot be read (a bad request, not an engine fault)."""


@dataclass(frozen=True, slots=True)
class Probe:
    duration_s: float
    width: int | None
    height: int | None
    fps: float | None
    frames: int | None
    has_audio: bool


def require_ffmpeg() -> None:
    missing = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
    if missing:
        raise RuntimeError(f"{' and '.join(missing)} not found on PATH: install ffmpeg on the server")


def run(command: list[str], *, stdin: bytes | None = None) -> bytes:
    try:
        result = subprocess.run(command, input=stdin, capture_output=True, check=False)
    except FileNotFoundError as e:
        raise RuntimeError(f"{command[0]} not found on PATH") from e
    if result.returncode != 0:
        tail = result.stderr.decode(errors="replace")[-1500:]
        raise MediaError(f"{command[0]} failed: {tail}")
    return result.stdout


def probe(path: Path) -> Probe:
    raw = run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", "-count_packets", str(path)])
    data = json.loads(raw)
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    fps = None
    if video and video.get("avg_frame_rate", "0/0") != "0/0":
        numerator, denominator = video["avg_frame_rate"].split("/")
        fps = float(numerator) / float(denominator)
    return Probe(
        duration_s=float(data.get("format", {}).get("duration", 0.0)),
        width=video.get("width") if video else None,
        height=video.get("height") if video else None,
        fps=fps,
        frames=int(video["nb_read_packets"]) if video and video.get("nb_read_packets") else None,
        has_audio=any(s.get("codec_type") == "audio" for s in streams),
    )


def read_frames(path: Path, first: int, count: int, *, fps: int = 24) -> list:
    """`count` RGB frames from index `first`, resampled to `fps`.

    `-fps_mode passthrough`: without it, with an audio track, ffmpeg fills the gap before the first kept frame by
    duplicating it and returns `count` copies of one image."""
    from PIL import Image

    info = probe(path)
    if info.width is None or info.height is None:
        raise MediaError(f"{path} has no video stream")
    raw = run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"fps={fps},select=gte(n\\,{first})",
               "-fps_mode", "passthrough", "-frames:v", str(count), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    size = info.width * info.height * 3
    return [Image.frombytes("RGB", (info.width, info.height), raw[i : i + size]) for i in range(0, len(raw) - size + 1, size)]


def read_numbered_frames(path: Path, numbers: list[int]) -> list:
    """The frames with the given (increasing, 0-based) numbers, in one pass and without resampling."""
    from PIL import Image

    info = probe(path)
    if info.width is None or info.height is None:
        raise MediaError(f"{path} has no video stream")
    selection = "+".join(f"eq(n\\,{n})" for n in numbers)
    raw = run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"select={selection}", "-fps_mode", "passthrough",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    size = info.width * info.height * 3
    frames = [Image.frombytes("RGB", (info.width, info.height), raw[i : i + size]) for i in range(0, len(raw) - size + 1, size)]
    if len(frames) != len(numbers):
        raise MediaError(f"{path}: read {len(frames)} of {len(numbers)} requested frames")
    return frames


def read_audio(path: Path, start_s: float, duration_s: float | None, *, rate: int = 48000):
    """(float32 samples [2, L], rate); reading stops at the end of the file."""
    import numpy as np

    command = ["ffmpeg", "-v", "error", "-ss", f"{start_s:.6f}", "-i", str(path)]
    if duration_s is not None:
        command += ["-t", f"{duration_s:.6f}"]
    command += ["-vn", "-ac", "2", "-ar", str(rate), "-f", "f32le", "-"]
    samples = np.frombuffer(run(command), dtype=np.float32)
    return samples.reshape(-1, 2).T.copy(), rate


def audio_tensor(path: Path, start_s: float, duration_s: float):
    """Stereo audio [2, L] as a torch tensor and its rate; a negative start is padded with silence."""
    import numpy as np
    import torch

    samples, rate = read_audio(path, max(0.0, start_s), duration_s + min(0.0, start_s))
    if start_s < 0:
        samples = np.concatenate([np.zeros((2, round(-start_s * rate)), dtype=np.float32), samples], axis=1)
    return torch.from_numpy(samples), rate
