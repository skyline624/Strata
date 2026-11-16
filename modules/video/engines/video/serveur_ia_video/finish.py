"""Mux stage: write the MP4, and for a continuation cut the overlap off with the joint corrected.

Ported from studio-sequences (`montage.commande_extraction`, `modules.video._correction_raccord` /
`_gain_son_raccord`). The ffmpeg command builders are pure so tests can check them.
"""

from __future__ import annotations

from pathlib import Path

from . import media
from .plan import FPS

AUDIO_RATE = 48000
VIDEO_CODEC = ["-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p"]
AUDIO_CODEC = ["-c:a", "aac", "-b:a", "192k", "-ar", str(AUDIO_RATE), "-ac", "2"]
# Mean difference (out of 255) under which a joint colour is left alone.
COLOR_THRESHOLD = 1.0
# LTX continuation: level measured on this long a window before the joint, gain followed per window, faded back to 1.
LEVEL_WINDOW_S = 0.3
GAIN_WINDOW_S = 0.125
GAIN_FADE_S = 2.0


def color_offset(reference, image) -> tuple[float, float, float] | None:
    """Mean per-channel (R, G, B) offset to add to `image` to get the colour of `reference`; None under threshold.

    At the joint of a continuation `reference` is the last kept frame of the previous sequence and `image` the same
    frame as H3 regenerated it at the start of the render: same content, colour a few levels off."""
    from PIL import ImageStat

    offset = tuple(a - b for a, b in zip(ImageStat.Stat(reference.convert("RGB")).mean,
                                         ImageStat.Stat(image.convert("RGB")).mean, strict=True))
    return offset if any(abs(v) >= COLOR_THRESHOLD for v in offset) else None


def yuv_offset(rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    """RGB offset (full range) as a Y, U, V offset in limited range (BT.601, the decode of an untagged video)."""
    r, g, b = rgb
    luma = (0.299 * r + 0.587 * g + 0.114 * b) * 219 / 255
    u = (-0.168736 * r - 0.331264 * g + 0.5 * b) * 224 / 255
    v = (0.5 * r - 0.418688 * g - 0.081312 * b) * 224 / 255
    return luma, u, v


def gain_expression(points: list[tuple[float, float]]) -> str:
    """ffmpeg expression of a gain interpolated linearly between (time, gain) points, 1 after the last."""
    expression = "1"
    for (t0, g0), (t1, g1) in reversed(list(zip(points, points[1:], strict=False))):
        expression = f"if(lt(t,{t1:.3f}),{g0:.3f}+{g1 - g0:.3f}*(t-{t0:.3f})/{t1 - t0:.3f},{expression})"
    return expression


def extract_command(render: Path, first: int, count: int, out: Path, *,
                    color: tuple[float, float, float] | None = None,
                    gain: list[tuple[float, float]] | None = None) -> list[str]:
    """Keep frames [first, first + count) of `render` and the matching audio, re-encoded to H.264 / AAC."""
    start_s, end_s = first / FPS, (first + count) / FPS
    level = f",volume='{gain_expression(gain)}':eval=frame" if gain else ""
    tint = ""
    if color is not None:
        # In YUV, without conversion: an RGB filter's YUV-RGB round trip darkens by about one level. ffmpeg truncates
        # its table values, so "+ 0.5" rounds them.
        luma, u, v = (f"val{x + 0.5:+.3f}" for x in yuv_offset(color))
        tint = f",lutyuv=y={luma}:u={u}:v={v}"
    return [
        "ffmpeg", "-v", "error", "-y", "-i", str(render), "-filter_complex",
        f"[0:v]trim=start_frame={first}:end_frame={first + count},setpts=PTS-STARTPTS{tint}[v];"
        f"[0:a]atrim=start={start_s:.6f}:end={end_s:.6f},asetpts=PTS-STARTPTS{level}[a]",
        "-map", "[v]", "-map", "[a]", "-r", str(FPS), *VIDEO_CODEC, *AUDIO_CODEC, "-movflags", "+faststart", str(out),
    ]


def joint_gain(previous: Path, render: Path, previous_frames: int, overlap: int) -> list[tuple[float, float]] | None:
    """LTX continuation: after the overlap, LTX starts its generated sound low (0.02 against 0.1 for 1.2 s, then it
    rises). The gain follows the level of the new part by windows so that at the joint the sound has the level of the
    last LEVEL_WINDOW_S of the previous sequence, then returns to 1 over GAIN_FADE_S. None when the levels already match
    (+-1.5 dB) or one of the two sounds is silent."""
    import numpy as np

    if not media.probe(previous).has_audio or not media.probe(render).has_audio:
        return None
    end_s = previous_frames / FPS
    before, _ = media.read_audio(previous, max(0.0, end_s - LEVEL_WINDOW_S), LEVEL_WINDOW_S)
    after, rate = media.read_audio(render, overlap / FPS, GAIN_FADE_S)
    target = float(np.sqrt(np.mean(before**2))) if before.size else 0.0
    if target < 1e-4:
        return None
    window = round(GAIN_WINDOW_S * rate)
    points = []
    for i in range(round(GAIN_FADE_S / GAIN_WINDOW_S) + 1):
        t = i * GAIN_WINDOW_S
        chunk = after[:, i * window : (i + 1) * window]
        level = float(np.sqrt(np.mean(chunk**2))) if chunk.size else 0.0
        raw = min(4.0, max(0.5, target / level)) if level >= 1e-4 else 1.0
        points.append((round(t, 3), round(1 + (raw - 1) * max(0.0, 1 - t / GAIN_FADE_S), 3)))
    return None if 0.84 <= points[0][1] <= 1.19 else points


def finish_continuation(render: Path, out: Path, *, previous: Path, previous_frames: int, overlap: int,
                        output_frames: int, family: str) -> dict:
    """Cut `overlap` frames off `render` into `out`; H3 gets the colour of the joint corrected, LTX the sound level."""
    color = gain = None
    if family == "h3":
        last = media.read_numbered_frames(previous, [previous_frames - 1])[0]
        regenerated = media.read_numbered_frames(render, [overlap - 1])[0]
        color = color_offset(last, regenerated)
    else:
        gain = joint_gain(previous, render, previous_frames, overlap)
    media.run(extract_command(render, overlap, output_frames, out, color=color, gain=gain))
    return {"joint_color_offset": [round(v, 2) for v in color] if color else None,
            "joint_audio_gain": gain[0][1] if gain else None}
