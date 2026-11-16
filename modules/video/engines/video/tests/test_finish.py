"""Mux stage: ffmpeg command builders, checked on a small synthetic clip (skipped without ffmpeg)."""

import shutil
import subprocess

import pytest

from serveur_ia_video import finish, media
from serveur_ia_video.h3 import reference_kind, reference_video_size

needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg not installed")


def test_gain_expression_interpolates_then_holds_one():
    assert finish.gain_expression([(0.0, 2.0), (1.0, 1.0)]) == "if(lt(t,1.000),2.000+-1.000*(t-0.000)/1.000,1)"
    assert finish.gain_expression([]) == "1"


def test_yuv_offset_of_grey_has_no_chroma():
    luma, u, v = finish.yuv_offset((10.0, 10.0, 10.0))
    assert luma == pytest.approx(10 * 219 / 255) and u == pytest.approx(0, abs=1e-9) and v == pytest.approx(0, abs=1e-9)


def test_extract_command_trims_frames_and_matching_audio():
    cmd = finish.extract_command("render.mp4", 17, 56, "out.mp4")
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert "trim=start_frame=17:end_frame=73" in graph
    assert f"atrim=start={17 / 24:.6f}:end={73 / 24:.6f}" in graph
    assert "lutyuv" not in graph and "volume" not in graph and cmd[-1] == "out.mp4"
    tinted = finish.extract_command("r.mp4", 1, 2, "o.mp4", color=(3.0, -2.0, 1.0), gain=[(0.0, 2.0), (1.0, 1.0)])
    graph = tinted[tinted.index("-filter_complex") + 1]
    assert "lutyuv=y=val" in graph and "volume='if(lt(t,1.000)" in graph


def test_reference_kind_follows_the_file_type(tmp_path):
    assert reference_kind(tmp_path / "a.PNG", "character") == "image"
    assert reference_kind(tmp_path / "a.wav", "") == "audio"
    with pytest.raises(ValueError, match="unsupported"):
        reference_kind(tmp_path / "a.gif", "")
    assert reference_video_size(768, 448) == {"ref_video_short_edge": 448, "ref_video_max_pixels": 768 * 448}


@pytest.fixture
def clip(tmp_path):
    """48 frames at 24 fps (2 s) with a sine track."""
    path = tmp_path / "render.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=128x96:rate=24:duration=2",
         "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-shortest", str(path)], check=True)
    return path


@needs_ffmpeg
def test_probe_and_video_reference_kind(clip):
    info = media.probe(clip)
    assert (info.width, info.height, info.has_audio) == (128, 96, True)
    assert info.frames == 48 and info.fps == pytest.approx(24)
    assert reference_kind(clip, "character") == "video_audio"
    assert reference_kind(clip, "structure") == "video"


@needs_ffmpeg
@pytest.mark.parametrize("kwargs", [{}, {"color": (4.0, -3.0, 2.0)}, {"gain": [(0.0, 2.0), (0.5, 1.0)]}])
def test_extract_cuts_the_overlap_off(clip, tmp_path, kwargs):
    out = tmp_path / "cut.mp4"
    media.run(finish.extract_command(clip, 17, 20, out, **kwargs))
    info = media.probe(out)
    assert info.frames == 20 and info.has_audio
    assert info.duration_s == pytest.approx(20 / 24, abs=0.1)


@needs_ffmpeg
def test_reads_audio_and_pads_negative_starts(clip):
    pytest.importorskip("torch")
    samples, rate = media.read_audio(clip, 0.5, 0.25)
    assert rate == 48000 and samples.shape[0] == 2 and abs(samples.shape[1] - 12000) < 2000
    tensor, _ = media.audio_tensor(clip, -0.5, 1.0)
    assert tensor.shape[1] == pytest.approx(48000, abs=2000) and float(tensor[:, :24000].abs().max()) == 0.0
