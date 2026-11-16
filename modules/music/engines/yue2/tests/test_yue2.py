"""The helpers of the engine that need no GPU: budgets, audio guard, WAV file."""

import numpy as np
import pytest
import soundfile

from serveur_ia_music.yue2 import MIN_SAMPLES, Yue2Engine, check_audio, max_seconds, token_budgets, write_wav
from serveur_ia_diffsynth.models import ModelPaths


def test_token_budgets_come_from_the_config_then_from_diffsynth():
    assert token_budgets({"abc": {"max_tokens": 2048}, "semantic": {"max_tokens": 6000, "top_k": 50}}) == (2048, 6000)
    assert token_budgets({"semantic": {"top_k": 50}}) == (4096, 9000)
    assert token_budgets({}) == (4096, 9000)


def test_max_seconds_is_the_semantic_budget_at_25_frames_per_second():
    assert max_seconds(9000) == 360  # the old studio's "up to about 6 minutes"
    assert max_seconds(6000) == 240


def test_the_listed_model():
    (model,) = Yue2Engine(ModelPaths()).models()
    assert (model.id, list(model.languages), model.max_seconds) == ("yue2-3b", ["en", "zh"], 360)


def stereo(seconds=1.5, value=0.1):
    return np.full((2, int(48000 * seconds)), value, dtype=np.float32)


def test_check_audio_accepts_a_stereo_song_of_at_least_one_second():
    check_audio(stereo())
    check_audio(np.zeros((2, MIN_SAMPLES), dtype=np.float32))


@pytest.mark.parametrize("audio", [
    np.zeros((2, MIN_SAMPLES - 1), dtype=np.float32),   # too short
    np.zeros((1, MIN_SAMPLES), dtype=np.float32),       # mono
    np.zeros(MIN_SAMPLES, dtype=np.float32),            # not 2-D
    np.full((2, MIN_SAMPLES), np.nan, dtype=np.float32),
    np.full((2, MIN_SAMPLES), np.inf, dtype=np.float32),
])
def test_check_audio_refuses_an_invalid_signal(audio):
    with pytest.raises(RuntimeError, match="invalid audio signal"):
        check_audio(audio)


def test_wav_is_48khz_stereo_16_bit_pcm_and_written_atomically(tmp_path):
    audio = stereo(value=0.5)
    audio[1] = -0.25
    path = tmp_path / "song.wav"
    write_wav(audio, path)
    info = soundfile.info(path)
    assert (info.samplerate, info.channels, info.subtype, info.format) == (48000, 2, "PCM_16", "WAV")
    assert info.frames == audio.shape[1]
    data, _ = soundfile.read(path, dtype="float32")
    assert data[0, 0] == pytest.approx(0.5, abs=1e-4) and data[0, 1] == pytest.approx(-0.25, abs=1e-4)
    assert [p.name for p in tmp_path.iterdir()] == ["song.wav"]  # no .part left behind


def test_a_failed_write_leaves_nothing(tmp_path):
    with pytest.raises(Exception):  # noqa: B017 - soundfile's own error type
        write_wav(stereo(), tmp_path / "missing" / "song.wav")
    assert list(tmp_path.iterdir()) == []
