"""Mapping of the requests to a validated plan: lyrics, defaults, bounds, seed, context budget (no GPU)."""

import pytest
from serveur_ia_engine.proto.music.v1 import music_pb2

from serveur_ia_music import plan as P

LYRICS = "[verse]\nWalking home\nunder neon rain\n\n\n[CHORUS]\nOh, take me back\n"


def song(tmp_path, **kw):
    kw.setdefault("style", "indie pop, female vocal, 96 bpm")
    kw.setdefault("lyrics", LYRICS)
    kw.setdefault("output_path", str(tmp_path / "song.wav"))
    return music_pb2.SongRequest(**kw)


def score(**kw):
    kw.setdefault("style", "indie pop")
    kw.setdefault("lyrics", LYRICS)
    return music_pb2.ScoreRequest(**kw)


# --- lyrics ------------------------------------------------------------------------------------------------------------


def test_lyrics_are_normalised_into_sections_with_the_case_fixed():
    text, warnings = P.structure_lyrics("  [verse] \r\nWalking home\r\n\r\n\r\nunder neon rain\n[CHORUS]\n\nOh, take me back\n\n")
    assert text == "[Verse]\nWalking home\n\nunder neon rain\n\n[Chorus]\nOh, take me back"
    assert warnings == ()


def test_lyrics_warnings_unknown_tag_no_verse_accents():
    _, unknown = P.structure_lyrics("[Verse]\nla\n[Drop]\nla")
    assert any("Drop" in w for w in unknown)
    _, no_structure = P.structure_lyrics("[Intro]\nhum")
    assert any("no [Verse] nor [Chorus]" in w for w in no_structure)
    _, accents = P.structure_lyrics("[Verse]\nl'été indien")
    assert any("accented" in w for w in accents)


@pytest.mark.parametrize("lyrics, text", [("", "empty"), (" \n\r\n ", "empty"), ("la la la\n[Verse]\nx", "section tag")])
def test_lyrics_must_start_with_a_section_tag(lyrics, text):
    with pytest.raises(ValueError, match=text):
        P.structure_lyrics(lyrics)


# --- song --------------------------------------------------------------------------------------------------------------


def test_song_defaults(tmp_path):
    plan = P.build_song_plan(song(tmp_path))
    assert (plan.model, plan.cot, plan.steps, plan.cfg, plan.abc, plan.score_only) == ("yue2-3b", "full", 30, 1.0, None, False)
    assert plan.output_path == tmp_path / "song.wav" and plan.lyrics.startswith("[Verse]\n")
    assert 0 <= plan.seed < 2**32  # drawn: fits a JSON double in a browser


def test_cfg_default_follows_cot_and_a_non_unit_cfg_warns(tmp_path):
    off = P.build_song_plan(song(tmp_path, chain_of_thought=music_pb2.CHAIN_OF_THOUGHT_OFF))
    assert off.cot == "off" and off.cfg == pytest.approx(1.01) and any("twice" in w for w in off.warnings)
    melody = P.build_song_plan(song(tmp_path, chain_of_thought=music_pb2.CHAIN_OF_THOUGHT_MELODY))
    assert melody.cot == "melody" and melody.cfg == 1.0 and not any("twice" in w for w in melody.warnings)
    explicit = P.build_song_plan(song(tmp_path, cfg=2.5, steps=100, seed=5))
    assert (explicit.cfg, explicit.steps, explicit.seed) == (2.5, 100, 5)


def test_seed_is_kept_when_given_and_drawn_when_not(tmp_path):
    assert P.build_song_plan(song(tmp_path, seed=0)).seed == 0  # zero is a seed, not "absent"
    assert P.build_song_plan(song(tmp_path, seed=2**63 - 1)).seed == 2**63 - 1
    assert len({P.build_song_plan(song(tmp_path)).seed for _ in range(8)}) > 1


def test_abc_is_trimmed_and_empty_means_none(tmp_path):
    assert P.build_song_plan(song(tmp_path, abc_score="  X:1\nK:C\n  ")).abc == "X:1\nK:C"
    assert P.build_song_plan(song(tmp_path, abc_score="  \n")).abc is None


@pytest.mark.parametrize("kw, text", [
    (dict(style="  "), "style is empty"),
    (dict(style="x" * 2001), "style is longer"),
    (dict(lyrics="[Verse]\n" + "x" * 10000), "lyrics are longer"),
    (dict(lyrics=""), "lyrics are empty"),
    (dict(model="other"), "not served"),
    (dict(steps=3), "steps must be between 4 and 100"),
    (dict(steps=101), "steps must be between 4 and 100"),
    (dict(cfg=0.99), "cfg must be between"),
    (dict(cfg=3.01), "cfg must be between"),
    (dict(cfg=float("nan")), "cfg must be between"),
    (dict(seed=2**63), "seed must be at most"),
    (dict(abc_score="x" * 12001), "abc_score is longer"),
    (dict(abc_score="X:1", chain_of_thought=music_pb2.CHAIN_OF_THOUGHT_OFF), "cannot guide"),
    (dict(chain_of_thought=17), "unknown chain_of_thought"),
    (dict(output_path=""), "output_path is empty"),
])
def test_invalid_song_requests(tmp_path, kw, text):
    request = music_pb2.SongRequest(**{
        "style": "pop", "lyrics": LYRICS, "output_path": str(tmp_path / "s.wav"), **kw})
    with pytest.raises(ValueError, match=text):
        P.build_song_plan(request)


def test_model_prefix_is_accepted(tmp_path):
    assert P.build_song_plan(song(tmp_path, model="yue2-3b")).model == "yue2-3b"


def test_output_folder_must_exist(tmp_path):
    plan = P.build_song_plan(song(tmp_path, output_path=str(tmp_path / "missing" / "s.wav")))
    with pytest.raises(ValueError, match="output folder"):
        P.check_files(plan)
    P.check_files(P.build_song_plan(song(tmp_path)))
    P.check_files(P.build_score_plan(score()))  # no output path: nothing to check


# --- score -------------------------------------------------------------------------------------------------------------


def test_score_plan():
    plan = P.build_score_plan(score(chain_of_thought=music_pb2.CHAIN_OF_THOUGHT_MELODY, seed=3))
    assert (plan.score_only, plan.cot, plan.seed, plan.output_path, plan.abc) == (True, "melody", 3, None, None)
    assert P.build_score_plan(score()).cot == "full"


def test_score_needs_planning_and_valid_text():
    with pytest.raises(ValueError, match="no score"):
        P.build_score_plan(score(chain_of_thought=music_pb2.CHAIN_OF_THOUGHT_OFF))
    with pytest.raises(ValueError, match="style is empty"):
        P.build_score_plan(score(style=""))
    with pytest.raises(ValueError, match="section tag"):
        P.build_score_plan(score(lyrics="no tag"))


# --- context -----------------------------------------------------------------------------------------------------------


def test_context_budget():
    # the model writes the score and the song: prompt + both budgets must fit
    assert P.check_context(1000, abc_budget=4096, semantic_budget=9000, writes_abc=True, song=True) == 14096
    # a given score or cot=off needs no score budget; a score-only call needs no semantic budget
    assert P.check_context(1000, abc_budget=4096, semantic_budget=9000, writes_abc=False, song=True) == 10000
    assert P.check_context(1000, abc_budget=4096, semantic_budget=9000, writes_abc=True, song=False) == 5096
    with pytest.raises(ValueError, match="shorten"):
        P.check_context(11500, abc_budget=4096, semantic_budget=9000, writes_abc=True, song=True)
    # exactly the context is still allowed
    P.check_context(24576 - 9000, abc_budget=4096, semantic_budget=9000, writes_abc=False, song=True)
