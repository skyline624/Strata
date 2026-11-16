"""The tqdm stand-in: DiffSynth's bars become the four stages of the contract, every step is a cancel point."""

import pytest
from serveur_ia_diffsynth.jobs import Cancelled, Job

from serveur_ia_music.progress import STAGES, TOKEN_REPORT_EVERY, Bars, classify


def job_with(reports, cancelled=lambda: False):
    return Job(None, lambda done, total, stage: reports.append((stage, done, total)), cancelled)


def test_classify_the_bars_of_diffsynth():
    assert classify("Generating abc tokens") == ("abc", 1, 1)
    assert classify("Generating semantic tokens") == ("tokens", 1, 1)
    assert classify("Synthesizing audio (2/3)") == ("synthesis", 2, 3)
    assert classify("Synthesizing audio") == ("synthesis", 1, 1)
    assert classify("Decoding audio") == ("decode", 1, 1)
    assert classify("something else") == (None, 1, 1)


def test_a_whole_song_reports_the_four_stages_in_order():
    reports = []
    job = job_with(reports)
    bars = Bars(job)
    for _ in bars(range(100), desc="Generating abc tokens"):
        pass
    for _ in bars(range(50), desc="Generating semantic tokens"):
        pass
    for chunk in (1, 2):  # a song of two context windows, 6 steps each: one stage of 12 steps
        for _ in bars(list(range(6)), desc=f"Synthesizing audio ({chunk}/2)"):
            pass
    decode = bars(total=3, desc="Decoding audio")
    for _ in range(3):
        decode.update(1)
    decode.close()
    job.leave()

    order = []
    for stage, *_ in reports:
        if stage not in order:
            order.append(stage)
    assert order == list(STAGES) == ["abc", "tokens", "synthesis", "decode"]
    synthesis = [(d, t) for s, d, t in reports if s == "synthesis"]
    assert synthesis[0] == (0, 12) and synthesis[-1] == (12, 12) and (6, 12) in synthesis and (7, 12) in synthesis
    assert [d for s, d, t in reports if s == "decode"][:4] == [0, 1, 2, 3]
    for stage in STAGES:  # progress never goes back inside a stage
        done = [d for s, d, _ in reports if s == stage]
        assert done == sorted(done)


def test_token_bars_report_every_few_tokens_and_ignore_the_early_stop():
    reports = []
    bar = Bars(job_with(reports))(range(4096), desc="Generating abc tokens")
    for step in bar:
        if step == 60:  # end-of-sequence token: the loop breaks, the bar is closed
            break
    bar.close()
    done = [d for s, d, t in reports if s == "abc"]
    assert done == [0, TOKEN_REPORT_EVERY, 2 * TOKEN_REPORT_EVERY]  # 60 steps -> reports at 25 and 50
    assert all(t == 4096 for _, _, t in reports)


def test_a_tensor_of_timesteps_is_iterated_without_asking_its_truth_value():
    class Tensor:
        def __len__(self):
            return 3

        def __bool__(self):
            raise RuntimeError("Boolean value of Tensor with more than one value is ambiguous")

        def __iter__(self):
            return iter((1, 2, 3))

    reports = []
    assert list(Bars(job_with(reports))(Tensor(), desc="Synthesizing audio (1/1)", unit="step")) == [1, 2, 3]
    assert (3, 3) in [(d, t) for _, d, t in reports]


def test_cancel_is_checked_at_every_step():
    flag = {"stop": False}
    bars = Bars(job_with([], lambda: flag["stop"]))
    seen = []
    with pytest.raises(Cancelled):
        for step in bars(range(1000), desc="Generating semantic tokens"):
            seen.append(step)
            if step == 10:
                flag["stop"] = True
    assert seen == list(range(11))


def test_cancel_before_a_stage_opens():
    with pytest.raises(Cancelled):
        Bars(job_with([], lambda: True))(range(3), desc="Decoding audio")


def test_an_unknown_bar_is_iterated_but_never_reported():
    reports = []
    assert list(Bars(job_with(reports))(range(3), desc="whatever")) == [0, 1, 2] and reports == []
