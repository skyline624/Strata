"""Mapping of a `SongRequest` / `ScoreRequest` to a validated `MusicPlan` (pure, no GPU).

Port of the rules of studio-sequences `domaine/musique.py` (`DemandeMusique.preparer`, `structurer_paroles`), with these
differences: errors are the ValueError the gRPC layer turns into INVALID_ARGUMENT, the tolerated oddities of the lyrics are
returned as warnings in the metrics instead of a French list, a missing seed is drawn at random (the result carries it)
instead of the fixed 42, and the stored-score id of the old studio is gone (the brain sends the ABC text itself).
"""

from __future__ import annotations

import re
import secrets
from dataclasses import dataclass
from pathlib import Path

from serveur_ia_engine.proto.music.v1 import music_pb2

MODEL = "yue2-3b"
COTS = ("full", "melody", "off")
MIN_STEPS, MAX_STEPS, DEFAULT_STEPS = 4, 100, 30
MIN_CFG, MAX_CFG = 1.0, 3.0
MAX_STYLE, MAX_LYRICS, MAX_ABC = 2000, 10000, 12000
SEED_MAX = 2**63 - 1  # torch.Generator.manual_seed of the pipeline
RANDOM_SEED_MAX = 2**32  # a drawn seed stays exact in a browser (JSON numbers are doubles)
SAMPLE_RATE = 48000
# YuE2 model context and the token budgets DiffSynth uses unless yue2_generation_config.json says otherwise.
CONTEXT = 24576
ABC_MAX_TOKENS, SEMANTIC_MAX_TOKENS = 4096, 9000
FRAMES_PER_SECOND = 25  # one semantic token per VAE frame: 48000 Hz / 1920 samples

# Section tags YuE2 knows, in their canonical spelling (the case given is corrected).
SECTIONS = (
    "Intro", "Verse", "Pre-Chorus", "Chorus", "Post-Chorus", "Hook", "Bridge", "Interlude", "Break", "Solo",
    "Instrumental", "Outro",
)
_CANONICAL = {section.lower(): section for section in SECTIONS}
_TAG = re.compile(r"^\[([^\[\]]+)\]$")
# Accented Latin letters: YuE2 only sings English and Chinese.
_ACCENTS = re.compile(r"[À-ÖØ-öø-ÿŒœ]")

_COT_NAMES = {
    music_pb2.CHAIN_OF_THOUGHT_UNSPECIFIED: "full",
    music_pb2.CHAIN_OF_THOUGHT_FULL: "full",
    music_pb2.CHAIN_OF_THOUGHT_MELODY: "melody",
    music_pb2.CHAIN_OF_THOUGHT_OFF: "off",
}


@dataclass(frozen=True, slots=True)
class MusicPlan:
    model: str
    style: str
    lyrics: str  # normalised: sections separated by one blank line
    cot: str  # full | melody | off
    abc: str | None  # the score to follow; None = the model writes its own (or none with cot=off)
    steps: int
    cfg: float
    seed: int
    output_path: Path | None  # None for a score-only plan
    score_only: bool
    warnings: tuple[str, ...]


def default_cfg(cot: str) -> float:
    """YuE2's own text guidance: 1.0 with a score, 1.01 without (which also doubles the token passes)."""
    return 1.01 if cot == "off" else 1.0


def structure_lyrics(lyrics: str) -> tuple[str, tuple[str, ...]]:
    """Normalise the lyrics into sections separated by one blank line; (text, warnings).

    Raises ValueError for empty lyrics or lyrics that do not start with a section tag."""
    lines = [line.strip() for line in lyrics.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    first = next((line for line in lines if line), None)
    if first is None:
        raise ValueError("lyrics are empty")
    if not _TAG.match(first):
        raise ValueError(f"lyrics must start with a section tag such as [Verse] or [Intro], not {first[:60]!r}")
    out: list[str] = []
    unknown: set[str] = set()
    sections: list[str] = []
    for line in lines:
        tag = _TAG.match(line)
        if tag is None:
            # One blank line at most between two lyric lines, none at the head of a section.
            if line or (out and out[-1] and not _TAG.match(out[-1])):
                out.append(line)
            continue
        name = tag.group(1).strip()
        canonical = _CANONICAL.get(name.lower())
        if canonical is None:
            unknown.add(name)
            canonical = name
        while out and not out[-1]:
            out.pop()
        if out:
            out.append("")
        out.append(f"[{canonical}]")
        sections.append(canonical)
    while out and not out[-1]:
        out.pop()
    warnings = []
    if unknown:
        warnings.append(f"section tags unknown to YuE2, kept as they are: {', '.join(sorted(unknown))}")
    if not any(s in ("Verse", "Chorus") for s in sections):
        warnings.append("no [Verse] nor [Chorus] section: the song may lack structure")
    if _ACCENTS.search(lyrics):
        warnings.append("the lyrics contain accented letters: YuE2 only sings well in English and Chinese")
    return "\n".join(out), tuple(warnings)


def _common(request) -> tuple[str, str, str, tuple[str, ...], str]:
    """Checks shared by both requests: (model, style, lyrics, warnings, cot)."""
    model = request.model or MODEL
    if not model.startswith(MODEL):
        raise ValueError(f"model {model!r} is not served by this engine (expected {MODEL}*)")
    style = request.style.strip()
    if not style:
        raise ValueError("style is empty: give genre, mood, instruments and voice")
    if len(style) > MAX_STYLE:
        raise ValueError(f"style is longer than {MAX_STYLE} characters")
    if len(request.lyrics) > MAX_LYRICS:
        raise ValueError(f"lyrics are longer than {MAX_LYRICS} characters")
    lyrics, warnings = structure_lyrics(request.lyrics)
    cot = _COT_NAMES.get(request.chain_of_thought)
    if cot is None:
        raise ValueError(f"unknown chain_of_thought {request.chain_of_thought}")
    return model, style, lyrics, warnings, cot


def _seed(request) -> int:
    if not request.HasField("seed"):
        return secrets.randbelow(RANDOM_SEED_MAX)
    if request.seed > SEED_MAX:
        raise ValueError(f"seed must be at most {SEED_MAX}")
    return request.seed


def build_song_plan(request: music_pb2.SongRequest) -> MusicPlan:
    """Validate `request` and fix everything the engine decides itself. Raises ValueError (message for the client)."""
    model, style, lyrics, warnings, cot = _common(request)
    if not request.output_path:
        raise ValueError("output_path is empty")
    abc = request.abc_score.strip() or None
    if abc is not None:
        if len(abc) > MAX_ABC:
            raise ValueError(f"abc_score is longer than {MAX_ABC} characters")
        if cot == "off":
            raise ValueError("an ABC score cannot guide a generation without planning (chain_of_thought off)")
    steps = request.steps or DEFAULT_STEPS
    if not MIN_STEPS <= steps <= MAX_STEPS:
        raise ValueError(f"steps must be between {MIN_STEPS} and {MAX_STEPS}")
    cfg = request.cfg if request.HasField("cfg") else default_cfg(cot)
    if not MIN_CFG <= cfg <= MAX_CFG:  # false for NaN too
        raise ValueError(f"cfg must be between {MIN_CFG:g} and {MAX_CFG:g}")
    if cfg != 1.0:
        warnings += (f"cfg {cfg:g}: the token generation takes about twice as long",)
    return MusicPlan(
        model=model, style=style, lyrics=lyrics, cot=cot, abc=abc, steps=steps, cfg=cfg, seed=_seed(request),
        output_path=Path(request.output_path), score_only=False, warnings=warnings,
    )


def build_score_plan(request: music_pb2.ScoreRequest) -> MusicPlan:
    model, style, lyrics, warnings, cot = _common(request)
    if cot == "off":
        raise ValueError("with chain_of_thought off YuE2 writes no score: choose full or melody")
    return MusicPlan(
        model=model, style=style, lyrics=lyrics, cot=cot, abc=None, steps=DEFAULT_STEPS, cfg=1.0, seed=_seed(request),
        output_path=None, score_only=True, warnings=warnings,
    )


def check_files(plan: MusicPlan) -> None:
    """The output folder exists; ValueError otherwise."""
    if plan.output_path is not None and not plan.output_path.parent.is_dir():
        raise ValueError(f"output folder does not exist: {plan.output_path.parent}")


def check_context(prefix_tokens: int, *, abc_budget: int, semantic_budget: int, writes_abc: bool, song: bool,
                  context: int = CONTEXT) -> int:
    """Tokens the request needs (prompt + room for the score the model writes + room for the song's semantic tokens);
    ValueError when that exceeds the model context. `prefix_tokens` is the tokenised prompt (with the given score)."""
    needed = prefix_tokens + (abc_budget if writes_abc else 0) + (semantic_budget if song else 0)
    if needed > context:
        raise ValueError(
            f"style, lyrics and score need {needed} tokens, the YuE2 context holds {context}: shorten them")
    return needed
