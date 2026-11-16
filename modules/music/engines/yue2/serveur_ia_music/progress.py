"""tqdm stand-in handed to the YuE2 pipeline (`progress_bar_cmd`): every bar it opens becomes one of the four stages of the
contract and every step is a cancel point.

Port of `SuiviProgression` of studio-sequences `moteurs/yue2.py` (which wrote a weighted bar to a file); the stages are now
reported as they are and the brain weights them. The bars DiffSynth opens, by their description:

- "Generating abc tokens"           -> `abc`: the model writes the ABC score; total = the token budget, it usually stops before
- "Generating semantic tokens"      -> `tokens`: the song's semantic tokens; same, total = the budget
- "Synthesizing audio (i/n)"        -> `synthesis`: flow-matching steps, n chunks of one song; total = steps x n
- "Decoding audio"                  -> `decode`: VAE tiles
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator

from serveur_ia_diffsynth.jobs import Job

STAGES = ("abc", "tokens", "synthesis", "decode")
_CHUNK = re.compile(r"\((\d+)/(\d+)\)")
# A token bar steps thousands of times: one report in this many. The other stages are a few dozen steps.
TOKEN_REPORT_EVERY = 25


def classify(description: str) -> tuple[str | None, int, int]:
    """(stage, rank of the chunk, number of chunks) of a DiffSynth bar; stage None for a bar this engine ignores."""
    if description.startswith("Generating abc"):
        return "abc", 1, 1
    if description.startswith("Generating semantic"):
        return "tokens", 1, 1
    if description.startswith("Synthesizing"):
        chunk = _CHUNK.search(description)
        return ("synthesis", int(chunk.group(1)), int(chunk.group(2))) if chunk else ("synthesis", 1, 1)
    if description.startswith("Decoding"):
        return "decode", 1, 1
    return None, 1, 1


class Bars:
    """Callable with the signature DiffSynth gives tqdm; one instance per call (it remembers the synthesis size)."""

    def __init__(self, job: Job) -> None:
        self._job = job
        self._synthesis_total: float = 0

    def __call__(self, iterable: Iterable | None = None, *, total: int | None = None, desc: str = "", **_ignored):
        stage, rank, chunks = classify(desc)
        size = total if total is not None else len(iterable) if hasattr(iterable, "__len__") else None
        offset = 0
        if stage == "synthesis":
            # One stage for all the chunks of the song: it opens with the first chunk and covers them all.
            if rank == 1:
                self._synthesis_total = (size or 1) * chunks
                self._job.enter(stage, self._synthesis_total)
            offset = (rank - 1) * (size or 0)
            total_for_stage = self._synthesis_total
        elif stage is not None:
            total_for_stage = size or 1
            self._job.enter(stage, total_for_stage)
        else:
            total_for_stage = size or 1
        return _Bar(self._job, stage, iterable, offset, total_for_stage)


class _Bar:
    """The subset of tqdm YuE2 uses: iteration, `update` and `close`."""

    def __init__(self, job: Job, stage: str | None, iterable: Iterable | None, offset: int, total: float) -> None:
        self._job, self._stage, self._iterable, self._offset, self._total = job, stage, iterable, offset, total
        self._every = TOKEN_REPORT_EVERY if stage in ("abc", "tokens") else 1
        self.n = 0

    def __iter__(self) -> Iterator:
        # DiffSynth sometimes iterates over a tensor of timesteps: its truth value would be ambiguous, hence the None test.
        for value in () if self._iterable is None else self._iterable:
            yield value
            self.update(1)

    def update(self, n: int = 1) -> None:
        self.n += n
        done = min(self._offset + self.n, self._total)
        if self._stage is not None and (done % self._every == 0 or done >= self._total):
            self._job.report(done, self._total, self._stage)
        self._job.check()  # raises Cancelled between two steps, never inside a kernel

    def close(self) -> None:
        pass
