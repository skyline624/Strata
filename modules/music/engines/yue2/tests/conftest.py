import sys
from pathlib import Path

# Run from the source tree without installing: the music package (parent of tests/) and the shared DiffSynth base.
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[3] / "engines" / "diffsynth-common"))
