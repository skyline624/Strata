import sys
from pathlib import Path

# Run from the source tree without installing: the package (parent of tests/). The SDK (serveur_ia_engine) comes from the venv,
# or from engines/python-sdk/src when running outside it.
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[3] / "engines" / "python-sdk" / "src"))
