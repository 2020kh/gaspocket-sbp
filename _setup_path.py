"""Put the repository root on sys.path so that `gaspocket` is importable when the scripts
are run from this folder without installing the package (`pip install -e .` also works)."""
import pathlib
import sys

_root = str(pathlib.Path(__file__).resolve().parents[1])
if _root not in sys.path:
    sys.path.insert(0, _root)
