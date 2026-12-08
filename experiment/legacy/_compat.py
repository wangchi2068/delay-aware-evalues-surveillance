"""Path shim for the archived 77d7f28 scripts: make the refactored package importable."""
import sys
from pathlib import Path

_CODE = Path(__file__).resolve().parents[1] / "code"
if str(_CODE) not in sys.path:
    sys.path.insert(0, str(_CODE))
