"""AI Movie Clipper Python package."""

import sys
from pathlib import Path

_PACKAGE_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _PACKAGE_DIR.parent

for _path in (str(_PROJECT_ROOT), str(_PACKAGE_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)
