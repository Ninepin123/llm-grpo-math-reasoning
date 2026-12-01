"""Make ``src/`` importable when the package is not installed (e.g. plain pytest runs).

With an editable install (``pip install -e .``) this is a harmless no-op.
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
