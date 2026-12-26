# SPDX-License-Identifier: GPL-3.0-or-later
"""The helpers these tests share with the app's (tests/orrunfx_*.py)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests"))
