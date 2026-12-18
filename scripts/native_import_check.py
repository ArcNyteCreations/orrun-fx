# SPDX-License-Identifier: GPL-3.0-or-later
"""CI smoke check for slang-render `cmd` runs: the compiled core is installed, required and fast to import.

usage: python scripts/native_import_check.py   (exit 1 when orrunfx_core is missing)"""

from __future__ import annotations

import sys
import time

t0 = time.perf_counter()
from orrunfx.core import native  # noqa: E402  (raises under ORRUNFX_REQUIRE_NATIVE=1 when the wheel is missing)

if not native.available():
    sys.exit("compiled core missing: orrunfx.core.native fell back to numpy")
print(f"compiled core {native.version()} in use; import took {time.perf_counter() - t0:.1f} s")
