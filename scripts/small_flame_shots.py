# SPDX-License-Identifier: GPL-3.0-or-later
"""Temporary: before and after pictures of the small flames (docs/plans/small-flames.md)."""
import base64
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import library_pictures as LP  # noqa: E402

from orrunfx.gas import presets  # noqa: E402

new = presets.flame_brightness
LP.skies()
bad = 0
for key, light in (("candle", None), ("torch", None), ("campfire", None), ("candle", "overcast")):
    for when in ("after", "before"):
        t0 = time.monotonic()
        presets.flame_brightness = new if when == "after" else (lambda *a: 1.0)
        LP.SMOKE = (key,) if light else ()
        out = LP.TMP / f"{key}{'-day' if light else ''}-{when}.jpg"
        try:
            LP.picture(f"effect:{key}", out)
            print("VK_SHOT", out.name, base64.b64encode(out.read_bytes()).decode(), flush=True)
            print(out.name, f"{time.monotonic() - t0:.0f} s", flush=True)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            bad += 1
sys.stdout.flush()
os._exit(1 if bad else 0)
