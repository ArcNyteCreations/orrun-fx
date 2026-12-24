# SPDX-License-Identifier: GPL-3.0-or-later
"""The night sky on a real card: its renderer tests, and finals of the ready-made nights (docs/plans/night-sky-and-move.md).

    slang-render with cmd=experimental/orrun-render/tools/slang/night_check.py app=true target=moonhome

Pictures go to slang-out/night/. Exit 1 when a test fails."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(os.environ.get("GITHUB_WORKSPACE", ".")) / "slang-out" / "night"


def scene(preset: str):
    """A tower in front of the preset's first moon (or its milky band), seen from near the ground."""
    import numpy as np
    from orrunrender import night

    from orrunfx.core.commands import Engine

    e = Engine()
    e.create_node("field_box", name="tower", params={"size": [1.2, 1.2, 5.0], "center": [0.0, 0.0, 2.5]})
    e.set_node_flag("tower", "display")
    e.apply_light_preset(preset)
    moons = e.scene.lighting["night"]["moons"]
    d = np.array(night.direction(moons[0]["azimuth"] if moons else 0.0, 0.0))
    eye = np.array([0.0, 0.0, 1.2]) - 11.0 * d + 2.2 * np.array([d[1], -d[0], 0.0])
    e.create_camera("shot", eye=eye.tolist(), target=(eye + 10.0 * d + np.array([0.0, 0.0, 2.6])).tolist())
    return e


def main() -> int:
    import pytest

    OUT.mkdir(parents=True, exist_ok=True)
    tests = ROOT / "experimental" / "orrun-render" / "tests"
    bad = pytest.main(["-q", str(tests / "test_night.py"), str(tests / "test_night_live.py")])
    for preset in ("moonlit", "giant_moon", "two_moons", "starry_night", "deep_space"):
        t = time.time()
        scene(preset).render_final(output=str(OUT / f"{preset}.png"), spp=256, width=1920, height=1080)
        print(f"{preset}: {time.time() - t:.1f} s", flush=True)
    return int(bad)


if __name__ == "__main__":
    sys.exit(main())
