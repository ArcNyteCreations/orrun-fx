"""Frozen-app check: PyInstaller builds this into a one-folder app on the 4090 runner, which then renders a
small FR1 picture through ``render_picture`` with no window and no Qt (headless). Prints ``FROZEN_RESULT {json}``.
Run unfrozen too (same output) so the two can be compared."""
from __future__ import annotations

import json
import sys
import time

import numpy as np


def main() -> None:
    from pathlib import Path

    from orrunrender.bench import field as F
    from orrunrender.bench.field import scene_for, u0_bricks

    import orrunrender.slang as SR

    api = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] != "auto" else None
    if len(sys.argv) > 2:  # test data folder (the frozen app has no repo around it)
        F.DATA = Path(sys.argv[2])
    t0 = time.perf_counter()
    sc = scene_for("hard", 128, "diffuse", bricks=u0_bricks("hard"))
    img = SR.render_picture(sc, spp=16, api=api)
    r = {"frozen": bool(getattr(sys, "frozen", False)), "api": api, "seconds": time.perf_counter() - t0,
         "mean": float(img.mean()), "shape": list(img.shape), "finite": bool(np.isfinite(img).all())}
    print("FROZEN_RESULT " + json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
