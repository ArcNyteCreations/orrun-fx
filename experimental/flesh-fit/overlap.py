# SPDX-License-Identifier: GPL-3.0-or-later
"""How much fitted shapes overlap, against the atlas itself: python overlap.py isa.zip fit.npz

The share of each shape's volume that is inside another one, on a 3 mm grid scaled with the body."""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / k) for k in ("flesh-arm", "flesh-shoulder")]
from build_arm import inside, load  # noqa: E402
from build_shoulder import BONES, NAMES  # noqa: E402


def shares(parts, step):
    """name -> (share inside another muscle, share inside a bone)"""
    lo = np.min([v.min(0) for v, _ in parts.values()], 0)
    dims = np.ceil((np.max([v.max(0) for v, _ in parts.values()], 0) - lo) / step).astype(int) + 1
    p = lo + step * np.stack(np.meshgrid(*map(np.arange, dims), indexing="ij"), -1).reshape(-1, 3)
    hit = {k: inside(m, p) for k, m in parts.items()}
    muscles, bones = sum(hit[k].astype(int) for k in NAMES), np.any([hit[k] for k in BONES], 0)
    return {k: (float((muscles[hit[k]] > 1).mean()), float(bones[hit[k]].mean())) for k in NAMES}


def main(zip_, fitted):
    d = np.load(fitted)
    fit = {k: (d[k + "|v"].astype(float) * 1e3, d[k + "|f"]) for k in [*BONES, *NAMES]}
    atlas = shares(load(zip_, [*BONES, *NAMES]), 3.0)
    new = shares(fit, 3.0 * 0.9)
    for k in NAMES:
        print(f"{k}: in a muscle {100 * atlas[k][0]:.0f} -> {100 * new[k][0]:.0f} %, in bone {100 * atlas[k][1]:.0f} -> {100 * new[k][1]:.0f} %")


if __name__ == "__main__":
    main(*sys.argv[1:3])
