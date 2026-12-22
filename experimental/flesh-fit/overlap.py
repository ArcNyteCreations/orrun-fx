# SPDX-License-Identifier: GPL-3.0-or-later
"""How much fitted shapes overlap, against the atlas itself: python overlap.py isa.zip extra.npz fit.npz

The share of each shape's volume that is inside another one, on a 4 mm grid scaled with the body."""
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / k) for k in ("flesh-arm",)]
from build_arm import inside  # noqa: E402
from shapes import BONES, MUSCLES, atlas  # noqa: E402


def shares(parts, step):
    """name -> (share inside another muscle, share inside a bone)"""
    box = {k: (v.min(0), v.max(0)) for k, (v, _) in parts.items()}
    out = {}
    for k in MUSCLES:
        lo, hi = box[k]
        p = np.stack(np.meshgrid(*(np.arange(a, b + step, step) for a, b in zip(lo, hi)), indexing="ij"), -1).reshape(-1, 3)
        p = p[inside(parts[k], p)]
        hit = {True: np.zeros(len(p), bool), False: np.zeros(len(p), bool)}
        for n in [*BONES, *MUSCLES]:
            if n != k and (box[n][0] < hi).all() and (box[n][1] > lo).all():
                hit[n in BONES] |= inside(parts[n], p)
        out[k] = hit[False].mean(), hit[True].mean()
    return out


def main(zip_, extra, fitted):
    d = np.load(fitted)
    fit = {k: (d[k + "|v"].astype(float) * 1e3, d[k + "|f"]) for k in [*BONES, *MUSCLES]}
    old = shares(atlas(zip_, extra), 4.0)
    new = shares(fit, 3.6)
    for k in MUSCLES:
        print(f"{k}: in a muscle {100 * old[k][0]:.0f} -> {100 * new[k][0]:.0f} %, in bone {100 * old[k][1]:.0f} -> {100 * new[k][1]:.0f} %")


if __name__ == "__main__":
    main(*sys.argv[1:4])
