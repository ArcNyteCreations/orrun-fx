# SPDX-License-Identifier: GPL-3.0-or-later
"""Rebuild tests/data/hair/groom_small.npz, the small splat-hair groom Orrun Render's tests load.

A sphere head with 400 hairs (melanin 0.6, redness 0.35) and 24 feathers on top, so the file holds hair rows and
flat (NaN) rows. Run ``python -m orrunfx.hair.splats_fixture [path]``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from .splats import HairSplats, fibre_gaussians
from .strands import Strands

DEFAULT = Path(__file__).resolve().parents[3] / "tests" / "data" / "hair" / "groom_small.npz"


def build() -> HairSplats:
    from ..core.commands import Engine

    e = Engine()
    e.create_node("sphere_mesh", "head", {"radius": 0.1, "rows": 24, "columns": 48, "center": [0, 0, 1.0]})
    groups = []
    for name, kind, count, seed in (("hair", "hair", 400, 1), ("feathers", "feather", 24, 2)):
        e.create_node("hair_roots", f"{name}_roots", {"count": count, "seed": seed})
        e.create_node("groom_fibres", name, {"kind": kind, "length": 0.12, "segments": 12, "melanin": 0.6,
                                             "redness": 0.35})
        for a in [("head", "geometry", f"{name}_roots", "skin"), (f"{name}_roots", "roots", name, "roots"),
                  ("head", "geometry", name, "skin")]:
            e.connect(*a)
        groups.append(fibre_gaussians(Strands.from_geometry(e.geometry(name))))
    a, b = groups
    return HairSplats(
        **{k: np.concatenate([getattr(a, k), getattr(b, k)]) for k in
           ("positions", "rotations", "scales", "opacities", "albedos", "hair", "segment")},
        fibre=np.concatenate([a.fibre, b.fibre + len(a.ids)]).astype(np.int32),
        ids=np.concatenate([a.ids, b.ids + 1_000_000]), kinds=a.kinds + b.kinds)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    path = Path(argv[0]) if argv else DEFAULT
    g = build()
    g.save_npz(path)
    print(f"{path}: {len(g)} Gaussians, {len(g.ids)} fibres, {path.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
