# SPDX-License-Identifier: GPL-3.0-or-later
"""The measured human the flesh starts from: real bone and muscle surfaces, and the import rig's template laid on its skin.

``data/atlas_bp3d.npz`` (BodyParts3D, CC BY 4.0) and ``data/atlas_z.npz`` (Z-Anatomy, CC BY-SA 4.0) are built by
``scripts/flesh_atlas``; points are stored in 1/65535 of the body's box (0.03 mm)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .shapes import BONES, MUSCLES

DATA = Path(__file__).resolve().parent / "data"


@dataclass
class Atlas:
    shapes: dict  # name -> (vertices [m], faces); feet on the ground, facing -Y, left on +X
    skin: np.ndarray  # the rig template's points laid on the atlas skin
    bind: np.ndarray  # (J, 4, 4) the template's joints there
    sizes: np.ndarray  # (J,) its bone sizes


def pack(shapes: dict, lo, span) -> dict:
    out = {"lo": np.asarray(lo, np.float64), "span": np.float64(span)}
    for n, (v, f) in shapes.items():
        out[n + "|v"] = np.round((v - lo) / span * 65535).astype(np.uint16)
        out[n + "|f"] = np.asarray(f, np.uint16)
    return out


def _unpack(d, names) -> dict:
    return {n: (d[n + "|v"] / 65535.0 * float(d["span"]) + d["lo"], d[n + "|f"].astype(np.int32)) for n in names}


@lru_cache(maxsize=1)
def atlas() -> Atlas:
    with np.load(DATA / "atlas_bp3d.npz") as a, np.load(DATA / "atlas_z.npz") as z:
        extra = [n for n in MUSCLES if n + "|v" in z]
        shapes = _unpack(a, [n for n in [*BONES, *MUSCLES] if n not in extra]) | _unpack(z, extra)
        return Atlas(shapes, a["skin"].astype(np.float64), a["bind"].astype(np.float64), a["sizes"].astype(np.float64))
