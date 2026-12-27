# SPDX-License-Identifier: GPL-3.0-or-later
"""Ground colours of real landscapes: the ``colour`` stage (docs/TERRAIN.md "Colour").

``palettes.json`` holds, for ten places, the colour each of our materials has there, measured from the US Geological Survey's
aerial photos with the sun and the haze taken off (scripts/terrain/palettes.py). The land's own shape says where each material lies, so
colour follows slope, wear, gravel, water and sun. A stage names a palette and may give a colour of your own for any material. The
map preview draws with these colours, and the scanned surfaces are tinted to have them on average, so a texture keeps its own
light and dark.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import cast

import numpy as np

from .shapes import TerrainError

OWN = "as scanned"  # no palette: the scanned surfaces' own colours


@functools.cache
def palettes() -> dict:
    return json.loads((Path(__file__).with_name("palettes.json")).read_text(encoding="utf-8"))


def names() -> tuple[str, ...]:
    return (OWN, *palettes())


def label(name: str) -> str:
    return "As scanned" if name == OWN else palettes()[name]["label"]


def colours(stages, own=None) -> dict[str, np.ndarray]:
    """The colour (linear light) every material gets from a terrain's colour stages. ``own(material)`` is the colour it has without
    one; a material left out of the answer keeps that."""
    out: dict[str, np.ndarray] = {}
    for s in stages:
        if s["kind"] != "colour":
            continue
        name = s.get("palette", OWN)
        if name != OWN:
            if name not in palettes():
                raise TerrainError(f"no colours called {name!r}; there are {', '.join(names())}")
            out.update({k: np.array(v, float) for k, v in palettes()[name]["colours"].items()})
        for k, v in (s.get("times") or {}).items():
            v = np.asarray(v, float)
            if (np.abs(v - 1.0) > 1e-6).any() and (base := out[k] if k in out else np.asarray(own(k), float) if own is not None else None) is not None:
                out[k] = base * v
    return out


def srgb(c) -> np.ndarray:
    c = np.clip(np.asarray(c, float), 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - 0.055)


def tints(stages, materials, surfaces) -> list[tuple[float, float, float]]:
    """What the scanned surface of each material is multiplied by to have the land's colour on average."""
    from ..look.ground import mean_colour

    of = dict(zip(materials, surfaces, strict=True))
    want = colours(stages, lambda m: mean_colour(of[m]))
    return [cast(tuple[float, float, float], tuple(float(v) for v in np.clip(want[m] / np.maximum(mean_colour(s), 1e-3), 0.05, 4.0))) if m in want else (1.0, 1.0, 1.0) for m, s in of.items()]
