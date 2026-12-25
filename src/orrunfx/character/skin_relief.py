# SPDX-License-Identifier: GPL-3.0-or-later
"""Pores, fine wrinkles, skin creases and fingerprints of a creator character (docs/characters/SKIN.md).

They are the detail recipe of ``recipe_maps`` (docs/characters/C2.md), which the renderer turns into relief where a ray meets
the skin. Fingerprints and the direction of the wrinkles belong to the body and are baked with its shape; how deep the pores
and wrinkles are goes with the skin that is worn, so a slider or another age costs no new shape."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from ..unified import bricks as B
from . import recipe_maps as RM

FINEST = 1.5e-3  # m: a coarser skin is for characters seen from afar, and goes without
SLOW_R = 4  # texels across a tile for what changes slowly
# Pores one can see on a cheek: 60-90 a cm2 of 0.16-0.22 mm2 each on most faces (Flament et al. 2015, doi 10.2147/CCID.S74401),
# held at the largest size the recipe takes. Otberg's 200 openings a cm2 of 0.11 mm are too fine to see.
CHEEK = (65.0, 0.22)
# Definition 1 deepens the fine lines: the recipe's 12 um on a face become 19, and its 22 um elsewhere 40, inside the 20-100 um
# that primary skin lines measure (EEMCO's range, quoted in pmc.ncbi.nlm.nih.gov/articles/PMC11202021) or just under it. At 48 um a
# face looked like leather in a close-up (judged). A face's cells also grow by LARGER, to about half a millimetre: finer ones were
# lost in a rendered close-up (judged).
DEEPER = {"face": 0.6, "body": 0.8}
LARGER = 0.5
PORE_MOST = 0.25  # mm: the largest the recipe takes
# Definition 1 gives a face its pores at full width: 0.16-0.22 mm2 is a circle of 0.45-0.53 mm. Their channel then holds up to WIDE mm
# instead. Only the cheeks were measured (90 is the top of that range); the other parts are judged by eye against them. (a cm2, the widest in mm): the renderer
# makes each its own width from 0.25 mm up to it, so about half are wide enough to be counted.
WIDE = 0.6
VISIBLE = {"face": (75.0, 0.52), "cheek": (90.0, 0.57), "tzone": (105.0, 0.52), "nose": (140.0, 0.58)}


def put(st: B.BrickStore, ch: B.TileChannel, brick: np.ndarray, facing: np.ndarray, vals: np.ndarray) -> None:
    """Texels (stored values, r * r a tile) as a channel of a store, at every level."""
    v = np.asarray(vals, np.float32).reshape(len(brick) * ch.r * ch.r, -1)
    img = np.zeros((len(v), 3), np.float32)
    img[:, : v.shape[1]] = v
    st.tile_channels[ch.name] = ch
    st._set_tiles(0, ch, brick, facing, img.reshape(-1, ch.r * ch.r, 3))
    for k in range(1, len(st.levels)):
        st._tiles_from_finer(ch, k)


def coarser(v: np.ndarray, r: int) -> np.ndarray:
    """Values at r x r texels a tile as the means at half as many across."""
    v = np.asarray(v, np.float64)
    out = v.reshape(-1, r // 2, 2, r // 2, 2, *v.shape[1:]).mean((2, 4))
    return out.reshape(-1, *v.shape[1:])


def bake_shape(src, st: B.BrickStore, rs: RM.RecipeSource, xf, box, brick, facing, friction: np.ndarray, flow: np.ndarray, r: int) -> None:
    """Fingerprints, creases and the wrinkles' direction (``flow``, a texel each) into a shape without a skin."""
    n = r * r
    phase, depth = RM.channel("ridge_phase", r), RM.channel("ridge_depth", r)
    got = {ch.name: np.tile(np.asarray(ch.default[:1], np.float32), (len(brick) * n, 1)) for ch in (phase, depth)}
    on = np.nonzero(friction.reshape(-1, n).max(1) > 0.01)[0]
    for a in range(0, len(on), 2000):
        t = on[a : a + 2000]
        p = RM._tile_lines(st, brick[t], facing[t], r).reshape(-1, 3)
        f = np.repeat(facing[t], n)
        v = RM.generate(src, rs, RM._apply_xf(xf, p), st.normal(p), f)
        at = (t[:, None] * n + np.arange(n)).ravel()
        for ch in (phase, depth):
            got[ch.name][at] = ch.stored(v[ch.name])
    for ch in (phase, depth):
        put(st, ch, brick, facing, got[ch.name])
    ch = RM.channel("tension_dir", SLOW_R)
    put(st, ch, brick, facing, ch.stored(coarser(flow, r)))
    st.recipe = RM.store_extras(rs, xf, box)


def pores_of(w: dict[str, np.ndarray], fr: np.ndarray, old: float, pores: float, definition: float) -> tuple[np.ndarray, np.ndarray]:
    """Pores a cm2 and their size in mm, with the Pores and Definition sliders in. Definition widens a face's pores only."""
    dens, size = RM.pore_values(w, fr, old)
    cheek = (w["cheek"] > 0.4) & (w["tzone"] <= 0.4) & (w["nose"] <= 0.4) & (dens > 0)
    dens[cheek], size[cheek] = CHEEK[0], CHEEK[1] * (1 + RM.RELIEF_LOOK["pore_size.old"] * old)
    face, t = w["face"] > 0.4, min(definition, 1.0)
    d1, s1 = dens.copy(), size.copy()  # at Definition 1; a place in several parts takes the last one's
    for part, (d, s) in VISIBLE.items():
        on = (w[part] > 0.4) & (dens > 0) & (fr <= 0.2)
        d1[on], s1[on] = d, s * (1 + RM.RELIEF_LOOK["pore_size.old"] * old)
    dens, size = dens + (d1 - dens) * t, size + (s1 - size) * t
    size = np.where(face, size * (1 + 0.2 * max(definition - 1, 0.0)), size)
    most = np.where(face, PORE_MOST + (WIDE - PORE_MOST) * t, PORE_MOST)
    # a hole is held at its largest; what the slider or age asks for past it goes into more of them, so as much skin is pore
    wide = size * pores
    dens = np.where(wide > most, np.clip(dens * (wide / most) ** 2, 0, np.maximum(dens, 600.0)), dens)
    return (dens if pores > 0 else 0 * dens), np.clip(wide, 0.05, most)


def wear(st: B.BrickStore, brick, facing, p, weights: dict[str, np.ndarray], r: int, age: float, pores: float, wrinkles: float, seed: int, definition: float = 0.0) -> None:
    """The pores and wrinkles of one skin. ``p`` and ``weights`` are at the shape's texels, ``friction`` among them."""
    at, w = coarser(p, r), {k: coarser(v, r) for k, v in weights.items()}
    old = float(np.clip((age - 30.0) / 50.0, 0.0, 1.0))
    fr = w["friction"]
    dens, wide = pores_of(w, fr, old, pores, definition)
    deep, cell = RM.relief_values(at, w, fr, old, seed)
    cell = cell * (1 + LARGER * min(definition, 1.0) * (w["face"] > 0.4))
    deep = deep * (1 + definition * np.where(w["face"] > 0.4, DEEPER["face"], DEEPER["body"]) * (1 - np.clip(fr, 0, 1)))
    vals: dict[str, Any] = {
        "pores": np.stack([dens, wide], 1),
        "relief": np.stack([np.clip(deep * wrinkles, 0.0, 0.1), np.clip(cell, 0.2, 1.0)], 1)}  # fmt: skip
    for name, v in vals.items():
        ch = RM.channel(name, SLOW_R)
        if name == "pores" and definition > 0:
            ch = replace(ch, scale=(RM.RECIPE["pores"][1][0], (WIDE - 0.05) / 255), offset=(0.0, 0.05))
        put(st, ch, brick, facing, ch.stored(v))
    lines = st.recipe.get("creases")
    if lines is not None and wrinkles != 1:
        rest = {k: v for k, v in st.recipe.items() if k != "creases"}
        st.recipe = {**rest, "creases": {**lines, "depth_mm": np.asarray(lines["depth_mm"]) * wrinkles}} if wrinkles > 0 else rest
