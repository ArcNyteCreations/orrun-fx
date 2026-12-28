# SPDX-License-Identifier: GPL-3.0-or-later
"""The eyes of a character made in the creator (docs/characters/SKIN.md): an eyeball with its iris, and a clear cornea over it,
carried by the eye joints. Shapes and sizes are ``stores``' (measured averages)."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from ..unified import bricks as B
from . import skin_recipe as R
from . import stores as S
from .regions import smoothstep
from .skin_maps import value_noise

CELL = 2e-4  # m
TILE = 16
EDGE = 3e-4  # m; the iris fades into the white over twice this, as the clear skin round it does


def _limbus_z(radius: float) -> float:
    return float(np.sqrt(radius**2 - S.LIMBUS**2))


def iris(q: np.ndarray, colour, white, pupil_mm: float, radius: float = S.EYE_R) -> np.ndarray:
    """(m, 3) linear colour of the eyeball's surface (eye frame): fibres in the iris, a darker ring at its edge and at the
    collarette, the pupil, and the white going a little pink toward the back."""
    rad, ang = np.hypot(q[:, 0], q[:, 1]), np.arctan2(q[:, 1], q[:, 0])
    on = q[:, 2] > _limbus_z(radius) - 1e-4
    r = np.minimum(rad / S.LIMBUS, 1.0)
    # how far a point is outside the iris' edge, along the flat iris or round the ball
    out_by = np.where(on, rad - S.LIMBUS, radius * (np.arccos(np.clip(q[:, 2] / radius, -1, 1)) - np.arcsin(S.LIMBUS / radius)))
    is_white = smoothstep(-EDGE, EDGE, out_by)[:, None]
    round_ = np.stack([np.cos(ang) * 0.02, np.sin(ang) * 0.02, 0.25 * rad], 1)
    fibre = value_noise(round_, 0.0005, 5, 7) + 0.6 * value_noise(round_, 0.0011, 5, 8)
    shade = np.exp(0.35 * fibre) * (1 - 0.65 * smoothstep(0.8, 1.0, r)) * (0.8 + 0.2 * smoothstep(0.0, 0.0007, np.abs(rad - 0.0031)))
    out = np.asarray(colour, float)[None] * shade[:, None]
    back = smoothstep(0.35, 0.95, np.arccos(np.clip(q[:, 2] / radius, -1, 1)) / (0.5 * np.pi))[:, None]
    out = out + is_white * (np.asarray(white, float)[None] * (1 - back * np.array([0.05, 0.22, 0.25])) - out)
    hole = 1 - smoothstep(0.5e-3 * pupil_mm - 1e-4, 0.5e-3 * pupil_mm + 1e-4, rad)
    return np.clip(out * np.where(on, 1 - 0.995 * hole, 1.0)[:, None], 0, 1)


@lru_cache(maxsize=8)
def _ball(colour: tuple, white: tuple, pupil_mm: float, radius: float) -> tuple[B.BrickStore, B.BrickStore]:
    from ..unified import views
    from ..unified.colour import Part
    from ..unified.colour_quality import raster
    from .look_read import _to_srgb

    top = _limbus_z(radius)

    def painted(name: str, distance, reach: tuple) -> B.BrickStore:
        st = B.BrickStore.from_distance(distance, reach, CELL, edges=None, name=name)
        m = views.quads(st)
        part = Part(m.V, m.triangles(), np.zeros((len(m.V), 2)), np.zeros((1, 1, 3), np.uint8))
        P, D, _C = raster([part], B.BRICK * st.cell / TILE, st.origin)
        pts = P.astype(np.float64) + st.origin
        st.bake_tiles(B.TileChannel("colour", "bc7", TILE, "srgb"), pts, D % B.DIRS, _to_srgb(iris(pts, colour, white, pupil_mm, radius)) * 255.0)
        return st

    white_ = painted("eye", lambda q: np.maximum(np.linalg.norm(q, axis=1) - radius, q[:, 2] - top), (np.full(3, -radius - 0.0005), np.full(3, radius + 0.0005)))
    wide, front = S.LIMBUS - 5e-5, top + 3e-5
    out = np.array([wide + 0.0005, wide + 0.0005, 0.0])
    disc = painted("iris", lambda q: np.maximum(np.hypot(q[:, 0], q[:, 1]) - wide, np.abs(q[:, 2] - front + 5e-4) - 5e-4),
                   (np.array([0, 0, front - 0.0015]) - out, np.array([0, 0, front + 0.0005]) + out))  # fmt: skip
    return white_, disc


@lru_cache(maxsize=8)
def cornea(radius: float = S.EYE_R) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(points, triangles, normals) of the clear cap over the iris, eye frame."""
    rings, round_ = 24, 64
    if radius == S.EYE_R:
        c = S.EYE_R + S.CORNEA_RISE - S.CORNEA_R
    else:  # on another ball the cap keeps its curve and stands on the iris' edge
        c = _limbus_z(radius) - float(np.sqrt(S.CORNEA_R**2 - S.LIMBUS**2))
    edge = np.arccos(np.clip((_limbus_z(radius) - c) / S.CORNEA_R, -1, 1))
    a = edge * np.arange(1, rings + 1) / rings
    t = 2 * np.pi * np.arange(round_) / round_
    n = np.stack([np.outer(np.sin(a), np.cos(t)), np.outer(np.sin(a), np.sin(t)), np.repeat(np.cos(a)[:, None], round_, 1)], -1).reshape(-1, 3)
    n = np.vstack([[0.0, 0.0, 1.0], n])
    k = np.arange(round_)
    j = (k + 1) % round_
    tris = [np.stack([np.zeros(round_, int), 1 + k, 1 + j], 1)]
    for i in range(rings - 1):
        lo, hi = 1 + i * round_, 1 + (i + 1) * round_
        tris += [np.stack([lo + k, hi + k, hi + j], 1), np.stack([lo + k, hi + j, lo + j], 1)]
    return n * S.CORNEA_R + [0.0, 0.0, c], np.concatenate(tris), n


def ball(eyes: dict, radius: float = S.EYE_R) -> tuple[B.BrickStore, B.BrickStore]:
    """The eyeball, and the disc of its iris just in front of it. They are apart because the white is wet and shines, and the iris
    lies in fluid behind the cornea and doesn't: a glossy flat iris mirrored a lamp as a grey veil over the eye."""
    e = {**R.EYES, **eyes}
    return _ball(tuple(map(float, e["colour"])), tuple(map(float, e["white"])), float(e["pupil_mm"]), float(radius))


def carried(names, bind: np.ndarray, world: np.ndarray, frames: dict[str, np.ndarray]) -> list[np.ndarray]:
    """Each eye's frame (3x4, eye to world) where its joint is now. ``frames``: at rest, by side."""
    out = []
    names = [str(n).rsplit("/", 1)[-1] for n in names]
    for side, xf in frames.items():
        k = names.index(f"{side}_eye")
        out.append((world[k] @ np.linalg.inv(np.asarray(bind[k], float)) @ np.vstack([xf, [0, 0, 0, 1]]))[:3])
    return out
