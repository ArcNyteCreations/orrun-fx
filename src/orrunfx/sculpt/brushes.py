# SPDX-License-Identifier: GPL-3.0-or-later
"""Brushes: what one dab of a stroke does (M3; on brick generations since the Rust brick core, ``gens.py``).

A stroke is plain data (``Stroke.from_dict``): the brush, radius and strength, the falloff, symmetry, an alpha stamp
and the dabs (world centre and pen pressure, already spaced along the stroke by the view). Replaying a stroke on a
field is deterministic, so a layer keeps only its strokes and re-applies them on whatever field comes in.

Each dab reads a dense box of the field around it (the field under the layer plus the layer so far), changes the
distance inside the brush's reach by the brush's rule and writes it back. Distances are negative inside: building
material up lowers them. A rule moves the surface but leaves the numbers around it stretched, so a stroke with
``remeasure`` ends by measuring the vertices it changed again (``SculptStroke.remeasure``). The rules run in the compiled core (native/orrunfx-core src/sculpt.rs) on the layer's brick
generations; this module holds the stroke data, falloffs and symmetry. The old numpy kernel is the tests' reference
(tests/sculpt/reference_brushes.py).

=================  ===================================================================================================
brush              rule
=================  ===================================================================================================
draw               moves the surface along the dab's mean normal
inflate            moves the surface along its own normals (grows everywhere at once)
clay               builds up towards a plane a little above the surface: hollows fill first
clay_strips        clay with a square footprint
layer              like draw, but one stroke never rises past ``height``
flatten            pulls the surface towards the plane through the dab
smooth             averages the distance with its neighbours
pinch              pulls the surface in the plane towards the dab centre (sharpens ridges)
crease             pinch plus a carve: a sharp groove
grab               moves the patch under the first dab with the cursor (one move per stroke)
elastic_grab       grab with a soft, wide falloff that keeps volume (Kelvinlet profile)
snake_hook         drags the surface along the stroke, dab by dab (horns, tentacles)
cloth              gathers the surface along the stroke into folds
boolean            adds (or with invert, cuts) a sphere or cube with a smooth seam: never fails
thickness          grows thin walls outward until they reach ``height`` thick, leaves thick walls alone
mask               paints the mask (strokes after it skip masked vertices); invert clears it
draw_sharp         draw with a sharp profile and no smoothing of its own: fine cuts and creases
blob               inflates and pushes outward in the plane: round blobs that magnify what is under them
fill               like flatten, but only adds material (fills hollows up to the plane)
scrape             like flatten, but only removes material (cuts peaks down to the plane)
multiplane_scrape  scrapes down to two planes ``angle`` degrees apart along the stroke (a ridge); invert: a V
thumb              pushes the surface along the stroke and flattens under it
clay_thumb         clay against a plane leaning back along the stroke, like a thumb pushing clay forward
nudge              pushes the surface along the stroke (no lift)
rotate             turns the patch under the press about its normal by the drag (one move per stroke)
twist              turns the surface about each dab's normal, most at the centre
pose               bends what is around the press about a pivot half a radius inside it (one move per stroke)
edge               rounds sharp edges and creases only (the field's Boundary brush); invert sharpens them
relax              mean-curvature flow: evens bumps out without moving flat or evenly curved parts
fillet             fills inside corners only (OpenVDB's fillet rule); invert rounds outside edges only
erase              takes the layer's strokes back toward the field under it (displacement eraser)
randomize          moves the surface in and out by a noise fixed in space (stamp scale sets its size)
=================  ===================================================================================================
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

BRUSHES = ("draw", "inflate", "clay", "clay_strips", "layer", "flatten", "smooth", "pinch", "crease", "grab",
           "elastic_grab", "snake_hook", "cloth", "boolean", "thickness", "mask", "draw_sharp", "blob", "fill",
           "scrape", "multiplane_scrape", "thumb", "clay_thumb", "nudge", "rotate", "twist", "pose", "edge", "relax",
           "fillet", "erase", "randomize", "project")  # fmt: skip
BRUSH_WORDS = {"draw": "Draw", "inflate": "Inflate", "clay": "Clay", "clay_strips": "Clay Strips", "layer": "Layer",
               "flatten": "Flatten", "smooth": "Smooth", "pinch": "Pinch", "crease": "Crease", "grab": "Grab",
               "elastic_grab": "Elastic Grab", "snake_hook": "Snake Hook", "cloth": "Cloth", "boolean": "Boolean",
               "thickness": "Thickness", "mask": "Mask", "draw_sharp": "Draw Sharp", "blob": "Blob", "fill": "Fill",
               "scrape": "Scrape", "multiplane_scrape": "Multiplane Scrape", "thumb": "Thumb",
               "clay_thumb": "Clay Thumb", "nudge": "Nudge", "rotate": "Rotate", "twist": "Twist", "pose": "Pose",
               "edge": "Edge", "relax": "Relax", "fillet": "Fillet", "erase": "Erase",
               "randomize": "Randomize", "project": "Project"}  # fmt: skip
GROUPS = (  # the Sculpt box shows brushes in these groups (and the brush pie per group)
    ("Add", ("draw", "draw_sharp", "clay", "clay_strips", "clay_thumb", "layer", "inflate", "blob", "crease")),
    ("Shape", ("smooth", "relax", "flatten", "fill", "scrape", "multiplane_scrape", "pinch", "edge", "fillet", "project")),
    ("Move", ("grab", "elastic_grab", "snake_hook", "thumb", "nudge", "rotate", "twist", "pose", "cloth")),
    ("Other", ("boolean", "thickness", "randomize", "erase", "mask")),
)
FALLOFFS = ("smooth", "sphere", "root", "sharp", "linear", "constant", "curve")
STAMPS = ("none", "noise", "pores", "scales", "ridges")
WHOLE_STROKE = ("grab", "elastic_grab", "rotate", "pose")  # only the stroke's first and last dab matter
HEIGHT = 0.04  # what one dab at full strength and pressure moves the surface, as a fraction of its radius
MAX_DABS = 20_000  # in one stroke


class StrokeError(ValueError):
    """A stroke that cannot be replayed; the message says what is wrong."""


@dataclass
class Stroke:
    brush: str
    radius: float
    strength: float = 0.5
    dabs: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))  # (n, 4): x, y, z, pressure
    invert: bool = False
    falloff: str = "smooth"
    curve: list = field(default_factory=list)  # [[t, w], ...] for falloff "curve", t from 0 (centre) to 1
    symmetry: str = ""  # any of "xyz": mirror planes through ``origin``
    radial: int = 1  # copies around the radial axis
    radial_axis: str = "z"
    origin: tuple = (0.0, 0.0, 0.0)
    stamp: str = "none"
    stamp_scale: float = 1.0
    height: float = 0.0  # layer: most a stroke rises; thickness: the wall it grows to (0: the radius)
    shape: str = "sphere"  # boolean
    cavity: float = 0.0  # auto mask: 0 off .. 1 only in cavities (or with invert_cavity, only on ridges)
    pressure_radius: bool = False
    angle: float = 60.0  # multiplane scrape: degrees between its two planes
    tile_count: int = 1  # tiling symmetry: copies of the stroke, each ``tile_offset`` further on
    tile_offset: tuple = (0.0, 0.0, 0.0)
    face_set: int = 0  # the mask brush paints this face set instead of the mask (invert clears it)
    remeasure: bool = False  # give the field its true distances back after the stroke (every stroke made since
    # 2026-12-22; one saved without it replays as it always did)
    old_pull: bool = False  # a Snake Hook stroke from before then, re-measured later: it pulls as it was made

    @staticmethod
    def from_dict(d: dict) -> Stroke:
        try:
            brush = str(d["brush"])
            r = float(d["radius"])
        except (KeyError, TypeError, ValueError):
            raise StrokeError("a stroke needs a brush and a radius") from None
        if brush not in BRUSHES:
            raise StrokeError(f"unknown brush {brush!r}; one of {', '.join(BRUSHES)}")
        if not (r > 0 and math.isfinite(r)):
            raise StrokeError("a stroke's radius must be a positive number of metres")
        dabs = np.asarray(d.get("dabs") or np.zeros((0, 4)), np.float64)
        if dabs.ndim != 2 or (len(dabs) and dabs.shape[1] not in (3, 4)) or not np.isfinite(dabs).all():
            raise StrokeError("dabs are [x, y, z] or [x, y, z, pressure] rows of numbers")
        if len(dabs) > MAX_DABS:
            raise StrokeError(f"a stroke holds at most {MAX_DABS} dabs")
        if len(dabs) and dabs.shape[1] == 3:
            dabs = np.c_[dabs, np.ones(len(dabs))]
        fo = str(d.get("falloff", "smooth"))
        if fo not in FALLOFFS:
            raise StrokeError(f"unknown falloff {fo!r}; one of {', '.join(FALLOFFS)}")
        sym = str(d.get("symmetry", ""))
        if set(sym) - set("xyz"):
            raise StrokeError("symmetry is any of x, y and z")
        stamp = str(d.get("stamp", "none"))
        if stamp not in STAMPS:
            raise StrokeError(f"unknown stamp {stamp!r}; one of {', '.join(STAMPS)}")
        return Stroke(brush, r, float(np.clip(float(d.get("strength", 0.5)), 0.0, 1.0)),
                      np.c_[dabs[:, :3], np.clip(dabs[:, 3], 0.0, 1.0)] if len(dabs) else np.zeros((0, 4)),
                      bool(d.get("invert", False)), fo, [list(map(float, c)) for c in d.get("curve") or []],
                      sym, max(1, min(int(d.get("radial", 1)), 64)), str(d.get("radial_axis", "z")),
                      tuple(float(v) for v in d.get("origin", (0.0, 0.0, 0.0))), stamp,
                      float(d.get("stamp_scale", 1.0)), float(d.get("height", 0.0)), str(d.get("shape", "sphere")),
                      float(np.clip(float(d.get("cavity", 0.0)), -1.0, 1.0)), bool(d.get("pressure_radius", False)),
                      float(np.clip(float(d.get("angle", 60.0)), 1.0, 179.0)),
                      max(1, min(int(d.get("tile_count", 1)), 64)),
                      _vec3(d.get("tile_offset", (0.0, 0.0, 0.0)), "tile_offset"),
                      max(0, min(int(d.get("face_set", 0)), 255)), bool(d.get("remeasure", False)),
                      bool(d.get("old_pull", False)))

    def to_dict(self) -> dict:
        out = {"brush": self.brush, "radius": round(self.radius, 7), "strength": round(self.strength, 4),
               "dabs": [[round(float(v), 6) for v in row[:3]] + [round(float(row[3]), 3)] for row in self.dabs]}
        defaults = Stroke(self.brush, self.radius)
        for k in ("invert", "falloff", "curve", "symmetry", "radial", "radial_axis", "origin", "stamp", "stamp_scale",
                  "height", "shape", "cavity", "pressure_radius", "angle", "tile_count", "tile_offset", "face_set",
                  "remeasure", "old_pull"):
            v = getattr(self, k)
            if v != getattr(defaults, k):
                out[k] = list(v) if isinstance(v, tuple) else v
        return out


def _vec3(v, name: str) -> tuple:
    try:
        out = tuple(float(x) for x in v)
    except (TypeError, ValueError):
        raise StrokeError(f"{name} is three numbers") from None
    if len(out) != 3 or not all(math.isfinite(x) for x in out):
        raise StrokeError(f"{name} is three finite numbers")
    return out


# -- falloff, stamps, symmetry ---------------------------------------------------------------------------------------
def falloff(t: np.ndarray, kind: str = "smooth", curve=None) -> np.ndarray:
    """Weight 1 at the centre (t = 0) to 0 at the rim (t = 1), 0 outside."""
    t = np.clip(np.asarray(t, np.float64), 0.0, 1.0)
    if kind == "smooth":
        w = 1 - t * t * (3 - 2 * t)
    elif kind == "sphere":
        w = np.sqrt(np.maximum(1 - t * t, 0.0))
    elif kind == "root":
        w = 1 - np.sqrt(t)
    elif kind == "sharp":
        w = (1 - t) ** 2
    elif kind == "linear":
        w = 1 - t
    elif kind == "constant":
        w = np.ones_like(t)
    elif kind == "curve":
        c = np.asarray(curve or [[0, 1], [1, 0]], np.float64)
        c = c[np.argsort(c[:, 0])]
        w = np.interp(t, c[:, 0], np.clip(c[:, 1], 0, 1))
    else:
        raise StrokeError(f"unknown falloff {kind!r}")
    return np.where(t >= 1.0, 0.0, w)


def _axis(name: str) -> int:
    return "xyz".index(name) if name in ("x", "y", "z") else 2


def mirrors(st: Stroke) -> list[np.ndarray]:
    """The 3x3 maps (about ``st.origin``) a stroke repeats through: symmetry planes and radial copies."""
    out = [np.eye(3)]
    for a in st.symmetry:
        m = np.eye(3)
        m[_axis(a), _axis(a)] = -1.0
        out += [product(m, o) for o in out]
    if st.radial > 1:
        ax = _axis(st.radial_axis)
        i, j = [k for k in range(3) if k != ax]
        rots = []
        for n in range(st.radial):
            a = 2 * math.pi * n / st.radial
            R = np.eye(3)
            R[i, i], R[i, j], R[j, i], R[j, j] = math.cos(a), -math.sin(a), math.sin(a), math.cos(a)
            rots.append(R)
        out = [product(R, o) for R in rots for o in out]
    uniq = []
    for m in out:
        if not any(np.allclose(m, u) for u in uniq):
            uniq.append(m)
    return uniq


def product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``a @ b`` (n x 3 by 3 x 3) in plain sums, so every machine rounds it the same. The matrix library picks its
    code by CPU, and an old Snake Hook stroke grows a last-bit difference in its copies into centimetres."""
    return a[:, :1] * b[0] + a[:, 1:2] * b[1] + a[:, 2:3] * b[2]


def copies(st: Stroke) -> list[tuple[np.ndarray, np.ndarray]]:
    """Every copy a stroke repeats as: (3x3 map about ``st.origin``, then a world offset). Mirror and radial
    copies (``mirrors``) times the tiling copies (``tile_count`` steps of ``tile_offset``)."""
    offs = [np.asarray(st.tile_offset, np.float64) * k for k in range(st.tile_count)]
    if st.tile_count > 1 and not np.any(offs[1]):
        offs = offs[:1]
    return [(M, o) for o in offs for M in mirrors(st)]
