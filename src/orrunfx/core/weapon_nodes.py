# SPDX-License-Identifier: GPL-3.0-or-later
"""Sword and Shield: weapons whose shape, metals and paint are settings (docs/ARMOR.md "Sword and shield")."""

from __future__ import annotations

import dataclasses
from functools import lru_cache

import numpy as np

from ..character import armor as AR
from ..character import armor_look
from ..character import plates as PL
from ..character import weapons as W
from . import geo_nodes as GN
from . import look_nodes as LN
from .geometry import Geometry
from .evaluator import parallel_safe
from .scatter_nodes import num, pick, said, vec, whole
from .value_geo_nodes import geo_node

SHARP = np.cos(np.radians(32.0))  # faces that meet at more than this keep their edge
_ONE = (0.0, 1.0)
_PLACE = {"position": vec("Position", (0.0, 0.0, 0.0), "m", "Where the middle of the grip is"),
          "rotation": vec("Rotation", (0.0, 0.0, 0.0), "°", "Degrees about X, then Y, then Z", (-180.0, 180.0), -36000.0, 36000.0)}  # fmt: skip


def _colour(label: str, d: tuple, help: str = ""):
    return vec(label, d, "", help or "Red, green and blue", _ONE, 0.0, 1.0)


def _linear(rgb) -> tuple:
    c = np.asarray(rgb, float)
    return tuple(np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).round(6).tolist())


def _metal(name: str, finish: str) -> str:
    rgb, rough = AR.metal_of(name)
    return armor_look.coated("metal", finish, _linear(rgb), min(rough + AR.FINISHES[finish][0], 0.8))


def _leather(name: str) -> str:
    return armor_look.coated("leather", "satin", _linear(AR.leather_of(name)), 0.5)


def _corners(p: np.ndarray, t: np.ndarray) -> np.ndarray:
    """A normal at each triangle's corners: smooth over a face, sharp at an edge."""
    fn = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    one = PL.unit(fn)
    at, face = t.ravel(), np.repeat(np.arange(len(t)), 3)
    order = np.argsort(at, kind="stable")
    first = np.searchsorted(at[order], np.arange(len(p) + 1))
    size = np.diff(first)
    out = np.zeros((len(at), 3))
    for k in np.unique(size[size > 0]):  # points with as many corners as each other go together
        of = order[first[:-1][size == k][:, None] + np.arange(k)]
        n, w = one[face[of]], fn[face[of]]
        near = np.einsum("pik,pjk->pij", n, n) > SHARP
        out[of] = np.einsum("pij,pjk->pik", near.astype(float), w)
    return PL.unit(out)


@lru_cache(maxsize=16)
def _made(what) -> tuple[Geometry, np.ndarray]:
    """The mesh of a ``Sword`` or ``Shield`` before it is placed, and what each triangle is made of."""
    s = W.sword(what) if isinstance(what, W.Sword) else W.shield(what)
    g = Geometry.from_polys(s.points, np.asarray(s.tris, np.int64))
    g.set_attrib("point", "rest", np.asarray(s.points, float))
    g.set_attrib("vertex", "N", _corners(s.points, s.tris))
    return g, np.asarray(s.parts)


def _dressed(what, looks: list[tuple[tuple, str]], p) -> Geometry:
    made, parts = _made(what)
    g = made.copy()
    R = GN._rotation(p["rotation"])
    g.attribs["point"]["P"] = made.P @ R.T + np.asarray(p["position"], float)
    g.set_attrib("vertex", "N", np.asarray(made.read("vertex", "N")) @ R.T)
    from .model_nodes import _is

    for kinds, look in looks:
        on = np.isin(parts, kinds)
        if on.any():
            LN.put(g, look, _is(g, on))
    return g


def _settings(cls, p):
    return cls(**{f.name: p[f.name] for f in dataclasses.fields(cls) if f.name in p})


_S, _H = W.Sword(), W.Shield()
_METALS, _LEATHERS, _FINISH = tuple(AR.METALS), tuple(AR.LEATHERS), tuple(AR.FINISHES)


@geo_node("sword", "Sword", options={
          "length": num("Blade length", _S.length, 0.1, 3.0, (0.2, 1.4), "m", "From the guard to the point: 0.75 to 0.85 for one hand, 1 or more for two"),
          "width": num("Blade width", _S.width, 0.01, 0.4, (0.02, 0.12), "m", "At the guard", 0.001, 3),
          "thickness": num("Blade thickness", _S.thickness, 0.001, 0.03, (0.003, 0.01), "m", "At the guard; it thins towards the point", 0.0002, 4),
          "section": pick("Cut", W.SECTIONS, _S.section, "The blade's cut across: a ridge down the middle, flat with bevelled edges, or rounded"),
          "taper": num("Taper", _S.taper, 0.0, 0.95, (0.0, 0.8), help="How much narrower the blade gets before its point"),
          "point": num("Point", _S.point, 0.02, 1.0, (0.05, 0.6), help="How much of the length the point takes"),
          "fuller": num("Groove", _S.fuller, 0.0, 0.95, (0.0, 0.9), help="How far up the blade the groove runs; 0: none"),
          "leaf": num("Leaf", _S.leaf, 0.0, 1.5, _ONE, help="Swells past the middle, as the old leaf-shaped swords do"),
          "curve": num("Curve", _S.curve, 0.0, 120.0, (0.0, 60.0), "°", "How far it bends back, as a sabre does", 1.0, 1),
          "waves": num("Waves", _S.waves, 0.0, 2.0, _ONE, help="A blade that runs in waves"),
          "nicks": num("Nicks", _S.nicks, 0.0, 3.0, _ONE, help="Notches in the edges from blows"),
          "guard": pick("Guard", W.GUARDS, _S.guard), "guard_width": num("Guard width", _S.guard_width, 0.03, 0.8, (0.06, 0.35), "m"),
          "guard_droop": num("Guard bend", _S.guard_droop, -1.5, 1.5, (-1.0, 1.0), help="Its ends towards the point, or under 0 towards the hand"),
          "guard_size": num("Guard thickness", _S.guard_size, 0.3, 4.0, (0.5, 2.0)),
          "grip": num("Grip length", _S.grip, 0.05, 0.6, (0.08, 0.30), "m", "0.1 for one hand, 0.2 or more for two"),
          "grip_width": num("Grip width", _S.grip_width, 0.012, 0.08, (0.022, 0.042), "m", "", 0.001, 3),
          "pommel": pick("Pommel", W.POMMELS, _S.pommel, "The weight at the end"), "pommel_size": num("Pommel size", _S.pommel_size, 0.3, 4.0, (0.6, 1.8)),
          "metal": pick("Blade metal", _METALS, "steel"), "hilt": pick("Hilt metal", _METALS, "dark steel", "Guard and pommel"),
          "finish": pick("Finish", _FINISH, "worn"), "leather": pick("Leather", _LEATHERS, "dark brown"),
          "seed": whole("Seed", _S.seed, 0, 2**31 - 1, (0, 1000), "Where the nicks are"), **_PLACE},
          geos=(), category="geometry", cls="geometry", summary="Sword, blade {length:.2f} m, {guard} guard")  # fmt: skip
def _sword(G, S, p, ctx):
    """A sword at its real size, the middle of its grip at Position and its point up. Hold (Person > Armor, or hold_object) puts it in a hand."""
    leather, hilt = _leather(p["leather"]), _metal(p["hilt"], p["finish"])
    return said(ctx, lambda: _dressed(_settings(W.Sword, p), [((PL.METAL,), _metal(p["metal"], p["finish"])), ((PL.TRIM, PL.RIVET), hilt), ((PL.STRAP,), leather)], p))


@geo_node("shield", "Shield", options={
          "shape": pick("Shape", W.SHAPES, _H.shape), "width": num("Width", _H.width, 0.2, 2.0, (0.3, 1.0), "m"),
          "height": num("Height", _H.height, 0.2, 3.0, (0.3, 1.5), "m", "A round one is as high as it is wide"),
          "curve": num("Curve", _H.curve, 0.0, 1.0, _ONE, help="How far its sides bend back round the arm"),
          "bulge": num("Bulge", _H.bulge, 0.0, 1.0, _ONE, help="How far its middle stands out, as a round shield's does"),
          "thickness": num("Thickness", _H.thickness, 0.002, 0.05, (0.004, 0.02), "m", "", 0.001, 3),
          "rim": num("Rim", _H.rim, 0.0, 0.1, (0.0, 0.05), "m", "How wide the metal edge is; 0: none", 0.001, 3),
          "rivets": num("Rivets", _H.rivets, 0.0, 4.0, (0.0, 2.0), help="How close they stand in the rim; 0: none"),
          "boss": num("Boss", _H.boss, 0.0, 2.0, (0.0, 1.5), help="A metal dome in the middle: its size"),
          "colour": _colour("Color", (0.62, 0.62, 0.58)), "second": _colour("Second color", (0.24, 0.05, 0.05)),
          "pattern": pick("Pattern", W.PATTERNS, "plain", "Where the second color goes"),
          "border": num("Painted border", _H.border, 0.0, 0.5, (0.0, 0.1), "m", "In the second color, inside the rim"),
          "chips": num("Paint worn off", 0.35, 0.0, 1.0, _ONE, help="Flakes and scratches that show the metal"),
          "emblem": pick("Emblem", AR.EMBLEMS, _H.emblem), "emblem_size": num("Emblem size", _H.emblem_size, 0.2, 3.0, (0.4, 2.0)),
          "emblem_up": num("Emblem height", _H.emblem_up, -0.5, 0.5, (-0.4, 0.4), help="How far over the middle"),
          "emblem_metal": pick("Emblem metal", _METALS, "dark steel"), "metal": pick("Rim metal", _METALS, "steel"), "finish": pick("Finish", _FINISH, "worn"),
          "leather": pick("Straps", _LEATHERS, "dark brown"), "arm": pick("Arm", ("left", "right"), _H.arm, "Which arm its straps are for"),
          "room": num("Room for the arm", _H.room, 0.02, 0.4, (0.04, 0.15), "m", "From the hand's strap to the board; Hold sets it to clear the arm and its armor", 0.001, 3),
          **_PLACE},
          geos=(), category="geometry", cls="geometry", summary="{shape} shield, {width:.2f} x {height:.2f} m")  # fmt: skip
def _shield(G, S, p, ctx):
    """A shield at its real size, its face to -Y and the hand's strap at Position. Hold (Person > Armor, or hold_object) puts it on an arm."""
    rim, under = _metal(p["metal"], p["finish"]), _linear(AR.metal_of("iron")[0])
    paint = lambda c: armor_look.coated("paint", p["finish"], _linear(c), 0.52, under, round(p["chips"], 3))  # noqa: E731
    looks = [((PL.METAL, PL.TRIM, PL.RIVET), rim), ((W.FIELD,), paint(p["colour"])), ((W.SECOND,), paint(p["second"])),
             ((W.BACK,), armor_look.coated("wood", "satin", (0.12, 0.066, 0.034), 0.7)), ((PL.STRAP,), _leather(p["leather"])),
             ((W.EMBLEM,), _metal(p["emblem_metal"], p["finish"]))]  # fmt: skip
    return said(ctx, lambda: _dressed(_settings(W.Shield, p), looks, p))


parallel_safe("sword")
parallel_safe("shield")
__all__: list[str] = []
