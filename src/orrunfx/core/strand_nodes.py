# SPDX-License-Identifier: GPL-3.0-or-later
"""Nodes that shape many curves at once: hair, fur, grass, vines (docs/PLANTS.md). ``Factor`` takes a value, so a painted map, a
picture or the distance along the curve can say where each one acts."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from . import path_nodes as PN
from . import strand_ops as O
from . import value_nodes as VN
from . import value_use as U
from .geometry import Geometry, GeometryError
from .nodegraph import GraphError, Socket
from .params import ParamSpec
from .value_geo_nodes import GEO, geo_node

SURFACE = Socket("surface", "geometry")
LEADERS = Socket("guides", "geometry")
FACTOR = {"factor": VN.num("Factor", 1.0, -10.0, 10.0, help="How much it acts. Wire a value in to vary it from place to place")}
MAX_POINTS = 50_000_000


def num(label, d, lo, hi, soft, unit="", help="", step=0.01, dec=3):
    return ParamSpec(label, unit, lo, hi, soft[0], soft[1], step, dec, help=help), float(d)


def whole(label, d, lo, hi, soft, help=""):
    return ParamSpec(label, "", lo, hi, soft[0], soft[1], 1, 0, integer=True, help=help), int(d)


def flag(label, d=False, help=""):
    return ParamSpec(label, toggle=True, help=help), d


def pick(label, options, d, help=""):
    return ParamSpec(label, choices=tuple(options), help=help), d


def text(label, d="", help="", most=60):
    return ParamSpec(label, text=True, max_len=most, help=help), d


def vec(label, d, help=""):
    return ParamSpec(label, "", -1e6, 1e6, -1.0, 1.0, 0.01, 3, vector=True, help=help), tuple(map(float, d))


SEED = {"seed": whole("Seed", 0, 0, 2**31 - 1, (0, 100), "Another random set")}
KEEP = {"keep_length": flag("Preserve Length", True, "Curves stay as long as they were")}
SHAPE = {"shape": num("Shape", 0.0, -1.0, 1.0, (-1.0, 1.0), help="Where along a curve it acts: 0 grows evenly to the tip, towards -1 only near the tip, 1 all along")}
TUFTS = {"guide_distance": num("Guide Distance", 0.02, 0.0, 1e4, (0.0, 0.2), "m", "Curves that lead a tuft stand at least this far apart", 0.001, 4),
         "guide_mask": text("Guide Mask", "", "A curve attribute or group: only curves where it is above a half may lead. Empty: any"),
         "guide_index": text("Guide Index", "", "A curve attribute that already holds each curve's leader (Create Guide Index Map writes one). Empty: worked out here")}  # fmt: skip


def lines_of(g: Geometry, ctx) -> tuple[Geometry, O.Lines]:
    """The geometry with every curve's points its own and in order, and its curves."""
    if g.count("prim") and g.prim_closed.any():
        raise GraphError(f"node {ctx.node_id!r}: it shapes open curves (hair, grass, lines); this has {int(g.prim_closed.sum())} closed faces")
    size = np.diff(g.prim_start)
    if (size < 2).any():
        raise GraphError(f"node {ctx.node_id!r}: a curve needs at least two points")
    if len(g.vertex_point) != g.count("point") or (g.vertex_point != np.arange(len(g.vertex_point))).any():
        g = _take(g, g.vertex_point, size, np.arange(len(size)))
    return g, O.Lines(np.asarray(g.P), g.prim_start)


def _take(g: Geometry, points: np.ndarray, size: np.ndarray, prims: np.ndarray) -> Geometry:
    """Curves made of rows ``points`` of ``g``, each like curve ``prims`` of it, with their attributes and groups."""
    out = PN._polylines({k: np.asarray(g.read("point", k))[points] for k in g.attribs["point"]}, np.asarray(size))
    PN._copy_prims(g, out, prims)
    for cls, rows in (("point", points), ("prim", prims)):
        for name in g.groups.get(cls, {}):
            out.set_group(cls, name, np.asarray(g._read_group(cls, name))[rows])
    return out


def moved(g: Geometry, L: O.Lines, P: np.ndarray) -> Geometry:
    """``g`` with its points at ``P``; what faces a way (N) turns along."""
    if not np.isfinite(P).all():
        raise GeometryError("a curve went to a place that is not a number (a setting or value is too large?)")
    out = g.copy()
    out.set_attrib("point", "P", P)
    N = g.read("point", "N") if g.has_attrib("point", "N") else None
    if N is not None and np.asarray(N).ndim == 2:
        a, b = L.tangent(), L.tangent(P)
        axis = np.cross(a, b)
        s = np.linalg.norm(axis, axis=1)
        out.set_attrib("point", "N", O.turned(np.asarray(N, float), O.unit(axis, np.array([0.0, 0.0, 1.0])), np.arctan2(s, np.einsum("ij,ij->i", a, b))))
    if g.has_attrib("point", "tangent"):
        out.set_attrib("point", "tangent", L.tangent(P))
    return out


def surface_of(g: Geometry | None, ctx, need=False):
    if g is None or not g.count("prim"):
        if need:
            raise GraphError(f"node {ctx.node_id!r}: wire the surface into 'surface'")
        return None
    from ..hair.field import MeshSurface

    return MeshSurface(np.asarray(g.P), g.triangles()[0])


def per_curve(g: Geometry, name: str, ctx, what: str) -> np.ndarray | None:
    """One number a curve from an attribute or group by name."""
    name = name.strip().removeprefix("@")
    if not name:
        return None
    a = U.Here(g, "prim", ctx).find(name)
    if a is None:
        raise GraphError(f"node {ctx.node_id!r}: the curves have no attribute or group {name!r} ({what})")
    return np.asarray(a, float).reshape(g.count("prim"), -1)[:, 0]


def tufts(g, L, p, ctx, leaders: Geometry | None = None) -> np.ndarray:
    """Each curve's leader."""
    had = per_curve(g, p["guide_index"], ctx, "Tuft attribute")
    if had is not None:
        i = np.round(had).astype(np.int64)
        if ((i < 0) | (i >= L.count)).any():
            raise GraphError(f"node {ctx.node_id!r}: {p['guide_index']!r} names curves that are not here")
        return i
    may = per_curve(g, p["guide_mask"], ctx, "Leaders")
    return O.guides(L, p["guide_distance"], p["seed"], None if may is None else may > 0.5)


def up_of(g: Geometry, L: O.Lines, surface) -> np.ndarray | None:
    """Which way is off the surface at each root."""
    if surface is not None:
        return surface.query(L.root)[1]
    if g.has_attrib("prim", "surface_normal"):
        return np.asarray(g.read("prim", "surface_normal"), float)
    if g.has_attrib("point", "N"):
        return O.unit(np.asarray(g.read("point", "N"), float)[L.first], np.array([0.0, 0.0, 1.0]))
    return None


NAMES: list[str] = []


def strand_node(name: str, label: str, options: dict | None = None, geos=(), sockets: dict | None = None, factor=True, **kw):
    """Register ``fn(L, f, p, ctx, G, g, S)`` that gives new positions (or a whole geometry)."""
    values = {**(FACTOR if factor else {}), **(sockets or {})}

    def register(fn):
        def run(G, S, p, ctx):
            g = G["geometry"]
            if not g.count("prim"):  # nothing has grown yet
                return (g, *(Geometry() for _ in kw["outs"][1:])) if "outs" in kw else g
            g, L = lines_of(g, ctx)
            f = U.Here(g, "point", ctx).read(S["factor"])[0].astype(float) if factor else 1.0
            got = fn(L, f, p, ctx, G, g, S)
            return moved(g, L, got) if isinstance(got, np.ndarray) else got

        run.__doc__ = fn.__doc__
        geo_node(name, label, values, options or {}, geos=(GEO, *geos), category="hair", cls="attribute", **kw)(run)
        NAMES.append(name)
        return fn

    return register


# -- together -------------------------------------------------------------------------------------------------------
@strand_node("curves_tufts", "Create Guide Index Map", {"name": text("Name", "tuft", "The curve attribute it writes: the number of each curve's leader"), **TUFTS, "group": text("Group ID", "", "A curve attribute: curves only follow a leader with the same number"), **SEED},
             factor=False, summary="Tufts {guide_distance} apart")  # fmt: skip
def _tufts(L, f, p: dict[str, Any], ctx, G, g, S):
    """Says which curve leads each curve and writes it down, so that clumps, braids and curls that come after use the same tufts."""
    p = {**p, "guide_index": ""}
    may, group = per_curve(g, p["guide_mask"], ctx, "Leaders"), per_curve(g, p["group"], ctx, "Keep apart")
    out = g.copy()
    out.set_attrib("prim", p["name"].strip() or "tuft", O.guides(L, p["guide_distance"], p["seed"], None if may is None else may > 0.5, group), type="int")
    return out


@strand_node("curves_blend", "Blend Hair Curves", {"radius": num("Radius", 0.05, 0.0, 1e4, (0.0, 0.5), "m", "How far away the neighbours may stand", 0.005, 4),
             "neighbours": whole("Neighbors", 8, 1, 256, (1, 32), "How many of the nearest curves count"), **KEEP}, summary="Like its {neighbours} neighbours")  # fmt: skip
def _blend(L, f, p, ctx, G, g, S):
    """Each curve takes on the shape of those that grow near it, so a groom loses its stray hairs."""
    return O.blend(L, f, p["radius"], p["neighbours"], p["keep_length"])


@strand_node("curves_clump", "Clump Hair Curves", {**SHAPE, "tip_spread": num("Tip Spread", 0.0, 0.0, 1e4, (0.0, 0.05), "m", "How far the tips stay apart", 0.0005, 4),
             "offset": num("Offset", 0.0, 0.0, 1e4, (0.0, 0.05), "m", "Every curve keeps this much of its own place", 0.0005, 4),
             "falloff": num("Falloff", 0.0, 0.0, 1e4, (0.0, 0.2), "m", "Curves that start further from the leader follow it less. 0: all alike", 0.001, 4),
             "threshold": num("Max Distance", 1e4, 0.0, 1e4, (0.0, 1.0), "m", "Curves further than this from the leader are left alone"), **TUFTS, **SEED, **KEEP}, summary="Tufts {guide_distance} apart")  # fmt: skip
def _clump(L, f, p, ctx, G, g, S):
    """Curves gather to the one that leads their tuft: wet hair, tussocks, fur."""
    return O.clump(L, tufts(g, L, p, ctx), f, p["shape"], p["tip_spread"], p["offset"], p["falloff"], p["threshold"], p["keep_length"], p["seed"])


@strand_node("curves_braid", "Braid Hair Curves", {"start": num("Start", 0.1, 0.0, 1.0, (0.0, 1.0), help="How far up the curve the plait begins"),
             "radius": num("Radius", 0.01, 0.0, 1e4, (0.0, 0.1), "m", "Half the width of the plait", 0.001, 4), "narrow": num("Radius Taper", 0.3, -1.0, 1.0, (-1.0, 1.0), help="Above 0 the plait narrows to its end, below 0 to its beginning"),
             "frequency": num("Frequency", 6.0, 0.0, 1000.0, (0.0, 30.0), help="How many times each lock goes across and back", step=0.1), "low": num("Factor Min", 1.0, 0.0, 10.0, (0.0, 2.0)), "high": num("Factor Max", 1.0, 0.0, 10.0, (0.0, 2.0)),
             "thickness": num("Thickness", 0.5, 0.0, 10.0, (0.0, 1.5), help="Of each of the three locks, as a share of the radius"), "thickness_shape": num("Thickness Shape", 0.0, -1.0, 1.0, (-1.0, 1.0)),
             "asymmetry": num("Shape Asymmetry", 0.0, -1.0, 1.0, (-1.0, 1.0)), "flare": num("Flare Length", 0.1, 0.0, 0.9, (0.0, 0.5), help="How much of the end stays loose past the tie"), "opening": num("Flare Opening", 0.5, 0.0, 10.0, (0.0, 2.0)),
             "tie": pick("Hair Tie", ("none", "ring", "shape"), "none", "What holds the end: a ring of curves, or the shape wired into 'tie'"), "tie_scale": num("Hair Tie Scale", 1.0, 0.0, 100.0, (0.0, 3.0)), **TUFTS, **SEED},
             geos=(Socket("tie", "geometry"),), outs=(GEO, Socket("tie", "geometry")), summary="{frequency} crossings")  # fmt: skip
def _braid(L, f, p, ctx, G, g, S):
    """Plaits each tuft: three locks over and under each other, a tie and a loose end."""
    lead = tufts(g, L, p, ctx)
    P = O.braid(L, lead, f, p["start"], p["radius"], p["narrow"], p["frequency"], p["low"], p["high"], p["thickness"], p["thickness_shape"], p["asymmetry"],
                p["flare"], p["opening"], p["seed"])  # fmt: skip
    return moved(g, L, P), _ties(L, lead, p, G.get("tie"), ctx)


def _ties(L, lead, p, shape, ctx) -> Geometry:
    size = np.bincount(lead, minlength=L.count)
    c = np.flatnonzero(size >= 3)
    if p["tie"] == "none" or not len(c):
        return Geometry()
    A, B, T = L.frames()
    d = (1.0 - p["flare"]) * L.length[c]
    at, a, b, t = L.sample(L.P, c, d), O.unit(L.sample(A, c, d)), O.unit(L.sample(B, c, d)), O.unit(L.sample(T, c, d))
    r = p["radius"] * p["thickness"] * p["tie_scale"] * 1.2
    if p["tie"] == "ring":
        w = np.linspace(0, 2 * np.pi, 25)
        ring = at[:, None] + r * (np.cos(w)[None, :, None] * a[:, None] + np.sin(w)[None, :, None] * b[:, None])
        out = PN._polylines({"P": ring.reshape(-1, 3)}, np.full(len(c), 25))
        out.set_attrib("point", "width", np.full(25 * len(c), r * 0.25))
        return out
    if shape is None or not shape.count("point"):
        raise GraphError(f"node {ctx.node_id!r}: wire the tie's shape into 'tie', or set Tie to ring")
    from .instances import real

    shape = real(shape) if shape.refs else shape
    n, S = shape.count("point"), np.asarray(shape.P) * p["tie_scale"]
    out = Geometry.from_points((at[:, None] + S[None, :, :1] * a[:, None] + S[None, :, 1:2] * b[:, None] + S[None, :, 2:] * t[:, None]).reshape(-1, 3))
    m, v = len(c), len(shape.vertex_point)
    out.vertex_point = (np.tile(shape.vertex_point, m) + np.repeat(np.arange(m) * n, v)).astype(np.int64)
    out.prim_start = np.concatenate([[0], (shape.prim_start[1:][None] + (np.arange(m) * v)[:, None]).ravel()]).astype(np.int64)
    out.prim_closed = np.tile(shape.prim_closed, m)
    return out


@strand_node("curves_curl", "Curl Hair Curves", {"start": num("Start", 0.0, 0.0, 1.0, (0.0, 1.0)), "radius": num("Radius", 0.01, 0.0, 1e4, (0.0, 0.05), "m", step=0.001, dec=4),
             "first": num("Factor Start", 1.0, 0.0, 10.0, (0.0, 2.0)), "last": num("Factor End", 1.0, 0.0, 10.0, (0.0, 2.0)), "frequency": num("Frequency", 5.0, -1000.0, 1000.0, (0.0, 30.0), step=0.1),
             "random": num("Random Offset", 0.0, 0.0, 1.0, (0.0, 1.0), help="Tufts begin their turns at different places"), **TUFTS, **SEED}, summary="{frequency} turns")  # fmt: skip
def _curl(L, f, p, ctx, G, g, S):
    """Tufts wind into ringlets. A tuft size of 0 curls every curve by itself: tendrils, wool."""
    lead = np.arange(L.count) if p["guide_distance"] <= 0 and not p["guide_index"] and not p["guide_mask"] else tufts(g, L, p, ctx)
    return O.curl(L, lead, f, p["start"], p["radius"], p["first"], p["last"], p["frequency"], p["random"], p["seed"])


@strand_node("curves_twist", "Twist Hair Curves", {"angle": num("Twist", 360.0, -1e6, 1e6, (-1080.0, 1080.0), "°", "How far a tuft is wrung from root to tip", 5.0, 1), **SHAPE, **TUFTS, **SEED}, summary="{angle}")  # fmt: skip
def _twist(L, f, p, ctx, G, g, S):
    """Wrings each tuft like a rope round the curve that leads it."""
    return O.twist(L, tufts(g, L, p, ctx), np.radians(p["angle"]), p["shape"], f)


# -- one by one -----------------------------------------------------------------------------------------------------
@strand_node("curves_noise", "Hair Curves Noise", {"distance": num("Distance", 0.01, 0.0, 1e4, (0.0, 0.2), "m", step=0.001, dec=4), **SHAPE, "scale": num("Scale", 10.0, 0.0, 1e6, (0.0, 100.0), "1/m", "Bends a meter", 0.5, 2),
             "along": num("Scale Along Curve", 1.0, 0.0, 1000.0, (0.0, 5.0)), "each": num("Offset per Curve", 0.0, 0.0, 1.0, (0.0, 1.0), help="0: neighbours sway alike. 1: every curve its own way"),
             "cumulative": flag("Cumulative Offset", False, "Every step adds to the one before, so curves wander off"), **SEED, **KEEP}, summary="By {distance}")  # fmt: skip
def _noise(L, f, p, ctx, G, g, S):
    """A smooth random sway, shared by neighbours or each its own."""
    return O.noise(L, f, p["distance"], p["shape"], p["scale"], p["along"], p["each"], p["cumulative"], p["keep_length"], p["seed"])


@strand_node("curves_frizz", "Frizz Hair Curves", {"distance": num("Distance", 0.002, 0.0, 1e4, (0.0, 0.05), "m", step=0.0005, dec=4), **SHAPE, "cumulative": flag("Cumulative Offset"), **SEED, **KEEP}, summary="By {distance}")  # fmt: skip
def _frizz(L, f, p, ctx, G, g, S):
    """Nudges every point by itself: frizz, dry grass, rough twine."""
    return O.frizz(L, f, p["distance"], p["shape"], p["cumulative"], p["keep_length"], p["seed"])


@strand_node("curves_kink", "Kink Hair Curves", {"kind": pick("Type", O.KINKS, "wave", "wave, curl, zigzag, braid (three phases that cross), spiral (the tip winds in, like a fern) or bend"),
             "amplitude": num("Amplitude", 0.01, -1e4, 1e4, (0.0, 0.1), "m", step=0.001, dec=4), "frequency": num("Frequency", 5.0, 0.0, 1000.0, (0.0, 30.0), step=0.1), **SHAPE,
             "flat": num("Flat", 0.0, 0.0, 1.0, (0.0, 1.0), help="1: only to one side"), "random": num("Random Amplitude", 0.0, 0.0, 1.0, (0.0, 1.0)), "axis": num("Direction", 0.0, -360.0, 360.0, (-180.0, 180.0), "°", step=1.0, dec=1),
             "axis_random": num("Random Orientation", 0.0, 0.0, 1.0, (0.0, 1.0)), "extra": whole("Subdivision", 0, 0, 200, (0, 32), "More points on every curve first, so that small kinks are round"), **SEED}, summary="{kind}")  # fmt: skip
def _kink(L, f, p, ctx, G, g, S):
    """Gives every curve a regular shape: waves, curls, zigzags, a plait, a fern's winding tip."""
    if p["extra"]:
        g, L, f = _denser(g, L, f, p["extra"])
    return moved(g, L, O.kink(L, p["kind"], p["amplitude"], p["frequency"], p["shape"], p["flat"], p["random"], p["axis"], p["axis_random"], p["seed"], f))


def _denser(g, L, f, extra: int):
    n = L.n + int(extra)
    if n.sum() > MAX_POINTS:
        raise GeometryError(f"{int(n.sum()):,} points are too many")
    curve = np.repeat(np.arange(L.count), n)
    at = np.concatenate([[0], np.cumsum(n)])
    u = (np.arange(at[-1]) - at[:-1][curve]) / (n[curve] - 1)
    f = L.sample(np.broadcast_to(f, len(L.P)), curve, u * L.length[curve])
    pts = PN._sample(g, np.arange(len(L.P)), L.at, curve, u * L.length[curve])
    for k in ("tangent", "u"):
        if not g.has_attrib("point", k):
            pts.pop(k, None)
    out = PN._copy_prims(g, PN._polylines(pts, n))
    return out, O.Lines(np.asarray(out.P), at), f


@strand_node("curves_roll", "Roll Hair Curves", {"length": num("Roll Length", 0.05, 0.0, 1e4, (0.0, 0.5), "m", "How much of the end rolls up", 0.005, 4), "radius": num("Roll Radius", 0.01, 1e-5, 1e4, (0.001, 0.1), "m", step=0.001, dec=4),
             "depth": num("Roll Depth", 0.0, -1e4, 1e4, (-0.05, 0.05), "m", "How far each turn moves to the side", 0.001, 4), "taper": num("Roll Taper", 0.3, 0.0, 0.99, (0.0, 0.99)),
             "variation": num("Random Length", 0.0, 0.0, 1.0, (0.0, 1.0)), "retain": flag("Retain Overall Shape", False, "The curve keeps the bends it had while it rolls"), "direction": num("Roll Direction", 0.0, -360.0, 360.0, (-180.0, 180.0), "°", step=1.0, dec=1),
             "random": num("Random Orientation", 0.0, 0.0, 1.0, (0.0, 1.0)), "extra": whole("Subdivision", 0, 0, 200, (0, 32), "More points on every curve first, so that the roll is round"), **SEED}, geos=(SURFACE,), summary="The last {length}")  # fmt: skip
def _roll(L, f, p, ctx, G, g, S):
    """Rolls the ends of curves up: curled tips, dry leaves of grass, fern crooks."""
    if p["extra"]:
        g, L, f = _denser(g, L, f, p["extra"])
    up = up_of(g, L, surface_of(G.get("surface"), ctx))
    return moved(g, L, O.roll(L, p["length"], p["radius"], p["depth"], p["taper"], p["variation"], p["retain"], p["direction"], p["random"], p["seed"], up, f))


@strand_node("curves_rotate", "Rotate Hair Curves", {"about": pick("Rotation Mode", ("surface", "curve", "axis"), "surface", "The way off the surface, the direction the curve starts in, or the axis below"), "axis": vec("Axis", (0.0, 0.0, 1.0)),
             "angle": num("Angle", 0.0, -1e6, 1e6, (-180.0, 180.0), "°", step=1.0, dec=1), "random": num("Random", 0.0, 0.0, 360.0, (0.0, 180.0), "°", "Up to this much more either way", 1.0, 1),
             "lock_ends": flag("Lock Ends", False, "Turns about the line from root to tip"), **SEED}, geos=(SURFACE,), summary="{angle} about the {about}")  # fmt: skip
def _rotate(L, f, p, ctx, G, g, S):
    """Turns every curve about its root."""
    if p["about"] == "axis":
        axis = np.tile(p["axis"], (L.count, 1)).astype(float)
    elif p["about"] == "curve":
        axis = L.tangent()[L.first]
    else:
        up = up_of(g, L, surface_of(G.get("surface"), ctx))
        axis = np.tile([0.0, 0.0, 1.0], (L.count, 1)) if up is None else up
    return O.rotate(L, axis, np.radians(p["angle"]), np.radians(p["random"]), p["lock_ends"], p["seed"], f)


@strand_node("curves_displace", "Displace Hair Curves", {**SHAPE, "along": pick("Axis", ("vector", "surface"), "vector", "The vector, or the way off the surface"), "distance": num("Distance", 0.0, -1e4, 1e4, (-0.2, 0.2), "m", "Off the surface", 0.001, 4)},
             geos=(SURFACE,), sockets={"vector": VN.vec3("Vector", (0.0, 0.0, 0.0), unit="m")}, summary="Along the {along}")  # fmt: skip
def _displace(L, f, p, ctx, G, g, S):
    """Moves curves, more towards their tips: wind-blown, combed over, lifted."""
    by = U.Here(g, "point", ctx).read(S["vector"])[0].astype(float)
    if p["along"] == "surface":
        up = up_of(g, L, surface_of(G.get("surface"), ctx))
        up = np.tile([0.0, 0.0, 1.0], (L.count, 1)) if up is None else up
        by = by + up[L.curve] * p["distance"]
    return O.displace(L, by, f, p["shape"])


@strand_node("curves_smooth", "Smooth Hair Curves", {"shape": num("Shape", 1.0, -1.0, 1.0, (-1.0, 1.0), help="1 acts all along, 0 more to the tip, -1 only near the tip"), "iterations": whole("Iterations", 5, 0, 500, (0, 50)), "weight": num("Weight", 0.5, 0.0, 1.0, (0.0, 1.0), help="How far a point goes to its neighbours each time"),
             "lock_tips": flag("Lock Tips"), "keep_length": flag("Preserve Length", False)}, summary="{iterations} times")  # fmt: skip
def _smooth(L, f, p, ctx, G, g, S):
    """Evens out the bends along each curve."""
    return O.smooth(L, f, p["shape"], p["iterations"], p["weight"], p["lock_tips"], p["keep_length"])


@strand_node("curves_straighten", "Straighten Hair Curves", {"shape": num("Shape", 1.0, -1.0, 1.0, (-1.0, 1.0), help="1 acts all along, 0 more to the tip, -1 only near the tip"), **KEEP}, summary="Straighter")  # fmt: skip
def _straighten(L, f, p, ctx, G, g, S):
    """Pulls curves towards the straight line from root to tip."""
    return O.straighten(L, f, p["shape"], p["keep_length"])


@strand_node("curves_shrinkwrap", "Shrinkwrap Hair Curves", {"offset": num("Offset Distance", 0.0, -1e4, 1e4, (0.0, 0.05), "m", step=0.001, dec=4), "above": flag("Above Surface", False, "Only what is inside or too close moves; the rest stays"),
             "smoothing": whole("Smoothing", 0, 0, 200, (0, 20)), "lock_roots": flag("Lock Roots", True)}, geos=(SURFACE,), summary="{offset} off it")  # fmt: skip
def _shrinkwrap(L, f, p, ctx, G, g, S):
    """Lays curves onto a surface, or pushes them out of it."""
    return O.shrinkwrap(L, surface_of(G.get("surface"), ctx, need=True), f, p["offset"], p["above"], p["smoothing"], p["lock_roots"])


# -- length, thickness, number --------------------------------------------------------------------------------------
@strand_node("curves_length", "Trim Hair Curves", {"scale": flag("Scale Uniform", True, "On: it keeps its shape. Off: its end is cut, or goes on straight"), "times": num("Length Factor", 1.0, 0.0, 1000.0, (0.0, 2.0), help="1 as long as it is"),
             "replace": flag("Replace Length", False), "length": num("Length", 0.1, 0.0, 1e4, (0.0, 2.0), "m", "Used with Set the length", 0.005, 4), "random": num("Random", 0.0, 0.0, 1.0, (0.0, 1.0), help="Up to this share shorter"),
             "pin": num("Pin at Parameter", 0.0, 0.0, 1.0, (0.0, 1.0), help="Where on the curve nothing moves: 0 the root, 1 the tip"), "drop": flag("Delete Empty", True, "Curves with no length left are taken away"), **SEED}, summary="Times {times}")  # fmt: skip
def _length(L, f, p, ctx, G, g, S):
    """Trims curves or makes them longer, by a share or to a length. Factor blends from the length they had."""
    want = np.full(L.count, p["length"]) if p["replace"] else L.length * p["times"]
    want = want * (1.0 - p["random"] * np.random.default_rng(p["seed"]).random(L.count))
    want = L.length + (want - L.length) * np.broadcast_to(f, len(L.P))[L.first]
    out = moved(g, L, O.cut(L, want, p["scale"], p["pin"]))
    gone = want <= 1e-7
    if p["drop"] and gone.any():
        out = _take(out, np.flatnonzero(~gone[L.curve]), L.n[~gone], np.flatnonzero(~gone))
    return out


@strand_node("curves_profile", "Set Hair Curve Profile", {"replace": flag("Replace Radius", True, "Off: multiplies the thickness they have"), "radius": num("Radius", 0.0005, 0.0, 1e4, (0.0, 0.01), "m", step=0.0001, dec=5),
             "shape": num("Shape", 0.0, -1.0, 1.0, (-1.0, 1.0), help="0 changes evenly from root to tip, below 0 only near the tip, above 0 from the root on"), "root": num("Factor Min", 1.0, 0.0, 100.0, (0.0, 2.0)), "tip": num("Factor Max", 0.1, 0.0, 100.0, (0.0, 2.0))}, summary="{root} to {tip}")  # fmt: skip
def _profile(L, f, p, ctx, G, g, S):
    """How thick curves are from root to tip: hair that narrows, grass, rope."""
    had = np.asarray(g.read("point", "width"), float) if g.has_attrib("point", "width") else np.full(len(L.P), p["radius"])
    along = p["root"] + (p["tip"] - p["root"]) * O.ramp(L.u, p["shape"])
    want = (p["radius"] if p["replace"] else had) * along
    out = g.copy()
    out.set_attrib("point", "width", np.maximum(had + (want - had) * f, 0.0))
    return out


@strand_node("curves_duplicate", "Duplicate Hair Curves", {"amount": whole("Amount", 10, 1, 10_000, (1, 100), "Curves for each one there is"), "shown": num("Viewport Amount", 1.0, 0.0, 1.0, (0.0, 1.0), help="The share shown while you work; final renders make them all"),
             "radius": num("Radius", 0.005, 0.0, 1e4, (0.0, 0.05), "m", "How thick a tuft becomes", 0.0005, 5), "shape": num("Distribution Shape", 0.0, -1.0, 1.0, (-1.0, 1.0), help="0 even, below 0 towards the middle, above 0 towards the rim"),
             "tip_round": num("Tip Roundness", 0.0, 0.0, 1.0, (0.0, 1.0), help="Curves at the rim end sooner"), "even": flag("Even Thickness", True, "Off: the tuft narrows to a point"), **SEED}, factor=False, summary="{amount} for each")  # fmt: skip
def _duplicate(L, f, p, ctx, G, g, S):
    """Grows a tuft round every curve, so that a few guides carry a full coat or a field of grass."""
    amount = p["amount"]
    if not getattr(ctx, "final", False):
        amount = max(1, round(amount * p["shown"]))
    if amount * len(L.P) > MAX_POINTS:
        raise GeometryError(f"{amount * len(L.P):,} points are too many; lower Amount, or Shown while you work")
    P, src = O.copies(L, amount, p["radius"], p["shape"], p["tip_round"], p["even"], p["seed"])
    out = _take(g, np.tile(np.arange(len(L.P)), amount), L.n[src], src)
    big = O.Lines(np.asarray(out.P), out.prim_start)
    out = moved(out, big, P)
    if g.has_attrib("prim", "id"):
        out.set_attrib("prim", "id", np.asarray(g.read("prim", "id"))[src] * amount + np.repeat(np.arange(amount), L.count), type="int")
    out.set_attrib("prim", "source", src, type="int")
    return out


@strand_node("curves_surface", "Curve Surface Info", {"write_colour": flag("Transfer Color", True, "Curves take the surface's color (Cd) at their roots")}, geos=(SURFACE,), factor=False, summary="What each root stands on")  # fmt: skip
def _surface(L, f, p, ctx, G, g, S):
    """Writes what each root stands on: surface_normal, surface_point, surface_distance, surface_face and, where the surface
    has them, surface_uv and its own values. Colours, masks and lengths can then follow the surface."""
    s = G.get("surface")
    skin = surface_of(s, ctx, need=True)
    d, n, at = skin.query(L.root)
    tris, _f = s.triangles()
    face = skin.face_of(L.root)
    T = np.asarray(s.P)[tris[face]]
    e0, e1, v = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0], at - T[:, 0]
    a, b, c = (e0 * e0).sum(1), (e0 * e1).sum(1), (e1 * e1).sum(1)
    x, y = (v * e0).sum(1), (v * e1).sum(1)
    det = np.maximum(a * c - b * b, 1e-30)
    w = np.clip(np.column_stack([np.zeros(len(v)), (c * x - b * y) / det, (a * y - b * x) / det]), 0.0, 1.0)
    w[:, 0] = np.maximum(1.0 - w[:, 1] - w[:, 2], 0.0)
    w /= w.sum(1, keepdims=True)
    out = g.copy()
    for k, a_ in (("surface_normal", n), ("surface_point", at), ("surface_distance", d), ("surface_uvw", w)):
        out.set_attrib("prim", k, a_)
    out.set_attrib("prim", "surface_face", face.astype(np.int64), type="int")
    for name in s.attribs["point"]:
        A = np.asarray(s.read("point", name))
        if name in ("P", "N") or A.dtype.kind not in "fiu":
            continue
        A = A.astype(float)
        A = A[:, None] if A.ndim == 1 else A
        got = (A[tris[face]] * w[:, :, None]).sum(1)
        out.set_attrib("prim", f"surface_{name}", got[:, 0] if got.shape[1] == 1 else got)
        if name == "Cd" and p["write_colour"]:
            out.set_attrib("point", "Cd", got[L.curve])
    return out


# -- by hand --------------------------------------------------------------------------------------------------------
@strand_node("curves_brush", "Groom Curves", {"brush": pick("Brush", O.BRUSHES, "comb", "What the next stroke does. " + "; ".join(f"{k}: {v}" for k, v in O.BRUSH_HELP.items())),
             "radius": num("Radius", 0.05, 0.001, 1000.0, (0.005, 1.0), "m", "How far the next stroke reaches", 0.005, 4), "strength": num("Strength", 1.0, -1.0, 1.0, (-1.0, 1.0)),
             "strokes": text("Strokes", "[]", "The strokes so far (JSON). The Groom tool adds to them while this node is picked", 4_000_000)}, geos=(SURFACE,), factor=False, summary="{brush}")  # fmt: skip
def _brush(L, f, p, ctx, G, g, S):
    """Shapes any curves by hand: comb, pull, cut, add. Every stroke stays in a list, so it can be undone or changed later."""
    surface = surface_of(G.get("surface"), ctx)
    for i, s in enumerate(strokes_of(p["strokes"], ctx)):
        if not L.count:
            break
        P, stay, new = O.brush(L, s["brush"], s["points"], s["radius"], s["strength"], up_of(g, L, surface), seed=i, surface=surface)
        out = moved(g, L, P)
        if new is not None:
            src, at = new
            extra = _take(out, np.concatenate([np.arange(L.first[c], L.last[c] + 1) for c in src]), L.n[src], src)
            E = O.Lines(np.asarray(extra.P), extra.prim_start)
            extra.set_attrib("point", "P", E.P + (at - E.root)[E.curve])
            if g.has_attrib("prim", "id"):
                top = int(np.asarray(g.read("prim", "id")).max()) + 1
                extra.set_attrib("prim", "id", np.arange(top, top + len(src)), type="int")
            out = _join(out, extra)
        elif not stay.all():
            out = _take(out, np.flatnonzero(stay[L.curve]), L.n[stay], np.flatnonzero(stay))
        g, L = out, O.Lines(np.asarray(out.P), out.prim_start)
    return g


def _join(a: Geometry, b: Geometry) -> Geometry:
    out = PN._polylines({k: np.concatenate([a.read("point", k), b.read("point", k)]) for k in a.attribs["point"]}, np.concatenate([np.diff(a.prim_start), np.diff(b.prim_start)]))
    for k in a.attribs["prim"]:
        out.attribs["prim"][k] = np.concatenate([np.asarray(a.read("prim", k)), np.asarray(b.read("prim", k))])
    for cls in ("point", "prim"):
        for name in a.groups.get(cls, {}):
            out.set_group(cls, name, np.concatenate([a._read_group(cls, name), b._read_group(cls, name)]))
    return out


def strokes_of(said: str, ctx) -> list[dict]:
    out: list[dict[str, Any]]
    try:
        data = json.loads(said or "[]")
        out = [{"brush": str(s["brush"]), "radius": float(s["radius"]), "strength": float(s.get("strength", 1.0)), "points": np.asarray(s["points"], float).reshape(-1, 3)} for s in data]
    except (ValueError, TypeError, KeyError) as e:
        raise GraphError(f"node {ctx.node_id!r}: strokes must be a list of {{brush, radius, strength, points}} ({e})") from None
    for i, s in enumerate(out):
        if s["brush"] not in O.BRUSHES:
            raise GraphError(f"node {ctx.node_id!r}: stroke {i} brush {s['brush']!r} is not one of {', '.join(O.BRUSHES)}")
        if not len(s["points"]) or not np.isfinite(s["points"]).all() or not s["radius"] > 0:
            raise GraphError(f"node {ctx.node_id!r}: stroke {i} needs points and a radius")
    return out
