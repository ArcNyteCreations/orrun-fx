# SPDX-License-Identifier: GPL-3.0-or-later
"""Feather nodes (docs/FEATHERS.md): make a feather, mix several on a body, drive a wing, keep them apart, make their barbs.

A feather on a wire is an open curve with ``N`` (the way its face looks), so Hair Roots, Groom Fibres, the groom brushes, the curve
nodes and the Fibre Solver all work on it. What Feather Types writes on it is plain numbers, which those keep: ``type_<name>`` (its
share of each type), ``cup``, ``flip``, and on its points how far the vane reaches to each side (``vane_left``, ``vane_right``, metres).
"""

from __future__ import annotations

import json
import re

import numpy as np

from ..core import looks
from ..core import value_use as U
from ..core import values as V
from ..core.evaluator import parallel_safe
from ..core.geometry import Geometry, GeometryError
from ..core.nodegraph import GraphError, Socket, node
from ..core.params import ParamSpec
from ..core.values import attr
from . import feather as F
from . import feather_card as FC
from . import feather_layers as FL
from . import feather_wing as W
from .kinds import KINDS

GEO = "geometry"
NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,30}$")
MAX_STRIPS = 60_000_000  # points of barbs made at once
STATIONS = 17  # a feather is looked at in this many places when feathers are kept apart

# length [m], width (share of the length), balance, widest, tip, base, quill, barb angle, barb curve, barbs per cm, down, cup, bow [deg],
# shaft radius [mm]
KIND = {
    "contour": (0.06, 0.42, 0.45, 0.55, 0.6, 0.6, 0.1, 42.0, 0.35, 18.0, 0.3, 0.7, 0.0, 0.35),
    "flight": (0.25, 0.17, 0.75, 0.6, 0.45, 0.5, 0.16, 35.0, 0.35, 14.0, 0.03, 0.5, 10.0, 1.3),
    "covert": (0.09, 0.38, 0.4, 0.6, 0.75, 0.6, 0.12, 42.0, 0.35, 18.0, 0.18, 0.7, 4.0, 0.5),
    "tail": (0.22, 0.2, 0.45, 0.75, 0.7, 0.4, 0.14, 38.0, 0.3, 14.0, 0.05, 0.3, 0.0, 1.1),
    "down": (0.035, 0.7, 0.5, 0.5, 0.6, 0.8, 0.04, 60.0, 0.1, 26.0, 1.0, 0.0, 0.0, 0.12),
}
_KEYS = ("length", "width", "balance", "widest", "tip", "base", "quill", "barb_angle", "barb_curve", "density", "down", "cup", "bow",
         "shaft")


def _share(label: str, help: str, lo: float = -1.0, hi: float = 1.0) -> ParamSpec:
    return ParamSpec(label, "", lo, hi, lo, hi, 0.01, 2, help=help + "; -1 uses the kind's")


def _rgb(label: str, help: str) -> ParamSpec:
    return ParamSpec(label, "", 0.0, 1.0, 0.0, 1.0, 0.01, 3, vector=True, help=help)


def _seed(help: str = "Same seed, same result, on every machine") -> ParamSpec:
    return ParamSpec("Seed", "", 0, 2**31 - 1, 0, 100, 1, 0, integer=True, help=help)


def _fail(ctx, text) -> GraphError:
    return GraphError(f"node {ctx.node_id!r}: {text}")


def _wired(ctx, inputs, name: str, what: str) -> Geometry:
    g = inputs.get(name)
    if g is None:
        raise _fail(ctx, f"wire {what} into {name.replace('_', ' ').capitalize()}")
    return g


def _name(ctx, text: str, fallback: str) -> str:
    name = text.strip() or fallback
    if not NAME.match(name):
        raise _fail(ctx, f"the name {name!r} may only hold letters, digits and _, and starts with a letter (at most 31)")
    return name


# -- one feather ------------------------------------------------------------------------------------------------------------------------
_BARBS = {
    "density": ParamSpec("Barbs per cm", "", 0.0, 60.0, 0.0, 30.0, 0.5, 1, help="Along the shaft, on each side; 0 uses the kind's"),
    "barb_points": ParamSpec("Barb points", "", 3, 32, 3, 16, 1, 0, integer=True, help="How many points bend each barb"),
    "barb_angle": ParamSpec("Barb angle", "deg", 0.0, 90.0, 0.0, 90.0, 1.0, 1,
                            help="Between a barb and the shaft where they part; 0 uses the kind's"),
    "barb_curve": _share("Barb curve", "How far barbs bend towards the tip (0 straight)"),
    "down": _share("Down", "Share of the vane, from its base, that is loose down"),
    "cup": ParamSpec("Cup", "", -1.0, 4.0, -1.0, 2.0, 0.05, 2, help="How far the vane curves down to its edges; -1 uses the kind's"),
    "shaft": ParamSpec("Shaft radius", "mm", 0.0, 20.0, 0.0, 3.0, 0.05, 2, help="At the root; 0 uses the kind's"),
}  # fmt: skip


def _numbers(p: dict) -> dict:
    """The settings with the kind's in place of those left to it."""
    own = dict(zip(_KEYS, KIND[p["kind"]], strict=True))
    out = {}
    for k in _KEYS:
        v = p.get(k)
        left = v is None or v < 0 if k not in ("length", "width", "density", "barb_angle", "shaft", "bow") else v is None or v == 0
        out[k] = own[k] if left else float(v)
    if p.get("bow_set") is False:
        out["bow"] = own["bow"]
    return out


def _spec(n: dict, p: dict) -> F.Barbs:
    return F.Barbs(n["density"], int(p["barb_points"]), n["barb_angle"], n["barb_curve"], min(n["quill"], 0.9), n["down"])


def _drawn(g: Geometry) -> tuple[list, list]:
    lines, closed = [], []
    for k in range(g.count("prim")):
        lines.append(np.asarray(g.P)[g.vertex_point[g.prim_start[k] : g.prim_start[k + 1]]])
        closed.append(bool(g.prim_closed[k]))
    return lines, closed


@node("feather_shape", "Feather Shape", "hair", "hair", inputs=[Socket("curves", GEO)], outputs=[Socket("type", GEO)],
      params={"name": ParamSpec("Name", text=True, max_len=31, help="What Feather Types and Feather Paint call it; empty for the kind's name"),
              "kind": ParamSpec("Kind", choices=tuple(KIND), help="contour: body feathers; flight: the long ones of a wing; covert: the rows "
                                "over their roots; tail; down: soft, with loose barbs. Settings left at their first value are the kind's"),
              "length": ParamSpec("Length", "m", 0.0, 10.0, 0.0, 0.5, 0.005, help="0 uses the kind's (or the size it is drawn at)"),
              "width": ParamSpec("Width", "", 0.0, 4.0, 0.0, 1.0, 0.01, 2, help="Of the whole vane, as a share of the length; 0 uses the kind's"),
              "balance": _share("Balance", "Share of the width on the left of the shaft (0.5: both sides alike)"),
              "widest": _share("Widest at", "Where along the vane it is widest (0 base, 1 tip)"),
              "tip": _share("Tip", "0 pointed, 1 blunt"),
              "base": _share("Base", "0 narrow, 1 full"),
              "quill": _share("Quill", "Share of the shaft that is bare at the root", hi=0.9),
              "bow": ParamSpec("Bow", "deg", -180.0, 180.0, -45.0, 45.0, 1.0, 1, help="How far the shaft bends sideways over its length; "
                               "0 uses the kind's"),
              **_BARBS,
              "colour": _rgb("Colour", "Of the vane"),
              "tip_colour": _rgb("Tip colour", "At the end of the vane"),
              "tip_share": ParamSpec("Tip share", "", 0.0, 1.0, 0.0, 1.0, 0.01, 2, help="How much of the vane has the tip colour"),
              "bar_colour": _rgb("Bar colour", "Of the bands across the vane"),
              "bars": ParamSpec("Bars", "", 0.0, 200.0, 0.0, 20.0, 0.5, 1, help="How many bands cross the vane"),
              "bar_width": ParamSpec("Bar width", "", 0.0, 1.0, 0.0, 1.0, 0.01, 2, help="How much of the vane they cover"),
              "edge_colour": _rgb("Edge colour", "Along the rim"),
              "edge_share": ParamSpec("Edge share", "", 0.0, 1.0, 0.0, 1.0, 0.01, 2, help="How wide the rim's colour is"),
              "shaft_colour": _rgb("Shaft colour", "Of the shaft"),
              "down_colour": _rgb("Down colour", "Of loose barbs")},
      defaults={"name": "", "kind": "contour", "length": 0.0, "width": 0.0, "balance": -1.0, "widest": -1.0, "tip": -1.0, "base": -1.0,
                "quill": -1.0, "bow": 0.0, "density": 0.0, "barb_points": 9, "barb_angle": 0.0, "barb_curve": -1.0, "down": -1.0,
                "cup": -1.0, "shaft": 0.0, "colour": (0.42, 0.32, 0.24), "tip_colour": (0.2, 0.14, 0.1), "tip_share": 0.12,
                "bar_colour": (0.75, 0.66, 0.52), "bars": 0.0, "bar_width": 0.3, "edge_colour": (0.6, 0.5, 0.38), "edge_share": 0.0,
                "shaft_colour": (0.8, 0.72, 0.58), "down_colour": (0.62, 0.58, 0.54)},
      summary="A {kind} feather")  # fmt: skip
def _feather_shape(ctx, inputs, p):
    """One type of feather: its shaft, its outline and its barbs, lying flat at its real size. Set it with the numbers, or wire in
    curves you drew (Curves from Splines turns Curve mode's into these): the shaft with an edge on each side, two edges, or one
    closed outline. Short lines from the shaft outwards show how the barbs run there."""
    from .feather_trace import TraceError, type_from_lines

    n = _numbers(p)
    name = _name(ctx, p["name"], p["kind"])
    paint = F.Paint(*(p[k] for k in ("colour", "tip_colour", "tip_share", "bar_colour", "bars", "bar_width", "edge_colour", "edge_share",
                                     "shaft_colour", "down_colour")))  # fmt: skip
    r = (n["shaft"] * 1e-3, n["shaft"] * 0.12e-3)
    g = inputs.get("curves")
    if g is not None:
        try:
            t = type_from_lines(name, *_drawn(g), _spec(n, p), paint, float(p["length"]), r, n["cup"])
        except TraceError as e:
            raise _fail(ctx, e) from None
        return {"type": F.to_geometry([t])}
    e = F.settings_edges(n["width"], n["balance"], n["widest"], n["tip"], n["base"], min(n["quill"], 0.9))
    a = np.radians(n["bow"]) * np.linspace(0.0, 1.0, 65) ** 1.2
    line = np.concatenate([[[0.0, 0.0, 0.0]], np.cumsum(np.column_stack([-np.sin(a), np.cos(a), 0 * a])[1:], 0)])
    return {"type": F.to_geometry([F.make_type(name, n["length"], e, _spec(n, p), paint, line, r, n["cup"])])}


@node("feather_trace", "Trace Feather", "hair", "hair", outputs=[Socket("type", GEO)],
      params={"image": ParamSpec("Image", text=True, max_len=4096, help="A picture of one feather on a plain backdrop, or cut out (PNG with "
                                 "a see-through background)"),
              "name": ParamSpec("Name", text=True, max_len=31, help="What Feather Types and Feather Paint call it; empty for the file's name"),
              "kind": ParamSpec("Kind", choices=tuple(KIND), help="Settings left at their first value are this kind's; the outline, shaft and "
                                "colours are the picture's"),
              "length": ParamSpec("Length", "m", 0.0, 10.0, 0.0, 0.5, 0.005, help="Of the real feather; 0 uses the kind's"),
              "threshold": ParamSpec("Threshold", "", 0.0, 2.0, 0.0, 1.0, 0.01, 2, help="How far a colour must be from the backdrop's to be "
                                     "the feather; 0 finds it by itself"),
              "shadow": ParamSpec("Leave out shadow", toggle=True, help="A mere darkening of the backdrop is the feather's shadow. Turn it off "
                                  "for a grey feather on white"),
              "turn_round": ParamSpec("Turn round", toggle=True, help="The quill is at the other end"),
              "middle": ParamSpec("Shaft in the middle", toggle=True, help="Don't look for the shaft; run it half-way between the edges"),
              **_BARBS},
      defaults={"image": "", "name": "", "kind": "flight", "length": 0.0, "threshold": 0.0, "shadow": True, "turn_round": False,
                "middle": False, "density": 0.0, "barb_points": 9, "barb_angle": 0.0, "barb_curve": -1.0, "down": -1.0, "cup": -1.0,
                "shaft": 0.0},
      summary="A {kind} feather traced from a picture")  # fmt: skip
def _feather_trace(ctx, inputs, p):
    """One type of feather from a picture of a real one: finds its outline, which end is the quill and where the shaft runs, and gives
    the barbs the picture's colours."""
    from pathlib import Path

    from ..core import pictures
    from .feather_trace import TraceError, type_from_picture

    if not p["image"].strip():
        raise _fail(ctx, "pick a picture of a feather (Image)")
    n = _numbers({**p, "bow": None})
    try:
        px = np.asarray(pictures.texels(pictures.source("image", p["image"], "colour")), np.float64)
        px = np.concatenate([np.clip(pictures.to_screen(px[..., :3]), 0.0, 1.0), px[..., 3:]], -1)
        step = max(1, int(np.ceil(max(px.shape[:2]) / 2400)))
        px = px[::step, ::step]
        name = p["name"].strip() or re.sub(r"\W+", "_", Path(p["image"].strip()).stem)[:31].strip("_") or "traced"
        name = _name(ctx, name if not name[0].isdigit() else "f_" + name[:29], "traced")
        t = type_from_picture(name, px, _spec(n, p), n["length"], float(p["threshold"]), p["turn_round"], p["middle"], p["shadow"],
                              (n["shaft"] * 1e-3, n["shaft"] * 0.12e-3), n["cup"], keep=True)  # fmt: skip
    except (pictures.PictureError, TraceError) as e:
        raise _fail(ctx, e) from None
    return {"type": F.to_geometry([t])}


@node("curves_from_splines", "Curves from Splines", "hair", "hair", inputs=[Socket("splines", "field", multi=True)],
      outputs=[Socket("curves", GEO)], summary="The lines of the splines")
def _curves_from_splines(ctx, inputs, p):
    """The lines of Field Splines (what Curve mode draws) as plain curves, for Feather Shape, Main Feathers and the curve nodes. Each keeps
    its points' radius as ``width``."""
    got = inputs.get("splines") or []
    pts, radius, polys, closed = [], [], [], []
    n = 0
    for c in got if isinstance(got, list) else [got]:
        s = c.nodes[c.root]
        if s.get("kind") != "sweep":
            raise _fail(ctx, "wire Field Splines straight into Splines")
        P = np.asarray(s["points"], float)
        if s.get("cyclic") and len(P) > 2 and np.allclose(P[0], P[-1]):
            P = P[:-1]
        pts.append(P)
        radius.append(np.asarray(s["radii"], float)[: len(P)] * float(s.get("radius", 0.01)))
        polys.append(np.arange(n, n + len(P)))
        closed.append(bool(s.get("cyclic")))
        n += len(P)
    if not pts:
        return {"curves": Geometry()}
    g = Geometry.from_polys(np.concatenate(pts), polys, closed)
    g.set_attrib("point", "width", np.concatenate(radius))
    return {"curves": g}


# -- feathers off a wire and back ------------------------------------------------------------------------------------------------------------
class Coat:
    """The feathers of a wire at even stations. ``put`` writes moved ones back at the points they had."""

    def __init__(self, ctx, g: Geometry, what: str = "feathers"):
        size = np.diff(g.prim_start)
        self.g = g
        self.prim = np.flatnonzero(~np.asarray(g.prim_closed, bool) & (size >= 2))
        self.size = size[self.prim]
        if not len(self.prim) and g.count("prim"):
            raise _fail(ctx, f"the {what} are not curves (Groom Fibres, Feathers Between and Main Feathers make them)")
        self.N = np.asarray(g.read("point", "N"), float) if g.has_attrib("point", "N") else None

    def __len__(self) -> int:
        return len(self.prim)

    def _groups(self):
        for n in np.unique(self.size):
            me = np.flatnonzero(self.size == n)
            yield n, me, self.g.vertex_point[self.g.prim_start[self.prim[me]][:, None] + np.arange(n)]

    def even(self, K: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        P, N, L = np.zeros((len(self), K, 3)), np.zeros((len(self), K, 3)), np.zeros(len(self))
        for _n, me, pts in self._groups():
            up = self.N[pts] if self.N is not None else np.broadcast_to([0.0, 0.0, 1.0], (*pts.shape, 3))
            P[me], N[me], size = F.even_shafts(np.asarray(self.g.P)[pts], up, K)
            L[me] = np.maximum(size, 1e-9)  # (a curve with no length is nothing, not an error)
        return P, N, L

    def number(self, name: str, default: float) -> np.ndarray:
        """A prim attribute, one number for each feather."""
        if not self.g.has_attrib("prim", name) or self.g.read("prim", name).dtype == object:
            return np.full(len(self), float(default))
        return np.asarray(self.g.read("prim", name), float).reshape(self.g.count("prim"), -1)[self.prim, 0]

    def along(self, name: str, K: int) -> np.ndarray | None:
        """A point attribute (one number) at the even stations."""
        if not self.g.has_attrib("point", name):
            return None
        a = np.asarray(self.g.read("point", name), float).reshape(self.g.count("point"), -1)[:, 0]
        out = np.zeros((len(self), K))
        for n, me, pts in self._groups():
            out[me] = _read_even(a[pts][..., None], K)[..., 0]
        return out

    def put(self, P: np.ndarray, N: np.ndarray, moved: np.ndarray, scale: np.ndarray | None = None) -> Geometry:
        g = self.g.copy()
        at, up = np.array(g.P, float), self.N.copy() if self.N is not None else np.tile([0.0, 0.0, 1.0], (g.count("point"), 1))
        for n, me, pts in self._groups():
            m = moved[me]
            if m.any():
                at[pts[m]] = F.even_shafts(P[me[m]], N[me[m]], n)[0] if n < P.shape[1] else _read_even(P[me[m]], n)
                up[pts[m]] = F.unit(_read_even(N[me[m]], n))
        g.set_attrib("point", "P", at)
        g.set_attrib("point", "N", up)
        return g


def _read_even(A: np.ndarray, n: int) -> np.ndarray:
    """(S, K, c) at even places as (S, n, c)."""
    K = A.shape[1]
    x = np.linspace(0.0, K - 1.0, n)
    i = np.minimum(x.astype(int), K - 2)
    w = (x - i)[None, :, None]
    return A[:, i] * (1 - w) + A[:, i + 1] * w


def _types(ctx, got) -> list[F.FeatherType]:
    gs = [g for g in (got if isinstance(got, list) else [got]) if g is not None and g.count("prim")]
    out: list[F.FeatherType] = []
    try:
        for g in gs:
            out += F.from_geometry(g)
    except ValueError as e:
        raise _fail(ctx, e) from None
    names = [t.name for t in out]
    twice = [k for k in dict.fromkeys(names) if names.count(k) > 1]
    if twice:
        raise _fail(ctx, f"two feather types are called {twice[0]!r}; give each its own name")
    return out


def _vane(c: Coat, K: int, L: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """((S, 2, K) reach to the left and right in metres, (S,) cup) as Feather Types wrote them; else a plain feather's (Groom Fibres)."""
    left, right = c.along("vane_left", K), c.along("vane_right", K)
    if left is not None and right is not None:
        return np.stack([left, right], 1), c.number("cup", 0.0)
    k = KINDS["feather"]
    v = np.clip((np.linspace(0.0, 1.0, K) - 0.12) / 0.88, 0.0, 1.0)
    w = 0.5 * k.width * np.sqrt(np.sin(np.pi * v).clip(0.0)) * c.number("width_scale", 1.0)[:, None]
    return np.stack([w, w], 1), np.zeros(len(c))


# -- several types on one body ----------------------------------------------------------------------------------------------------------------
def _amounts(ctx, text: str, names: list[str]) -> np.ndarray:
    """"1, 1, 2" in the order they are wired, or "flight 2, covert 1"."""
    out = np.ones(len(names))
    for k, part in enumerate(x.strip() for x in text.split(",") if x.strip()):
        m = re.match(r"^(?:([A-Za-z_]\w*)\s*[:= ]\s*)?([0-9.]+)$", part)
        if not m or (m[1] and m[1] not in names) or (not m[1] and k >= len(names)):
            raise _fail(ctx, f"Amounts: {part!r} is not a number, or a type and a number; the types are {', '.join(names)}")
        out[names.index(m[1]) if m[1] else k] = float(m[2])
    return out


def _at_roots(skin: Geometry, name: str, c: Coat, root: np.ndarray) -> np.ndarray:
    """A number on the skin's points (0..1) read where each feather grows."""
    a = np.asarray(skin.read("point", name), float).reshape(skin.count("point"), -1)[:, 0]
    g = c.g
    if g.has_attrib("prim", "root_tri") and g.has_attrib("prim", "root_uvw"):
        tri, uvw = np.asarray(g.read("prim", "root_tri"))[c.prim], np.asarray(g.read("prim", "root_uvw"), float)[c.prim]
        if (tri >= 0).all() and tri.max(initial=0) < len(a):
            return np.clip((a[tri] * uvw).sum(1), 0.0, 1.0)
    from ..unified.meshquery import MeshQuery

    tris, _ = skin.triangles()
    _d, face, bary = MeshQuery(np.asarray(skin.P), tris).query(root)
    return np.clip((a[tris[np.maximum(face, 0)]] * bary).sum(1), 0.0, 1.0)


def _stroke_reach(ctx, g: Geometry | None, names: list[str], root: np.ndarray, soft: bool):
    """For each stroke: (type number or -1 for none, its hold on each feather 0..1)."""
    from .field import _closest_on_polylines

    if g is None or not g.count("prim"):
        return
    pr = {k: g.read("prim", k) for k in ("stroke", "radius", "strength") if g.has_attrib("prim", k)}
    for k in range(g.count("prim")):
        pts = np.asarray(g.P)[g.vertex_point[g.prim_start[k] : g.prim_start[k + 1]]]
        what = str(pr["stroke"][k]) if "stroke" in pr else ""
        if what != "none" and what not in names:
            raise _fail(ctx, f"a stroke paints {what!r}, which is not wired in; the types are {', '.join(names)}, or none")
        r = float(pr["radius"][k]) if "radius" in pr else 0.03
        d = _closest_on_polylines(root, pts[:-1], pts[1:])[0]
        hold = F.smooth01((r - d) / (0.35 * r)) if soft else (d <= r).astype(float)
        yield (names.index(what) if what != "none" else -1), hold * float(np.clip(pr["strength"][k] if "strength" in pr else 1.0, 0.0, 1.0))


@node("feather_types", "Feather Types", "hair", "hair",
      inputs=[Socket("feathers", GEO), Socket("types", GEO, multi=True), Socket("skin", GEO), Socket("strokes", GEO)],
      outputs=[Socket("feathers", GEO), Socket("types", GEO)],
      params={"pick": ParamSpec("Pick", choices=("chance", "blend", "layer"), help="chance: each feather is one type; blend: a mix of them by "
                                "their amounts; layer: the first type on layer 0, the second on layer 1 (the rows of Feathers Between)"),
              "amounts": ParamSpec("Amounts", text=True, max_len=1024, help="How much of each: 1, 1, 2 in the order they are wired, or flight 2, "
                                   "covert 1; empty for even shares"),
              "painted": ParamSpec("Only where painted", toggle=True, help="Feathers no stroke has reached are left out"),
              "size": ParamSpec("Size", "", 0.01, 100.0, 0.1, 3.0, 0.05, 2, help="Times the type's own length"),
              "size_variation": ParamSpec("Size variation", "", 0.0, 0.9, 0.0, 0.5, 0.01, 2, help="Each feather's length varies by up to this share"),
              "own_length": ParamSpec("Keep length", toggle=True, help="Feathers stay as long as they come in (a wing's); the type gives the rest"),
              "bend": ParamSpec("Shaft bend", "", 0.0, 2.0, 0.0, 1.0, 0.05, 2, help="How much of the type's own bend they take on"),
              "mirror": ParamSpec("Mirror across X", toggle=True, help="Feathers with their roots on the -X side are turned left for right"),
              "seed": _seed()},
      defaults={"pick": "chance", "amounts": "", "painted": False, "size": 1.0, "size_variation": 0.1, "own_length": False, "bend": 1.0,
                "mirror": False, "seed": 0},
      summary="Feathers of the wired types by {pick}")  # fmt: skip
def _feather_types(ctx, inputs, p):
    """Gives each feather its type and that type's size and bend. A number on the skin's points with a type's name (a map, painted or worked
    out) says where that type may grow; strokes from Feather Paint come on top. Every type has a name; wire any number in."""
    g = _wired(ctx, inputs, "feathers", "feathers (Groom Fibres, Feathers Between)")
    types = _types(ctx, inputs.get("types"))
    if not types:
        raise _fail(ctx, "wire Feather Shape or Trace Feather into Types")
    names = [t.name for t in types]
    c = Coat(ctx, g)
    held = F.to_geometry(types)
    if not len(c):
        return {"feathers": g, "types": held}
    root = np.asarray(g.P)[g.vertex_point[g.prim_start[c.prim]]]
    S, T = len(c), len(types)
    ids = c.number("id", -1.0).astype(np.int64)
    ids = np.arange(S) if (ids < 0).any() else ids
    w = np.tile(_amounts(ctx, p["amounts"], names), (S, 1))
    if p["pick"] == "layer":
        layer = np.clip(c.number("layer", 0.0).astype(int), 0, T - 1)
        w = np.where(np.arange(T)[None] == layer[:, None], 1.0, 0.0)
    skin = inputs.get("skin")
    for k, name in enumerate(names):
        if skin is not None and skin.has_attrib("point", name) and skin.read("point", name).dtype != object:
            w[:, k] *= _at_roots(skin, name, c, root)
    total = w.sum(1)
    keep = np.ones(S) if not p["painted"] else np.zeros(S)
    bare = total <= 0
    w = np.where(bare[:, None], 0.0, w / np.maximum(total, 1e-12)[:, None])
    here = np.where(bare, 0.0, 1.0)  # a skin map that gives nothing here leaves no feather
    for k, hold in _stroke_reach(ctx, inputs.get("strokes"), names, root, p["pick"] == "blend"):
        if k < 0:
            keep *= 1.0 - hold
            continue
        w = w * (1.0 - hold)[:, None]
        w[:, k] += hold
        keep = np.maximum(keep, hold)
        here = np.maximum(here, hold)
    stay = F._hash(int(p["seed"]) + 101, ids) < keep * here
    w /= np.maximum(w.sum(1, keepdims=True), 1e-12)
    if p["pick"] != "blend":
        at = F._hash(int(p["seed"]) + 102, ids)
        one = np.minimum((np.cumsum(w, 1) <= at[:, None]).sum(1), T - 1)
        w = np.where(np.arange(T)[None] == one[:, None], 1.0, 0.0)
    P, N, L = c.even(F.STATIONS)
    want = L if p["own_length"] else w @ np.array([t.length for t in types])
    want = want * float(p["size"]) * (1.0 + float(p["size_variation"]) * (2.0 * F._hash(int(p["seed"]) + 103, ids) - 1.0))
    if not p["own_length"] and g.has_attrib("prim", "length_scale"):
        want = want * c.number("length_scale", 1.0)
    flip = c.number("flip", 0.0) > 0.5  # (a wing for the other side says so)
    if p["mirror"]:
        flip = flip ^ (root[:, 0] < 0)
    P, N = _shaped(P, N, want, types, w, flip, float(p["bend"]))
    out = c.put(P, N, np.ones(S, bool))
    u = np.linspace(0.0, 1.0, STATIONS)
    edge = np.einsum("st,tak->sak", w, np.stack([t.edges(u) for t in types]))
    edge = np.where(flip[:, None, None], edge[:, ::-1], edge) * want[:, None, None]
    radius = np.einsum("st,tk->sk", w, np.stack([t.shaft_radius for t in types])) * (want / np.maximum(w @ [t.length for t in types], 1e-9))[:, None]
    P_ = out.count("point")
    at = {k: np.zeros(P_) for k in ("vane_left", "vane_right")}
    at["width"] = np.array(out.read("point", "width"), float) if out.has_attrib("point", "width") else np.zeros(P_)
    for n, me, pts in c._groups():
        for k, a in (("vane_left", edge[:, 0]), ("vane_right", edge[:, 1]), ("width", radius)):
            at[k][pts] = _read_even(a[me][..., None], n)[..., 0]
    for k, a in at.items():
        out.set_attrib("point", k, a)

    def on_prims(name, a, type="float"):
        full = np.zeros(out.count("prim"))
        full[c.prim] = a
        out.set_attrib("prim", name, full.astype(np.int64) if type == "int" else full, type=type)

    for k, name in enumerate(names):
        on_prims(f"type_{name}", w[:, k])
    on_prims("cup", w @ np.array([t.cup for t in types]))
    on_prims("flip", flip)
    on_prims("width_scale", 2.0 * edge.max((1, 2)) / KINDS["feather"].width)  # what the plain ribbon and the wind go by
    if not out.has_attrib("prim", "kind"):
        out.set_attrib("prim", "kind", "feather", type="string")
    if not stay.all():
        gone = np.zeros(out.count("prim"), bool)
        gone[c.prim[~stay]] = True
        out = _without(out, gone)
    return {"feathers": out, "types": held}


def _without(g: Geometry, gone: np.ndarray) -> Geometry:
    """The geometry without some prims and the points only they used."""
    keep = np.flatnonzero(~gone)
    size = np.diff(g.prim_start)[keep]
    verts = np.repeat(g.prim_start[keep], size) + _count_up(size)
    pts, vp = np.unique(g.vertex_point[verts], return_inverse=True)
    out = Geometry()
    for k, a in g.attribs["point"].items():
        out.attribs["point"][k] = a[pts]
    out.vertex_point = vp.astype(np.int64)
    out.prim_start = np.concatenate([[0], np.cumsum(size)]).astype(np.int64)
    out.prim_closed = np.asarray(g.prim_closed)[keep]
    for cls, i in (("vertex", verts), ("prim", keep)):
        for k, a in g.attribs[cls].items():
            out.attribs[cls][k] = a[i]
    out.attribs["detail"] = dict(g.attribs["detail"])
    return out


def _count_up(size: np.ndarray) -> np.ndarray:
    return np.arange(int(size.sum())) - np.repeat(np.cumsum(size) - size, size)


def _shaped(P, N, want, types, w, flip, bend):
    """Shafts of the wanted lengths, with their types' own bend on top of theirs."""
    S, K = P.shape[:2]
    step = np.diff(P, axis=1)
    T = F.unit(step)
    if bend > 0:
        own = np.stack([F.unit(np.diff(t.shaft, axis=0)) for t in types])  # (T, K - 1, 3) in the type's frame: right, along, up
        d = F.unit(np.einsum("st,tkc->skc", w, own))
        d = np.where(flip[:, None, None], d * [-1.0, 1.0, 1.0], d)
        n = F.squared(0.5 * (N[:, 1:] + N[:, :-1]), T)
        X = np.cross(T, n)
        d = d * [bend, 1.0, bend]
        T = F.unit(d[..., 1:2] * T + d[..., :1] * X + d[..., 2:] * n)
    size = (want / (K - 1))[:, None, None]
    Q = P[:, :1] + np.concatenate([np.zeros((S, 1, 3)), np.cumsum(T * size, 1)], 1)
    return Q, F.squared(N, F.tangents(Q))


@node("feather_paint", "Feather Paint", "hair", "hair", outputs=[Socket("strokes", GEO)],
      params={"brush": ParamSpec("Type", text=True, max_len=31, help="The feather type the next stroke paints, by its name; none clears feathers "
                                 "away"),
              "radius": ParamSpec("Radius", "m", 0.001, 1.0, 0.002, 0.2, 0.001, help="How far the next stroke reaches"),
              "strength": ParamSpec("Strength", "", 0.0, 1.0, 0.0, 1.0, 0.05, help="Share of the feathers it reaches that take the type"),
              "strokes": ParamSpec("Strokes", text=True, max_len=4_000_000, help="The strokes painted so far (JSON; the Groom tool adds to it)")},
      defaults={"brush": "none", "radius": 0.03, "strength": 1.0, "strokes": "[]"},
      summary="Paints {brush}")  # fmt: skip
def _feather_paint(ctx, inputs, p):
    """Where each feather type grows, painted on the body with the Groom tool (or sent with groom_stroke). Wire it into Feather Types'
    Strokes. A later stroke covers an earlier one."""
    try:
        data = json.loads(p["strokes"] or "[]")
        rows = [(np.asarray(s["points"], float).reshape(-1, 3), str(s["brush"]), float(s["radius"]), float(s["strength"])) for s in data]
    except (ValueError, KeyError, TypeError):
        raise _fail(ctx, "strokes must be a list of {points, brush, radius, strength}") from None
    rows = [r for r in rows if len(r[0]) >= 2]
    if not rows:
        return {"strokes": Geometry()}
    if not all(np.isfinite(r[0]).all() for r in rows):
        raise _fail(ctx, "a stroke has a point that is not a number")
    size = np.array([len(r[0]) for r in rows])
    first = np.cumsum(size) - size
    g = Geometry.from_polys(np.concatenate([r[0] for r in rows]), [np.arange(a, a + n) for a, n in zip(first, size, strict=True)], closed=False)
    g.set_attrib("prim", "stroke", [r[1] for r in rows], type="string")
    g.set_attrib("prim", "radius", np.array([r[2] for r in rows]))
    g.set_attrib("prim", "strength", np.array([r[3] for r in rows]))
    return {"strokes": g}


# -- wings --------------------------------------------------------------------------------------------------------------------------------------
def _feathers(P: np.ndarray, N: np.ndarray, **prims) -> Geometry:
    S, K = P.shape[:2]
    g = Geometry.from_points(P.reshape(-1, 3))
    g.vertex_point = np.arange(S * K, dtype=np.int64)
    g.prim_start = np.arange(S + 1, dtype=np.int64) * K
    g.prim_closed = np.zeros(S, bool)
    k = KINDS["feather"]
    g.set_attrib("point", "N", N.reshape(-1, 3))
    g.set_attrib("point", "width", np.tile(k.radius_at(np.linspace(0.0, 1.0, K)), S))
    g.set_attrib("prim", "kind", "feather", type="string")
    g.set_attrib("prim", "id", np.arange(S), type="int")
    for name, a in prims.items():
        g.set_attrib("prim", name, a)
    return g


@node("main_feathers", "Main Feathers", "hair", "hair", inputs=[Socket("arm", GEO)], outputs=[Socket("feathers", GEO), Socket("arm", GEO)],
      params={"count": ParamSpec("Feathers", "", 1, 200, 1, 20, 1, 0, integer=True, help="How many main feathers; the rest are worked out from them"),
              "fold": ParamSpec("Fold", "", 0.0, 1.0, 0.0, 1.0, 0.01, 2, help="0 spread, 1 folded; key it to open and close the wing"),
              "spread": ParamSpec("Spread", "", 0.0, 3.0, 0.0, 1.5, 0.01, 2, help="How far the fan opens"),
              "inner_angle": ParamSpec("Inner angle", "deg", -180.0, 180.0, 0.0, 180.0, 1.0, 1, help="Where the first feather points: 0 outward "
                                       "along the arm, 90 straight back"),
              "outer_angle": ParamSpec("Outer angle", "deg", -180.0, 180.0, 0.0, 180.0, 1.0, 1, help="Where the last feather points"),
              "folded_angle": ParamSpec("Folded angle", "deg", -180.0, 180.0, 0.0, 180.0, 1.0, 1, help="Where they all point when it is folded"),
              "inner_length": ParamSpec("Inner length", "m", 0.001, 100.0, 0.02, 1.0, 0.005, help="Of the first feather"),
              "outer_length": ParamSpec("Outer length", "m", 0.001, 100.0, 0.02, 1.0, 0.005, help="Of the last feather"),
              "first": ParamSpec("First at", "", 0.0, 0.95, 0.0, 0.95, 0.01, 2, help="Share of the arm where the first feather stands"),
              "bend": ParamSpec("Bend", "deg", -180.0, 180.0, -45.0, 45.0, 1.0, 1, help="How far each bows back along its length"),
              "droop": ParamSpec("Droop", "deg", -180.0, 180.0, -45.0, 45.0, 1.0, 1, help="How far each bends down along its length"),
              "up": ParamSpec("Up", "", -1.0, 1.0, -1.0, 1.0, 0.05, vector=True, help="Where the wing's upper side looks"),
              "other_side": ParamSpec("Other side", toggle=True, help="Feathers trail on the other side of the arm (the other wing)"),
              "arm_size": ParamSpec("Arm size", "", 0.001, 1000.0, 0.1, 5.0, 0.05, 2, help="Of the plain arm that is there when none is wired "
                                    "(1: 40 cm from shoulder to tip)")},
      defaults={"count": 7, "fold": 0.0, "spread": 1.0, "inner_angle": 95.0, "outer_angle": 18.0, "folded_angle": 88.0, "inner_length": 0.16,
                "outer_length": 0.3, "first": 0.12, "bend": 12.0, "droop": 10.0, "up": (0.0, 0.0, 1.0), "other_side": False, "arm_size": 1.0},
      summary="{count} main feathers, folded {fold}")  # fmt: skip
def _main_feathers(ctx, inputs, p):
    """The few feathers that shape a wing, a tail or a crest, set along an arm. Wire in a curve for the arm (first point at the shoulder; it
    may move), or use the plain one that folds with Fold. Feathers Between fills in the rest."""
    g = inputs.get("arm")
    side = -1.0 if p["other_side"] else 1.0
    out = None
    if g is None:
        line = W.arm_line(float(p["arm_size"]), float(p["fold"]))
        line = line * [1.0, side, 1.0]
        out = np.array([1.0, 0.0, 0.0])
        up = np.asarray(p["up"], float)
        if np.linalg.norm(up) < 1e-9:
            raise _fail(ctx, "Up cannot be (0, 0, 0)")
        if np.linalg.norm(np.cross(up, [0.0, 0.0, 1.0])) > 1e-9 or up[2] < 0:  # the plain arm lies in the wing's own plane
            u = F.unit(up)
            x = F.squared(np.array([[1.0, 0.0, 0.0]]), u[None])[0]
            line = line[:, :1] * x + line[:, 1:2] * np.cross(u, x)
            out = x
    else:
        lines, _ = _drawn(g)
        lines = [q for q in lines if len(q) >= 2]
        if not lines:
            raise _fail(ctx, "Arm needs one curve, from the shoulder outwards")
        line, up = lines[0], np.asarray(p["up"], float)
        if np.linalg.norm(up) < 1e-9:
            raise _fail(ctx, "Up cannot be (0, 0, 0)")
    keys = ("count", "first", "fold", "spread", "inner_angle", "outer_angle", "folded_angle", "inner_length", "outer_length", "bend", "droop",
            "other_side")
    try:
        P, N, t = W.main_feathers(line, up, W.Wing(**{k: p[k] for k in keys}), out)
    except ValueError as e:
        raise _fail(ctx, e) from None
    arm = Geometry.from_polys(line, [np.arange(len(line))], closed=False)
    arm.set_attrib("point", "width", np.linspace(0.012, 0.004, len(line)) * float(p["arm_size"]))
    return {"feathers": _feathers(P, N, arm_at=t, flip=np.full(len(P), float(p["other_side"]))), "arm": arm}


@node("feathers_between", "Feathers Between", "hair", "hair", inputs=[Socket("main", GEO), Socket("arm", GEO)], outputs=[Socket("feathers", GEO)],
      params={"count": ParamSpec("Feathers", "", 2, 5000, 2, 80, 1, 0, integer=True, help="In the first row, main ones' places included"),
              "rows": ParamSpec("Cover rows", "", 0, 12, 0, 6, 1, 0, integer=True, help="Rows of shorter feathers over the roots of the first"),
              "row_length": ParamSpec("Row length", "", 0.05, 1.0, 0.2, 1.0, 0.01, 2, help="Each row's length as a share of the row under it"),
              "row_count": ParamSpec("Row feathers", "", 0.2, 5.0, 0.5, 2.0, 0.05, 2, help="Each row's number as a share of the row under it"),
              "row_shift": ParamSpec("Row shift", "m", -1.0, 1.0, 0.0, 0.05, 0.001, 4, help="How far each row's roots stand towards the front of the "
                                     "one under it"),
              "row_rise": ParamSpec("Row rise", "m", 0.0, 1.0, 0.0, 0.02, 0.0005, 4, help="And above it; too little, and the rows crowd each other when the wing folds"),
              "variation": ParamSpec("Variation", "", 0.0, 1.0, 0.0, 0.3, 0.01, 2, help="Small random differences in length and direction"),
              "underside": ParamSpec("Outer on top", toggle=True, help="Of two in a row the outer one lies on top, not the inner one"),
              "seed": _seed()},
      defaults={"count": 24, "rows": 2, "row_length": 0.55, "row_count": 1.0, "row_shift": 0.002, "row_rise": 0.005, "variation": 0.05,
                "underside": False, "seed": 0},
      summary="{count} feathers and {rows} rows over them")  # fmt: skip
def _feathers_between(ctx, inputs, p):
    """Fills a wing from its main feathers, taken in order: direction, bend, length and roots run smoothly from each to the next, and are
    exactly the main ones' at their places. Wire the arm in as well so that roots follow it. Rows of shorter feathers cover the roots;
    ``layer`` and ``order`` tell Feather Layering what lies on what, so nothing swaps as the wing folds."""
    g = _wired(ctx, inputs, "main", "Main Feathers (or a few feathers of your own)")
    c = Coat(ctx, g, "main feathers")
    if len(c) < 2:
        raise _fail(ctx, "it takes at least two main feathers")
    P, N, L = c.even(max(13, int(c.size.max())))
    arm = inputs.get("arm")
    line = at = None
    if arm is not None and arm.count("prim"):
        lines, _ = _drawn(arm)
        line = lines[0]
        at = c.number("arm_at", -1.0)
        if (at < 0).any():
            at = _nearest_on(line, P[:, 0])
    M = len(P)
    got: dict = {k: [] for k in ("P", "N", "layer", "order", "id")}
    n = int(p["count"])
    share, rise = 1.0, F.unit(N[:, 0].mean(0))
    for r in range(int(p["rows"]) + 1):
        t = np.linspace(0.0, M - 1.0, n) if r % 2 == 0 or n < 3 else (np.arange(n - 1) + 0.5) * (M - 1.0) / (n - 1)
        ids = r * 100_000 + np.arange(len(t))
        v = float(p["variation"])
        wild = [2.0 * F._hash(int(p["seed"]) + k, ids) - 1.0 for k in range(3)]
        A, B = W.between(P, N, t, share * (1.0 + 0.5 * v * wild[0]), line, at)
        if v > 0:
            A, B = _nudged(A, B, 0.12 * v * wild[1], 0.12 * v * wild[2])
        T = F.tangents(A)[:, :1]
        got["P"].append(A - T * float(p["row_shift"]) * r + rise * float(p["row_rise"]) * r)
        got["N"].append(B)
        got["layer"].append(np.full(len(t), float(r)))
        got["order"].append(t if p["underside"] else -t)
        got["id"].append(ids)
        share *= float(p["row_length"])
        n = max(2, round(n * float(p["row_count"])))
    out = _feathers(np.concatenate(got["P"]), np.concatenate(got["N"]), layer=np.concatenate(got["layer"]), order=np.concatenate(got["order"]))
    out.set_attrib("prim", "id", np.concatenate(got["id"]), type="int")
    out.set_attrib("prim", "flip", np.full(len(out.prim_closed), float(c.number("flip", 0.0).mean() > 0.5)))
    return {"feathers": out}


def _nearest_on(line: np.ndarray, q: np.ndarray) -> np.ndarray:
    from .field import _closest_on_polylines

    _d, i, near = _closest_on_polylines(q, line[:-1], line[1:])
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    return (s[i] + np.linalg.norm(near - line[i], axis=1)) / s[-1]


def _nudged(P, N, side, up):
    """Feathers turned a little about their roots (radians)."""
    T = F.tangents(P)
    X = np.cross(T, F.squared(N, T))
    d = np.diff(P, axis=1)
    size = np.linalg.norm(d, axis=2, keepdims=True)
    turn = side[:, None, None] * X[:, :1] + up[:, None, None] * N[:, :1]
    step = F.unit(F.unit(d) + turn) * size
    Q = P[:, :1] + np.concatenate([np.zeros((len(P), 1, 3)), np.cumsum(step, 1)], 1)
    return Q, F.squared(N, F.tangents(Q))


@node("follow_feathers", "Follow Main Feathers", "hair", "hair", inputs=[Socket("feathers", GEO), Socket("rest", GEO), Socket("main", GEO)],
      outputs=[Socket("feathers", GEO)],
      params={"near": ParamSpec("Main feathers each", "", 1, 32, 1, 12, 1, 0, integer=True, help="How many of the nearest main ones move a feather"),
              "roots": ParamSpec("Move roots", toggle=True, help="Off: roots stay where they come in (feathers that already sit on a moving skin)")},
      defaults={"near": 4, "roots": True},
      summary="Feathers follow the main ones")  # fmt: skip
def _follow_feathers(ctx, inputs, p):
    """Carries any number of feathers along with a few main ones: where those were goes into Rest, where they are now into Main (keyed, posed,
    or out of the Fibre Solver). Each goes by the nearest, turns and bends with them, and keeps its length."""
    c = Coat(ctx, _wired(ctx, inputs, "feathers", "the feathers to carry"))
    a = Coat(ctx, _wired(ctx, inputs, "rest", "the main feathers where they were"), "main feathers")
    b = Coat(ctx, _wired(ctx, inputs, "main", "the main feathers where they are now"), "main feathers")
    if len(a) != len(b):
        raise _fail(ctx, f"Rest has {len(a)} feathers and Main has {len(b)}; they must be the same ones")
    if not len(c) or not len(a):
        return {"feathers": c.g}
    K = max(STATIONS, int(c.size.max()))
    P, N, _ = c.even(K)
    A, B = a.even(K), b.even(K)
    Q, M = W.follow(P, N, A[:2], B[:2], bool(p["roots"]), int(p["near"]))
    return {"feathers": c.put(Q, M, np.abs(Q - P).max((1, 2)) > 1e-12)}


# -- apart ------------------------------------------------------------------------------------------------------------------------------------------
@node("feather_layering", "Feather Layering", "hair", "hair", inputs=[Socket("feathers", GEO), Socket("body", GEO), Socket("rest", GEO)],
      outputs=[Socket("feathers", GEO)],
      params={"gap": ParamSpec("Gap", "mm", 0.0, 100.0, 0.0, 5.0, 0.05, 2, help="Kept between feathers that lie on each other"),
              "side": ParamSpec("Side", choices=("right over left", "left over right"), help="Which lies on top of two that stand side by side "
                                "(seen with their tips down)"),
              "max_lift": ParamSpec("Max lift", "deg", 1.0, 80.0, 5.0, 60.0, 1.0, 1, help="No feather rises further than this from where it was"),
              "passes": ParamSpec("Passes", "", 1, 8, 1, 4, 1, 0, integer=True, help="How often they are laid again; more for very crowded ones"),
              "smooth": ParamSpec("Sharing", "", 0, 10, 0, 6, 1, 0, integer=True, help="How long crowded feathers give way to each other before they are "
                                  "laid; 0 only ever lifts the upper one")},
      defaults={"gap": 0.4, "side": "right over left", "max_lift": 35.0, "passes": 4, "smooth": 6},
      summary="Keeps feathers {gap} apart")  # fmt: skip
def _feather_layering(ctx, inputs, p):
    """Pushes overlapping feathers apart so that none cuts through another. They bend and roll, roots stay, lengths stay. Of two, the one
    further up lies on top, like roof tiles; ``layer`` (rows of a wing) and ``order`` on the feathers come first. Wire a body in to keep
    them out of it, and the feathers before they move into Rest so that the order never changes. ``crowded`` says how far (m) a feather
    still sits in others when Max lift stopped it."""
    g = _wired(ctx, inputs, "feathers", "feathers")
    c = Coat(ctx, g)
    if len(c) < 1:
        return {"feathers": g}
    P, N, L = c.even(STATIONS)
    wide, cup = _vane(c, STATIONS, L)
    s = FL.Sheets(P.copy(), N.copy(), wide, cup)
    gap = float(p["gap"]) * 1e-3
    order = _place(ctx, c, inputs.get("rest"), s, gap, 1.0 if p["side"] == "right over left" else -1.0)
    body = inputs.get("body")
    skin = None
    if body is not None and body.count("prim"):
        tris, _ = body.triangles()
        if len(tris):
            from ..unified.meshquery import MeshQuery

            skin = MeshQuery(np.asarray(body.P), tris)
    left = FL.separate(s, order, gap, float(p["max_lift"]), skin, int(p["smooth"]), int(p["passes"]))
    out = c.put(s.P, s.N, np.abs(s.P - P).max((1, 2)) > 1e-9)
    full = np.zeros(out.count("prim"))
    full[c.prim] = left
    out.set_attrib("prim", "crowded", full)
    return {"feathers": out}


def _place(ctx, c: Coat, rest: Geometry | None, s: FL.Sheets, gap: float, side: float) -> np.ndarray:
    """Each feather's place from the bottom up."""
    layer = c.number("layer", 0.0)
    if c.g.has_attrib("prim", "order"):
        at = np.lexsort((np.arange(len(c)), c.number("order", 0.0), layer))
        out = np.empty(len(c), int)
        out[at] = np.arange(len(c))
        return out
    if rest is not None:
        r = Coat(ctx, rest)
        if len(r) != len(c):
            raise _fail(ctx, f"Rest has {len(r)} feathers and Feathers has {len(c)}; they must be the same ones")
        P, N, L = r.even(STATIONS)
        s = FL.Sheets(P, N, *_vane(r if r.g.has_attrib("point", "vane_left") else c, STATIONS, L))
    return FL.rank(s, side, layer if layer.any() else None, gap)


# -- barbs ------------------------------------------------------------------------------------------------------------------------------------------
def barbules() -> tuple:
    """(what is there: 1 or 0, brightness) at a place on a barb. A barb is a thin stem (ramus) with a comb of side fibres (barbules) that lean
    to its tip. Hooked together they close the vane but for pinholes; let go, they stand apart with air between. ``strand`` on the points says
    where a place is: across the barb (-1..1), along it in barbules, how far they have let go, and which barb it is."""
    s = attr("strand", 4)
    f, across, apart = V.f, V.f("abs", s[0]), s[2]
    side = V.where(s[0] < 0.0, 0.0, 1.0)
    along = s[1] - across * 2.5
    cell = f("floor", along)
    own = V.native("white", 1, (2,), V.vec(cell, V.f("floor", s[3] + 0.5) * 2.0 + side, 0.0, 0.0))
    reach = 1.0 - own * (0.08 + 0.5 * apart)
    wide = (1.0 - 0.72 * apart) * (1.0 - 0.3 * apart * across)
    fibre = V.f("abs", along - cell - 0.5) * 2.0
    stem = 0.14 - 0.05 * apart
    here = V.where(across < stem, 1.0, V.where(across < reach, V.where(fibre < wide, 1.0, 0.0), 0.0))
    # the stem is pale and smooth, a fibre is darker where it dips under the next one
    tone = V.where(across < stem, 1.18, (0.86 + 0.22 * own) * (1.06 - 0.3 * fibre * fibre))
    return here, tone


def feather_look(rough: float, through: float, shine: float, picture: tuple | None = None, comb: bool = False) -> str:
    """How feathers take light, as a look of nodes that can be opened and changed: a Principled BSDF in the feather's colours, and light
    through. ``picture``: colours and alpha from that picture at ``uv``; ``comb``: barbs as :func:`barbules` draws them."""
    white = V.const((1.0, 1.0, 1.0))
    here, c = None, attr("Cd", 3, "colour")
    if picture is not None:
        px = V.image(picture, attr("uv", 2), 1)
        here, c = px[3], V.to(px, 3) * c
    elif comb:
        here, tone = barbules()
        c = c * tone
    has = {"base": c, "roughness": V.const(rough), "ior": V.const(1.54), "spec_level": V.const(0.4), "sheen_w": V.const(shine),
           "sheen_rough": V.const(0.3)}  # fmt: skip
    lobes = [looks.Lobe(white, has)]
    if through > 0:
        lobes.append(looks.Lobe(white, {"base": c * through}, "translucent"))
    if here is None:
        return looks.dump(looks.Shader(lobes), name="Feather")
    return looks.dump(looks.Shader([b.times(here) for b in lobes], through=white * (1.0 - here)), name="Feather")


@node("feather_strands", "Feather Strands", "hair", "hair", inputs=[Socket("feathers", GEO), Socket("types", GEO, multi=True), Socket("body", GEO)],
      outputs=[Socket("geometry", GEO)],
      params={"make": ParamSpec("Make", choices=("texture", "ribbons", "curves", "sheets"), help="texture: each feather is a bent sheet with "
                                "a detailed picture of its colours and an alpha channel for the gaps; ribbons: every barb as a thin flat strip, for the view and "
                                "renders; curves: every barb as a line with a width, for other nodes and programs; sheets: one plain surface "
                                "for each feather"),
              "texture_size": ParamSpec("Texture size", "px", 128, 4096, 512, 3072, 128, 0, integer=True, help="Pixels along each feather's picture. A "
                                "traced feather uses its photo as it is"),
              "shown": ParamSpec("Shown in view", "", 0.02, 1.0, 0.05, 1.0, 0.05, 2, help="Share of the barbs made for the view, each wider to cover the "
                                 "same; the final render makes them all"),
              "points": ParamSpec("Barb points", "", 0, 32, 0, 16, 1, 0, integer=True, help="On each barb; 0 uses the type's (fewer in the view)"),
              "fill": ParamSpec("Fill", "", 0.05, 1.5, 0.1, 1.0, 0.05, 2, help="Width of each barb: at 1 neighbours touch"),
              "tilt": ParamSpec("Tilt", "", 0.0, 2.0, 0.0, 1.0, 0.05, 2, help="Each barb turned a little, as roof tiles are, so light shows the lines"),
              "splits": ParamSpec("Splits", "", 0.0, 20.0, 0.0, 6.0, 0.1, 1, help="How many splits open in each side of a vane, on average"),
              "split_size": ParamSpec("Split size", "", 0.0, 2.0, 0.0, 1.0, 0.05, 2, help="How far they open"),
              "split_depth": ParamSpec("Split depth", "", 0.0, 1.0, 0.0, 1.0, 0.05, 2, help="How far in from the edge they go"),
              "ruffle": ParamSpec("Ruffle", "", 0.0, 5.0, 0.0, 1.0, 0.05, 2, help="Barbs out of line along the vane"),
              "ruffle_up": ParamSpec("Ruffle up", "", 0.0, 5.0, 0.0, 1.0, 0.05, 2, help="Barbs out of line above and below it"),
              "fluff": ParamSpec("Fluff", "", 0.0, 3.0, 0.0, 2.0, 0.05, 2, help="How far loose down stands off"),
              "gaps": ParamSpec("Gaps", "", 0.0, 2.0, 0.0, 1.5, 0.05, 2, help="How far the tiny side fibres of the barbs (barbules) have let go of "
                                "each other: 0 a closed vane, 0.5 a worn one, more: air between all of them. Renders show it"),
              "barbules": ParamSpec("Barbules per mm", "", 1.0, 100.0, 5.0, 40.0, 1.0, 0, help="Side fibres along each barb; real feathers have 15 to 40"),
              "colour_variation": ParamSpec("Colour variation", "", 0.0, 1.0, 0.0, 0.5, 0.01, 2, help="How much brightness differs from feather to feather"),
              "roughness": ParamSpec("Roughness", "", 0.0, 1.0, 0.0, 1.0, 0.01, 2, help="Of the feather's own look (a material on the object replaces it)"),
              "translucency": ParamSpec("Translucency", "", 0.0, 1.0, 0.0, 1.0, 0.01, 2, help="How much light comes through"),
              "sheen": ParamSpec("Sheen", "", 0.0, 1.0, 0.0, 1.0, 0.01, 2, help="Soft light at grazing angles"),
              "seed": _seed("Another seed, other splits and ruffles")},
      defaults={"make": "texture", "texture_size": 1536, "shown": 0.2, "points": 0, "fill": 1.0, "tilt": 0.25, "splits": 1.6, "split_size": 0.35, "split_depth": 0.6,
                "ruffle": 0.15, "ruffle_up": 0.1, "fluff": 1.0, "gaps": 0.35, "barbules": 20.0, "colour_variation": 0.12, "roughness": 0.55, "translucency": 0.35, "sheen": 0.15,
                "seed": 0},
      summary="Barbs as {make}")  # fmt: skip
def _feather_strands(ctx, inputs, p):
    """The fine strands of every feather, made from its type and laid on its bent shaft. Wire it last: after grooming, wind, a wing and Feather
    Layering. Barbs are never stored; the view gets fewer, wider ones and the final render all of them. What is wired into Body is passed
    on with them, so that a body and its feathers are one object."""
    g = _wired(ctx, inputs, "feathers", "feathers")
    types = _types(ctx, inputs.get("types"))
    if not types:
        raise _fail(ctx, "wire the feather types into Types (Feather Types passes them on)")
    c = Coat(ctx, g)
    body = inputs.get("body")
    if not len(c):
        return {"geometry": body if body is not None else Geometry()}
    w = np.stack([c.number(f"type_{t.name}", 0.0) for t in types], 1)
    w[w.sum(1) <= 0, 0] = 1.0  # feathers no Feather Types has seen: the first type
    ids = c.number("id", -1.0).astype(np.int64)
    ids = np.arange(len(c)) if (ids < 0).any() else ids
    how = F.Vane(1.0 if ctx.final or p["make"] == "curves" else float(p["shown"]), int(p["points"]),
                 *(float(p[k]) for k in ("fill", "tilt", "splits", "split_size", "split_depth", "ruffle", "ruffle_up", "fluff", "gaps")), seed=int(p["seed"]))  # fmt: skip
    if not ctx.final and not how.points and p["make"] == "ribbons":
        how = F.replace(how, points=5)
    P, N, L = c.even(STATIONS)
    cup = c.number("cup", 0.0) if g.has_attrib("prim", "cup") else w @ np.array([t.cup for t in types])
    flip = c.number("flip", 0.0) > 0.5
    shade = 1.0 + float(p["colour_variation"]) * (2.0 * F._hash(int(p["seed"]) + 21, ids) - 1.0)
    radius = np.einsum("st,tk->sk", w, np.stack([_read_even(t.shaft_radius[None, :, None], STATIONS)[0, :, 0] for t in types]))
    radius = radius * (L / np.maximum(w @ [t.length for t in types], 1e-9))[:, None]
    shaft_cd = np.einsum("st,tkc->skc", w, np.stack([_read_even(t.shaft_cd[None], STATIONS)[0] for t in types])) * shade[:, None, None]
    if p["make"] == "texture":
        return {"geometry": _with_body(ctx, body, _textured(ctx, types, w, flip, P, N, L, cup, shade, radius, shaft_cd, ids, how, p))}
    if p["make"] == "sheets":
        return {"geometry": _with_body(ctx, body, _dressed(_sheets(types, w, flip, P, N, L, cup, shade), p))}
    B = max(4, round(max(t.count for t in types) * how.shown))
    M = how.points or max(t.barbs.shape[2] for t in types)
    many = len(c) * 2 * B * M * (2 if p["make"] == "ribbons" else 1)
    if many > MAX_STRIPS:
        raise _fail(ctx, f"{len(c):,} feathers would make {many:,} barb points (at most {MAX_STRIPS:,}); lower Barbs per cm or Barb points")
    parts = []
    for a in range(0, len(c), 512):  # (a batch at a time, so that a big coat needs no more memory than what it makes)
        k = slice(a, a + 512)
        made = F.make_barbs(types, w[k], flip[k], ids[k], how)
        parts.append(_curves(P[k], N[k], L[k], cup[k], made, radius[k], shaft_cd[k], shade[k], ids[k]) if p["make"] == "curves" else
                     _ribbons(P[k], N[k], L[k], cup[k], made, 1e3 * float(p["barbules"]), how.tilt, radius[k], shaft_cd[k], shade[k], 6 if ctx.final else 4))  # fmt: skip
    out = _joined(parts)
    return {"geometry": _with_body(ctx, body, out if p["make"] == "curves" else _dressed(out, p))}


def _with_body(ctx, body: Geometry | None, g: Geometry) -> Geometry:
    """The feathers and what they grow on. Where one side lacks a normal or a colour that the other has, it is worked out, so that joining
    changes how neither looks."""
    if body is None or not body.count("prim"):
        return g
    b = body.copy()
    for k in ("N", "Cd"):
        if not g.has_attrib("point", k):
            continue
        at = next((c for c in ("vertex", "point", "prim") if b.has_attrib(c, k)), None)
        if at in ("vertex", "prim"):  # its edges are sharp: both sides then say it corner by corner
            b.set_attrib("vertex", k, U.carried(b, b.read(at, k), at, "vertex"))
            g.set_attrib("vertex", k, np.asarray(g.read("point", k))[g.vertex_point])
        elif at is None:
            b.set_attrib("point", k, U.normals(b, "point") if k == "N" else np.full((b.count("point"), 3), 0.8))
    try:
        return Geometry.merge([b, g])
    except GeometryError as e:
        raise _fail(ctx, e) from None


def _textured(ctx, types, w, flip, P, N, L, cup, shade, radius, shaft_cd, ids, how, p) -> Geometry:
    """Each feather as a bent sheet that wears its type's picture, and its shaft. A feather between two types wears the stronger one's."""
    from ..core import pictures
    from ..core.look_nodes import put

    card = FC.Card(rows=int(p["texture_size"]), splits=how.splits, split_size=how.split_size / 0.35, split_depth=how.split_depth, gaps=how.gaps,
                   seed=how.seed)  # fmt: skip
    rough, through, shine = (float(p[k]) for k in ("roughness", "translucency", "sheen"))
    K, C = (33, 6) if ctx.final else (17, 4)
    pick, parts = w.argmax(1), []
    for k, t in enumerate(types):
        me = np.flatnonzero(pick == k)
        if not len(me):
            continue
        try:
            s = FC.sheet(t, card)
            src = pictures.source("image", s.path, "colour")
        except (OSError, pictures.PictureError) as e:
            raise _fail(ctx, f"the picture of {t.name!r} can't be kept: {e}") from None
        kind = np.minimum((F._hash(how.seed + 41, ids[me]) * s.kinds).astype(int), s.kinds - 1)
        v = np.linspace(0.0, 1.0, K)
        read = np.stack([np.stack([np.interp(v, np.linspace(0, 1, r.shape[1]), e) for e in r]) for r in s.reach])  # (kinds, 2, K)
        f = np.linspace(0.0, 1.0, C + 1)
        x = np.concatenate([-read[:, 0][..., None] * f[:0:-1], read[:, 1][..., None] * f], -1)[kind]  # (m, K, 2 C + 1)
        n = 2 * C + 1
        uv = np.stack([(kind[:, None, None] + 0.5 + 0.5 * x / s.half) / s.kinds, np.broadcast_to(v[None, :, None], x.shape)], -1)
        x = np.where(flip[me][:, None, None], -x, x)
        u = np.broadcast_to((s.low + (s.high - s.low) * v)[None, :, None], x.shape)
        # the rim is never quite flat: it waves up and down along the vane
        wave = np.stack([F._wave(how.seed + 2, ids[me], np.arange(2), v, q)[..., None] for q in (6.0, 15.0)])
        side = np.where(np.arange(n) < C, 0, 1)
        off = (0.7 * wave[0] + 0.3 * wave[1])[..., 0][:, side].transpose(0, 2, 1) * how.ruffle_up * 0.35 * x * x / max(s.half, 1e-6)
        W = F.on_shaft(P[me], N[me], np.stack([u, x], -1).reshape(len(me), -1, 2), cup[me], off.reshape(len(me), -1)).reshape(len(me), K, n, 3)
        nrm = np.cross(np.gradient(W, axis=2), np.gradient(W, axis=1))
        up = _at_u(F.squared(N[me], F.tangents(P[me])), u)
        size = np.linalg.norm(nrm, axis=-1, keepdims=True)
        nrm = np.where((nrm * up).sum(-1, keepdims=True) < 0, -nrm, nrm)
        nrm = F.unit(np.where(size > 1e-14, nrm / np.maximum(size, 1e-30), up))
        i, j = np.meshgrid(np.arange(K - 1), np.arange(n - 1), indexing="ij")
        quads = np.stack([i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j], -1).reshape(-1, 4)
        faces = quads[None] + (np.arange(len(me)) * K * n)[:, None, None]
        faces = np.where(flip[me][:, None, None], faces[..., ::-1], faces).reshape(-1, 4)
        tone = np.broadcast_to(shade[me][:, None, None, None], (len(me), K, n, 3))
        g = _mesh(W.reshape(-1, 3), faces, N=nrm.reshape(-1, 3), Cd=tone.reshape(-1, 3), sheet=np.stack([u, x], -1).reshape(-1, 2), uv=uv.reshape(-1, 2))
        parts.append(put(g, feather_look(rough, through, shine, src)))
        sides = 6 if ctx.final else 4
        tube, tq = F.shaft_tubes(P[me], N[me], radius[me], sides)
        m = tube.shape[1] * sides
        mid = F.unit(tube - P[me][:, :, None])
        st = np.broadcast_to(np.stack([np.linspace(0, 1, tube.shape[1]), np.zeros(tube.shape[1])], -1)[None, :, None], (*tube.shape[:3], 2))
        cd = np.broadcast_to(np.clip(shaft_cd[me], 0, 1)[:, :, None], tube.shape)
        g = _mesh(tube.reshape(-1, 3), (tq[None] + (np.arange(len(me)) * m)[:, None, None]).reshape(-1, 4), N=mid.reshape(-1, 3),
                  Cd=cd.reshape(-1, 3), sheet=st.reshape(-1, 2), uv=np.zeros((len(me) * m, 2)))  # fmt: skip
        parts.append(put(g, feather_look(rough, through, shine)))
    out = _joined(parts)
    out.set_attrib("prim", "ready_made", np.ones(out.count("prim"), bool))
    return out


def _dressed(g: Geometry, p: dict) -> Geometry:
    from ..core.look_nodes import put

    g.set_attrib("prim", "ready_made", np.ones(g.count("prim"), bool))  # (the view draws no wires over barbs: app/geo_overlay.py)
    return put(g, feather_look(float(p["roughness"]), float(p["translucency"]), float(p["sheen"]), comb=p["make"] == "ribbons"))


def _mesh(P, quads, **points) -> Geometry:
    g = Geometry.from_points(P)
    g.vertex_point = quads.reshape(-1).astype(np.int64)
    g.prim_start = np.arange(len(quads) + 1, dtype=np.int64) * 4
    g.prim_closed = np.ones(len(quads), bool)
    for k, a in points.items():
        g.set_attrib("point", k, np.asarray(a, np.float32))  # (a big coat has millions of points)
    return g


def _joined(parts: list[Geometry]) -> Geometry:
    return parts[0] if len(parts) == 1 else Geometry.merge(parts)


def _ribbons(P, N, L, cup, made, barbules, tilt, radius, shaft_cd, shade, sides) -> Geometry:
    S = len(P)
    Q, quads, uv = F.ribbons(P, N, made, cup, tilt)
    n = Q[0].size // 3
    A = Q.reshape(S, *Q.shape[1:4], 2, 3)
    along, across = np.gradient(A[..., 0, :] + A[..., 1, :], axis=3), A[..., 1, :] - A[..., 0, :]
    face = np.cross(F.unit(along), F.unit(across))
    size = np.linalg.norm(face, axis=-1, keepdims=True)
    up = _at_u(F.squared(N, F.tangents(P)), made.uv[..., 0])
    face = np.where((face * up).sum(-1, keepdims=True) < 0, -face, face)  # both sides of the vane look up
    face = F.unit(np.where(size > 0.1, face, up))  # (a strip pinched to nothing has no face of its own)
    cd = np.repeat(np.clip(made.cd * (shade[:, None, None, None] * made.tone)[..., None], 0.0, 1.0)[..., None, :], 2, 4)
    round_ = 0.45 * F.unit(across)  # a barb is no flat strip: its sides lean away, so each one catches the light by itself
    nrm = np.stack([F.unit(face - round_), F.unit(face + round_)], 4)
    # where each point is on its barb, for the barbules that the look draws (barbules())
    B, M = made.uv.shape[2:4]
    step = np.linalg.norm(np.diff(made.uv, axis=3), axis=-1)
    run = np.concatenate([np.zeros((S, 2, B, 1)), np.cumsum(step, 3)], 3) * L[:, None, None, None] * barbules
    which = np.broadcast_to(np.arange(2 * B, dtype=float).reshape(1, 2, B, 1), run.shape)
    strand = np.stack([np.stack([np.full(run.shape, e), run, made.open, which], -1) for e in (-1.0, 1.0)], 4)
    tube, tq = F.shaft_tubes(P, N, radius, sides)
    m = tube.shape[1] * sides
    mid = F.unit(tube - P[:, :, None])
    st = np.stack(np.broadcast_arrays(np.linspace(0.0, 1.0, P.shape[1])[None, :, None], np.zeros((1, 1, 1))), -1)
    pts = np.concatenate([Q.reshape(S, n, 3), tube.reshape(S, m, 3)], 1).reshape(-1, 3)
    faces = (np.concatenate([quads, tq + n])[None] + (np.arange(S) * (n + m))[:, None, None]).reshape(-1, 4)
    nrm = np.concatenate([nrm.reshape(S, n, 3), mid.reshape(S, m, 3)], 1)
    col = np.concatenate([cd.reshape(S, n, 3), np.repeat(np.clip(shaft_cd, 0, 1)[:, :, None], sides, 2).reshape(S, m, 3)], 1)
    sheet = np.concatenate([uv.reshape(S, n, 2), np.broadcast_to(st, (S, P.shape[1], sides, 2)).reshape(S, m, 2)], 1)
    strand = np.concatenate([strand.reshape(S, n, 4), np.zeros((S, m, 4))], 1)  # (a shaft has none: it is all there)
    return _mesh(pts, faces, N=nrm.reshape(-1, 3), Cd=col.reshape(-1, 3), sheet=sheet.reshape(-1, 2), strand=strand.reshape(-1, 4))


def _at_u(A: np.ndarray, u: np.ndarray) -> np.ndarray:
    """(S, K, 3) read at shares ``u`` (S, ...) along each shaft."""
    S, K = A.shape[:2]
    x = np.clip(u, 0.0, 1.0).reshape(S, -1) * (K - 1)
    i = np.minimum(x.astype(int), K - 2)
    w = (x - i)[..., None]
    row = np.arange(S)[:, None]
    return (A[row, i] * (1 - w) + A[row, i + 1] * w).reshape(*u.shape, A.shape[2])


def _curves(P, N, L, cup, made, radius, shaft_cd, shade, ids) -> Geometry:
    S, K = P.shape[:2]
    B, M = made.uv.shape[2:4]
    Q = F.on_shaft(P, N, made.uv.reshape(S, -1, 2), cup, made.off.reshape(S, -1))
    n = K + 2 * B * M
    g = Geometry.from_points(np.concatenate([P, Q], 1).reshape(-1, 3))
    size = np.tile(np.concatenate([[K], np.full(2 * B, M)]), S)
    g.vertex_point = np.arange(S * n, dtype=np.int64)
    g.prim_start = np.concatenate([[0], np.cumsum(size)]).astype(np.int64)
    g.prim_closed = np.zeros(len(size), bool)
    cd = np.concatenate([shaft_cd, (made.cd * shade[:, None, None, None, None]).reshape(S, -1, 3)], 1)
    g.set_attrib("point", "Cd", np.clip(cd, 0.0, 1.0).reshape(-1, 3))
    g.set_attrib("point", "width", np.concatenate([radius, (made.half * L[:, None, None, None]).reshape(S, -1)], 1).reshape(-1))
    g.set_attrib("prim", "part", np.tile(np.concatenate([[0], np.full(B, 1), np.full(B, 2)]), S), type="int")
    g.set_attrib("prim", "feather", np.repeat(ids, 2 * B + 1), type="int")
    return g


def _sheets(types, w, flip, P, N, L, cup, shade) -> Geometry:
    """One smooth surface for each feather, from its outline."""
    S, K = P.shape[:2]
    u = np.linspace(0.0, 1.0, K)
    edge = np.einsum("st,tak->sak", w, np.stack([t.edges(u) for t in types]))
    edge = np.where(flip[:, None, None], edge[:, ::-1], edge)
    C = 4
    f = np.linspace(0.0, 1.0, C + 1)
    x = np.concatenate([-edge[:, 0][..., None] * f[:0:-1], np.zeros((S, K, 1)), edge[:, 1][..., None] * f[1:]], -1)  # (S, K, 2 C + 1)
    uv = np.stack([np.broadcast_to(u[None, :, None], x.shape), x], -1)
    Q = F.on_shaft(P, N, uv.reshape(S, -1, 2), cup)
    m = 2 * C + 1
    i, k = np.meshgrid(np.arange(K - 1), np.arange(m - 1), indexing="ij")
    quads = np.stack([i * m + k, i * m + k + 1, (i + 1) * m + k + 1, (i + 1) * m + k], -1).reshape(-1, 4)
    faces = (quads[None] + (np.arange(S) * K * m)[:, None, None]).reshape(-1, 4)
    colour = np.zeros((S, K, m, 3))
    for t, share in zip(types, w.T, strict=True):
        colour += share[:, None, None, None] * _sheet_colour(t, u, f)[None]
    colour = np.where(flip[:, None, None, None], colour[:, :, ::-1], colour) * shade[:, None, None, None]
    up = np.broadcast_to(F.squared(N, F.tangents(P))[:, :, None], (S, K, m, 3))
    return _mesh(Q.reshape(-1, 3), faces, N=up.reshape(-1, 3), Cd=np.clip(colour, 0, 1).reshape(-1, 3), sheet=uv.reshape(-1, 2))


def _sheet_colour(t: F.FeatherType, u: np.ndarray, f: np.ndarray) -> np.ndarray:
    """(K, 2 C + 1, 3) a type's colours at shares ``f`` of the way out, from the nearest barb point."""
    from scipy.spatial import KDTree

    e = t.edges(u)
    x = np.concatenate([-e[0][:, None] * f[:0:-1], np.zeros((len(u), 1)), e[1][:, None] * f[1:]], 1)
    q = np.stack([np.broadcast_to(u[:, None], x.shape), x], -1).reshape(-1, 2)
    _d, i = KDTree(t.barbs.reshape(-1, 2)).query(q)
    return t.cd.reshape(-1, 3)[i].reshape(*x.shape, 3)


for _k in ("feather_shape", "feather_trace", "curves_from_splines", "feather_types", "feather_paint", "main_feathers", "feathers_between",
           "follow_feathers", "feather_layering", "feather_strands"):
    parallel_safe(_k)
