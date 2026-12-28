# SPDX-License-Identifier: GPL-3.0-or-later
"""An assembly's data made into fields: every panel, rib, bolt and hinge half a closed solid of its own.

A panel is the layer between the hull and the hull moved in by its thickness, cut by one plane for each edge of its outline.
The plane goes through the edge's two corners and along the hull's normal between them, then moves in by half the gap. Two
panels that share an edge share its plane, so the gap between them is the set gap, square to the surface.

``Build`` answers where things are (which part a point is over, what a bolt goes through); ``pieces`` gives the solids. A
piece is made once for its recipe and kept, with the bricks baked from it, so a change bakes only the parts it changes."""

from __future__ import annotations

import functools
import hashlib
import json
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from ..fields.model import FieldError, FieldModel
from . import spec as S

THIN = 1 / 900  # of its length: a panel or rib thinner than this can't be drawn whole
SEAT = 0.0001  # m: parts that lie on each other stay this far apart, so the fit check reads them as two
TAP = 0.00005  # m: a rib's hole is this much wider than the bolt, a side
NEAR = 1e-3  # m: how far an outline point may be from the hull
BARREL = 0.005  # m: a hinge's radius
LEAF = (0.04, 0.026, 0.0023)  # m: a hinge leaf along the edge, across it, thick
LIFT = 0.0005  # m: a hinge's barrel over the face
STRAIGHT = 0.001  # m: how far a hinge's edge may bow
_KEPT: OrderedDict[str, FieldModel] = OrderedDict()
_KEPT_MOST = 4096
_WORKED: OrderedDict[tuple, object] = OrderedDict()  # regions and rib lines by hull and data (Build._worked)


@dataclass(frozen=True)
class Region:
    """What a panel or rib takes up seen along the hull's normals: inside every plane (m . x < c) and the box."""

    m: np.ndarray  # (k, 3) outward
    c: np.ndarray  # (k,)
    centre: np.ndarray
    axes: np.ndarray  # columns: the box's x, y and outward z
    half: np.ndarray

    def depth(self, x) -> np.ndarray:
        """How far in from the outline each point is, across the surface (negative outside, or above or below the box)."""
        x = np.asarray(x, float).reshape(-1, 3)
        d = (self.c - x @ self.m.T).min(1)
        z = self.half[2] - np.abs((x - self.centre) @ self.axes[:, 2])
        return np.where(z < 0, np.minimum(d, z), d)


@dataclass
class Piece:
    """One solid as it is baked, and where it is put. ``owner``: the panel, rib or bolt it belongs to."""

    key: str
    owner: str
    kind: str  # panel, rib, bolt, hinge (turns with its panel), leaf (stays)
    field: FieldModel
    places: np.ndarray  # (k, 4, 4) local to world
    material: str
    owners: tuple = ()  # of each place, for bolts
    thick: float = 0.0  # of a panel or rib: its cells are finer than this


def slope_from(p: dict) -> float:
    """The height off the hull where a panel's sides begin to lean in: under the bevel of its outer face."""
    return layers(p)[0] - min(p["edge"], 0.45 * p["t"])


def turn_to(n, x=None) -> np.ndarray:
    """A frame (columns x, y, z) whose z is ``n``, and x as near ``x`` as it goes."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    if x is None or np.linalg.norm(np.cross(n, x)) < 1e-9:
        x = [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0]
    x = np.asarray(x, float) - (np.asarray(x, float) @ n) * n
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(n, x), n], 1)


def euler(R: np.ndarray) -> list[float]:
    from ..fields.core.gesture import _euler_xyz

    return _euler_xyz(R)


def place(R: np.ndarray, at) -> np.ndarray:
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, at
    return M


def about(point, axis, deg: float) -> np.ndarray:
    """The turn by ``deg`` about the line through ``point`` along ``axis``."""
    from scipy.spatial.transform import Rotation

    R = Rotation.from_rotvec(np.radians(deg) * np.asarray(axis, float)).as_matrix()
    return place(R, np.asarray(point, float) - R @ np.asarray(point, float))


def on_hull(hull: FieldModel, x, steps: int = 12) -> np.ndarray:
    """Points moved onto the hull along its normals."""
    x = np.array(x, float).reshape(-1, 3)
    for _ in range(steps):
        d = hull.distance(x)
        if np.max(np.abs(d)) < 1e-7:
            break
        x = x - d[:, None] * normals(hull, x)
    return x


def normals(hull: FieldModel, x) -> np.ndarray:
    g = np.asarray(hull.gradient(np.asarray(x, float).reshape(-1, 3)), float)
    n = np.linalg.norm(g, axis=1, keepdims=True)
    if np.any(n < 1e-9):
        raise S.AssemblyError("the base shape has no clear outside there")
    return g / n


def layers(p: dict) -> tuple[float, float]:
    """(outer, inner) face of a panel as distances from the hull (Solidify's Offset, and how far it is lifted off)."""
    t = p["t"]
    outer = {"in": 0.0, "centre": 0.5 * t, "out": t}[p["side"]] + p["lift"]
    return outer, outer - t


def kept(name: str, nodes: dict, root: str, own: dict | None = None) -> FieldModel:
    """The field of a recipe: the same object, with the bricks it has, for as long as the recipe is used. ``own``: the
    nodes that tell it from others of that ``name`` (all of them)."""
    k = hashlib.sha1((name + json.dumps([nodes if own is None else own, root], sort_keys=True, default=float)).encode()).hexdigest()
    f = _KEPT.get(k)
    if f is None:
        f = _KEPT[k] = FieldModel(nodes, root)
        while len(_KEPT) > _KEPT_MOST:
            _KEPT.popitem(last=False)
    _KEPT.move_to_end(k)
    return f


class Build:
    """An assembly on its hull."""

    def __init__(self, hull: FieldModel, a: dict):
        self.hull, self.a = hull, a
        self.panels = {p["id"]: p for p in a["panels"]}
        self.ribs = {r["id"]: r for r in a["ribs"]}

    # -- where things are ----------------------------------------------------------------------------------------------
    def _edges(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The outward plane through each edge of an outline: normals (k, 3) and a point on each."""
        q = np.roll(pts, -1, 0)
        mid = on_hull(self.hull, 0.5 * (pts + q))
        m = np.cross(q - pts, normals(self.hull, mid))
        size = np.linalg.norm(m, axis=1, keepdims=True)
        if np.any(size < 1e-9):
            raise S.AssemblyError("an edge of the outline runs straight into the base shape")
        return m / size, 0.5 * (pts + q)

    def _box(self, pts: np.ndarray, m: np.ndarray, c: np.ndarray, x, up: float, down: float) -> Region:
        """A region with the box round what the hull does inside the outline."""
        n = normals(self.hull, on_hull(self.hull, pts.mean(0)))[0]
        R = turn_to(n, x)
        lo, hi = ((pts - pts.mean(0)) @ R).min(0), ((pts - pts.mean(0)) @ R).max(0)
        u, v = np.meshgrid(np.linspace(lo[0], hi[0], 9), np.linspace(lo[1], hi[1], 9))
        # down onto the hull from outside, along the normal, as the outline was drawn
        start = pts.mean(0) + np.stack([u.ravel(), v.ravel(), np.full(u.size, hi[2])], 1) @ R.T
        z = np.array([(q - pts.mean(0)) @ n for q in on_hull(self.hull, start)])
        inside = (c - on_hull(self.hull, start) @ m.T).min(1) > -NEAR
        z = np.concatenate([z[inside], ((pts - pts.mean(0)) @ n)])
        low, high = float(z.min()) - down, float(z.max()) + up
        pad = up + down
        half = np.array([0.5 * (hi[0] - lo[0]) + pad, 0.5 * (hi[1] - lo[1]) + pad, 0.5 * (high - low)])
        mid = np.array([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (low + high)])
        return Region(m, c, pts.mean(0) + R @ mid, R, half)

    def _worked(self, what: str, data: list, make):
        """``make()``, once for this hull and data: an edit works out only the parts it changes."""
        k = (self.hull.key(), what, json.dumps(data, default=float))
        if k not in _WORKED:
            _WORKED[k] = make()
            while len(_WORKED) > _KEPT_MOST:
                _WORKED.popitem(last=False)
        _WORKED.move_to_end(k)
        return _WORKED[k]

    @functools.cached_property
    def regions(self) -> dict[str, Region]:
        """Each panel's (set back by half the gap) and each rib's region."""
        out = {}
        for k, p in self.panels.items():
            data = [p["corners"], p["edge"], *layers(p), self.a["gap"]]
            out[k] = self._worked("panel", data, lambda k=k, p=p: self._panel_region(k, p))
        over = max((p["lift"] + p["t"] for p in self.a["panels"] if p["lift"]), default=0.0)
        for k, r in self.ribs.items():
            out[k] = self._worked("rib", [r["a"], r["b"], r["w"], r["depth"], over], lambda r=r: self._rib_region(r, over))
        return out

    def _panel_region(self, k: str, p: dict) -> Region:
        pts = np.asarray(p["corners"], float)
        m, at = self._edges(pts)
        c = (m * at).sum(1) - 0.5 * self.a["gap"]
        if np.any(on_hull(self.hull, pts.mean(0)) @ m.T > c):
            raise S.AssemblyError(f"{p['name'] or k}: its outline is no wider than the gap, or its corners run the wrong way round")
        turn = np.roll(pts, -1, 0) - pts
        bend = (np.cross(turn, np.roll(turn, -1, 0)) * normals(self.hull, on_hull(self.hull, np.roll(pts, -1, 0)))).sum(1)
        if np.any(bend < -1e-9):
            raise S.AssemblyError(f"{p['name'] or k}: an outline may not bend inwards; split it into two panels")
        outer, inner = layers(p)
        r = 2.0 * p["edge"] + 0.002
        return self._box(pts, m, c, pts[1] - pts[0], max(outer, 0.0) + r, r - min(inner, 0.0))

    def _rib_region(self, r: dict, over: float) -> Region:
        """``over``: how far the highest lifted panel stands off, which the rib's box has to clear."""
        a, b = np.asarray(r["a"], float), np.asarray(r["b"], float)
        n = normals(self.hull, on_hull(self.hull, np.stack([a, b, 0.5 * (a + b)])))
        side = np.cross(b - a, n[2])
        side /= np.linalg.norm(side)
        ta, tb = (b - a) - ((b - a) @ n[0]) * n[0], (b - a) - ((b - a) @ n[1]) * n[1]
        ta, tb = ta / np.linalg.norm(ta), tb / np.linalg.norm(tb)
        m = np.stack([side, -side, -ta, tb])
        c = np.array([side @ a + 0.5 * r["w"], -(side @ a) + 0.5 * r["w"], -(ta @ a), tb @ b])
        w = 0.5 * r["w"] * side
        return self._box(np.stack([a - w, b - w, b + w, a + w]), m, c, b - a, 0.002 + over, r["depth"] + 0.06)

    def _rib_line(self, r: dict, across: np.ndarray) -> np.ndarray:
        """Points of the hull along a rib's middle and near both its sides: a rib behind a seam has both panels beside its middle."""
        a, b = np.asarray(r["a"], float), np.asarray(r["b"], float)
        along = a + np.linspace(0.02, 0.98, 25)[:, None] * (b - a)
        return on_hull(self.hull, np.concatenate([along + side * 0.45 * r["w"] * across for side in (-1, 0, 1)]))

    @functools.cached_property
    def tops(self) -> dict[str, float]:
        """How far under the hull each rib's outer face is: against the deepest panel over it."""
        out = {}
        for k, r in self.ribs.items():
            line = self._worked("line", [r["a"], r["b"], r["w"]], lambda k=k, r=r: self._rib_line(r, self.regions[k].m[0]))
            over = [layers(p)[1] for i, p in self.panels.items() if np.any(self.regions[i].depth(line) > 0)]
            out[k] = min(over, default=0.0) - SEAT
        return out

    @functools.cached_property
    def held(self) -> dict[str, dict]:
        """Of each bolt: the panel under its head, the panels that one lies over, the ribs it reaches, where it stands (the
        panel's outer face), the hull under it ("foot") and the outward normal there."""
        out: dict[str, dict] = {}
        bolts = self.a["bolts"]
        if not bolts:
            return out
        at = on_hull(self.hull, [b["at"] for b in bolts])
        n = normals(self.hull, at)
        inside = {k: g.depth(at) for k, g in self.regions.items()}
        for i, b in enumerate(bolts):
            over = [k for k in self.panels if inside[k][i] > 0]
            p = max(over, key=lambda k: (round(layers(self.panels[k])[0], 6), inside[k][i])) if over else None
            top = layers(self.panels[p])[0] if p else 0.0
            out[b["id"]] = {"panel": p, "under": [k for k in over if k != p], "ribs": [k for k in self.ribs if inside[k][i] > 0], "at": at[i] + top * n[i], "foot": at[i], "n": n[i],
                            "edge": float(inside[p][i]) if p else 0.0}
        return out

    # -- the solids ----------------------------------------------------------------------------------------------------
    def _layer(self, nodes: dict, name: str, outer: float, inner: float) -> tuple[str, str]:
        """Names of the hull moved to ``outer`` and to ``inner``."""
        got = []
        for tag, d in (("out", outer), ("in", inner)):
            if d == 0.0:
                got.append(self.hull.root)
                continue
            nodes[f"{name}{tag}"] = {"kind": "offset", "child": self.hull.root, "amount": float(d)}
            got.append(f"{name}{tag}")
        return got[0], got[1]

    def _cut(self, nodes: dict, g: Region, radius: float, style: str, p: dict | None = None) -> tuple[str, str]:
        """The outline as a prism with its corners rounded or cut off, and the box that ends it. The sides of a panel ``p``
        with an edge slope lean in from ``slope_from`` down, so the gap at the face stays as set."""
        kids = []
        lean = np.tan(np.radians(p["slope"])) if p else 0.0
        for i in range(len(g.m)):
            m, c = g.m[i], g.c[i]
            if p and lean:
                a, b = (np.asarray(p["corners"][j % len(p["corners"])], float) for j in (i, i + 1))
                at = on_hull(self.hull, 0.5 * (a + b))
                n = normals(self.hull, at)[0]
                at = at[0] + slope_from(p) * n
                n = n - (n @ m) * m
                n /= np.linalg.norm(n)
                m = m - lean * n
                c = (c - lean * (at @ n)) / np.linalg.norm(m)
                m = m / np.linalg.norm(m)
            nodes[f"edge{i}"] = {"kind": "halfspace", "normal": m.tolist(), "offset": float(c)}
            kids.append(f"edge{i}")
        out: dict = {"kind": "intersect", "children": kids}
        nodes["outline"] = out
        if radius > 0:
            out.update(blend="round" if style == "round" else "chamfer", radius=float(radius))
        nodes["box"] = {"kind": "box", "size": (2.0 * g.half).tolist(), "round": 0.0,
                        "transform": {"translate": g.centre.tolist(), "rotate": euler(g.axes)}}
        return "outline", "box"

    def _drill(self, nodes: dict, bolts: list[dict], through: bool) -> list[str]:
        """The holes of these bolts, each placed on its own: a cut skips the holes whose box a point
        is outside of, and the compiled core reads them (it has no scatter). ``through``: the panel's (clearance and head)."""
        kinds: dict[str, list] = {}
        for b in bolts:
            kinds.setdefault(json.dumps([b["size"], b["head"], b["sink"]]), []).append(b)
        out = []
        faces = [d for p in self.a["panels"] for d in layers(p)] + [d for k, r in self.ribs.items() for d in (self.tops[k], self.tops[k] - r["depth"])]
        long = max(0.1, 2.0 * (max(faces) - min(faces)) + 0.01)  # it stands half out of the face: the other half is through everything
        for j, (kind, some) in enumerate(sorted(kinds.items())):
            size, head, sink = json.loads(kind)
            s, i = S.SIZES[size], S.FITS.index(self.a["fit"])
            r = 0.0005 * s.holes[i] if through else 0.0005 * s.d + TAP
            nodes[f"drill{j}"] = {"kind": "cylinder", "radius": r, "height": long}
            kids = [f"drill{j}"]
            if through and head == "countersunk":  # the cone goes on past the face, so the hole has no lid
                top, over = 0.0005 * s.sunk[0], 0.001
                deep = S.sink_depth({"size": size, "head": head})
                nodes[f"sink{j}"] = {"kind": "cone", "radius1": top - deep + S.SINK_LAND, "radius2": top + S.SINK_LAND + over, "height": deep + over,
                                     "transform": {"translate": [0.0, 0.0, 0.5 * (over - deep)]}}
                kids.append(f"sink{j}")
            elif through and sink > 0:
                w = s.socket[0] if head == "socket" else s.hexagon[0] * 1.9  # room for a socket wrench round a hex head
                nodes[f"sink{j}"] = {"kind": "cylinder", "radius": 0.0005 * w + 0.0002, "height": 2.0 * sink}
                kids.append(f"sink{j}")
            for b in some:
                x, y, z, _, *turn = self._instance(b)
                name = f"hole-{b['id']}"
                nodes[name] = {"kind": "union", "children": kids, "transform": {"translate": [x, y, z], "rotate": turn}}
                out.append(name)
        return out

    def _instance(self, b: dict) -> list[float]:
        h = self.held[b["id"]]
        return [*map(float, h["at"]), 1.0, *euler(turn_to(h["n"]))]

    def _field(self, key: str, nodes: dict, root: str, drills=(), hull: bool = True) -> FieldModel:
        """The piece's field, the same object while nothing in its recipe changes."""
        if drills:
            nodes["solid"] = {"kind": "subtract", "children": [root, *drills]}
            root = "solid"
        return kept(key + (self.hull.key() if hull else ""), {**(self.hull._nodes if hull else {}), **nodes}, root, nodes)

    def solid(self, key: str, drilled: bool = True) -> FieldModel:
        """A panel (closed) or a rib as a field."""
        g, nodes = self.regions[key], {}
        bolts = [b for b in self.a["bolts"] if drilled and self._reaches(g, b)]
        if key in self.panels:
            p = self.panels[key]
            top, bottom = self._layer(nodes, "", *layers(p))
            outline, box = self._cut(nodes, g, p["corner"], p["style"], p)
            face: dict = {"kind": "intersect", "children": [outline, top]}
            nodes["face"] = face
            if p["edge"] > 0:
                face.update(blend="round" if p["style"] == "round" else "chamfer", radius=float(min(p["edge"], 0.45 * p["t"])))
            nodes["sheet"] = {"kind": "subtract", "children": ["face", bottom]}
            nodes["part"] = {"kind": "intersect", "children": ["sheet", box]}
        else:
            r = self.ribs[key]
            top, bottom = self._layer(nodes, "", self.tops[key], self.tops[key] - r["depth"])
            outline, box = self._cut(nodes, g, 0.0, "round")
            nodes["face"] = {"kind": "intersect", "children": [outline, top]}
            nodes["sheet"] = {"kind": "subtract", "children": ["face", bottom]}
            nodes["part"] = {"kind": "intersect", "children": ["sheet", box]}
        return self._field(key, nodes, "part", self._drill(nodes, bolts, key in self.panels))

    def _reaches(self, g: Region, b: dict) -> bool:
        s = S.SIZES[b["size"]]
        return float(g.depth(self.held[b["id"]]["foot"])[0]) > -0.0005 * max(s.sunk[0], s.hexagon[0] * 1.9)

    def bolt_length(self, b: dict) -> float:
        """The set length, or through what it holds and a little past, to the millimetre."""
        if b["length"] > 0:
            return float(b["length"])
        h = self.held[b["id"]]
        t = self.panels[h["panel"]]["t"] if h["panel"] else 0.005
        ribs = [layers(self.panels[h["panel"]])[0] - self.tops[k] + self.ribs[k]["depth"] if h["panel"] else self.ribs[k]["depth"] for k in h["ribs"]]
        ribs = ribs or [layers(self.panels[h["panel"]])[0] - layers(self.panels[k])[1] + 0.003 for k in h["under"]]
        need = (max if h["under"] and not h["ribs"] else min)(ribs, default=t + 0.003)  # through every panel, or into the nearest rib
        return float(np.ceil(1000.0 * (need + 0.001 - (b["sink"] if b["head"] != "countersunk" else 0.0))) / 1000.0)

    def bolt(self, size: str, head: str, sink: float, length: float) -> FieldModel:
        """One bolt, its head's outer face at z = 0 when it sits flush, standing along +z."""
        s, N = S.SIZES[size], {}
        r, base = 0.0005 * s.d, -float(sink) if head != "countersunk" else 0.0

        def at(z):
            return {"translate": [0.0, 0.0, float(z)]}

        def hexagon(name, flats, high, z):
            a = 0.0005 * flats / np.cos(np.pi / 6)
            N[name] = {"kind": "profile", "points": [[float(a * np.cos(k * np.pi / 3)), float(a * np.sin(k * np.pi / 3))] for k in range(6)],
                       "mode": "extrude", "depth": float(high), "transform": at(z)}

        if head == "countersunk":
            top, deep = 0.0005 * s.sunk[0], S.sink_depth({"size": size, "head": head}) - S.SINK_LAND
            N["head"] = {"kind": "cone", "radius1": r, "radius2": top, "height": deep, "transform": at(-S.SINK_LAND - 0.5 * deep)}
            face, key, start = -S.SINK_LAND, s.sunk[1], -S.SINK_LAND - deep
        elif head == "socket":
            high = 0.001 * s.d
            N["head"] = {"kind": "cylinder", "radius": 0.0005 * s.socket[0], "height": high, "round": 0.0, "transform": at(base + SEAT + 0.5 * high)}
            face, key, start = base + SEAT + high, s.socket[1], base + SEAT
        else:
            high = 0.001 * s.hexagon[1]
            hexagon("head", s.hexagon[0], high, base + SEAT + 0.5 * high)
            face, key, start = base + SEAT + high, 0.0, base + SEAT
        end = base - float(length)
        N["shank"] = {"kind": "cylinder", "radius": r, "height": start - end + 0.0004, "transform": at(0.5 * (start + 0.0004 + end))}
        N["bolt"] = {"kind": "union", "children": ["head", "shank"]}
        root = "bolt"
        if key:
            deep = 0.0005 * s.d if head == "socket" else 0.45 * (0.001 * s.d)
            hexagon("key", key, 2.0 * deep, face)
            N["cut"] = {"kind": "subtract", "children": ["bolt", "key"]}
            root = "cut"
        return self._field("bolt", N, root, hull=False)

    # -- hinges --------------------------------------------------------------------------------------------------------
    def axis(self, key: str, edge: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """(middle, direction, outward normal, length) of a panel's hinge; turning by a positive angle opens it. Says no
        for an edge that is not straight: a hinge needs one line to turn about."""
        p = self.panels[key]
        i = p["hinge"]["edge"] if edge is None else edge
        a, b = np.asarray(p["corners"][i], float), np.asarray(p["corners"][(i + 1) % len(p["corners"])], float)
        line = a + np.linspace(0, 1, 33)[:, None] * (b - a)
        bow = float(np.max(np.abs(self.hull.distance(line))))
        if bow > STRAIGHT:
            raise S.AssemblyError(f"{p['name'] or key}: that edge bows by {1000 * bow:.1f} mm, and a hinge needs a straight one to turn about")
        mid = on_hull(self.hull, 0.5 * (a + b))[0]
        n = normals(self.hull, mid)[0]
        d = (b - a) / np.linalg.norm(b - a)
        n = n - (n @ d) * d  # square to the line: the hull may lean along it
        n /= np.linalg.norm(n)
        return mid + (layers(p)[0] + LIFT + BARREL) * n, d, n, float(np.linalg.norm(b - a))

    def swing(self, key: str, deg: float | None = None) -> np.ndarray:
        """Where a panel's opening puts it."""
        p = self.panels[key]
        deg = p["open"] if deg is None else deg
        if p["hinge"] is None or deg == 0:
            return np.eye(4)
        at, d, _, _ = self.axis(key)
        return about(at, d, deg)

    def hinge(self, key: str) -> tuple[FieldModel, FieldModel]:
        """(the half on the panel, the half that stays) of all of a panel's hinges."""
        at, d, n, long = self.axis(key)
        outer = layers(self.panels[key])[0]
        inward = np.cross(n, d)
        R = np.stack([d, inward, n], 1)
        count = max(2, round(long / 0.5) + 1)
        reach = min(LEAF[0], 0.3 * long)
        spots = [(k + 0.5) / count * long - 0.5 * long for k in range(count)]
        low = -(LIFT + BARREL)  # the face, seen from the axis
        g = 0.0002

        def half(own: bool) -> FieldModel:
            N: dict = {}
            side = 1.0 if own else -1.0
            top, bottom = self._layer(N, "", outer + SEAT + LEAF[2], outer + SEAT)
            third = reach / 3.0
            parts = []

            def box(name, x, wx, y0, y1, z0, z1):
                c = at + R @ np.array([x, side * 0.5 * (y0 + y1), 0.5 * (z0 + z1)])
                N[name] = {"kind": "box", "size": [wx, y1 - y0, z1 - z0], "round": 0.0, "transform": {"translate": c.tolist(), "rotate": euler(R)}}
                return name

            def rod(name, x, wx, r):
                c = at + R @ np.array([x, 0.0, 0.0])
                N[name] = {"kind": "cylinder", "radius": r, "height": wx, "transform": {"translate": c.tolist(), "rotate": euler(turn_to(d))}}
                return name

            pins = []
            for j, x in enumerate(spots):
                plates = [box(f"plate{j}", x, reach, BARREL + 0.001, BARREL + 0.001 + LEAF[1], low - 0.02, low + 0.02)]
                knuckles = [(x, third)] if own else [(x - third, third), (x + third, third)]
                for q, (kx, w) in enumerate(knuckles):
                    plates.append(box(f"tongue{j}{q}", kx, w - 2 * g, 0.0, BARREL + 0.002, low - 0.02, low + 0.02))
                    parts.append(rod(f"knuckle{j}{q}", kx, w - 2 * g, BARREL))
                N[f"area{j}"] = {"kind": "union", "children": plates}
                N[f"skin{j}"] = {"kind": "intersect", "children": [f"area{j}", top]}
                N[f"leaf{j}"] = {"kind": "subtract", "children": [f"skin{j}", bottom]}
                parts.append(f"leaf{j}")
                pins.append(rod(f"pin{j}", x, third + 0.002, 0.45 * BARREL + (0.00015 if own else 0.0)))
            if not own:
                N["half"] = {"kind": "union", "children": [*parts, *pins]}
            else:
                N["all"] = {"kind": "union", "children": parts}
                N["half"] = {"kind": "subtract", "children": ["all", *pins]}
            return self._field(key + str(own), N, "half")

        return half(True), half(False)

    # -- all of it -----------------------------------------------------------------------------------------------------
    def pieces(self) -> list[Piece]:
        for k, t in (*((k, p["t"]) for k, p in self.panels.items()), *((k, r["depth"]) for k, r in self.ribs.items())):
            least = THIN * 2.0 * float(self.regions[k].half[:2].max())
            if t < least:
                raise S.AssemblyError(f"{S.label(self.a, k)} is too thin for its size: it needs {1000 * least:.2f} mm at least, or split it")
        return self._pieces()

    def _pieces(self) -> list[Piece]:
        """Every solid to bake and where it goes. Panels that are off (pulled away) are left out, with their hinges and
        bolts; the ribs keep their holes."""
        one = np.eye(4)[None]
        out = []
        for k, p in self.panels.items():
            if p["off"]:
                continue
            at = self.swing(k)[None]
            out.append(Piece(k, k, "panel", self.solid(k), at, p["material"], thick=p["t"]))
            if p["hinge"] is not None:
                own, stays = self.hinge(k)
                out += [Piece(f"{k}.hinge", k, "hinge", own, at, "steel"), Piece(f"{k}.leaf", k, "leaf", stays, one, "steel")]
        out += [Piece(k, k, "rib", self.solid(k), one, r["material"], thick=r["depth"]) for k, r in self.ribs.items()]
        kinds: dict[tuple, list] = {}
        for b in self.a["bolts"]:
            h = self.held[b["id"]]
            if h["panel"] and self.panels[h["panel"]]["off"]:
                continue
            kinds.setdefault((b["size"], b["head"], b["sink"], self.bolt_length(b)), []).append(b)
        for (size, head, sink, length), some in kinds.items():
            M = []
            for b in some:
                h = self.held[b["id"]]
                m = place(turn_to(h["n"]), h["at"])
                M.append(self.swing(h["panel"]) @ m if h["panel"] else m)
            out.append(Piece(f"bolt.{size}.{head}.{sink:g}.{length:g}", some[0]["id"], "bolt", self.bolt(size, head, sink, length),
                             np.stack(M), "steel", tuple(b["id"] for b in some)))
        return out


def whole(name: str, pieces: list[Piece], mark: str = "") -> FieldModel:
    """All the pieces as one field, each panel and rib a physical part of its own (``Panel 1`` is ``p1``): what the nodes
    after it, exports and simulations read."""
    if not pieces:
        raise FieldError("no parts yet: draw a panel or a rib")
    nodes: dict = {}
    tags: dict = {}
    kids = []
    for p in pieces:
        own = p.field._nodes
        ren = {k: f"{name}:{p.key}/{k}" for k in own}
        for k, n in own.items():
            n = dict(n)
            for q in ("child", "owner"):
                if q in n:
                    n[q] = ren[n[q]]
            if "children" in n:
                n["children"] = [ren[c] for c in n["children"]]
            nodes[ren[k]] = n
        top = f"{name}:{p.key}"
        turns = [[*map(float, m[:3, 3]), 1.0, *euler(m[:3, :3])] for m in p.places]
        if p.kind == "bolt":
            nodes[top] = {"kind": "scatter", "child": ren[p.field.root], "instances": turns}
        else:
            nodes[top] = {"kind": "union", "children": [ren[p.field.root]], "transform": {"translate": turns[0][:3], "rotate": turns[0][4:]}}
        if p.kind in ("panel", "rib"):
            tags[p.key] = {"material": p.material, "form": "shell" if p.kind == "panel" else "solid", "thickness": 0.0, "grain": [0.0, 0.0, 0.0], "root": top}
        kids.append(top)
    nodes[name] = {"kind": "union", "children": kids}
    if mark:  # what finds the pieces again once this field is moved, copied or joined (nodes.pieces_of)
        nodes[name]["assembly"] = mark
    return FieldModel(nodes, name, tags)
