# SPDX-License-Identifier: GPL-3.0-or-later
"""The field side of vehicles: finding the wheels in a model, measuring them and the body, and the field as the vehicle
stands at a moment: body moved, wheels turned and steered, tires pressed flat where they meet the ground.

A wheel is any part of the field (one shape, or a whole subtree such as a rim with spokes in a Field Radial) that nothing
above it bends, mirrors or repeats. The body is everything else, whatever it is made of, moved as one."""

from __future__ import annotations

import math
import re
from dataclasses import replace

import numpy as np

from ..fields import features as F
from ..fields.model import FieldError, FieldModel
from ..rig.solve import min_rot, to_euler
from .model import FORWARD, Shape, VehicleError, Wheel

WHEEL = re.compile(r"wheel|tire|tyre", re.I)
NOT_WHEEL = re.compile(r"wheel_?(house|well|arch|base|barrow)|steering|flywheel|spare|fender|guard", re.I)
TIRE = re.compile(r"tire|tyre|rubber", re.I)
RIGID = ("union", "intersect", "subtract", "groove")  # what may stand over a wheel
ROUND = ("cylinder", "torus", "cone", "sphere", "profile")
RAYS = 24


def _children(n: dict) -> list[str]:
    from splatchar.model.recipe import children_of

    return children_of(n)


def _frame(n: dict) -> tuple[np.ndarray, np.ndarray, float]:
    return F.frame(n)


class Tree:
    """A field's recipe with where every part sits: the turn, place and scale of all that stands above it."""

    def __init__(self, f: FieldModel):
        self.f = f
        self.r = f.recipe()
        self.nodes = self.r.nodes
        self.above: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        self.blocked: dict[str, str] = {}  # part -> the kind above it that bends, mirrors or repeats it
        self.order: list[str] = []
        self._walk(f.root, np.eye(3), np.zeros(3), 1.0, "")

    def _walk(self, k: str, R: np.ndarray, t: np.ndarray, s: float, why: str) -> None:
        if k in self.above:
            self.blocked.setdefault(k, "used twice")
            return
        self.above[k] = (R, t, s)
        self.order.append(k)
        if why:
            self.blocked[k] = why
        n = self.nodes[k]
        kids = _children(n)
        if not kids:
            return
        R1, t1, s1 = _frame(n)
        if not why and n["kind"] not in RIGID:
            why = {"mirror": "mirrored", "array": "repeated", "radial": "repeated", "scatter": "repeated"}.get(n["kind"], f"inside a {n['kind']}")
        for c in kids:
            self._walk(c, R @ R1, t + s * (R @ t1), s * s1, why)

    def check(self, k: str) -> None:
        if k not in self.above:
            raise VehicleError(f"there is no part {k!r} in the field (renamed or deleted upstream?)")
        why = self.blocked.get(k)
        if why:
            how = "make each wheel a part of its own" if why in ("mirrored", "repeated", "used twice") else "wire it in after that"
            raise VehicleError(f"{k} can't turn by itself: it is {why}. For a wheel, {how}")

    def distance(self, k: str, p: np.ndarray) -> np.ndarray:
        """Distance to part ``k`` alone, from points in the field."""
        R, t, s = self.above[k]
        return self.r.evaluate((np.asarray(p, np.float64) - t) @ R / s, k)[0] * s

    def box(self, k: str) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = (np.asarray(v, np.float64) for v in self.r._node_bounds(k))
        R, t, s = self.above[k]
        c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        w = s * c @ R.T + t
        return w.min(0), w.max(0)

    def under(self, k: str) -> list[str]:
        out, todo = [], [k]
        while todo:
            a = todo.pop()
            out.append(a)
            todo += _children(self.nodes[a])
        return out


# -- finding them ----------------------------------------------------------------------------------------------
def find_wheels(f: FieldModel) -> list[str]:
    """The parts that are wheels: those called wheel or tire (the topmost part with the name), or failing that the round
    shapes lying on their side whose foot is where the model's foot is."""
    tr = Tree(f)
    named, inside = [], set()
    for k in tr.order:
        if k == f.root or k in inside or k in tr.blocked:
            continue
        n = tr.nodes[k]
        if WHEEL.search(k) and not NOT_WHEEL.search(k):
            if _children(n) and len([c for c in _children(n) if WHEEL.search(c) and not NOT_WHEEL.search(c)]) > 1 and _apart(tr, _children(n)):
                continue  # a part that holds several wheels: they are inside
            named.append(k)
            inside |= set(tr.under(k))
    if named:
        return _whole(tr, named)
    lo, hi = tr.box(f.root)
    out = []
    for k in tr.order:
        n = tr.nodes[k]
        if n["kind"] not in ROUND or k in tr.blocked or (n["kind"] == "profile" and n.get("mode") != "revolve"):
            continue
        R = tr.above[k][0] @ _frame(n)[0]
        a = R[:, 2]
        if abs(a[2]) > 0.1 and n["kind"] != "sphere":
            continue
        b0, b1 = tr.box(k)
        r = 0.5 * (b1[2] - b0[2])
        across = float(np.abs(a[:2]) @ (b1 - b0)[:2])
        if n["kind"] == "sphere" or across > 3.0 * r or r > 0.6 * (hi[2] - lo[2]) + 1e-9 and len(tr.order) > 2:
            continue
        if b0[2] - lo[2] < 0.15 * r:
            out.append(k)
    return out


def _whole(tr: Tree, named: list[str]) -> list[str]:
    """One name per wheel: of parts round one middle (a tire and its rim under two names) the largest stands for all."""
    got: list[tuple[str, np.ndarray, float]] = []
    for k in named:
        lo, hi = tr.box(k)
        got.append((k, 0.5 * (lo + hi), 0.5 * float(hi[2] - lo[2])))
    got.sort(key=lambda g: -g[2])
    out: list[tuple[str, np.ndarray, float]] = []
    for g in got:
        if not any(np.linalg.norm(g[1] - o[1]) < 0.5 * o[2] for o in out):
            out.append(g)
    keep = {g[0] for g in out}
    return [k for k in named if k in keep]


def _apart(tr: Tree, parts: list[str]) -> bool:
    mid = [0.5 * sum(tr.box(c)) for c in parts if WHEEL.search(c)]
    size = [0.5 * float(tr.box(c)[1][2] - tr.box(c)[0][2]) for c in parts if WHEEL.search(c)]
    return any(np.linalg.norm(a - b) > min(s, t) for i, (a, s) in enumerate(zip(mid, size, strict=True))
               for b, t in list(zip(mid, size, strict=True))[i + 1 :])  # fmt: skip


def companions(f: FieldModel, wheels: list[Wheel]) -> list[Wheel]:
    """The wheels with the other wheel-named parts round the same middle added to them."""
    tr = Tree(f)
    have = {p for w in wheels for p in (w.part, *w.more)}
    taken = {k for p in have if p in tr.above for k in tr.under(p)}
    out = []
    boxes = {w.part: tr.box(w.part) for w in wheels}
    for w in wheels:
        lo, hi = boxes[w.part]
        c, r = 0.5 * (lo + hi), 0.5 * float(hi[2] - lo[2])
        more = list(w.more)
        for k in tr.order:
            if k in taken or k in tr.blocked or k == f.root or not WHEEL.search(k) or NOT_WHEEL.search(k):
                continue
            if set(tr.under(k)) & taken:
                continue
            a, b = tr.box(k)
            if np.linalg.norm(0.5 * (a + b) - c) < 0.5 * r and 0.5 * float(b[2] - a[2]) <= 1.01 * r:
                more.append(k)
                taken |= set(tr.under(k))
        out.append(replace(w, more=more))
    return out


def _tire_of(tr: Tree, w: Wheel) -> str:
    """The part of a wheel that gives way: the one named, one called tire, else the outermost shape that is not a spoke."""
    if w.tire:
        if w.tire not in tr.above:
            raise VehicleError(f"wheel {w.part}: there is no part {w.tire!r} to be its tire")
        return w.tire
    parts = [k for p in (w.part, *w.more) for k in tr.under(p)]
    for k in parts:
        if TIRE.search(k) and k not in tr.blocked:
            return k
    return w.part


# -- measuring --------------------------------------------------------------------------------------------------
def forward_frame(tr: Tree, wheels: list[Wheel], forward: str) -> np.ndarray:
    """The vehicle's own axes in the field: columns are forward, left and up."""
    if forward not in FORWARD:
        raise VehicleError(f"Forward Axis must be one of {', '.join(FORWARD)}")
    said = forward != "auto"
    if not said:
        x = y = 0.0
        for w in wheels:
            lo, hi = tr.box(w.part)
            x, y = x + hi[0] - lo[0], y + hi[1] - lo[1]
        forward = "+X" if x > y * 1.02 else "-Y"  # a wheel is thinnest along its axle; ready models look towards -Y
        if abs(x - y) <= 0.02 * max(x, y):  # wheels as thick as they are tall: along the way they stand apart most
            mid = np.array([0.5 * sum(tr.box(w.part)) for w in wheels])
            forward = "+X" if np.ptp(mid[:, 0]) >= np.ptp(mid[:, 1]) else "-Y"
    s = 1.0 if forward[0] == "+" else -1.0
    f = np.array([s, 0.0, 0.0]) if forward[1] == "X" else np.array([0.0, s, 0.0])
    a = _axle_way(tr, wheels)
    if a is not None:  # the model stands at an angle: that way, the end of it nearest the axis chosen
        g = np.array([math.sin(a), -math.cos(a), 0.0])
        g = g if not said or g @ f >= 0 else -g
        f = g if not said or g @ f > math.cos(math.radians(50.0)) else f
    up = np.array([0.0, 0.0, 1.0])
    return np.stack([f, np.cross(up, f), up], axis=1)


def _axle_way(tr: Tree, wheels: list[Wheel]) -> float | None:
    """The way the axles lie seen from above, radians from X, when they agree and that is neither along X nor along Y."""
    a = np.arange(90) * (np.pi / 90)
    way = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
    got = []
    for w in wheels:
        lo, hi = tr.box(w.part)
        c = np.broadcast_to(0.5 * (lo + hi), way.shape)
        big = 0.6 * float(np.linalg.norm(hi - lo))
        across = np.sum([_outline(lambda p, k=w.part: tr.distance(k, p), c, s * way, big) for s in (1.0, -1.0)], axis=0)
        thin = across < 1.05 * max(float(across.min()), 1e-9)
        got.append(np.exp(2j * a[thin]).mean())
    turn = np.array(got) / np.maximum(np.abs(got), 1e-9)
    mean = turn.mean()
    if abs(mean) < 1e-9 or np.abs(np.angle(turn / mean)).max() > math.radians(6.0):
        return None
    out = 0.5 * float(np.angle(mean))  # -90 to 90 degrees
    off = (out + math.pi / 4) % (math.pi / 2) - math.pi / 4
    if abs(off) < math.radians(1.5):
        return None
    return out if out > -math.pi / 4 else out + math.pi


def _outline(dist, p: np.ndarray, way: np.ndarray, reach: float) -> np.ndarray:
    """How far along ``way`` (rows, unit) from points ``p`` the outside of a solid is, looking back in from ``reach``
    (0 where there is none)."""
    t = np.full(len(p), reach)
    live = np.ones(len(p), bool)
    for _ in range(80):
        if not live.any():
            break
        d = dist(p[live] + t[live, None] * way[live])
        t[live] -= np.maximum(0.9 * d, 1e-5 * reach) * (d > 1e-5 * reach)
        done = d <= 1e-5 * reach
        idx = np.flatnonzero(live)
        live[idx[done]] = False
        live &= t > 0
    return np.maximum(t, 0.0)


def _measure_wheel(tr: Tree, parts: list[str], fr: np.ndarray) -> tuple[np.ndarray, float, float]:
    """(middle in the vehicle's axes, radius, width) of a wheel, from its solid (boxes round spokes are too large)."""
    boxes = [tr.box(k) for k in parts]
    lo, hi = np.min([b[0] for b in boxes], 0), np.max([b[1] for b in boxes], 0)
    c = 0.5 * (lo + hi)

    def dist(p):
        return np.min([tr.distance(k, p) for k in parts], 0)

    f, left, up = fr.T
    for _ in range(2):  # the second time round the found middle
        big = 0.6 * float(np.linalg.norm(hi - lo))
        a = np.linspace(0, 2 * np.pi, RAYS, endpoint=False)
        way = np.cos(a)[:, None] * f + np.sin(a)[:, None] * up
        wide = 0.5 * float(np.abs(left) @ (hi - lo))
        off = np.linspace(-0.9, 0.9, 7) * wide
        P = (c + off[:, None] * left)[:, None, :] + 0.0 * way[None]
        r = _outline(dist, P.reshape(-1, 3), np.repeat(way[None], 7, 0).reshape(-1, 3), big).reshape(7, RAYS).max(0)
        sol = np.linalg.lstsq(2.0 * np.stack([r * np.cos(a), r * np.sin(a)], 1), r**2 - np.mean(r**2), rcond=None)[0]
        c = c + sol[0] * f + sol[1] * up
    radius = float(np.median(r))
    if radius <= 0:
        raise VehicleError(f"wheel {parts[0]}: it has no solid to roll on")
    rr = np.array([0.45, 0.7, 0.85, 0.94]) * radius
    q = (c + (rr[:, None, None] * way[None])).reshape(-1, 3)
    side = []
    for s in (1.0, -1.0):
        d = _outline(dist, q, np.broadcast_to(s * left, q.shape), 1.2 * wide + 0.05 * radius)
        side.append(float(d.max()))
    c = c + 0.5 * (side[0] - side[1]) * left
    return fr.T @ c, radius, max(side[0] + side[1], 0.02 * radius)


def _rim(tr: Tree, w: Wheel, tire: str, fr: np.ndarray, hub: np.ndarray, radius: float) -> float:
    """How far from the middle a tire can be pressed in: to the rest of the wheel under it."""
    if tire == w.part and not w.more:
        return 0.7 * radius
    n = tr.nodes[tire]
    if n["kind"] == "torus":
        s = tr.above[tire][2] * _frame(n)[2]
        return float(np.clip(s * (float(n["major"]) - 0.6 * float(n["minor"])), 0.3 * radius, 0.92 * radius))
    return 0.8 * radius


def without(f: FieldModel, gone: set[str]) -> FieldModel | None:
    """The field with those parts left out (None when nothing is left)."""
    nodes = f.nodes

    def keep(k: str) -> bool:
        if k in gone:
            return False
        n = nodes[k]
        if "children" in n and n["kind"] in RIGID:
            kids = n["children"]
            left = [c for c in kids if keep(c)]
            if n["kind"] in ("subtract", "groove") and kids[0] not in left:
                return False
            if not left:
                return False
            if len(left) < len(kids):
                n["children"] = left
                if len(left) == 1 or n["kind"] == "groove":
                    n = nodes[k] = {"kind": "union", "children": left, **({"transform": n["transform"]} if "transform" in n else {})}
        return True

    if not keep(f.root):
        return None
    return FieldModel(nodes, f.root)


def measure(f: FieldModel, wheels: list[Wheel], forward: str, bar: tuple[str, ...] = ()) -> tuple[Shape, list[Wheel]]:
    """(the vehicle's shape at rest, its wheels with their tires named)."""
    tr = Tree(f)
    for w in wheels:
        for k in (w.part, *w.more):
            tr.check(k)
    for k in bar:
        tr.check(k)
    fr = forward_frame(tr, wheels, forward)
    hubs, radii, widths, rims, named = [], [], [], [], []
    for w in wheels:
        c, r, wide = _measure_wheel(tr, [w.part, *w.more], fr)
        tire = _tire_of(tr, w)
        named.append(replace(w, tire=tire))
        hubs.append(c)
        radii.append(r)
        widths.append(wide)
        rims.append(_rim(tr, w, tire, fr, c, r))
    body = without(f, {p for w in wheels for p in (w.part, *w.more)} | set(bar))
    hub, rad = np.array(hubs), np.array(radii)
    if body is None:  # wheels alone: a light frame between them
        lo, hi = hub.min(0) - 0.2 * rad.max(), hub.max(0) + 0.2 * rad.max()
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        pts, cell = np.vstack([corners, hub]), float(np.prod(hi - lo)) / (8 + len(hub))
        surface = np.zeros((0, 3))
    else:
        pts, cell, surface, lo, hi = _solid(body, fr)
    com = pts.mean(0)
    q = pts - com
    I = (np.eye(3) * (q * q).sum() - q.T @ q) / len(q) + np.eye(3) * (0.02 * float(np.max(hi - lo))) ** 2
    return Shape(fr, hub, rad, np.array(widths), np.array(rims), float(cell * len(pts)), com, I, surface, lo, hi), named


def _solid(body: FieldModel, fr: np.ndarray, cells: int = 28):
    lo, hi = body.bounds()
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        raise VehicleError("its body has no end (a half space?): a vehicle needs a solid of its own size")
    size = np.maximum(hi - lo, 1e-9)
    h = float(size.max()) / cells
    n = np.maximum(np.ceil(size / h).astype(int), 1)
    step = size / n
    ax = [lo[i] + (np.arange(n[i]) + 0.5) * step[i] for i in range(3)]
    g = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    d = body.distance(g)
    inside = d < 0.25 * h  # (a plate thinner than a cell still counts)
    pts = g[inside] if inside.any() else g[[int(np.argmin(d))]]
    share = np.clip(0.5 - d[inside] / h, 0.0, 1.0).mean() if inside.any() else 0.1
    skin = g[np.abs(d) < h]
    if len(skin):
        for _ in range(3):  # onto the surface
            skin = skin - body.distance(skin)[:, None] * body.gradient(skin)
        way = _ways()
        far = np.unique(np.argmax(skin @ way.T, axis=0))
        skin = skin[far]
    w = pts @ fr
    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]) @ fr
    return w, float(np.prod(step)) * float(share), skin @ fr, c.min(0), c.max(0)


def _ways(n: int = 60) -> np.ndarray:
    k = np.arange(n) + 0.5
    z = 1 - 2 * k / n
    a = np.pi * (1 + 5**0.5) * k
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(a), r * np.sin(a), z], 1)


# -- posing -----------------------------------------------------------------------------------------------------
def _put(R: np.ndarray, t: np.ndarray) -> dict:
    return {"translate": [float(v) for v in t], "rotate": to_euler(R)}


def _between(tr: Tree, part: str, R: np.ndarray, t: np.ndarray) -> dict:
    """The transform to put right above ``part`` so that it moves by (R, t) as seen in the field."""
    A, a, s = tr.above[part]
    return _put(A.T @ R @ A, A.T @ (R @ a + t - a) / s)


def pressed(child: str, name: str, radius: float, width: float, high: float, press: float, bulge: float, up, rim: float = 0.0,
            edge: tuple | None = None) -> dict[str, dict]:
    """Parts that press a tire flat: ``child`` is upright round the origin with Z up and its axle along Y; its foot is cut off
    ``high`` below its middle, square to ``up``, and what was there (``press`` of it) goes out to the sides. ``edge``: (way, distance) of
    a second cut."""
    r, w = radius, 0.5 * width
    out: dict[str, dict] = {}
    top = child
    if bulge > 0.0:
        move = bulge * min(0.45 * press, 0.2 * w)
        # (dying away towards the rim, which keeps its shape)
        off = [[0.0, float(move * (5.0, 0.3, 0.0, 0.0)[z] * (0.0, 1.0, 1.0, 0.0)[x] * (-1.0, -0.6, 0.6, 1.0)[y]), 0.0]
               for z in range(4) for y in range(4) for x in range(4)]  # fmt: skip
        out[f"{name}:bulge"] = {"kind": "deform", "child": child, "op": "lattice", "counts": [4, 4, 4], "offsets": off,
                                "lo": [-1.15 * r, -1.6 * w, -1.05 * r], "hi": [1.15 * r, 1.6 * w, -0.4 * rim]}  # fmt: skip
        top = f"{name}:bulge"
    n = np.asarray(up, np.float64)
    out[f"{name}:ground"] = {"kind": "halfspace", "normal": [float(-v) for v in n], "offset": float(high)}
    out[f"{name}:foot"] = {"kind": "intersect", "children": [top, f"{name}:ground"]}
    if edge is not None:
        out[f"{name}:edge"] = {"kind": "halfspace", "normal": [float(-v) for v in edge[0]], "offset": float(edge[1])}
        out[f"{name}:foot"]["children"].append(f"{name}:edge")
    return out


def posed(f: FieldModel, node_id: str, body: tuple[np.ndarray, np.ndarray], moves: dict[str, tuple[np.ndarray, np.ndarray]],
          tires: dict[str, dict], gives: dict[str, dict] | None = None) -> FieldModel:  # fmt: skip
    """``f`` as the vehicle stands: the whole moved by ``body`` (R, t), and each part of ``moves`` by its own (R, t), both
    from where the field was modelled. ``tires``: part -> {"owner": the moved part it belongs to, "middle" and "axle" of the
    wheel as it stands, "ground": the ground's way up there, "radius", "width", "high": from its middle to the
    ground, "press": how much of it that takes away, "bulge", "rim": the radius that keeps its shape, "edge": a second flat (its way up, how
    far below the middle)}. ``gives``: part of ``moves`` -> {"stretch": (its fixed end, the way along it, factor)} or {"bend": (middle, the
    way along it, half its length, the way up, how far its middle goes that way)}, as it was modelled."""
    tr = Tree(f)
    nodes, tags = f.nodes, f.tags
    B, b = body
    new: dict[str, dict] = {}
    into: dict[str, str] = {}
    held = {k: p for p in sorted(moves, key=lambda p: len(tr.under(p)), reverse=True) for k in tr.under(p) if k != p}  # by the innermost
    for part, (R, t) in moves.items():
        if part in held:  # it sits in a part that moves itself (a wheel in its axle): only what is left over
            Ro, to = moves[held[part]]
            R, t = B @ Ro.T @ R, B @ Ro.T @ (t - to) + b
        name = f"{part}:moved"
        new[name] = {"kind": "union", "children": [part], "transform": _between(tr, part, B.T @ R, B.T @ (t - b))}
        into[part] = name
    for part, q in (gives or {}).items():
        A, a, k = tr.above[part]
        name = f"{part}:give"
        if "stretch" in q:
            at, way, factor = q["stretch"]
            Q = min_rot(np.array([0.0, 0.0, 1.0]), way)
            deform = {"kind": "deform", "child": f"{name}:in", "op": "stretch", "axis": 2, "factor": float(factor)}
        else:
            at, way, half, up, rise = q["bend"]
            up = up - (up @ way) * way
            up /= np.linalg.norm(up)
            Q = np.stack([way, np.cross(up, way), up], 1)
            off = [[0.0, 0.0, 2.0 * float(rise) if x == 1 else 0.0] for _z in range(2) for _y in range(2) for x in range(3)]
            deform = {"kind": "deform", "child": f"{name}:in", "op": "lattice", "counts": [3, 2, 2], "offsets": off,
                      "lo": [-half] * 3, "hi": [half] * 3}  # fmt: skip
        new[f"{name}:in"] = {"kind": "union", "children": [part], "transform": {**_put(Q.T @ A, Q.T @ (a - at)), "scale": float(k)}}
        new[f"{name}:bent"] = deform
        new[name] = {"kind": "union", "children": [f"{name}:bent"],
                     "transform": {**_put(A.T @ Q, A.T @ (at - a) / k), "scale": 1.0 / float(k)}}  # fmt: skip
        new[f"{part}:moved"]["children"] = [name]
    for part, q in tires.items():
        if q["press"] <= 0.0 or part in tr.blocked:
            continue
        ax, up, mid = q["axle"], q["ground"], q["middle"]
        fw = np.cross(ax, up)
        fw /= np.linalg.norm(fw)
        Q = np.stack([fw, ax, np.cross(fw, ax)], 1)  # upright at the wheel: its axle along Y, the ground below
        Ro, to = moves[q["owner"]]
        A, a, k = tr.above[part]
        name = f"{part}:tire"
        new[f"{name}:in"] = {"kind": "union", "children": [part],
                             "transform": {**_put(Q.T @ Ro @ A, Q.T @ (Ro @ a + to - mid)), "scale": float(k)}}  # fmt: skip
        new |= pressed(f"{name}:in", name, q["radius"], q["width"], q["high"], q["press"], q["bulge"], Q.T @ up, q["rim"],
                       (Q.T @ q["edge"][0], q["edge"][1]) if "edge" in q else None)
        # and back, so that what stands above the part puts it where it was
        new[name] = {"kind": "union", "children": [f"{name}:foot"],
                     "transform": {**_put(A.T @ Ro.T @ Q, A.T @ (Ro.T @ (mid - to) - a) / k), "scale": 1.0 / float(k)}}  # fmt: skip
        if part in moves:
            new[f"{part}:moved"]["children"] = [name]
        else:
            into[part] = name
    for n in list(nodes.values()):
        if "children" in n:
            n["children"] = [into.get(c, c) for c in n["children"]]
        if n.get("child") in into:
            n["child"] = into[n["child"]]
    nodes.update(new)
    for tag in tags.values():
        tag["root"] = into.get(tag["root"], tag["root"])
    root = into.get(f.root, f.root)
    nodes[node_id] = {"kind": "union", "children": [root], "transform": _put(B, b)}
    from splatchar.model.recipe import RecipeError, check_node

    try:
        for k in (*new, node_id):
            check_node(k, nodes[k], nodes)
    except RecipeError as e:
        raise FieldError(str(e)) from None
    return FieldModel(nodes, node_id, tags)
