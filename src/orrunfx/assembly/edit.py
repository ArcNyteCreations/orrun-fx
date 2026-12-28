# SPDX-License-Identifier: GPL-3.0-or-later
"""The Parts tools as plain functions on an assembly: draw, split, bolt, rib, hinge, mirror, move. Each takes the hull and
the data and changes the data it is given; the commands (``commands.py``) and the view's tools share them, so a script and
a mouse make the same parts."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from ..fields.model import FieldModel
from . import spec as S
from .build import Build, layers, normals, on_hull, turn_to

SPACING = 0.085  # m between the bolts round a panel
SNAP = 0.03  # m: how near an edge pulls
RIB_W = 0.05


def drop(hull: FieldModel, x, way, steps: int = 40) -> np.ndarray:
    """Points moved along the one direction ``way`` until they lie on the hull; the nearest hull point where that line
    misses it."""
    x = np.array(x, float).reshape(-1, 3)
    start, way = x.copy(), np.asarray(way, float) / np.linalg.norm(way)
    for _ in range(steps):
        d = hull.distance(x)
        if np.max(np.abs(d)) < 1e-8:
            return x
        slope = normals(hull, x) @ way
        x = x - np.clip(d / np.where(np.abs(slope) < 0.2, 0.2 * np.where(slope < 0, -1, 1), slope), -0.5, 0.5)[:, None] * way
    off = np.abs(hull.distance(x)) > 1e-5
    if off.any():
        x[off] = on_hull(hull, start[off], 40)
    return x


def onto(hull: FieldModel, x, planes: list[tuple]) -> np.ndarray:
    """One point moved onto the hull and the given planes (normal, a point of it)."""
    x = np.array(x, float)
    for _ in range(60):
        was = x
        for m, at in planes:
            x = x - ((x - at) @ m) * m
        x = on_hull(hull, x, 2)[0]
        if np.linalg.norm(x - was) < 1e-9:
            break
    return x


def nearest_edge(b: Build, x, keys=None, within: float = np.inf, but: str = "") -> tuple[str, int, float] | None:
    """(panel, edge, distance) of the outline edge nearest a point of the hull."""
    best = None
    x = np.asarray(x, float)
    for k in keys if keys is not None else b.panels:
        if k == but:
            continue
        pts = np.asarray(b.panels[k]["corners"], float)
        q = np.roll(pts, -1, 0)
        t = np.clip(((x - pts) * (q - pts)).sum(1) / ((q - pts) ** 2).sum(1), 0, 1)
        n = normals(b.hull, x)[0]  # across the surface: a chord runs under a curved one
        off = x - pts - t[:, None] * (q - pts)
        d = np.linalg.norm(off - (off @ n)[:, None] * n, axis=1)
        i = int(np.argmin(d))
        if d[i] <= within and (best is None or d[i] < best[2]):
            best = (k, i, float(d[i]))
    return best


def plane(b: Build, key: str, edge: int) -> tuple[np.ndarray, np.ndarray]:
    """An edge's plane before the gap: (outward normal, a point of it)."""
    g = b.regions[key]
    return g.m[edge], g.m[edge] * (g.c[edge] + 0.5 * b.a["gap"])


@dataclass
class Frame:
    """The drawing plane where a tool started: a point on the hull, the outward normal and the two ways to go."""

    at: np.ndarray
    n: np.ndarray
    x: np.ndarray
    y: np.ndarray


def frame(b: Build, at, x=None, turn: float = 0.0) -> Frame:
    """At a point of the hull: lined up with the nearest panel's nearest edge, else with ``x``, else with the world."""
    at = on_hull(b.hull, at)[0]
    n = normals(b.hull, at)[0]
    if x is None:
        near = nearest_edge(b, at, within=1.0)
        if near is not None:
            pts = np.asarray(b.panels[near[0]]["corners"], float)
            x = pts[1] - pts[0]
        else:
            x = np.eye(3)[min(range(3), key=lambda i: (round(abs(n[i]), 6), i))]
    R = turn_to(n, x)
    if turn:
        c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
        R = np.stack([c * R[:, 0] + s * R[:, 1], c * R[:, 1] - s * R[:, 0], n], 1)
    return Frame(at, n, R[:, 0], R[:, 1])


@dataclass
class Snapped:
    """A point the tools moved, the planes it was pulled onto and a word for each."""

    at: np.ndarray
    planes: list = field(default_factory=list)
    why: list[str] = field(default_factory=list)


def snap(b: Build, fr: Frame, at, within: float = SNAP, step: float = 0.0, but: str = "", ribs: bool = True) -> Snapped:
    """A point of the hull pulled onto what is near: a panel's edge, corner or edge middle, a rib's middle line, else the
    step. Each of the frame's two ways snaps on its own."""
    at = np.asarray(at, float)
    got: dict[int, tuple] = {}

    def offer(m, p, why, reach):
        ax = 0 if abs(m @ fr.x) > abs(m @ fr.y) else 1
        d = abs((at - p) @ m)
        if d <= reach and abs(m @ (fr.x, fr.y)[ax]) > 0.7 and (ax not in got or (reach, -d) > (got[ax][3], -got[ax][2])):
            got[ax] = (m, p, d, reach, why)

    if within > 0:
        for k, p in b.panels.items():
            if k == but:
                continue
            pts = np.asarray(p["corners"], float)
            if np.min(np.linalg.norm(pts - at, axis=1)) > within + 1.5 * np.max(np.linalg.norm(pts - np.roll(pts, 1, 0), axis=1)):
                continue
            for i in range(len(pts)):
                m, q = plane(b, k, i)
                offer(m, q, f"edge of {p['name'] or k}", within)
                a, c = pts[i], pts[(i + 1) % len(pts)]
                if abs((at - q) @ m) < within:  # along this edge: its middle
                    way = (c - a) / np.linalg.norm(c - a)
                    offer(way, 0.5 * (a + c), "middle of the edge", 0.4 * within)
        for k, r in b.ribs.items() if ribs else ():
            a, c = np.asarray(r["a"], float), np.asarray(r["b"], float)
            m = b.regions[k].m[0]
            offer(m, a, f"middle of {r['name'] or k}", 0.5 * within)
    out = Snapped(at)
    uv = [(at - fr.at) @ fr.x, (at - fr.at) @ fr.y]
    for ax, way in enumerate((fr.x, fr.y)):
        if ax in got:
            m, p, _, _, why = got[ax]
            out.planes.append((m, p))
            out.why.append(why)
        elif step > 0:
            to = step * round(uv[ax] / step)
            out.planes.append((way, fr.at + to * way))
            out.why.append("")
    if out.planes:
        out.at = onto(b.hull, at, out.planes)
    return out


def rectangle(b: Build, fr: Frame, start: Snapped, end: Snapped) -> np.ndarray:
    """The corners of a box drawn from one point of the hull to another, on the planes they were pulled onto."""
    u = [float((s.at - fr.at) @ fr.x) for s in (start, end)]
    v = [float((s.at - fr.at) @ fr.y) for s in (start, end)]
    if min(abs(u[1] - u[0]), abs(v[1] - v[0])) < max(2.5 * b.a["gap"], 0.002):
        raise S.AssemblyError("too small for a panel: drag further")
    corners = []
    for a, c in ((0, 0), (1, 0), (1, 1), (0, 1)):
        at = drop(b.hull, fr.at + u[a] * fr.x + v[c] * fr.y, fr.n)[0]
        on = [(m, p) for s, ax in (((start, end)[a], 0), ((start, end)[c], 1)) for m, p in s.planes if (abs(m @ fr.x) > abs(m @ fr.y)) == (ax == 0)]
        corners.append(onto(b.hull, at, on) if on else at)
    if (u[1] > u[0]) != (v[1] > v[0]):
        corners.reverse()
    return np.array(corners)


def add_panel(a: dict, corners, **settings) -> str:
    key = S.fresh_id(a, "panels")
    p = {"id": key, "name": settings.pop("name", "") or S.fresh_name(a, "panels"), "corners": np.asarray(corners, float).tolist(), **settings}
    a["panels"].append(S._panel(p))
    return key


def add_rib(a: dict, start, end, **settings) -> str:
    key = S.fresh_id(a, "ribs")
    a["ribs"].append(S._rib({"id": key, "name": settings.pop("name", "") or S.fresh_name(a, "ribs"),
                             "a": np.asarray(start, float).tolist(), "b": np.asarray(end, float).tolist(), **settings}))
    return key


def add_bolt(a: dict, at, **settings) -> str:
    key = S.fresh_id(a, "bolts")
    a["bolts"].append(S._bolt({"id": key, "at": np.asarray(at, float).tolist(), **settings}))
    return key


def remove(a: dict, key: str) -> None:
    """Takes a part out; a panel's own bolts go with it."""
    kind, x = S.find(a, key)
    a[kind].remove(x)


def remove_panel(b: Build, key: str) -> None:
    gone = {k for k, h in b.held.items() if h["panel"] == key}
    b.a["bolts"] = [x for x in b.a["bolts"] if x["id"] not in gone]
    remove(b.a, key)


def split(b: Build, key: str, at, way) -> tuple[str, str]:
    """Cut a panel in two along the direction ``way`` through a point of the hull. The two share the cut's plane, so the
    set gap opens between them. The first keeps the panel's id."""
    p = b.panels[key]
    at = on_hull(b.hull, at)[0]
    m = np.cross(way, normals(b.hull, at)[0])
    m /= np.linalg.norm(m)
    pts = np.asarray(p["corners"], float)
    s = (pts - at) @ m
    s[np.abs(s) < 1e-6 * max(1.0, float(np.abs(s).max()))] = 0.0  # a corner on the cut belongs to both halves
    two: list[list] = [[], []]
    from_edge: list[list[int]] = [[], []]  # the old edge each new edge lies on (-1: the cut)
    n = len(pts)
    for i in range(n):
        j = (i + 1) % n
        if s[i] == 0:
            for q, way_in in enumerate((s[j] < 0, s[j] > 0)):
                two[q].append(pts[i])
                from_edge[q].append(i if way_in else -1)
            continue
        q = 0 if s[i] < 0 else 1
        two[q].append(pts[i])
        from_edge[q].append(i)
        if s[i] * s[j] < 0:
            c = pts[i] + s[i] / (s[i] - s[j]) * (pts[j] - pts[i])
            em, ep = plane(b, key, i)
            c = onto(b.hull, c, [(m, at), (em, ep)])
            two[q].append(c)
            from_edge[q].append(-1)
            two[1 - q].append(c)
            from_edge[1 - q].append(i)
    if min(len(two[0]), len(two[1])) < 3:
        raise S.AssemblyError("the cut doesn't cross the panel")
    if min(np.max(np.abs((np.array(t) - at) @ m)) for t in two) < max(2.5 * b.a["gap"], 0.002):
        raise S.AssemblyError("too near the panel's edge to split")
    new = copy.deepcopy(p)
    for q, x in enumerate((p, new)):
        x["corners"] = [np.asarray(c, float).tolist() for c in two[q]]
        if x["hinge"] is not None:
            if p is x and x["hinge"]["edge"] not in from_edge[q] or x is new and new["hinge"]["edge"] not in from_edge[q]:
                x["hinge"], x["open"] = None, 0.0
            else:
                x["hinge"]["edge"] = from_edge[q].index(x["hinge"]["edge"])
    new["id"], new["name"] = S.fresh_id(b.a, "panels"), S.fresh_name(b.a, "panels")
    if new["hinge"] is not None and new["hinge"]["with"] in b.panels:  # double doors: the half on the hinge stays the partner's
        b.panels[new["hinge"]["with"]]["hinge"]["with"] = new["id"]
    b.a["panels"].append(new)
    return key, new["id"]


def ring(b: Build, key: str, spacing: float = SPACING, count: int = 0, edges=None, size: str = "M6", head: str = "countersunk",
         sink: float = 0.0, everywhere: bool = False) -> list[str]:
    """Bolts round a panel, set in from its edge, wherever a rib is behind. ``count``: so many along each edge in place of
    the ``spacing``. ``edges``: only along these (part of the ring)."""
    p, g, hull = b.panels[key], b.regions[key], b.hull
    s = S.SIZES[size]
    d = 0.001 * s.d
    e = max(2.4 * d, 0.55 * p["corner"] + d, 0.0006 * max(s.sunk[0], s.hexagon[0]) + p["edge"])
    n = len(g.m)
    ins = [(g.m[i], g.m[i] * (g.c[i] - e)) for i in range(n)]
    pts = np.asarray(p["corners"], float)
    inset = [onto(hull, pts[i], [ins[i - 1], ins[i]]) for i in range(n)]
    if np.any(g.depth(np.array(inset)) < 0.5 * e):
        raise S.AssemblyError(f"{p['name'] or key} is too narrow for {size} bolts round it")
    spots = []
    for i in range(n):
        if edges is not None and i not in edges:
            continue
        a, c = inset[i], inset[(i + 1) % n]
        k = max(1, count - 1 if count else round(np.linalg.norm(c - a) / spacing))
        last = edges is not None and (i + 1) % n not in edges
        spots += [onto(hull, a + j / k * (c - a), [ins[i]]) for j in range(k + (1 if last else 0))]
    spots = np.array(spots)
    behind = np.zeros(len(spots), bool)
    for r in b.ribs:
        behind |= b.regions[r].depth(spots) > 0.5 * d + 0.001
    taken = [np.asarray(x["at"], float) for x in b.a["bolts"]]
    out = []
    for x, ok in zip(spots, behind, strict=True):
        if (ok or everywhere) and all(np.linalg.norm(x - t) > 3.3 * d for t in taken):
            out.append(add_bolt(b.a, x, size=size, head=head, sink=sink))
            taken.append(x)
    if not out and not everywhere and not behind.any():
        raise S.AssemblyError(f"nothing is behind {p['name'] or key} to bolt it to: put a rib there first")
    return out


def ribs_behind(b: Build, keys=None, w: float = RIB_W, depth: float = 0.012, material: str = "steel") -> list[str]:
    """A rib behind every seam and outer edge of the panels (all of them, or ``keys``) that has none yet."""
    out = []
    for k in keys or list(b.panels):
        pts = np.asarray(b.panels[k]["corners"], float)
        for i in range(len(pts)):
            a, c = pts[i], pts[(i + 1) % len(pts)]
            line = on_hull(b.hull, a + np.linspace(0.05, 0.95, 9)[:, None] * (c - a))
            if b.ribs and np.all(np.max([b.regions[r].depth(line) - 0.3 * min(w, b.ribs[r]["w"]) for r in b.ribs], 0) > 0):
                continue
            way = 0.5 * w * (c - a) / np.linalg.norm(c - a)  # past the corner, so the ribs that meet there join
            r = add_rib(b.a, on_hull(b.hull, a - way)[0], on_hull(b.hull, c + way)[0], w=w, depth=depth, material=material)
            b = Build(b.hull, b.a)  # the next edge sees it
            out.append(r)
    return out


def set_hinge(b: Build, key: str, edge: int | None, limit: float = 110.0) -> None:
    """Hang a panel on one of its edges (None: take the hinge off). A curved edge is refused, with the reason."""
    p = b.panels[key]
    if edge is None:
        p["hinge"], p["open"] = None, 0.0
        return
    b.axis(key, edge)
    p["hinge"] = {"edge": int(edge), "limit": float(limit), "with": (p["hinge"] or {}).get("with", "")}
    held = {k for k, h in b.held.items() if h["panel"] == key}
    b.a["bolts"] = [x for x in b.a["bolts"] if x["id"] not in held]  # bolts would hold it shut


def sharing(b: Build, key: str, edge: int) -> list[tuple[str, int]]:
    """The other panels' edges that lie on this edge's plane, beside it."""
    m, at = plane(b, key, edge)
    pts = np.asarray(b.panels[key]["corners"], float)
    a, c = pts[edge], pts[(edge + 1) % len(pts)]
    way = (c - a) / np.linalg.norm(c - a)
    out = []
    for k, p in b.panels.items():
        if k == key:
            continue
        q = np.asarray(p["corners"], float)
        for i in range(len(q)):
            u, w = q[i], q[(i + 1) % len(q)]
            lo, hi = sorted(((u - a) @ way, (w - a) @ way))
            if max(abs((u - at) @ m), abs((w - at) @ m)) < 2e-4 and b.regions[k].m[i] @ m < -0.99 and min(hi, np.linalg.norm(c - a)) - max(lo, 0.0) > 1e-3 \
                    and np.linalg.norm(0.5 * (u + w) - 0.5 * (a + c)) < np.linalg.norm(c - a) + np.linalg.norm(w - u):
                out.append((k, i))
    return out


def move_edge(b: Build, key: str, edge: int, to, alone: bool = False) -> None:
    """Move an edge to go through ``to`` (a point of the hull). Panels that share the seam follow, so the gap stays, unless
    ``alone``."""
    to = on_hull(b.hull, to)[0]
    m, _ = plane(b, key, edge)
    for k, i in [(key, edge), *([] if alone else sharing(b, key, edge))]:
        p, n = b.panels[k], len(b.panels[k]["corners"])
        pts = np.asarray(p["corners"], float)
        for j, side in ((i, (i - 1) % n), ((i + 1) % n, (i + 1) % n)):  # each end slides along the edge beside it
            pts[j] = onto(b.hull, pts[j], [(m, to), plane(b, k, side)])
        p["corners"] = pts.tolist()


def align(b: Build, key: str, edge: int, m, at) -> None:
    """Put an edge onto a plane (a neighbour's), its ends sliding along the edges beside it."""
    p, n = b.panels[key], len(b.panels[key]["corners"])
    pts = np.asarray(p["corners"], float)
    for j, side in ((edge, (edge - 1) % n), ((edge + 1) % n, (edge + 1) % n)):
        pts[j] = onto(b.hull, pts[j], [(m, at), plane(b, key, side)])
    p["corners"] = pts.tolist()


def mirror(b: Build, keys, point, normal) -> list[str]:
    """Copies of parts on the other side of a plane, on the hull there. A copied panel's bolts come along."""
    a, m = b.a, np.asarray(normal, float) / np.linalg.norm(normal)
    point = np.asarray(point, float)

    def over(x):
        x = np.asarray(x, float).reshape(-1, 3)
        return on_hull(b.hull, x - 2.0 * ((x - point) @ m)[:, None] * m)

    keys = list(keys)
    keys += [k for k, h in b.held.items() if h["panel"] in keys and k not in keys]
    out = []
    for k in keys:
        kind, x = S.find(a, k)
        new = copy.deepcopy(x)
        new["id"] = S.fresh_id(a, kind)
        if kind == "panels":
            new["name"] = S.fresh_name(a, kind)
            n = len(x["corners"])
            new["corners"] = over(x["corners"])[::-1].tolist()  # still counter-clockwise from outside
            if new["hinge"] is not None:
                new["hinge"]["edge"] = (n - 2 - new["hinge"]["edge"]) % n
        elif kind == "ribs":
            new["name"] = S.fresh_name(a, kind)
            new["a"], new["b"] = (over(x[e])[0].tolist() for e in ("a", "b"))
        else:
            new["at"] = over(x["at"])[0].tolist()
        a[kind].append(new)
        out.append(new["id"])
    twin = dict(zip(keys, out, strict=True))
    for k in out:  # double doors copied together stay a pair
        h = S.find(a, k)[1].get("hinge")
        if h:
            h["with"] = twin.get(h["with"], "")
    return out


def together(b: Build, key: str, other: str) -> None:
    """Two hinged panels that open at the same time, as double doors do ("" for ``other``: each on its own again)."""
    p = b.panels[key]
    if p["hinge"] is None:
        raise S.AssemblyError(f"{S.label(b.a, key)} has no hinge")
    if p["hinge"]["with"] in b.panels:
        was = b.panels[p["hinge"]["with"]]["hinge"]
        if was is not None:
            was["with"] = ""
    p["hinge"]["with"] = other
    if not other:
        return
    q = b.panels.get(other)
    if other == key or q is None or q["hinge"] is None:
        raise S.AssemblyError(f"{S.label(b.a, key)} can only open together with another panel on a hinge")
    if q["hinge"]["with"] not in ("", key):
        b.panels[q["hinge"]["with"]]["hinge"]["with"] = ""
    q["hinge"]["with"] = key
    q["open"] = min(p["open"], q["hinge"]["limit"])


def lay_over(b: Build, key: str, clearance: float = 0.0) -> list[str]:
    """Lift a panel so that it lies on every panel its outline crosses, like a blade or a roof tile. Answers those panels."""
    from .fit import crossing

    p = b.panels[key]
    below = [k for k, q in b.panels.items() if k != key and not q["off"] and crossing(b, key, k) is not None]
    p["lift"] = 0.0
    inner = layers(p)[1]
    p["lift"] = max(0.0, max((layers(b.panels[k])[0] for k in below), default=inner) + clearance - inner)
    return below


def ruler(b: Build | None, p, q, r=None) -> dict:
    """Between two points: the distance, each axis, and along the surface; with a third, the angle at the second."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    out = {"distance": float(np.linalg.norm(q - p)), "axes": (q - p).tolist()}
    if b is not None and np.max(np.abs(b.hull.distance(np.stack([p, q])))) < 0.05:
        line = on_hull(b.hull, p + np.linspace(0, 1, 65)[:, None] * (q - p))
        out["along"] = float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
    if r is not None:
        u, w = p - q, np.asarray(r, float) - q
        out["angle"] = float(np.degrees(np.arctan2(np.linalg.norm(np.cross(u, w)), u @ w)))
    return out


__all__ = ["Frame", "Snapped", "add_bolt", "add_panel", "add_rib", "align", "drop", "frame", "layers", "mirror", "move_edge", "nearest_edge", "onto", "plane",
           "rectangle", "remove", "remove_panel", "ribs_behind", "ring", "ruler", "set_hinge", "sharing", "snap", "split"]
