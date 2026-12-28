# SPDX-License-Identifier: GPL-3.0-or-later
"""Creature setup (docs/POSING.md, "Creatures of your own"): a ready skeleton laid in any mesh, its joints moved to fit, and the
skin's shares of every bone worked out in one go.

``laid``     a plan (``core/rig/plans.py``, ``core/rig/animals.py``) sized to the mesh, each joint in the middle of the flesh round it
``shares``   how much each bone moves each point: how far a point is from every bone *through the inside of the mesh* (a paw next to
             the other paw is far away) says which bone holds it, and the shares are then evened out over the surface like heat
             (Baran and Popovic, "Automatic Rigging and Animation of 3D Characters", 2007), so nothing tears where two bones meet
``made``     the character: mesh, bones, joint limits, muscles and shares
``KEPT``     the file beside a package that keeps its plan, so that joints can be moved again later

Metres, Z up, facing -Y, the creature's left at +X."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

KEPT = "creature.json"
CELLS = 110  # grid cells along the mesh's longest side
MOST = 4  # bones a point
LEAST = 0.01  # a share under this is dropped
ROOT = (("tilt", (1.0, 0.0, 0.0)), ("side_tilt", (0.0, 1.0, 0.0)), ("turn", (0.0, 0.0, 1.0)))


@dataclass
class Inside:
    """The room inside a mesh on a grid: ``solid`` cells, how ``deep`` each is, and the nearest solid cell to any cell."""

    lo: np.ndarray
    h: float
    solid: np.ndarray
    deep: np.ndarray
    nearest: np.ndarray

    def cell(self, p) -> np.ndarray:
        c = np.floor((np.atleast_2d(p) - self.lo) / self.h).astype(np.int64)
        return np.clip(c, 0, np.array(self.solid.shape) - 1)

    def centre(self, c) -> np.ndarray:
        return self.lo + (np.asarray(c, float) + 0.5) * self.h

    def depth(self, p) -> np.ndarray:
        return self.deep[tuple(self.cell(p).T)]


def inside(points: np.ndarray, tris: np.ndarray, cells: int = CELLS) -> Inside:
    from scipy import ndimage

    from ..audio.modal.tetmesh import inside_cells

    used = points[np.unique(tris)]
    lo, hi = used.min(0), used.max(0)
    h = float((hi - lo).max()) / cells
    if not h > 0:
        raise ValueError("the mesh has no size")
    lo = lo - 2 * h
    n = np.ceil((hi - lo) / h).astype(np.int64) + 2
    solid = np.zeros(tuple(n), bool)
    solid[tuple(np.asarray(inside_cells(points, tris, lo, np.full(3, h), n), np.int64).reshape(-1, 3).T)] = True
    skin = np.zeros_like(solid)  # the surface too: a thin ear or an open mesh still has room for its bone
    v = points[tris]
    k = max(1, int(np.ceil(min(np.linalg.norm(v - np.roll(v, 1, 1), axis=2).max() / h, 40))))
    a, b = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
    keep = a + b <= k
    w = np.stack([a[keep], b[keep], k - a[keep] - b[keep]], 1) / k
    for i in range(0, len(v), max(1, 2_000_000 // len(w))):
        q = np.einsum("wk,tkd->twd", w, v[i : i + max(1, 2_000_000 // len(w))]).reshape(-1, 3)
        skin[tuple(np.floor((q - lo) / h).astype(np.int64).T)] = True
    solid = ndimage.binary_fill_holes(solid | skin)
    deep = ndimage.distance_transform_edt(solid) * h
    nearest = ndimage.distance_transform_edt(~solid, return_distances=False, return_indices=True)
    return Inside(lo, h, solid, deep, nearest)


# -- laying a skeleton in the mesh -----------------------------------------------------------------------------------
def laid(plan, points: np.ndarray, tris: np.ndarray, room: Inside | None = None):
    """A copy of ``plan`` sized to the mesh with its joints in the middle of the flesh: the feet of the plan go over the feet of the
    mesh, its back to the height of the back, its tail along the tail."""
    room = room or inside(points, tris)
    js = copy.deepcopy(plan.joints)
    P = np.array([j["pos"] for j in js], float)
    g = np.array([j["girth"] for j in js], float)
    left = np.array([bool(j.get("mirror")) for j in js])
    ends = np.array([j["name"].split(".")[0].endswith("_end") for j in js])
    trunk = np.array([bool(j.get("mirror")) and j["role"] in ("hip", "girdle", "shoulder") for j in js])  # inside the body, not in its middle
    round_ = np.where(ends, 0.0, g)[:, None]
    body = np.array([j["parent"] is not None for j in js])  # the root only places it
    everyone = np.concatenate([P[body], P[body & left] * [-1, 1, 1]])
    room_of = np.concatenate([round_[body], round_[body & left]])
    a, b = (everyone - room_of).min(0), (everyone + room_of).max(0)
    used = points[np.unique(tris)]
    lo, hi = used.min(0), used.max(0)
    size = np.where(b - a > 1e-9, (hi - lo) / np.maximum(b - a, 1e-9), 1.0)
    mid = 0.5 * (lo[0] + hi[0])
    P = lo + (P - a) * size
    P[:, 0] = np.where(left, P[:, 0], mid)
    g = g * float(np.exp(np.log(size).mean()))
    at = {j["name"]: i for i, j in enumerate(js)}
    up = [at.get(j["parent"], -1) for j in js]
    behind = _feet(js, up, P, room, mid, lo, hi)
    kids = {i: [c for c, p in enumerate(up) if p == i] for i in range(len(js))}
    back = np.array([behind is not None and j["role"] == "spine" for j in js])  # a back runs above the middle of the trunk
    along = _tail(js, up, P, room, behind)
    for _ in range(3):
        Q = P.copy()
        for i in range(len(js)):
            if up[i] < 0 or ends[i] or i in along or ((trunk[i] or back[i]) and room.depth(P[i])[0] > 0.5 * g[i]):
                continue
            on = kids[i][0] if kids[i] else i
            d = P[on] - P[up[i]] if up[up[i]] >= 0 else P[on] - P[i]
            Q[i] = _middle(room, P[i], d, 1.6 * g[i], None if left[i] else mid, side=mid if left[i] else None)
        P = Q
    for i, j in enumerate(js):
        j["pos"] = P[i].tolist()
        deep = float(room.depth(_middle(room, P[i], [0, 1, 0], 2.0 * g[i], mid, None) if back[i] else P[i])[0])
        j["girth"] = float(np.clip(min(deep, 1.3 * g[i]) if trunk[i] else deep, 0.5 * room.h, None)) if not ends[i] and up[i] >= 0 else float(g[i])
    return type(plan)(plan.name, settled(js))


def settled(js: list[dict]) -> list[dict]:
    """The root on the first bone: the whole body turns and moves about there."""
    root = next(j for j in js if j["parent"] is None)
    first = next((j for j in js if j["parent"] == root["name"]), None)
    if first is not None:
        root["pos"] = list(first["pos"])
    return js


def _at_height(pts, z: float) -> np.ndarray:
    """Where the line through ``pts`` is at height ``z``."""
    for a, b in zip(pts, pts[1:], strict=False):
        if min(a[2], b[2]) <= z <= max(a[2], b[2]) and a[2] != b[2]:
            return a + (b - a) * (z - a[2]) / (b[2] - a[2])
    return pts[-1]


def _feet(js, up, P, room: Inside, mid: float, lo, hi) -> float | None:
    """Move the plan so that its left legs stand where the mesh's do: the body between them stretches along, and each leg goes
    sideways over its own. Where the last leg ends at the back, or None without legs."""
    from scipy import ndimage

    n = {j["name"]: i for i, j in enumerate(js)}
    tall = float(hi[2] - lo[2])
    legs = []
    for j in js:
        if j.get("mirror") and j["name"].endswith("_end.L") and P[n[j["name"]], 2] < lo[2] + 0.1 * tall:
            chain = [n[j["name"]]]
            while up[chain[-1]] >= 0 and js[up[chain[-1]]].get("mirror"):
                chain.append(up[chain[-1]])
            legs.append(chain[::-1])
    if not legs:
        return None
    half = int((mid - room.lo[0]) / room.h) + 1

    def cut(share):  # the pieces of a level slice left of the middle: (middle, size, back end) of each, front first
        k = int((lo[2] + share * tall - room.lo[2]) / room.h)
        flat = room.solid[:, :, k].copy()
        flat[:half] = False
        ids, many = ndimage.label(flat)
        out = []
        for i in range(1, many + 1):
            c = np.argwhere(ids == i)
            out.append((room.lo[:2] + (c.mean(0) + 0.5) * room.h, len(c), room.lo[1] + (np.max(c[:, 1]) + 1) * room.h))
        return room.lo[2] + (k + 0.5) * room.h, out

    found = None
    for share in (0.12, 0.17, 0.08, 0.22):  # where the legs stand apart
        z, got = cut(share)
        if len(got) >= len(legs):
            got = sorted(got, key=lambda x: -x[1])[: len(legs)]
            if got[-1][1] >= 0.15 * got[0][1]:
                found = z, sorted(got, key=lambda x: x[0][1])
                break
    if found is None:
        return None
    z, feet = found
    legs.sort(key=lambda c: _at_height(P[c], z)[1])
    a = [_at_height(P[c], z)[1] for c in legs]
    b = [f[0][1] for f in feet]
    if len(legs) > 1 and min(np.diff(a)) > room.h:
        P[:, 1] = np.interp(P[:, 1], [lo[1], *a, hi[1]], [lo[1], *b, hi[1]])
        back = [i for i, j in enumerate(js) if j["role"] == "spine" and up[i] >= 0]  # the back's height, half way between the legs
        y = 0.5 * (b[0] + b[-1])
        c = room.cell([mid, y, lo[2]])[0]
        col = np.flatnonzero(room.solid[c[0], c[1]])
        if len(back) and len(col):
            low, top = room.lo[2] + col[0] * room.h, room.lo[2] + (col[-1] + 1) * room.h
            was = float(np.median(P[back, 2]))
            if lo[2] < was < hi[2]:
                P[:, 2] = np.interp(P[:, 2], [lo[2], was, hi[2]], [lo[2], 0.35 * low + 0.65 * top, hi[2]])
    else:
        P[:, 1] += np.mean(b) - np.mean(a)
    rear = []
    for chain, (foot, many, _) in zip(legs, feet, strict=True):
        move = foot - _at_height(P[chain], z)[:2]
        top = P[chain[0], 2]
        for i in chain:
            P[i, :2] += move * np.clip((top - P[i, 2]) / max(top - z, 1e-9), 0.0, 1.0)
        for share in np.arange(0.06, 0.5, 0.04):  # up the leg while it is still a leg
            near = [x for x in cut(share)[1] if np.linalg.norm(x[0] - foot) < 0.15 * tall and x[1] < 5 * many]
            rear += [x[2] for x in near]
    return max(rear, default=None)


def _tail(js, up, P, room: Inside, behind: float | None) -> set[int]:
    """Lay the plan's tail (or a body that is all tail) along the mesh's own, however it is held. Returns the joints laid."""
    from scipy import ndimage
    from scipy.sparse.csgraph import dijkstra

    chain = [i for i, j in enumerate(js) if j["role"] == "tail" and not j.get("mirror") or j["name"] in ("tail_end", "tentacle_end")]
    if len(chain) < 3:
        return set()
    idx, graph = _graph(room, by_depth=True)
    cells = np.argwhere(room.solid)
    y = room.centre(cells)[:, 1]
    first = P[chain[0]].copy()
    if behind is None:
        on = np.ones(len(cells), bool) if up[up[chain[0]]] < 0 else y > first[1]
    else:
        on = y > behind + 0.5 * room.h
    if on.sum() < 8:
        return set()
    lump = np.zeros_like(room.solid)
    lump[tuple(cells[on].T)] = True
    ids, many = ndimage.label(lump, np.ones((3, 3, 3)))
    if many > 1:  # the piece that holds the most
        lump = ids == 1 + int(np.argmax(ndimage.sum_labels(lump, ids, np.arange(1, many + 1))))
    start = idx[tuple(room.nearest[(slice(None), *room.cell(first)[0])])]
    steps = dijkstra(_graph(room)[1], directed=False, indices=start)
    mine = idx[lump]
    mine = mine[np.isfinite(steps[mine])]
    if not len(mine):
        return set()
    tip = mine[np.argmax(steps[mine])]
    _, back = dijkstra(graph, directed=False, indices=start, return_predecessors=True)
    way = [tip]
    while way[-1] != start and back[way[-1]] >= 0:
        way.append(back[way[-1]])
    line = room.centre(cells[way[::-1]])
    if behind is not None:
        out = np.flatnonzero(line[:, 1] > behind)
        line = line[max(int(out[0]) - 2, 0) :] if len(out) else line
    if len(line) < 4 or np.linalg.norm(np.diff(line, axis=0), axis=1).sum() < 0.35 * np.linalg.norm(np.diff(P[chain], axis=0), axis=1).sum():
        return set()  # hardly a tail: leave the plan's where it was put
    soft = line.copy()
    for _ in range(6):
        soft[1:-1] = 0.25 * soft[:-2] + 0.5 * soft[1:-1] + 0.25 * soft[2:]
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(soft, axis=0), axis=1))]
    t = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P[chain], axis=0), axis=1))]
    t = t / t[-1] * s[-1]
    P[chain] = np.stack([np.interp(t, s, soft[:, k]) for k in range(3)], 1)
    return set(chain)


def _graph(room: Inside, by_depth: bool = False):
    """(each solid cell's number, the solid cells as a graph of touching ones). ``by_depth``: steps near the surface cost more, so
    the shortest way runs down the middle."""
    from scipy import sparse

    idx = -np.ones(room.solid.shape, np.int64)
    cells = np.argwhere(room.solid)
    idx[room.solid] = np.arange(len(cells))
    deep = room.deep[room.solid]
    rows, cols, val = [], [], []
    for d in [(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) > (0, 0, 0)]:
        to = cells + d
        ok = ((to >= 0) & (to < room.solid.shape)).all(1)
        j = idx[tuple(to[ok].T)]
        i = np.flatnonzero(ok)[j >= 0]
        j = j[j >= 0]
        cost = np.full(len(i), room.h * float(np.sqrt(np.dot(d, d))))
        rows.append(i)
        cols.append(j)
        val.append(cost * (room.h * 8 / (deep[i] + deep[j])) ** 2 if by_depth else cost)
    return idx, sparse.csr_matrix((np.concatenate(val), (np.concatenate(rows), np.concatenate(cols))), shape=(len(cells),) * 2)


def _middle(room: Inside, p, along, reach: float, on: float | None, side: float | None) -> np.ndarray:
    """The deepest place near ``p`` across the bone that runs ``along``: on the middle plane (``on``) or on the left (``side``)."""
    n = max(1, int(np.ceil(reach / room.h)))
    r = np.arange(-n, n + 1)
    c = room.cell(p)[0] + np.stack(np.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
    c = c[((c >= 0) & (c < room.solid.shape)).all(1)]
    q = room.centre(c)
    if on is not None:
        q[:, 0] = on
    d = np.asarray(along, float)
    d = d / max(np.linalg.norm(d), 1e-9)
    off = q - p
    far = np.linalg.norm(off, axis=1)
    keep = (np.abs(off @ d) <= 0.75 * room.h) & (far <= reach) & room.solid[tuple(c.T)]
    if side is not None:
        keep &= q[:, 0] > side
    if not keep.any():
        c = room.cell(p)[0]
        near = room.centre(room.nearest[(slice(None), *c)])
        near[0] = on if on is not None else max(near[0], (side or 0.0) + room.h)
        return near
    score = room.deep[tuple(c[keep].T)] - 0.12 * far[keep]
    best = score >= score.max() - 0.35 * room.h  # several cells share the middle
    return q[keep][best].mean(0)


# -- the skin's shares -----------------------------------------------------------------------------------------------
def sticks(sk, joints=None) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """(joint, from, to) of every bone: from each joint to each joint under it; the root holds nothing unless it is all there is."""
    t, out = sk.bind[:, :3, 3], []
    for c, p in enumerate(sk.parents):
        if p >= 0 and (sk.parents[p] >= 0 or np.linalg.norm(t[c] - t[p]) > 1e-6):
            out.append((p, t[p], t[c]))
    lone = set(range(len(t))) - {j for j, _, _ in out} - {j for j, p in enumerate(sk.parents) if p < 0 and len(t) > 1}
    return out + [(j, t[j], t[j]) for j in lone if not sk.joints[j].split(".")[0].endswith("_end")]


def _off(p, a, b) -> np.ndarray:
    d = b - a
    s = np.clip((p - a) @ d / max(float(d @ d), 1e-18), 0.0, 1.0)
    return np.linalg.norm(p - a - s[:, None] * d, axis=1)


def shares(points: np.ndarray, tris: np.ndarray, sk, room: Inside | None = None, most: int = MOST) -> tuple[np.ndarray, np.ndarray]:
    """(N, most) joints and shares of every point."""
    from scipy import sparse
    from scipy.sparse.csgraph import dijkstra
    from scipy.sparse.linalg import splu

    room = room or inside(points, tris)
    seen, first, back = np.unique(np.round(points / (1e-5 * room.h * CELLS)).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    back = back.reshape(-1)
    p, f = points[first], back[tris]  # points split along a seam are one
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    n = len(seen)
    idx, graph = _graph(room)
    home = room.nearest[(slice(None), *room.cell(p).T)].T
    home = idx[tuple(home.T)]
    J = len(sk.joints)
    D = np.full((n, J), np.inf)
    straight = np.full((n, J), np.inf)
    for j, a, b in sticks(sk):
        k = max(2, int(np.ceil(np.linalg.norm(b - a) / (0.5 * room.h))) + 1)
        c = room.cell(a + np.linspace(0, 1, k)[:, None] * (b - a))
        src = np.unique(idx[tuple(room.nearest[(slice(None), *c.T)])])
        way = dijkstra(graph, directed=False, indices=src, min_only=True)[home]
        near = _off(p, a, b)
        # steps from cell to cell are up to a tenth longer than the way itself: where nothing is in between it is the straight line
        way = np.where(way <= 1.15 * near + 2.5 * room.h, near, np.maximum(way, near))
        D[:, j] = np.minimum(D[:, j], way)
        straight[:, j] = np.minimum(straight[:, j], near)
    D = np.where(np.isfinite(D).any(1)[:, None], D, 1e3 * straight)  # a loose piece no bone runs through
    d = np.maximum(D.min(1), 0.25 * room.h)
    hold = (D <= d[:, None] * 1.0001).astype(float)
    hold /= hold.sum(1, keepdims=True)
    L, area = _laplacian(p, f)
    H = np.maximum(area, 1e-6 * room.h**2) / d**2
    W = splu((L + sparse.diags(H)).tocsc(), permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True}).solve(H[:, None] * hold)
    W = np.maximum(W - LEAST, 0.0)
    k = min(most, J)
    order = np.argsort(-W, axis=1, kind="stable")
    who = order[:, :k]
    w = np.take_along_axis(W, who, 1)
    if J > k:  # what the first bone left out holds comes off the others too, so that no bone comes or goes with a jump
        w = np.maximum(w - np.take_along_axis(W, order[:, k : k + 1], 1), 0.0)
    w /= np.maximum(w.sum(1, keepdims=True), 1e-12)
    return who[back].astype(np.int64), w[back]


def _laplacian(p, f):
    """(the surface's cotangent Laplacian, positive; the area round each point)."""
    from scipy import sparse

    n = len(p)
    rows, cols, val, area = [], [], [], np.zeros(n)
    twice = np.linalg.norm(np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]), axis=1)
    for k in range(3):
        a, b, c = f[:, k], f[:, (k + 1) % 3], f[:, (k + 2) % 3]
        cot = np.einsum("nd,nd->n", p[b] - p[a], p[c] - p[a]) / np.maximum(twice, 1e-18)
        cot = 0.5 * np.clip(cot, 0.0, 20.0)
        rows += [b, c]
        cols += [c, b]
        val += [cot, cot]
        np.add.at(area, a, twice / 6.0)
    A = sparse.csr_matrix((np.concatenate(val), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    return sparse.diags(np.asarray(A.sum(1)).ravel()) - A, area


# -- the character --------------------------------------------------------------------------------------------------
def made(name: str, plan, points: np.ndarray, tris: np.ndarray, room: Inside | None = None, muscles: bool = True):
    """The Character of a mesh with ``plan``'s joints where they are now."""
    from .core.anatomy import Dof
    from .core.package import Body
    from .core.rig.plans import Plan, build_plan

    room = room or inside(points, tris)
    ch = build_plan(Plan(name, settled(copy.deepcopy(plan.joints))), muscles=muscles, skin=False, ligaments=False).character
    assert ch is not None
    who, w = shares(points, tris, ch.skeleton, room)
    fat = float(ch.fat_layer.default) if ch.fat_layer else 0.004
    ch.body = Body(np.asarray(points, float), np.full(len(tris), 3, np.int64), np.asarray(tris, np.int64).ravel(), who, w,
                   fat_thickness=np.full(len(points), min(fat, 0.2 * float(np.percentile(room.deep[room.solid], 90)))))  # fmt: skip
    root = next(s for s in ch.joint_specs if s.joint == ch.skeleton.joints[0])
    root.dofs = [Dof(n, a, -180.0, 180.0) for n, a in ROOT]
    ch.measurements = {"height_cm": 100.0 * float(np.ptp(points[np.unique(tris), 2]))}
    ch.source = "A mesh with a skeleton laid in it by Orrastra (the mesh's own license applies)"
    return ch


@dataclass
class Laid:
    """A plan's joints where they are now."""

    name: str
    joints: list[dict]


def keep(package: str | Path, plan, template: str, muscles: bool = True) -> None:
    Path(package).with_name(KEPT).write_text(json.dumps({"template": template, "muscles": bool(muscles), "joints": plan.joints}, indent=1), encoding="utf-8")


def kept(package: str | Path) -> dict | None:
    """{"template", "joints"} of a creature made here, or None."""
    try:
        got = json.loads(Path(package).with_name(KEPT).read_text(encoding="utf-8"))
        return got if isinstance(got.get("joints"), list) else None
    except (OSError, ValueError, AttributeError):
        return None
