# SPDX-License-Identifier: GPL-3.0-or-later
"""Overlapping scales that never pass through each other (hair H6b).

A scale is a flat plate hinged at its root. Its neighbours shingle like roof tiles: a scale whose plate reaches
over the next scale's root lies ON TOP of it. When the skin bends or squashes, scales crowd together and their
plates would cut through each other. ``layer_scales`` stops that by lifting each covering plate about its hinge
just enough to clear the plates under it, plus a ``gap``. Plates only ever rise; they never sink into the skin
and never bend.

The solve is geometric and exact for flat plates. For each covering pair it samples the outline and the middle
of the lower plate, finds the smallest hinge angle of the upper plate that keeps every sample at least ``gap``
below it, and sweeps until no plate needs to move. ``plates_cross`` is an independent check that tests
triangles against triangles.
"""

from __future__ import annotations

import numpy as np

from .kinds import KINDS
from .strands import Strands


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _rotate(v, axis, ang):
    """Rodrigues: rotate points v (m, 3) about the unit axis by ang radians."""
    c, s = np.cos(ang), np.sin(ang)
    return v * c + np.cross(axis, v) * s + np.outer(v @ axis, axis) * (1 - c)


def _potential(root: np.ndarray, flat: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """k with k[j] - k[i] ~ (root[j] - root[i]) . mean direction, over neighbour pairs (least squares)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import lsqr

    i, j = pairs[:, 0], pairs[:, 1]
    m = len(pairs)
    rows = np.repeat(np.arange(m), 2)
    cols = np.stack([i, j], 1).ravel()
    vals = np.tile([-1.0, 1.0], m)
    A = coo_matrix((vals, (rows, cols)), shape=(m + 1, len(root))).tolil()
    A[m, 0] = 1.0  # pin one value
    rhs = np.append(np.sum((root[j] - root[i]) * _unit(flat[i] + flat[j]), 1), 0.0)
    return lsqr(A.tocsr(), rhs, atol=1e-10, btol=1e-10)[0]


def plate_ids(st: Strands) -> np.ndarray:
    return np.flatnonzero([str(k) in KINDS and KINDS[str(k)].section == "plate" for k in st.kind])


def _outline(root, tip, normal, kind_name, n_u=5, scale=1.0):
    """Points of a plate's outline (left edge root to tip, then right edge back) and its centre line."""
    from .usd import ribbon_width

    d = tip - root
    side = _unit(np.cross(d, normal))
    u = np.linspace(0.0, 1.0, n_u)
    w = 0.5 * scale * ribbon_width(kind_name, u)
    c = root + u[:, None] * d
    return c + w[:, None] * side, c - w[:, None] * side, c


def _samples(root, tip, normal, kind_name, scale=1.0, n=33):
    left, right, centre = _outline(root, tip, normal, kind_name, n, scale)
    across = left[0] + np.linspace(0.0, 1.0, 9)[:, None] * (right[0] - left[0])  # the root edge
    return np.concatenate([left, right, centre, across])


def layer_scales(st: Strands, skin_n: np.ndarray, gap: float = 0.2e-3, max_lift: float = 60.0,
                 min_width: float = 0.5) -> tuple[Strands, dict]:
    """Lift covering plates so no plate passes through another. ``skin_n`` (S, 3) is the skin normal at each
    fibre's root. A plate that would have to rise past ``max_lift`` degrees to clear (roots packed tighter than
    scales can lie) stops there and is counted as ``crowded``. Returns new fibres (other kinds untouched) and a
    report."""
    from scipy.spatial import cKDTree

    ids = plate_ids(st)
    out = Strands(st.points.copy(), st.counts, st.width, st.normal.copy(), st.kind, st.root_tri, st.root_uvw,
                  st.ids, dict(st.prim_extra), dict(st.point_extra))
    report = {"plates": len(ids), "pairs": 0, "lifted": 0, "max_lift_deg": 0.0, "crowded": 0, "narrowed": 0,
              "crowded_fibres": []}
    if len(ids) < 2:
        return out, report
    off = st.offsets
    a, b = off[ids], off[ids + 1]
    P = out.points.astype(np.float64)
    root, tip = P[a], P[b - 1]
    L = np.linalg.norm(tip - root, axis=1)
    n_up = _unit(np.asarray(skin_n, np.float64)[ids])
    names = [str(st.kind[i]) for i in ids]
    width = np.array([KINDS[k].width for k in names])
    d = _unit(tip - root)
    flat = _unit(d - np.sum(d * n_up, 1, keepdims=True) * n_up)  # the plate's direction laid on the skin
    side = _unit(np.cross(flat, n_up))
    theta = np.arctan2(np.sum(d * n_up, 1), np.sum(d * flat, 1))  # elevation above the skin plane
    theta0 = theta.copy()
    # scales grow to the room they have: a plate whose root sits beside another's (not behind it) narrows so
    # the two do not overlap at the roots, where no hinge angle could clear them
    from .usd import ribbon_scale

    wsc = ribbon_scale(st)[ids].copy()
    narrowed = 0
    tree = cKDTree(root)
    for i, j in tree.query_pairs(float(width.max()), output_type="ndarray"):
        q = root[j] - root[i]
        x, y = abs(q @ flat[i]), abs(q @ side[i])
        if x > 0.25 * min(L[i], L[j]):
            continue  # one is behind the other: the hinge handles it
        have = 0.5 * (wsc[i] * width[i] + wsc[j] * width[j])
        room = y - 2 * gap
        if have > room:
            f = max(room / have, min_width)
            wsc[i] *= f
            wsc[j] *= f
            narrowed += 1
    report["narrowed"] = narrowed
    # who lies on top: a scalar "upstream" potential whose gradient follows the plates' directions (a least
    # squares solve over neighbours), so the order is global and has no cycles; upstream plates lie on top
    reach = float(np.max(L + width))
    near = tree.query_pairs(reach, output_type="ndarray")
    report["pairs"] = len(near)
    if not len(near):
        return out, report
    key = _potential(root, flat, near)
    upper = np.where(key[near[:, 0]] < key[near[:, 1]], near[:, 0], near[:, 1])
    lower = np.where(key[near[:, 0]] < key[near[:, 1]], near[:, 1], near[:, 0])
    below: dict[int, list[int]] = {}
    for i, j in zip(upper.tolist(), lower.tolist(), strict=True):
        below.setdefault(i, []).append(j)

    from .usd import ribbon_width

    max_rad = np.radians(max_lift)

    def frame(k, th):
        dk = np.cos(th) * flat[k] + np.sin(th) * n_up[k]
        return dk, _unit(np.cross(side[k], dk))

    def over(points, k, th, sign):
        """Signed clearance (m, minus the gap) of points that lie over or under plate k at angle th: points
        above it count with sign +1, below with -1; points outside its outline give +inf."""
        dk, nk = frame(k, th)
        q = points - root[k]
        x, y, h = q @ dk, q @ side[k], q @ nk
        half = 0.5 * wsc[k] * ribbon_width(names[k], np.clip(x / L[k], 0.0, 1.0)) + gap
        inside = (x >= 0.0) & (x <= L[k]) & (np.abs(y) <= half)
        return np.where(inside, sign * h - gap, np.inf)

    def margin(i, th, lows, low_samples):
        dk, nk = frame(i, th)
        mine = _samples(root[i], root[i] + L[i] * dk, nk, names[i], wsc[i])
        m = np.inf
        for j, Q in zip(lows, low_samples, strict=True):
            m = min(m, float(over(mine, j, theta[j], +1.0).min()), float(over(Q, i, th, -1.0).min()))
        return m

    crowded: list[int] = []
    for i in np.argsort(-key):  # downstream first: every plate under this one is already final
        lows = below.get(int(i), [])
        if not lows:
            continue
        low_samples = [_samples(root[j], root[j] + L[j] * frame(j, theta[j])[0], frame(j, theta[j])[1], names[j],
                                wsc[j]) for j in lows]
        th = theta[i]
        if margin(i, th, lows, low_samples) >= 0.0:
            continue
        step = np.radians(1.0)
        lo, hi = th, None
        t = th
        while t < max_rad:
            t = min(t + step, max_rad)
            if margin(i, t, lows, low_samples) >= 0.0:
                hi = t
                break
            lo = t
        if hi is None:
            theta[i] = max(max_rad, theta0[i])
            crowded.append(int(ids[i]))
            continue
        for _ in range(12):  # bisect to about 0.0003 degrees
            mid = 0.5 * (lo + hi)
            if margin(i, mid, lows, low_samples) >= 0.0:
                hi = mid
            else:
                lo = mid
        theta[i] = hi
    report["crowded"] = len(crowded)
    report["crowded_fibres"] = crowded
    lift = theta - theta0
    for k in np.flatnonzero(lift > 1e-9):
        axis = _unit(np.cross(flat[k], n_up[k]))  # turning about flat x up raises the plate toward up
        pts = P[a[k]:b[k]] - root[k]
        P[a[k]:b[k]] = root[k] + _rotate(pts, axis, lift[k])
        out.normal[a[k]:b[k]] = _rotate(st.normal[a[k]:b[k]].astype(np.float64), axis, lift[k]).astype(np.float32)
    out.points = P.astype(np.float32)
    full = ribbon_scale(st).copy()
    full[ids] = wsc
    out.prim_extra["width_scale"] = full.astype(np.float32)
    report["lifted"] = int(np.sum(lift > 1e-9))
    report["max_lift_deg"] = float(np.degrees(lift.max())) if len(lift) else 0.0
    return out, report


def _triangles(st: Strands, ids: np.ndarray) -> np.ndarray:
    """Each plate as triangles (K, T, 3, 3), from its outline."""
    from .usd import ribbon_scale

    off = st.offsets
    sc = ribbon_scale(st)
    tris = []
    for s in ids:
        p = st.points[off[s]:off[s + 1]].astype(np.float64)
        left, right, _c = _outline(p[0], p[-1], st.normal[off[s]].astype(np.float64), str(st.kind[s]), 5, sc[s])
        t = []
        for k in range(len(left) - 1):
            t.append([left[k], right[k], left[k + 1]])
            t.append([right[k], right[k + 1], left[k + 1]])
        tris.append(t)
    return np.array(tris)


def _seg_tri(p0, p1, tri):
    """Does each segment (m, 3) cross triangle tri (3, 3)?"""
    e1, e2 = tri[1] - tri[0], tri[2] - tri[0]
    d = p1 - p0
    h = np.cross(d, e2)
    det = h @ e1
    ok = np.abs(det) > 1e-18
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = p0 - tri[0]
    u = np.sum(s * h, 1) * inv
    q = np.cross(s, e1)
    v = np.sum(q * d, 1) * inv
    t = (q @ e2) * inv
    eps = 1e-9
    return ok & (u > eps) & (v > eps) & (u + v < 1 - eps) & (t > eps) & (t < 1 - eps)


def plates_cross(st: Strands, pairs: list | None = None) -> int:
    """How many pairs of plates cut through each other (triangle edges crossing triangles). Plates that only
    share their root area are not counted: their roots sit apart on the skin. ``pairs`` collects the fibre
    pairs that cross."""
    from scipy.spatial import cKDTree

    ids = plate_ids(st)
    if len(ids) < 2:
        return 0
    T = _triangles(st, ids)
    cen = T.reshape(len(ids), -1, 3).mean(1)
    rad = np.linalg.norm(T.reshape(len(ids), -1, 3) - cen[:, None], axis=2).max(1)
    tree = cKDTree(cen)
    bad = 0
    for i, j in tree.query_pairs(2 * rad.max()):
        if np.linalg.norm(cen[i] - cen[j]) > rad[i] + rad[j]:
            continue
        hit = False
        for A, B in ((T[i], T[j]), (T[j], T[i])):
            edges = np.concatenate([np.stack([t[[0, 1, 2]], t[[1, 2, 0]]], 1) for t in A])  # (3T, 2, 3)
            for tri in B:
                if _seg_tri(edges[:, 0], edges[:, 1], tri).any():
                    hit = True
                    break
            if hit:
                break
        bad += hit
        if hit and pairs is not None:
            pairs.append((int(ids[i]), int(ids[j])))
    return bad
