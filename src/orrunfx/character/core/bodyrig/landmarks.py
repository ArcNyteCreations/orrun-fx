# SPDX-License-Identifier: GPL-3.0-or-later
"""Tips of a body found from its own surface: crown, toes, ten fingertips and the two wrists.

Distance along the skin from the hips grows towards every tip, so each tip is a local peak of it. Peaks are ranked by
persistence (how far the distance falls before the peak's region meets a higher peak's): a fingertip stands a whole
finger above its web, surface noise only millimetres. Nothing here depends on the pose, so arms may hang, point
sideways or be bent, as long as hands and arms do not touch the body in the mesh."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .mesh import components, edges, face_normals, geodesic

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
MIN_PEAK = 0.012  # of the height: least persistence of a fingertip (2 cm on a 1.7 m body)


class NotABody(ValueError):
    """The mesh does not look like a person this rig can be placed in."""


@dataclass
class Tips:
    dist: np.ndarray  # (n,) distance along the skin from the hips
    head: int
    feet: dict[str, int]  # l/r -> point
    hands: dict[str, list[int]]  # l/r -> fingertip points, highest peak first (5, or 1 when the fingers are not apart)
    webs: dict[str, float]  # l/r -> distance where the last finger joins the hand
    part: np.ndarray  # (n,) 0, or 1 + place in hands["l"] (6 + place in hands["r"]) of the finger the point is on


def peaks(dist: np.ndarray, faces: np.ndarray, least: float):
    """[(point, persistence, distance where it merges, point of the higher peak it merges into)], highest first."""
    n = len(dist)
    e = edges(faces)
    d = np.where(np.isfinite(dist), dist, -1.0)
    order = np.lexsort((np.arange(n), -d))
    rank = np.empty(n, np.int64)
    rank[order] = np.arange(n)
    # every edge acts when its lower end is reached
    late = np.maximum(rank[e[:, 0]], rank[e[:, 1]])
    s = np.argsort(late, kind="stable")
    lo = order[late[s]]
    hi = np.where(e[s, 0] == lo, e[s, 1], e[s, 0])
    root = np.arange(n)
    out = []

    def find(a):
        while root[a] != a:
            root[a] = root[root[a]]
            a = root[a]
        return a

    for a, b in zip(lo.tolist(), hi.tolist(), strict=True):
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        if rank[ra] < rank[rb]:
            ra, rb = rb, ra
        # ra: the lower peak dies here
        if d[ra] - d[a] >= least:
            out.append((ra, d[ra] - d[a], d[a], rb))
        root[ra] = rb
    for r in np.unique([find(int(i)) for i in order[:1]]):
        out.append((int(r), float(d[r]), 0.0, -1))
    return sorted(out, key=lambda t: -t[1])


def find_tips(v: np.ndarray, f: np.ndarray) -> Tips:
    """Tips of one connected skin ``v`` (metres-like, Z up, feet near z = 0, x = the body's left/right)."""
    h = v[:, 2].max() - v[:, 2].min()
    z = v[:, 2] - v[:, 2].min()
    # the hips' middle: half the skin area of that band lies either side (a hand hanging there has little of it)
    c = v[f].mean(1)
    on = np.flatnonzero(np.abs(c[:, 2] - v[:, 2].min() - 0.55 * h) < 0.05 * h)
    if not len(on):
        raise NotABody("no skin at the hips: is the mesh a whole standing body with its up axis right?")
    on = on[np.argsort(c[on, 0])]
    share = np.cumsum(np.linalg.norm(face_normals(v, f[on]), axis=1))
    mid = float(c[on[np.searchsorted(share, 0.5 * share[-1])], 0])
    belt = np.flatnonzero((np.abs(z - 0.55 * h) < 0.02 * h) & (np.abs(v[:, 0] - mid) < 0.08 * h))
    if not len(belt):
        raise NotABody("no skin at the hips: is the mesh a whole standing body with its up axis right?")
    dist = geodesic(v, f, belt)
    pk = peaks(dist, f, MIN_PEAK * h)
    pts = np.array([p[0] for p in pk])
    if len(pts) < 5:
        raise NotABody(f"only {len(pts)} limbs stand out of the body (a person has a head, two hands and two feet); "
                       "a hand or arm may be joined to the body")  # fmt: skip
    x, zz = v[pts, 0] - mid, z[pts]
    # limb = the tips that join each other before they reach the trunk: group by where the paths come from
    limb = _limbs(v, f, dist, pts, h)
    info = []
    for k in np.unique(limb):
        m = np.flatnonzero(limb == k)
        info.append((m, x[m].mean(), zz[m].mean(), max(pk[i][1] for i in m)))
    info = sorted(info, key=lambda t: -t[3])[:5]
    if len(info) < 5:
        raise NotABody(f"found {len(info)} limbs, expected a head, two hands and two feet")
    by_z = sorted(info, key=lambda t: t[2])
    feet, rest = by_z[:2], by_z[2:]
    head = min(rest, key=lambda t: abs(t[1]))
    hands = [t for t in rest if t is not head]
    for two in (feet, hands):
        two.sort(key=lambda t: t[1])
        if two[1][1] - two[0][1] < 0.03 * h:
            raise NotABody("could not tell left from right: the hands or feet are not on either side of the body")
    out_h, webs = {}, {}
    part = np.zeros(len(v), np.int64)
    for sd, t in zip("rl", hands, strict=True):
        m = t[0]
        m = m[np.argsort([-pk[i][1] for i in m])]
        five = len(m) >= 5
        keep = m[:5] if five else m[:1]
        out_h[sd] = [int(pts[i]) for i in keep]
        webs[sd] = min(pk[i][2] for i in m[1:5]) if five else float("nan")
        if five:
            for q, i in enumerate(keep):
                # a finger: the skin past the place where it joins its neighbour (the last one joins where the rest did)
                web = pk[i][2] if q else max(pk[k][2] for k in keep[1:])
                on = dist > web
                c = components(f[on[f].all(1)], len(v))
                part[on & (c == c[pts[i]])] = 1 + q + (5 if sd == "r" else 0)
    crown = np.flatnonzero(z > 0.97 * h)
    hx = v[pts[head[0]]].mean(0)
    crown = crown[np.linalg.norm(v[crown, :2] - hx[:2], axis=1) < 0.12 * h]
    top = int(crown[np.argmax(z[crown])]) if len(crown) else int(pts[head[0][0]])
    return Tips(dist, top, {sd: int(pts[t[0][0]]) for sd, t in zip("rl", feet, strict=True)}, out_h, webs, part)


def _limbs(v, f, dist, pts, h) -> np.ndarray:
    """Which limb each tip belongs to: tips whose regions far from the hips are connected."""
    # the skin beyond 60 % of each tip's own distance: fingers of one hand share the arm there, limbs never meet
    out = np.full(len(pts), -1)
    for i, p in enumerate(pts):
        if out[i] >= 0:
            continue
        cut = 0.6 * dist[p]
        on = dist > cut
        ff = f[on[f].all(1)]
        c = components(ff, len(v))
        same = (c[pts] == c[p]) & on[pts]
        out[same & (out < 0)] = i
    return out


def level_centre(v, dist, tip: int, back: float, width: float, near: float) -> np.ndarray:
    """Middle of the skin ring ``back`` before ``tip`` along the skin (within ``near`` of the tip in space)."""
    m = (np.abs(dist - (dist[tip] - back)) < width) & (np.linalg.norm(v - v[tip], axis=1) < near)
    if not m.any():
        return v[tip].copy()
    p = v[m]
    return 0.5 * (p.min(0) + p.max(0))
