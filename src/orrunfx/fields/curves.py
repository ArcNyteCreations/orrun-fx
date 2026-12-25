# SPDX-License-Identifier: GPL-3.0-or-later
"""Curves: Bezier, poly and NURBS splines with per-point radius and tilt, and the edits Curve mode makes on them.

A curve is plain JSON (the Field Curve node's ``points`` parameter), a list of control points::

    {"co": [x, y, z], "left": [x, y, z], "right": [x, y, z], "handle": "auto", "radius": 1.0, "tilt": 0.0}

``handle`` is ``auto`` (smooth, set from the neighbours like Blender's Auto), ``vector`` (points at the
neighbour: a corner), ``aligned`` (left and right stay opposite) or ``free``. A ``poly`` curve ignores handles
(straight segments); so does a ``nurbs`` curve, which is pulled toward its points, each by its ``weight`` (1 when
missing), over the knots of ``knot_vector`` (splatchar.model.nurbs). ``radius`` scales the sweep's profile; ``tilt`` (degrees) turns it about the curve.

``sample`` turns a curve into a dense polyline (points, radius, tilt per sample) by de Casteljau evaluation, which
the ``sweep`` recipe kind and Curve Deform read. Edits (``add``, ``extrude``, ``move``, ``subdivide``,
``delete``, ``set_handle``, ``reverse``, ``snap``, ``fit``) return a new list and never change their input.
"""

from __future__ import annotations

import numpy as np

KINDS = ("bezier", "poly", "nurbs")
KNOTS = ("endpoint", "uniform", "custom")
HANDLES = ("auto", "vector", "aligned", "free")
MAX_POINTS = 2000


def place(co) -> list[float]:
    """``co`` as [x, y, z]; ValueError when it isn't three finite numbers."""
    try:
        c = [float(v) for v in co]
    except (TypeError, ValueError, OverflowError):
        c = []
    if len(c) != 3 or not np.isfinite(c).all():
        raise ValueError(f"a curve point is [x, y, z], three numbers, not {co!r:.80}")
    return c


def point(co, radius: float = 1.0, tilt: float = 0.0, handle: str = "auto") -> dict:
    c = place(co)
    return {"co": c, "left": list(c), "right": list(c), "handle": handle, "radius": float(radius),
            "tilt": float(tilt)}  # fmt: skip


def check(pts: list, kind: str = "bezier") -> None:
    if kind not in KINDS:
        raise ValueError(f"curve type must be one of {', '.join(KINDS)}")
    if not isinstance(pts, list) or len(pts) > MAX_POINTS:
        raise ValueError(f"a curve holds at most {MAX_POINTS} points")
    for i, p in enumerate(pts):
        for k in ("co", "left", "right"):
            v = p.get(k)
            if not (isinstance(v, (list, tuple)) and len(v) == 3 and all(np.isfinite(float(x)) for x in v)):
                raise ValueError(f"point {i}: {k} must be [x, y, z]")
        if p.get("handle", "auto") not in HANDLES:
            raise ValueError(f"point {i}: handle must be one of {HANDLES}")
        if not float(p.get("radius", 1.0)) >= 0:
            raise ValueError(f"point {i}: radius must not be negative")
        if not 0 < float(p.get("weight", 1.0)) < np.inf:
            raise ValueError(f"point {i}: weight must be above 0")


def recalc(pts: list, cyclic: bool = False) -> list:
    """Set auto and vector handles from the neighbours (Blender's rules: auto = a third of the way to the
    neighbours along their chord; vector = a third of the way to the neighbour)."""
    out = [dict(p) for p in pts]
    n = len(out)
    for i, p in enumerate(out):
        c = np.asarray(p["co"], np.float64)
        prev = out[i - 1]["co"] if (i > 0 or cyclic) and n > 1 else None
        nxt = out[(i + 1) % n]["co"] if (i < n - 1 or cyclic) and n > 1 else None
        if p.get("handle", "auto") == "vector":
            p["left"] = list(c + (np.asarray(prev) - c) / 3.0) if prev is not None else list(c)
            p["right"] = list(c + (np.asarray(nxt) - c) / 3.0) if nxt is not None else list(c)
        elif p.get("handle", "auto") == "auto":
            if prev is None and nxt is None:
                p["left"], p["right"] = list(c), list(c)
                continue
            a = np.asarray(prev if prev is not None else 2 * c - np.asarray(nxt), np.float64)
            b = np.asarray(nxt if nxt is not None else 2 * c - np.asarray(prev), np.float64)
            la, lb = np.linalg.norm(c - a), np.linalg.norm(b - c)
            t = (b - a) / max(np.linalg.norm(b - a), 1e-12)
            p["left"] = list(c - t * la / 3.0)
            p["right"] = list(c + t * lb / 3.0)
        p["left"] = [float(v) for v in p["left"]]
        p["right"] = [float(v) for v in p["right"]]
    return out


def bezier(p0, p1, p2, p3, t: np.ndarray) -> np.ndarray:
    """A cubic Bezier at parameters t, by de Casteljau (the reference the tests compare to)."""
    t = np.asarray(t, np.float64)[:, None]
    a, b, c = p0 + (p1 - p0) * t, p1 + (p2 - p1) * t, p2 + (p3 - p2) * t
    d, e = a + (b - a) * t, b + (c - b) * t
    return d + (e - d) * t


def segments(pts: list, cyclic: bool) -> list[tuple[int, int]]:
    n = len(pts)
    segs = [(i, i + 1) for i in range(n - 1)]
    if cyclic and n > 2:
        segs.append((n - 1, 0))
    return segs


def nurbs_of(pts: list, cyclic: bool = False, order: int = 4, knots="endpoint"):
    """A NURBS curve ready to evaluate: (values (n, 5) = position, radius, tilt; weights; knots; order). A curve with
    fewer points than its order is of the order it can be; a closed one repeats its first points."""
    from splatchar.model import nurbs as NB

    n = len(pts)
    k = max(2, min(int(order), n, NB.MAX_ORDER))
    Q = np.array([[*p["co"], p.get("radius", 1.0), p.get("tilt", 0.0)] for p in pts], np.float64)
    w = np.array([p.get("weight", 1.0) for p in pts], np.float64)
    if cyclic and n > 2:
        return np.concatenate([Q, Q[: k - 1]]), np.concatenate([w, w[: k - 1]]), NB.knots(n + k - 1, k, "uniform"), k
    U = NB.knots(n, k, knots) if isinstance(knots, str) else NB.check_knots(knots, n, k)
    return Q, w, U, k


def _sample_nurbs(pts, cyclic, resolution, order, knots):
    from splatchar.model import nurbs as NB

    Q, w, U, k = nurbs_of(pts, cyclic, order, knots)
    n = len(Q)
    ends = np.unique(U[k - 1 : n + 1])  # the spans with any length
    r = max(int(resolution), 1) if k > 2 or np.ptp(w) > 0 else 1
    t = np.concatenate([a + (b - a) * np.arange(r) / r for a, b in zip(ends[:-1], ends[1:], strict=True)] + [ends[-1:]])
    v = NB.curve(Q, w, U, k, t)
    if cyclic and len(pts) > 2:
        v[-1] = v[0]
    return v[:, :3], np.maximum(v[:, 3], 0.0), v[:, 4], np.interp(t, NB.greville(U, n, k), np.arange(n))


def sample(pts: list, cyclic: bool = False, kind: str = "bezier", resolution: int = 12, order: int = 4,
           knots="endpoint"):
    """Dense polyline of the curve: (points (M, 3), radius (M,), tilt in degrees (M,), control index per sample
    as a float: i + t). ``order`` and ``knots`` (endpoint, uniform or the knots themselves) are for ``nurbs``."""
    if len(pts) == 0:
        return np.zeros((0, 3)), np.zeros(0), np.zeros(0), np.zeros(0)
    if len(pts) == 1:
        c = np.asarray([pts[0]["co"]], np.float64)
        return c, np.array([pts[0].get("radius", 1.0)]), np.array([pts[0].get("tilt", 0.0)]), np.zeros(1)
    if kind == "nurbs":
        return _sample_nurbs(pts, cyclic, resolution, order, knots)
    P, R, T, U = [], [], [], []
    segs = segments(pts, cyclic)
    for k, (i, j) in enumerate(segs):
        a, b = pts[i], pts[j]
        last = k == len(segs) - 1 and not cyclic
        res = 1 if kind == "poly" else max(int(resolution), 1)
        t = np.linspace(0.0, 1.0, res + 1)[: None if last else -1]
        p0, p3 = np.asarray(a["co"], np.float64), np.asarray(b["co"], np.float64)
        if kind == "poly":
            seg = p0 + (p3 - p0) * t[:, None]
        else:
            seg = bezier(p0, np.asarray(a["right"], np.float64), np.asarray(b["left"], np.float64), p3, t)
        s = t * t * (3 - 2 * t)  # radius and tilt ease between points (Blender's default "ease" interpolation)
        P.append(seg)
        R.append(a.get("radius", 1.0) + (b.get("radius", 1.0) - a.get("radius", 1.0)) * s)
        T.append(a.get("tilt", 0.0) + (b.get("tilt", 0.0) - a.get("tilt", 0.0)) * s)
        U.append(i + t)
    if cyclic:  # close the loop: repeat the first sample
        P.append(P[0][:1])
        R.append(R[0][:1])
        T.append(T[0][:1])
        U.append(np.array([float(len(pts))]))
    return np.concatenate(P), np.concatenate(R), np.concatenate(T), np.concatenate(U)


def length(pts: list, cyclic: bool = False, kind: str = "bezier", order: int = 4, knots="endpoint") -> float:
    P = sample(pts, cyclic, kind, 64, order, knots)[0]
    return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())


# -- edits -------------------------------------------------------------------------------------------------------
def _copy(pts):
    return [dict(p, co=list(p["co"]), left=list(p["left"]), right=list(p["right"])) for p in pts]


def add(pts: list, co, at: int | None = None, cyclic: bool = False, **kw) -> list:
    """A new point at ``co``, inserted before index ``at`` (None: at the end). Pen tool's click."""
    out = _copy(pts)
    p = point(co, **kw)
    out.insert(len(out) if at is None else int(at), p)
    return recalc(out, cyclic)


def extrude(pts: list, end: int, co, cyclic: bool = False) -> list:
    """A new point after the last (end = -1 or len-1) or before the first (end = 0), carrying that end's radius
    and tilt."""
    src = pts[end] if pts else {"radius": 1.0, "tilt": 0.0}
    at = 0 if (end == 0 and len(pts) > 1) else None
    return add(pts, co, at, cyclic, radius=src.get("radius", 1.0), tilt=src.get("tilt", 0.0))


def move(pts: list, index: int, co=None, left=None, right=None, cyclic: bool = False) -> list:
    """Move a point (its handles go with it) or one of its handles. Dragging a handle of an auto point makes it
    aligned (Blender does the same); an aligned point's other handle turns to stay opposite."""
    out = _copy(pts)
    p = out[index]
    c = np.asarray(p["co"], np.float64)
    if co is not None:
        d = np.asarray(place(co)) - c
        p["co"] = list(c + d)
        p["left"] = list(np.asarray(p["left"]) + d)
        p["right"] = list(np.asarray(p["right"]) + d)
    for side, val in (("left", left), ("right", right)):
        if val is None:
            continue
        val = place(val)
        if p["handle"] in ("auto", "vector"):
            p["handle"] = "aligned" if p["handle"] == "auto" else "free"
        p[side] = list(val)
        if p["handle"] == "aligned":
            other = "right" if side == "left" else "left"
            v = np.asarray(val, np.float64) - c
            n = np.linalg.norm(v)
            lo = np.linalg.norm(np.asarray(p[other]) - c)
            if n > 1e-12:
                p[other] = list(c - v / n * lo)
    for p in out:
        p["co"] = [float(v) for v in p["co"]]
        p["left"] = [float(v) for v in p["left"]]
        p["right"] = [float(v) for v in p["right"]]
    return recalc(out, cyclic)


def subdivide(pts: list, indices, cyclic: bool = False, kind: str = "bezier") -> list:
    """Split every segment that starts at one of ``indices`` (and ends at the next) at its middle, keeping the
    curve's shape exactly (de Casteljau split)."""
    sel = {int(i) for i in indices}
    out: list = []
    n = len(pts)
    src = _copy(pts)
    news: dict[int, dict] = {}
    for i, j in segments(src, cyclic):
        if i not in sel or (j not in sel and not (len(sel) == 1)):
            continue
        a, b = src[i], src[j]
        p0, p1 = np.asarray(a["co"]), np.asarray(a["right"])
        p2, p3 = np.asarray(b["left"]), np.asarray(b["co"])
        if kind == "poly":
            m = 0.5 * (p0 + p3)
            news[i] = point(m, 0.5 * (a["radius"] + b["radius"]), 0.5 * (a["tilt"] + b["tilt"]), "vector")
            continue
        q0, q1, q2 = (p0 + p1) / 2, (p1 + p2) / 2, (p2 + p3) / 2
        r0, r1 = (q0 + q1) / 2, (q1 + q2) / 2
        m = (r0 + r1) / 2
        a["right"], b["left"] = list(q0), list(q2)
        for e in (a, b):
            if e["handle"] in ("auto", "vector"):
                e["handle"] = "free" if e["handle"] == "vector" else "aligned"
        mp = point(m, 0.5 * (a["radius"] + b["radius"]), 0.5 * (a["tilt"] + b["tilt"]), "aligned")
        mp["left"], mp["right"] = list(r0), list(r1)
        news[i] = mp
    for i in range(n):
        out.append(src[i])
        if i in news:
            out.append(news[i])
    for p in out:
        p["co"], p["left"], p["right"] = ([float(v) for v in p[k]] for k in ("co", "left", "right"))
    return recalc(out, cyclic)


def subdivide_nurbs(pts: list, indices, order: int = 4, knots="endpoint") -> tuple[list, list, int]:
    """A point more in every segment between neighbouring ``indices``, the open NURBS curve unchanged (Boehm's knot
    insertion): (points, knots, order). The order is lower than asked where the curve had too few points for it."""
    from splatchar.model import nurbs as NB

    Q, w, U, k = nurbs_of(pts, False, order, knots)
    n = len(pts)
    sel = {int(i) % n for i in indices}
    g = NB.greville(U, n, k)
    at = [0.5 * (g[i] + g[i + 1]) for i in range(n - 1) if i in sel and (i + 1 in sel or len(sel) == 1)]
    for t in at:
        Q, w, U = NB.insert_knot(Q, w, U, k, float(np.clip(t, U[k - 1], U[len(Q)])))
    out = []
    for q, wt in zip(Q, w, strict=True):
        out.append({**point(q[:3], max(float(q[3]), 0.0), q[4]), "weight": float(wt)})
    return recalc(out), U.tolist(), k


def delete(pts: list, indices, cyclic: bool = False) -> list:
    sel = {int(i) for i in indices}
    return recalc([p for i, p in enumerate(_copy(pts)) if i not in sel], cyclic)


def set_handle(pts: list, indices, handle: str, cyclic: bool = False) -> list:
    if handle not in HANDLES:
        raise ValueError(f"handle must be one of {HANDLES}")
    out = _copy(pts)
    for i in indices:
        out[int(i)]["handle"] = handle
    return recalc(out, cyclic)


def _weight(w: float) -> float:
    if not 1e-6 <= w <= 1e6:
        raise ValueError("weight must be 0.000001 to 1000000")
    return w


def set_values(pts: list, indices, radius: float | None = None, tilt: float | None = None,
               weight: float | None = None, factor: float | None = None) -> list:
    out = _copy(pts)
    for i in indices:
        if factor is not None:  # each point's own weight, so their ratios (a circle's) stay
            out[int(i)]["weight"] = _weight(float(out[int(i)].get("weight", 1.0)) * float(factor))
        if radius is not None:
            out[int(i)]["radius"] = float(radius)
        if tilt is not None:
            out[int(i)]["tilt"] = float(tilt)
        if weight is not None:
            out[int(i)]["weight"] = _weight(float(weight))
    return out


def reverse(pts: list) -> list:
    """Switch direction: points in reverse order, each point's handles swapped."""
    out = _copy(pts)[::-1]
    for p in out:
        p["left"], p["right"] = p["right"], p["left"]
    return out


def snap(pts: list, field, cyclic: bool = False, offset: float = 0.0, iters: int = 6) -> list:
    """Move every point onto the surface of ``field`` (a FieldModel or anything with distance and gradient),
    ``offset`` above it: Newton steps along the gradient. Handles move with their point."""
    out = _copy(pts)
    if not out:
        return out
    P = np.asarray([p["co"] for p in out], np.float64)
    Q = P.copy()
    for _ in range(iters):
        d = field.distance(Q) - offset
        g = field.gradient(Q)
        gn = np.maximum(np.linalg.norm(g, axis=1), 1e-12)
        Q = Q - (d / gn)[:, None] * (g / gn[:, None])
    for p, a, b in zip(out, P, Q, strict=True):
        dv = b - a
        p["co"] = [float(v) for v in b]
        p["left"] = [float(v) for v in np.asarray(p["left"]) + dv]
        p["right"] = [float(v) for v in np.asarray(p["right"]) + dv]
    return recalc(out, cyclic)


def fit(samples, tolerance: float = 0.005, cyclic: bool = False) -> list:
    """A freehand stroke (Draw tool) as a few auto Bezier points: Ramer-Douglas-Peucker keeps the points the
    stroke turns at, within ``tolerance`` metres."""
    S = np.asarray(samples, np.float64)
    if len(S) == 0:
        return []
    keep = _rdp(S, tolerance)
    pts = [point(S[i]) for i in keep]
    return recalc(pts, cyclic)


def _rdp(S: np.ndarray, tol: float) -> list[int]:
    keep = {0, len(S) - 1}
    stack = [(0, len(S) - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        ab = S[b] - S[a]
        L = np.linalg.norm(ab)
        rel = S[a + 1 : b] - S[a]
        if L < 1e-12:
            dist = np.linalg.norm(rel, axis=1)
        else:
            dist = np.linalg.norm(np.cross(rel, ab / L), axis=1)
        k = int(np.argmax(dist))
        if dist[k] > tol:
            m = a + 1 + k
            keep.add(m)
            stack += [(a, m), (m, b)]
    return sorted(keep)
