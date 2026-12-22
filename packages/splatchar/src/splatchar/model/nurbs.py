# SPDX-License-Identifier: GPL-3.0-or-later
"""NURBS curves and surfaces (Piegl & Tiller, The NURBS Book, 1997), and the distance to a surface (recipe kind
``nurbs``).

A B-spline of order k (degree k - 1) over n control points has a knot vector of n + k numbers that never go down; the
curve is defined between knots k - 1 and n. Weights make it rational, which is what lets one be an exact circle.

The ``nurbs`` recipe kind: ``points`` ([x, y, z, weight] rows, v fastest), ``nu`` and ``nv``, ``order_u``,
``order_v``, ``knots_u``, ``knots_v``, ``thickness`` (a sheet: this thick, centred on the surface) or ``solid`` true
(a closed surface: the space inside it, grown by half the thickness). The distance is to the closest point of the
surface, by Newton's method on (u, v) from the nearest samples (Ma & Hewitt 2003), so it is a true distance.
"""

from __future__ import annotations

import numpy as np

MAX_ORDER = 6
MAX_SIDE = 256  # control points along u or v
STARTS = 4  # samples Newton starts from: the nearest, then the nearest that lie apart from those
NEAR = 48  # how many near samples they are picked from
STEPS = 40


def knots(n: int, order: int, kind: str = "endpoint") -> np.ndarray:
    """``endpoint``: the curve starts and ends on its end points; ``uniform``: evenly spaced (it stops short of
    them, and closes smoothly when the points wrap)."""
    if not 2 <= order <= MAX_ORDER:
        raise ValueError(f"NURBS order must be 2..{MAX_ORDER}")
    if n < order:
        raise ValueError(f"a NURBS of order {order} needs at least {order} points, got {n}")
    if kind == "uniform":
        return np.arange(n + order, dtype=np.float64)
    if kind != "endpoint":
        raise ValueError("knots are endpoint or uniform")
    return np.concatenate([np.zeros(order - 1), np.linspace(0.0, 1.0, n - order + 2), np.ones(order - 1)])


def check_knots(U, n: int, order: int) -> np.ndarray:
    U = np.asarray(U, np.float64)
    if U.shape != (n + order,) or not np.all(np.isfinite(U)):
        raise ValueError(f"{n} points of order {order} need {n + order} knots, got {U.size}")
    if np.any(np.diff(U) < 0) or not U[n] > U[order - 1]:
        raise ValueError("knots must not go down, and must span some length")
    return U


def span_of(U: np.ndarray, order: int, t: np.ndarray) -> np.ndarray:
    """The knot span i (U[i] <= t < U[i + 1]) each parameter lies in, the last one at the curve's end."""
    n = len(U) - order
    s = np.searchsorted(U, t, side="right") - 1
    last = int(np.searchsorted(U, U[n], side="left")) - 1  # the last span with any length
    return np.clip(s, order - 1, max(last, order - 1))


def basis(U: np.ndarray, order: int, t: np.ndarray, span: np.ndarray, der: int = 0) -> np.ndarray:
    """The ``order`` basis functions that are not zero at each t (or their ``der``-th derivatives), for points
    span - order + 1 .. span; (N, order)."""
    N = len(t)
    if order == 1:
        return np.ones((N, 1)) if der == 0 else np.zeros((N, 1))
    low = basis(U, order - 1, t, span, max(der - 1, 0))
    p = order - 1
    out = np.zeros((N, order))
    for j in range(p):  # function j of the lower order feeds j and j + 1 here
        i = span - p + 1 + j
        a, b = U[i], U[i + p]
        w = low[:, j] / np.where(b > a, b - a, 1.0) * (b > a)
        if der == 0:
            out[:, j] += (b - t) * w
            out[:, j + 1] += (t - a) * w
        else:
            out[:, j] -= p * w
            out[:, j + 1] += p * w
    return out


def curve(co, w, U, order: int, t) -> np.ndarray:
    """Points of a NURBS curve at parameters t; ``co`` (n, d)."""
    co, w = np.asarray(co, np.float64), np.asarray(w, np.float64)
    U, t = np.asarray(U, np.float64), np.atleast_1d(np.asarray(t, np.float64))
    s = span_of(U, order, t)
    B = basis(U, order, t, s)
    idx = s[:, None] - order + 1 + np.arange(order)
    bw = B * w[idx]
    return np.einsum("nj,njd->nd", bw, co[idx]) / bw.sum(1)[:, None]


def insert_knot(co, w, U, order: int, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One more knot at t and one more point, the curve unchanged (Boehm 1980)."""
    co, w, U = np.asarray(co, np.float64), np.asarray(w, np.float64), np.asarray(U, np.float64)
    n, p = len(co), order - 1
    H = np.c_[co * w[:, None], w]
    k = int(span_of(U, order, np.array([t]))[0])
    Q = np.empty((n + 1, H.shape[1]))
    Q[: k - p + 1] = H[: k - p + 1]
    Q[k + 1 :] = H[k:]
    for i in range(k - p + 1, k + 1):
        span = U[i + p] - U[i]
        a = (t - U[i]) / span if span > 0 else 0.0
        Q[i] = a * H[i] + (1 - a) * H[i - 1]
    return Q[:, :-1] / Q[:, -1:], Q[:, -1], np.insert(U, k + 1, t)


def greville(U: np.ndarray, n: int, order: int) -> np.ndarray:
    """Where along the parameter each control point sits (the mean of its inner knots)."""
    return np.array([U[i + 1 : i + order].mean() for i in range(n)])


# -- surfaces ---------------------------------------------------------------------------------------------------------
def check(n: dict) -> None:
    from .recipe import RecipeError

    nu, nv = int(n.get("nu", 0)), int(n.get("nv", 0))
    P = np.asarray(n.get("points", ()), np.float64)
    if not (2 <= nu <= MAX_SIDE and 2 <= nv <= MAX_SIDE) or P.shape != (nu * nv, 4) or not np.all(np.isfinite(P)):
        raise RecipeError(f"a NURBS surface needs nu x nv points [x, y, z, weight], 2..{MAX_SIDE} a side")
    if np.any(P[:, 3] <= 0):
        raise RecipeError("NURBS weights must be above 0")
    try:
        for a, m in (("u", nu), ("v", nv)):
            k = int(n.get(f"order_{a}", 0))
            if not 2 <= k <= min(MAX_ORDER, m):
                raise ValueError(f"order_{a} must be 2..{min(MAX_ORDER, m)} for {m} points")
            check_knots(n.get(f"knots_{a}", ()), m, k)
    except ValueError as e:
        raise RecipeError(str(e)) from None
    if not float(n.get("thickness", 0.0)) >= 0 or (not n.get("solid") and not float(n.get("thickness", 0.0)) > 0):
        raise RecipeError("a NURBS sheet needs a thickness")


def _uphill(a, b, c, uu, vv):
    """The second derivatives [[a, b], [b, c]] with every downward curvature turned up, so a step from them always
    goes down and leaves a saddle or a ridge fast (Dauphin et al. 2014). Curvatures are judged per metre along u
    and v (``uu``, ``vv``: the squared lengths of Su and Sv)."""
    ridge = 1e-9 * (uu + vv) + 1e-300
    su, sv = np.sqrt(uu + ridge), np.sqrt(vv + ridge)
    x, y, z = a / (su * su), b / (su * sv), c / (sv * sv)
    m, h = 0.5 * (x + z), np.hypot(0.5 * (x - z), y)
    hi, lo = np.maximum(np.abs(m + h), 1e-9), np.maximum(np.abs(m - h), 1e-9)
    # |A| = p A + q for a 2 x 2 matrix with eigenvalues m + h and m - h
    p = np.where(h > 0, (hi - lo) / np.where(h > 0, 2 * h, 1.0), 0.0)
    q = np.where(h > 0, hi - p * (m + h), hi)
    ok = m - h > 1e-9
    p, q = np.where(ok, 1.0, p), np.where(ok, 0.0, q)
    return (p * x + q) * su * su, p * y * su * sv, (p * z + q) * sv * sv


class Surface:
    """One nurbs node, ready to measure to: its samples (Newton's starts) and which way is out."""

    def __init__(self, n: dict):
        from scipy.spatial import cKDTree

        self.nu, self.nv = int(n["nu"]), int(n["nv"])
        P = np.asarray(n["points"], np.float64).reshape(self.nu, self.nv, 4)
        self.H = np.concatenate([P[..., :3] * P[..., 3:], P[..., 3:]], -1)  # homogeneous: (wx, wy, wz, w)
        self.box = P[..., :3].reshape(-1, 3).min(0), P[..., :3].reshape(-1, 3).max(0)
        self.k = int(n["order_u"]), int(n["order_v"])
        self.U = np.asarray(n["knots_u"], np.float64), np.asarray(n["knots_v"], np.float64)
        self.solid = bool(n.get("solid", False))
        self.half = 0.5 * float(n.get("thickness", 0.0))
        self.lo = np.array([self.U[a][self.k[a] - 1] for a in (0, 1)])
        self.hi = np.array([self.U[a][m] for a, m in ((0, self.nu), (1, self.nv))])
        size = float(np.linalg.norm(self.box[1] - self.box[0]))
        self.wrap = np.array([self._closed(a, 1e-9 * size) for a in (0, 1)])
        grid = [self._samples(a) for a in (0, 1)]
        self.step = np.array([float(np.diff(g).max()) for g in grid])
        uu, vv = np.meshgrid(*grid, indexing="ij")
        uv = np.stack([uu.ravel(), vv.ravel()], 1)
        S, Su, Sv = self.derivs(uv, 1)
        # starts: not the second edge of a seam, nor an edge that is one point (Newton could not tell which way to go)
        keep = np.minimum(np.linalg.norm(Su, axis=1) * (self.hi - self.lo)[0],
                          np.linalg.norm(Sv, axis=1) * (self.hi - self.lo)[1]) > 1e-9 * size  # fmt: skip
        for a in (0, 1):
            keep &= ~(self.wrap[a] & (uv[:, a] >= self.hi[a]))
        keep = keep if keep.any() else np.ones(len(uv), bool)
        self.uv, self.starts = uv[keep], S[keep]
        self.tree = cKDTree(self.starts)
        self.out = 1.0
        if self.solid:  # the volume its samples close round, by its sign
            G = S.reshape(len(grid[0]), len(grid[1]), 3)
            a, b, c, d = G[:-1, :-1], G[1:, :-1], G[1:, 1:], G[:-1, 1:]
            vol = float((np.cross(a, b) * c).sum() + (np.cross(a, c) * d).sum())
            self.out = 1.0 if vol >= 0 else -1.0

    def _closed(self, a: int, tol: float) -> bool:
        """Whether the surface's two edges across parameter ``a`` are the same curve."""
        t = np.linspace(self.lo[1 - a], self.hi[1 - a], 17)
        ends = []
        for e in (self.lo[a], self.hi[a]):
            uv = np.empty((17, 2))
            uv[:, a], uv[:, 1 - a] = e, t
            ends.append(self.derivs(uv, 0)[0])
        return bool(np.abs(ends[0] - ends[1]).max() <= tol)

    def _samples(self, a: int) -> np.ndarray:
        """Parameters of the samples: a few in every knot span, with both ends."""
        k = np.unique(np.clip(self.U[a], self.lo[a], self.hi[a]))
        per = 3 * self.k[a]
        return np.concatenate([np.linspace(k[i], k[i + 1], per, endpoint=False) for i in range(len(k) - 1)] + [k[-1:]])

    def derivs(self, uv: np.ndarray, order: int = 2) -> list[np.ndarray]:
        """[S] or [S, Su, Sv, Suu, Suv, Svv] at (N, 2) parameters."""
        s = [span_of(self.U[a], self.k[a], uv[:, a]) for a in (0, 1)]
        B = [[basis(self.U[a], self.k[a], uv[:, a], s[a], d) for d in range(order + 1)] for a in (0, 1)]
        i = s[0][:, None] - self.k[0] + 1 + np.arange(self.k[0])
        j = s[1][:, None] - self.k[1] + 1 + np.arange(self.k[1])
        C = self.H[i[:, :, None], j[:, None, :]]

        def at(du, dv):
            return np.einsum("ni,nj,nijd->nd", B[0][du], B[1][dv], C)

        A = at(0, 0)
        w = A[:, 3:]
        S = A[:, :3] / w
        if order == 0:
            return [S]
        Au, Av = at(1, 0), at(0, 1)
        Su, Sv = (Au[:, :3] - Au[:, 3:] * S) / w, (Av[:, :3] - Av[:, 3:] * S) / w
        if order == 1:
            return [S, Su, Sv]
        Auu, Auv, Avv = at(2, 0), at(1, 1), at(0, 2)
        Suu = (Auu[:, :3] - 2 * Au[:, 3:] * Su - Auu[:, 3:] * S) / w
        Suv = (Auv[:, :3] - Au[:, 3:] * Sv - Av[:, 3:] * Su - Auv[:, 3:] * S) / w
        Svv = (Avv[:, :3] - 2 * Av[:, 3:] * Sv - Avv[:, 3:] * S) / w
        return [S, Su, Sv, Suu, Suv, Svv]

    def _hold(self, uv: np.ndarray) -> np.ndarray:
        """Parameters kept on the surface: round again where it closes, else stopped at the edge."""
        L = self.hi - self.lo
        out = np.clip(uv, self.lo, self.hi)
        for a in (0, 1):
            if self.wrap[a]:
                out[:, a] = self.lo[a] + np.mod(uv[:, a] - self.lo[a], L[a])
        return out

    def closest(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The closest surface point's distance and (u, v) for each point."""
        N = len(p)
        near = self.tree.query(p, k=min(NEAR, len(self.uv)), workers=-1)[1].reshape(N, -1)
        free = np.ones(near.shape, bool)
        best, buv = np.full(N, np.inf), np.zeros((N, 2))
        for _ in range(STARTS):
            on = np.flatnonzero(free.any(1))
            if not len(on):
                break
            uv = self.uv[near[on, free[on].argmax(1)]]
            apart = np.abs(self.uv[near[on]] - uv[:, None])
            for a in (0, 1):
                if self.wrap[a]:
                    apart[..., a] = np.minimum(apart[..., a], self.hi[a] - self.lo[a] - apart[..., a])
            free[on] &= (apart > 2.5 * self.step).any(2)  # the next start lies apart from this one
            d2, uv = self._newton(p[on], uv.copy())
            m = d2 < best[on]
            best[on[m]], buv[on[m]] = d2[m], uv[m]
        return np.sqrt(best), buv

    def _newton(self, p: np.ndarray, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        N = len(p)
        cur, d2 = uv, np.full(N, np.inf)
        try_uv, move, lam = uv, np.zeros((N, 2)), np.ones(N)
        for it in range(STEPS):
            S, Su, Sv, Suu, Suv, Svv = self.derivs(try_uv)
            r = S - p
            e = np.einsum("nd,nd->n", r, r)
            ok = e <= d2
            lam = np.where(ok, 1.0, lam * 0.25)
            cur = np.where(ok[:, None], try_uv, cur)
            d2 = np.where(ok, e, d2)
            if it == STEPS - 1 or (it and not (np.abs(lam[:, None] * move) > 1e-14 * (self.hi - self.lo)).any()):
                break

            def dot(a, b):
                return np.einsum("nd,nd->n", a, b)

            f, g = dot(r, Su), dot(r, Sv)
            uu, uv_, vv = dot(Su, Su), dot(Su, Sv), dot(Sv, Sv)
            a, b, c = uu + dot(r, Suu), uv_ + dot(r, Suv), vv + dot(r, Svv)
            a, b, c = _uphill(a, b, c, uu, vv)
            # an edge the step would leave through holds that parameter; the other one still moves
            stop = [np.zeros(N, bool) if self.wrap[k] else
                    ((try_uv[:, k] <= self.lo[k]) & (h > 0)) | ((try_uv[:, k] >= self.hi[k]) & (h < 0))
                    for k, h in ((0, f), (1, g))]  # fmt: skip
            det = a * c - b * b
            du, dv = -(c * f - b * g) / det, -(a * g - b * f) / det
            du, dv = np.where(stop[1], -f / a, du), np.where(stop[0], -g / c, dv)
            step = np.stack([np.where(stop[0], 0.0, du), np.where(stop[1], 0.0, dv)], 1)
            step = np.clip(step, -2 * self.step, 2 * self.step)
            move = np.where(ok[:, None], step, move)
            try_uv = self._hold(cur + lam[:, None] * move)
        return d2, cur

    def normal(self, uv: np.ndarray) -> np.ndarray:
        """The outward side at (u, v): the unit normals just round it, summed, so a pole or a crease has one too."""
        e = 1e-5 * (self.hi - self.lo)
        n = np.zeros((len(uv), 3))
        for su in (-1.0, 1.0):
            for sv in (-1.0, 1.0):
                _, Su, Sv = self.derivs(self._hold(uv + e * [su, sv]), 1)
                c = np.cross(Su, Sv)
                L = np.linalg.norm(c, axis=1)
                n += c / np.where(L > 0, L, 1.0)[:, None]
        return self.out * n

    def distance(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, np.float64).reshape(-1, 3)
        if not len(p):
            return np.zeros(0)
        d, uv = self.closest(p)
        if self.solid:
            away = np.einsum("nd,nd->n", p - self.derivs(uv, 0)[0], self.normal(uv))
            d = np.where(away < 0, -d, d)
        return d - self.half

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.box[0] - self.half, self.box[1] + self.half  # it lies in its points' hull (weights > 0)


# -- shapes -----------------------------------------------------------------------------------------------------------
ARC = np.array([[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1], [1, 0]], np.float64)
ARC_W = np.array([1, np.sqrt(0.5)] * 4 + [1.0])
ARC_KNOTS = [0, 0, 0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1, 1, 1]
HALF_KNOTS = [0, 0, 0, 0.5, 0.5, 1, 1, 1]


def _revolved(profile, w, order: int, U) -> dict:
    """A profile [[radius, z], ...] turned all the way round z: exact circles (a quadratic in four arcs)."""
    P = [[r * c, r * s, z, wa * wp] for (c, s), wa in zip(ARC, ARC_W, strict=True)
         for (r, z), wp in zip(profile, w, strict=True)]  # fmt: skip
    return {"points": [[float(v) for v in q] for q in P], "nu": 9, "nv": len(profile), "order_u": 3, "order_v": order,
            "knots_u": list(ARC_KNOTS), "knots_v": [float(v) for v in U]}  # fmt: skip


def sphere(r: float) -> dict:
    s = np.sqrt(0.5)
    return {**_revolved([[0, -r], [r, -r], [r, 0], [r, r], [0, r]], [1, s, 1, s, 1], 3, HALF_KNOTS), "solid": True}


def torus(major: float, minor: float) -> dict:
    return {**_revolved(ARC * minor + [major, 0.0], ARC_W, 3, ARC_KNOTS), "solid": True}


def tube(r: float, height: float) -> dict:
    return _revolved([[r, -0.5 * height], [r, 0.5 * height]], [1, 1], 2, [0, 0, 1, 1])


def sheet(width: float, depth: float, nu: int = 4, nv: int = 4, order: int = 4) -> dict:
    ku, kv = min(order, nu), min(order, nv)
    P = [[float(x), float(y), 0.0, 1.0] for x in np.linspace(-0.5 * width, 0.5 * width, nu)
         for y in np.linspace(-0.5 * depth, 0.5 * depth, nv)]  # fmt: skip
    return {"points": P, "nu": nu, "nv": nv, "order_u": ku, "order_v": kv, "knots_u": knots(nu, ku).tolist(),
            "knots_v": knots(nv, kv).tolist()}  # fmt: skip


def closes(n: dict) -> bool:
    """Whether the surface bounds a solid: across each parameter its two edges meet, or shrink to a point."""
    s = Surface({**n, "solid": False, "thickness": 1.0})
    tol = 1e-9 * float(np.linalg.norm(s.box[1] - s.box[0]))
    for a in (0, 1):
        if s.wrap[a]:
            continue
        for e in (s.lo[a], s.hi[a]):
            uv = np.empty((17, 2))
            uv[:, a], uv[:, 1 - a] = e, np.linspace(s.lo[1 - a], s.hi[1 - a], 17)
            if np.ptp(s.derivs(uv, 0)[0], axis=0).max() > tol:
                return False
    return True
