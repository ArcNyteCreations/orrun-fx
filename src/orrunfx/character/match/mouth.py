# SPDX-License-Identifier: GPL-3.0-or-later
"""Lips from body B on body A's own face (docs/plans/match-points.md).

A mouth is two sheets of skin that touch, so "nearest skin" mixes the upper and the lower lip up. Everything here goes
by the view from the front instead: the line between the lips is the deepest groove seen between the two lip edges,
found on both faces, and a point above it on A only ever takes B's skin from above it. The map is the smooth warp
through the clicked points and that line; no surface fit (on free faces it did not bring the lips' edges closer).

The change is one smooth field for both lips, so they cannot be pushed through each other. A's skin inside the mouth
stays A's own and follows the lips, fading out 18 mm in, so the mouth still opens as it did.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from . import surface as S
from . import transfer as TR
from .mesh import BodyMesh, parts_under, smoother, weld
from .wrap import similarity, thin_plate

LIMIT_MM = 3.0  # a spot of the lip line further off fails the match
SPOTS = np.linspace(0.1, 0.9, 17)  # shares of the way from the right corner to the left; every other one only checks
GROOVE = 0.0003  # m, a line between the lips shallower than this is not clear
DEEP = 0.08  # of the mouth's width: deeper than this counts as this deep, and the middle of that stretch is taken
NEAR = 3.2  # mouth widths of skin round the mouth that are looked at
MARGIN = 0.2  # of the mouth's width: skin round the lips that moves with them
FADE = 0.7  # of the way out: from here on the change fades to nothing
BAND = 0.0008  # m either side of the line where the skin follows the lips instead of being copied
INSIDE = 0.018  # m into the mouth that A's own skin follows
FINEST = 0.0003  # m


class Front:
    """The mouth of one face, seen from the front. ``V``, ``F``: the welded skin round it, in metres."""

    def __init__(self, body: BodyMesh, scale: float, points: dict[str, np.ndarray]):
        p = {k: np.asarray(v, np.float64) * scale for k, v in points.items()}
        self.points, self.right = p, p["right_corner"]
        across = p["left_corner"] - self.right
        self.width = float(np.linalg.norm(across))
        up = p["nose_tip"] - p["chin"]
        self.x = across / max(self.width, 1e-12)
        up = up - up @ self.x * self.x
        self.y = up / max(float(np.linalg.norm(up)), 1e-12)
        self.z = np.cross(self.x, self.y)
        near = np.linalg.norm(body.V * scale - (self.right + across / 2), axis=1) < NEAR * self.width
        rows = np.flatnonzero(near[body.F].all(1))
        if len(rows) < 20:
            raise ValueError("too little skin round the mouth")
        used, F = np.unique(body.F[rows], return_inverse=True)
        first, inv = weld(body.V[used])
        V, F = body.V[used[first]] * scale, inv[F.reshape(-1, 3)]
        ok = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])
        rows, F = rows[ok], F[ok]
        skin = parts_under(V, F, S.query(V, F).closest(np.array(list(p.values())))[1])
        self.rows, self.V, self.F = rows[skin], V, F[skin]  # rows: of body.F
        if np.median(S.face_normals(V, self.F)[self._facing()] @ self.z) < 0:  # the file is inside out
            self.F = self.F[:, ::-1]
        self.query = S.query(V, self.F)
        self.N = S.vertex_normals(V, self.F)
        self.line, self.depth = self._line()
        self._at = np.r_[0.0, SPOTS, 1.0]
        self._height = np.r_[0.0, (self.line - self.right) @ self.y, 0.0]
        middle = float(np.interp(0.5, self._at, self._height))
        self.above = max(float((p["upper_lip"] - self.right) @ self.y) - middle, 0.02 * self.width)
        nose = float((p["under_nose"] - self.right) @ self.y) - middle  # the nose stays as it is
        self.top = float(np.clip(nose - self.above, 0.04 * self.width, MARGIN * self.width))
        self.below = max(middle - float((p["lower_lip"] - self.right) @ self.y), 0.02 * self.width)

    def _facing(self) -> np.ndarray:
        """The triangles at the clicked points."""
        c = np.array([self.points[k] for k in ("nose_tip", "chin", "under_nose", "upper_lip", "lower_lip")])
        return S.query(self.V, self.F).closest(c)[1]

    def _line(self, steps: int = 121) -> tuple[np.ndarray, np.ndarray]:
        """(the line between the lips at SPOTS, how deep its groove is, m): at each spot rays from the front look for
        the lowest place between higher skin above and below, inside the lips' edges; one even line through all."""
        w = self.width
        round_ = 0.85 * np.sqrt(1 - (2 * SPOTS - 1) ** 2)
        top = np.maximum((self.points["upper_lip"] - self.right) @ self.y * round_, 0.02 * w) + 0.02 * w
        low = np.minimum((self.points["lower_lip"] - self.right) @ self.y * round_, -0.02 * w) - 0.02 * w
        h = low[:, None] + (top - low)[:, None] * np.linspace(0, 1, steps)
        c = self.right + (self.points["left_corner"] - self.right) * SPOTS[:, None]
        out = w  # rays start this far in front
        o = (c[:, None] + h[..., None] * self.y + out * self.z).reshape(-1, 3)
        t, f, _ = self.query.ray(o, np.tile(-self.z, (len(o), 1)), 2 * w)
        d = np.where(f >= 0, out - t, -out).reshape(h.shape)
        rim = np.minimum(np.maximum.accumulate(d[:, ::-1], 1)[:, ::-1], np.maximum.accumulate(d, 1))
        deep = np.minimum(rim - d, DEEP * w)
        at, score = 50 * h / w, 50 * deep / w  # both in mm on a mouth 50 mm wide
        best, back = score[0], []
        for k in range(1, len(SPOTS)):
            m = best[:, None] - 0.15 * (at[k - 1][:, None] - at[k][None]) ** 2
            back.append(m.argmax(0))
            best = m.max(0) + score[k]
        i = [int(best.argmax())]
        for b in reversed(back):
            i.append(int(b[i[-1]]))
        i = np.array(i[::-1])
        k = np.arange(len(SPOTS))
        height = []
        for row, j in zip(deep, i, strict=True):  # an open mouth: the middle of the gap
            a = b = int(j)
            while a > 0 and row[a - 1] >= row[j] - 1e-4:
                a -= 1
            while b < steps - 1 and row[b + 1] >= row[j] - 1e-4:
                b += 1
            height.append((a + b) / 2 / (steps - 1))
        y = low + (top - low) * np.array(height)
        z = np.maximum(d[k, i], rim[k, i] - DEEP * w)
        return self.query.closest(c + y[:, None] * self.y + z[:, None] * self.z)[0], deep[k, i]

    def place(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(share of the way from corner to corner, height over the lip line in m)"""
        d = p - self.right
        u = d @ self.x / self.width
        return u, d @ self.y - np.interp(u, self._at, self._height)

    def out(self, p: np.ndarray) -> np.ndarray:
        """0 at the middle of the mouth, 1 at the edge of what moves."""
        u, t = self.place(p)
        m = MARGIN * self.width
        r = np.hypot((u - 0.5) / (0.5 + MARGIN), t / np.where(t > 0, self.above + self.top, self.below + m))
        r[(p - self.right) @ self.z < -0.6 * self.width] = np.inf  # the back of the neck and the throat
        return r

    def seen(self, p: np.ndarray, n: np.ndarray) -> np.ndarray:
        """Skin that faces the front with nothing before it."""
        _, f, _ = self.query.ray(p + 3e-4 * self.z, np.tile(self.z, (len(p), 1)), 2 * self.width)
        return (f < 0) & (n @ self.z > 0.05)


@dataclass
class MouthMap:
    a: Front
    b: Front
    warp: Callable[[np.ndarray], np.ndarray]  # A's skin to B's, through every point and every other spot of the line
    plain: Callable[[np.ndarray], np.ndarray]  # through the clicked points alone
    scale: float
    guides: tuple
    stats: dict = field(default_factory=dict)


def lay_mouth(a: BodyMesh, b: BodyMesh, match: dict) -> MouthMap:
    side = {s: {k: np.array(p[s], np.float64) for k, p in match["points"].items() if s in p} for s in ("a", "b")}
    A, B = (Front(m, match[s]["scale"], side[s]) for m, s in ((a, "a"), (b, "b")))
    names = [k for k in A.points if k in B.points]
    pa, pb = np.array([A.points[k] for k in names]), np.array([B.points[k] for k in names])

    def through(p, q):
        s, R, t = similarity(p, q)
        bend = thin_plate(s * p @ R.T + t, q)
        return s, lambda x: bend(s * x @ R.T + t)

    s, plain = through(pa, pb)
    guides = ([f"lip line {100 * u:.0f} %" for u in SPOTS[::2]], A.line[::2], B.line[::2])
    s, warp = through(np.r_[pa, guides[1]], np.r_[pb, guides[2]])
    lips = A.V[A.out(A.V) < 1]
    gap = np.linalg.norm(B.query.closest(warp(lips))[0] - warp(lips), axis=1) if len(lips) else np.zeros(1)
    return MouthMap(A, B, warp, plain, s, guides, {"gap_median_mm": 1e3 * float(np.median(gap)) / s})


def check(m: MouthMap, limit_mm: float = LIMIT_MM) -> dict:
    """How far the spots of the lip line between the guides land from the same spots found on B, mm at A's size."""
    pa, pb = m.a.line[1::2], m.b.line[1::2]
    clear = min(float(m.a.depth.min()), float(m.b.depth.min())) > GROOVE

    def off(f):
        return 1e3 * np.linalg.norm(m.b.query.closest(f(pa))[0] - pb, axis=1) / m.scale

    errors = off(m.warp)
    rows = [{"name": f"lip line {100 * u:.0f} %", "off_mm": round(float(e), 2), "warp_mm": round(float(w), 2),
             "passed": bool(e <= limit_mm)} for u, e, w in zip(SPOTS[1::2], errors, off(m.plain), strict=True)]
    worst = round(float(errors.max()), 2)
    return {"points": rows, "worst_mm": worst, "limit_mm": limit_mm, "passed": clear and worst <= limit_mm,
            "unchecked": [] if clear else ["mouth"]}


def transfer(a: BodyMesh, m: MouthMap, match: dict, detail: float | None = None, smooth: int = 0) -> tuple[BodyMesh, dict]:
    """(A's mesh with B's lips, report)."""
    from scipy.sparse.linalg import splu

    if not 0 <= smooth <= TR.SMOOTHEST:
        raise ValueError(f"smooth is 0 to {TR.SMOOTHEST}")
    A, B, sc, given = m.a, m.b, match["a"]["scale"], len(a.F)
    if smooth:
        a = smoother(a, smooth, 1 / sc)
        A = Front(a, sc, {k: p["a"] for k, p in match["points"].items() if "a" in p})
    mid, n = A.V[A.F].mean(1), S.face_normals(A.V, A.F)
    lips = A.out(mid) < 1
    shown = np.zeros(len(mid), bool)
    shown[lips] = A.seen(mid[lips], n[lips])
    # B's skin on either side of its lip line, as far as the front shows it
    cb, nb = B.V[B.F].mean(1), S.face_normals(B.V, B.F)
    rows = np.flatnonzero(B.out(cb) < 1.8)
    rows = rows[B.seen(cb[rows], nb[rows])]
    if shown.sum() < 4 or len(rows) < 4:
        raise ValueError("no lips are seen from the front: check the points")
    if detail is None:
        detail = float(np.median(S.edge_lengths(B.V, B.F[rows]))) / m.scale
    detail = max(detail, FINEST)
    dots = TR._dots(A.V, A.F[shown])
    ids = weld(a.V)[1]
    while True:
        wide = np.zeros(len(a.F), bool)
        wide[A.rows[lips]] = True
        sizes = TR._sizes(dots, detail)
        wide |= _around(A, sizes, len(a.F))
        try:
            P, W, F, new, VT, FT, M = S.split_long(a.V * sc, ids, a.F, wide, sizes, a.VT, a.FT, a.M)
            break
        except S.TooFine:
            detail *= 1.1
    order = np.concatenate([np.flatnonzero(~wide), np.full(int(new.sum()), -1)])
    own = np.zeros(len(a.F), bool)
    own[A.rows] = True
    skin = new | np.where(order >= 0, own[order], False)
    pos, first, inv = np.unique(W, return_index=True, return_inverse=True)
    X, G = P[first], inv.ravel()[F]
    T = G[skin]
    if _flipped(A, a, sc):
        T = T[:, ::-1]
    N = S.vertex_normals(X, T)
    at = np.unique(T)
    r = np.full(len(X), np.inf)
    r[at] = A.out(X[at])
    u, t = A.place(X)
    see = np.zeros(len(X), bool)
    look = np.flatnonzero(r < 1.6)
    see[look] = A.seen(X[look], N[look])
    see &= (np.abs(t) > BAND) | (u < -0.02) | (u > 1.02)
    # the front skin takes B's
    use, H = np.unique(T[see[T].all(1)], return_inverse=True)
    H = H.reshape(-1, 3)
    x, free = X[use], r[use] < 1
    if not free.any() or free.all():
        raise ValueError("the lips have no surroundings to blend into")
    y = m.warp(x)
    ub, tb = B.place(cb[rows])
    beside = (ub <= 0) | (ub >= 1)
    for sign in (1, -1):
        g, half = t[use] * sign >= 0, rows[(tb * sign > -3e-4) | beside]
        if g.any() and len(half):
            y[g] = S.query(B.V, B.F[half]).closest(y[g])[0]
    s, R, move = similarity(x[~free], y[~free])  # B's pose and size at the lips' surroundings
    q = (y - move) @ R / s
    rim = np.flatnonzero(~free)
    pick = rim[np.unique(np.floor(q[rim] / 0.004).astype(int), axis=0, return_index=True)[1]]
    shift = np.zeros_like(X)
    fade = np.clip((r[use[free]] - FADE) / (1 - FADE), 0, 1)
    fade = 1 - fade * fade * (3 - 2 * fade)
    shift[use[free]] = fade[:, None] * (thin_plate(q[pick], x[pick], 1e-3)(q[free]) - x[free])
    # the skin behind them follows
    deep = S.walk(X, T, use[free], 0.03)
    part, K = np.unique(T[np.isfinite(deep[T]).all(1)], return_inverse=True)
    K = K.reshape(-1, 3)
    fixed = np.zeros(len(X), bool)
    fixed[use] = True
    follow = ~fixed[part] & (deep[part] < INSIDE)
    if follow.any():
        L = S.laplacian(X[part], K)[0].tocsr()  # an average of what is round it: the shift never overshoots
        shift[part[follow]] = splu(L[follow][:, follow].tocsc()).solve(-(L[follow][:, ~follow] @ shift[part[~follow]]))
    X2 = X + shift
    V = np.concatenate([a.V, P[len(a.V):] / sc])
    moved = np.linalg.norm(shift, axis=1)[inv.ravel()] > 0
    V[moved] = X2[inv.ravel()[moved]] / sc
    poly = None if a.poly is None else np.where(order >= 0, a.poly[order], -1)
    out = replace(a, V=V, F=F, poly=poly, VT=a.VT if VT is None else VT, FT=a.FT if FT is None else FT,
                  M=a.M if M is None else M)
    touched = T[(shift[T] != 0).any((1, 2))]
    n0, n1 = S.face_normals(X, touched), S.face_normals(X2, touched)
    over = np.einsum("ij,ij->i", n0, n1) < -0.2
    a2, b2, c2 = np.moveaxis(X2[touched[over]], 1, 0)
    before, after = (_through(Y, touched) for Y in (X, X2))
    report = {"detail_mm": round(1e3 * detail, 2), "size": 1.0, "smooth": smooth, "triangles": [given, len(F)],
              "points_in_region": int(free.sum()), "points_that_follow": int(follow.sum()),
              "moved_max_mm": round(1e3 * float(np.linalg.norm(shift, axis=1).max()), 2),
              "turned_over": int(over.sum()),
              "turned_over_mm2": round(5e5 * float(np.linalg.norm(np.cross(b2 - a2, c2 - a2), axis=1).sum()), 2),
              "through_each_other_before_mm": before, "through_each_other_after_mm": after,
              "open_edges_added": TR._open_edges(G) - TR._open_edges(ids[a.F])}
    return out, report


def _flipped(A: Front, a: BodyMesh, sc: float) -> bool:
    """Whether the file winds its triangles the other way round than ``A`` does."""
    n = S.face_normals(a.V * sc, a.F[A.rows[:200]])
    return float(np.median(np.einsum("ij,ij->i", n, S.face_normals(A.V, A.F[:200])))) < 0


def _around(A: Front, sizes, count: int) -> np.ndarray:
    e, te = S.edges_of(A.F)
    p, q = A.V[e[:, 0]], A.V[e[:, 1]]
    long = np.linalg.norm(p - q, axis=1) > sizes(0.5 * (p + q))
    out = np.zeros(count, bool)
    out[A.rows[long[te].any(1)]] = True
    return out


def _through(X: np.ndarray, F: np.ndarray) -> dict:
    """How much of the moved skin passes through other moved skin: edges, and how deep at most, mm."""
    e, _ = S.edges_of(F)
    d = X[e[:, 1]] - X[e[:, 0]]
    long = np.linalg.norm(d, axis=1)
    e, d, long = e[long > 1e-7], d[long > 1e-7], long[long > 1e-7]
    t, f, _ = S.query(X, F).ray(X[e[:, 0]] + 0.02 * d, d / long[:, None], long)
    hit = np.flatnonzero((f >= 0) & (t < 0.96 * long))
    hit = hit[~(F[f[hit]][:, :, None] == e[hit][:, None, :]).any((1, 2))]
    if not len(hit):
        return {"edges": 0, "deepest": 0.0}
    n = S.face_normals(X, F[f[hit]])
    over = np.minimum(np.abs(np.einsum("ij,ij->i", X[e[hit, 0]] - X[F[f[hit], 0]], n)),
                      np.abs(np.einsum("ij,ij->i", X[e[hit, 1]] - X[F[f[hit], 0]], n)))
    return {"edges": len(hit), "deepest": round(1e3 * float(over.max()), 2)}
