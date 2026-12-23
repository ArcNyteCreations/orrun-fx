# SPDX-License-Identifier: GPL-3.0-or-later
"""Lips from body B on body A's own face (docs/plans/match-points.md).

A mouth is two sheets of skin that touch, so "nearest skin" mixes the upper and the lower lip up. Everything here goes
by the view from the front instead: the line between the lips is the deepest groove seen between the two lip edges,
found on both faces, and a point above it on A only ever takes B's skin from above it. The smooth warp through the
clicked points and that line says which place on B belongs to a place on A.

B's surface is not copied point by point: that tore CC4's lips into creased slivers. The two faces are compared at
places 2 mm apart, and the smoothest field of shifts through those moves A's own rounded triangles.
The change is one smooth field for both lips, so they cannot be pushed through each other. A's skin inside the mouth
stays A's own and follows the lips, fading out 22 mm in, so the mouth still opens as it did.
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
MARGIN = 0.3  # of the mouth's width: skin over and under the lips that moves with them, but never the nose
SIDE = 0.45  # the same beside the corners
ROOM = 0.4  # of the skin between a lip's edge and the end of what moves: a fuller lip may take this much, no more
BAND = 0.0008  # m either side of the line where the skin follows the lips instead of being copied
INSIDE = 0.022  # m behind the face that A's own skin follows, less and less
LIP = 0.004  # m behind the face where it still follows whole: the lips' own thickness
CREASED = 1.0  # % of the edges round a clean mouth that may be bent sharply
DETAIL = 0.0010  # m, the triangles round the mouth
ROUNDED = 1.3  # of the way out: A's triangles are rounded this far
EVERY = 0.0018  # m between the places where the two faces are compared
STIFF = 0.1  # m: the same for the difference between the two faces round the lips
SOFT = 0.004  # m: how stiff the field of shifts is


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
        d = self.front(o, 2 * w)
        d = np.where(np.isnan(d), -out, out + d).reshape(h.shape)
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

    def front(self, o: np.ndarray, reach: float) -> np.ndarray:
        """How far before ``o`` the first skin is, seen along the view (so negative); nan without any. A ray that runs
        exactly along an edge can slip through and see the back of the head: of three close ones the nearest counts."""
        best = np.full(len(o), np.nan)
        for side in (0.0, 7e-5, -7e-5):
            t, f, _ = self.query.ray(o + side * self.x + 0.6 * side * self.y, np.tile(-self.z, (len(o), 1)), reach)
            best = np.fmax(best, np.where(f >= 0, -t, np.nan))
        return best

    def deepest(self) -> tuple[float, float]:
        """(height over the lip line, depth) in m of the deepest groove that runs across the middle of the face
        anywhere between chin and nose. If that is not the lip line, the line was looked for in the wrong place."""
        w, u = self.width, np.linspace(0.3, 0.7, 9)
        low, top = ((self.points[k] - self.right) @ self.y for k in ("chin", "under_nose"))
        step = 0.0003
        h = np.arange(low - 0.1 * w, top - 0.06 * w, step)
        line = np.interp(u, self._at, self._height)
        o = self.right + u[:, None, None] * w * self.x + (line - line.mean() + h[:, None]).T[..., None] * self.y + w * self.z
        d = self.front(o.reshape(-1, 3), 2 * w)
        d = np.where(np.isnan(d), -2 * w, d).reshape(len(u), len(h))
        n = max(int(0.07 * w / step), 2)
        pad = np.pad(d, ((0, 0), (n, n)), constant_values=-2 * w)
        see = np.lib.stride_tricks.sliding_window_view(pad, n + 1, axis=1)
        g = np.median(np.minimum(see[:, :len(h)].max(2), see[:, n:].max(2)) - d, 0)
        k = int(g.argmax())
        return float(h[k] - line.mean()), float(g[k])

    def place(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(share of the way from corner to corner, height over the lip line in m)"""
        d = p - self.right
        u = d @ self.x / self.width
        return u, d @ self.y - np.interp(u, self._at, self._height)

    def out(self, p: np.ndarray) -> np.ndarray:
        """0 at the middle of the mouth, 1 at the edge of what moves."""
        u, t = self.place(p)
        m = MARGIN * self.width
        r = np.hypot((u - 0.5) / (0.5 + SIDE), t / np.where(t > 0, self.above + self.top, self.below + m))
        r[(p - self.right) @ self.z < -0.6 * self.width] = np.inf  # the back of the neck and the throat
        return r

    def creased(self) -> tuple[float, float]:
        """(% of the edges' length round the mouth that is bent over 25 degrees, % of the skin's area that a viewer
        in front sees from behind), without the line between the lips, which is a fold by nature."""
        c, n = self.V[self.F].mean(1), S.face_normals(self.V, self.F)
        u, t = self.place(c)
        k = np.flatnonzero((self.out(c) < 1) & ((np.abs(t) > 0.05 * self.width) | (u < -0.05) | (u > 1.05)))
        _, f, _ = self.query.ray(c[k] + 3e-4 * self.z, np.tile(self.z, (len(k), 1)), 2 * self.width)
        k = k[f < 0]
        if len(k) < 4:
            return 100.0, 100.0
        size = np.linalg.norm(np.cross(self.V[self.F[k, 1]] - self.V[self.F[k, 0]], self.V[self.F[k, 2]] - self.V[self.F[k, 0]]), axis=1)
        e, te = S.edges_of(self.F[k])
        o = np.argsort(te.ravel(), kind="stable")
        edge, tri = te.ravel()[o], k[np.repeat(np.arange(len(k)), 3)[o]]
        two = np.flatnonzero(edge[1:] == edge[:-1])
        long = np.linalg.norm(self.V[e[edge[two], 0]] - self.V[e[edge[two], 1]], axis=1)
        bent = np.einsum("ij,ij->i", n[tri[two]], n[tri[two + 1]]) < np.cos(np.radians(25))
        return 100 * float(long[bent].sum() / long.sum()), 100 * float(size[n[k] @ self.z < 0].sum() / size.sum())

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
    for f in (m.a, m.b):  # the crease under the lower lip is a groove too, and a deeper one elsewhere is the mouth
        off_by, deep = f.deepest()
        clear &= abs(off_by) < 0.08 * f.width or deep < 1.3 * float(np.median(f.depth))

    def off(f):
        return 1e3 * np.linalg.norm(m.b.query.closest(f(pa))[0] - pb, axis=1) / m.scale

    errors = off(m.warp)
    rows = [{"name": f"lip line {100 * u:.0f} %", "off_mm": round(float(e), 2), "warp_mm": round(float(w), 2),
             "passed": bool(e <= limit_mm)} for u, e, w in zip(SPOTS[1::2], errors, off(m.plain), strict=True)]
    worst = round(float(errors.max()), 2)
    return {"points": rows, "worst_mm": worst, "limit_mm": limit_mm, "passed": clear and worst <= limit_mm,
            "unchecked": [] if clear else ["mouth"]}


def transfer(a: BodyMesh, m: MouthMap, match: dict, detail: float = DETAIL, smooth: int = 0) -> tuple[BodyMesh, dict]:
    """(A's mesh with its lips in the shape of B's, report). ``detail``: how fine A's triangles round the mouth are made,
    m. ``smooth``: as for the chest, A's whole skin."""
    if not 0 <= smooth <= TR.SMOOTHEST:
        raise ValueError(f"smooth is 0 to {TR.SMOOTHEST}")
    sc, given, gaps = match["a"]["scale"], len(a.F), TR._open_edges(weld(a.V)[1][a.F])
    at = {k: p["a"] for k, p in match["points"].items() if "a" in p}
    if smooth:
        a = smoother(a, smooth, 1 / sc)
    A = m.a if not smooth else Front(a, sc, at)
    rounded = 0
    while rounded < TR.SMOOTHEST:  # A's own coarse triangles, rounded: a finer shape on flat facets shows every facet
        part = A.out(A.V[A.F].mean(1)) < ROUNDED
        if not part.any() or np.median(S.edge_lengths(A.V, A.F[part])) <= detail:
            break
        only = np.zeros(len(a.F), bool)
        only[A.rows[part]] = True
        a, rounded = smoother(a, 1, 1 / sc, only), rounded + 1
        A = Front(a, sc, at)
    X, T = A.V, A.F
    r = A.out(X)
    lips = np.flatnonzero((r < 1) & (np.bincount(T.ravel(), minlength=len(X)) > 0))
    see = lips[A.seen(X[lips], A.N[lips])]
    if len(see) < 4:
        raise ValueError("no lips are seen from the front: check the points")
    p, d, fits = _samples(m)
    behind = _front_depth(p, A, X[lips]) - (X[lips] - A.right) @ A.z  # by depth, not along the skin: the mouth's
    move = lips[behind < INSIDE]  # floor must make way for a lower lip that sits further back
    keep = _ease((behind[behind < INSIDE] - LIP) / (INSIDE - LIP)) * _ease((r[move] - 0.9) / 0.1)
    full = np.zeros_like(X)
    full[move] = keep[:, None] * _field(p, d, SOFT)(X[move])
    for share in (1.0, 0.85, 0.7, 0.55, 0.4):  # as much of the change as the skin takes without folding
        shift = share * full
        X2 = X + shift
        touched = T[(shift[T] != 0).any((1, 2))]
        n0, n1 = S.face_normals(X, touched), S.face_normals(X2, touched)
        over = np.einsum("ij,ij->i", n0, n1) < 0
        if not over.any():
            break
    V = a.V.copy()
    used = np.unique(a.F[A.rows])
    from scipy.spatial import KDTree

    row = KDTree(X).query(a.V[used] * sc)[1]  # every vertex of the file on the skin, also a UV seam's second one
    go = np.linalg.norm(shift[row], axis=1) > 0
    V[used[go]] += shift[row[go]] / sc
    before, after = (_through(Y, touched) for Y in (X, X2))
    report = {"detail_mm": round(1e3 * detail, 2), "size": 1.0, "smooth": smooth, "rounded": rounded,
              "triangles": [given, len(a.F)], "points_in_region": len(see), "points_that_follow": len(move) - len(see),
              "moved_max_mm": round(1e3 * float(np.linalg.norm(shift, axis=1).max()), 2),
              "share": share,
              "lips_height_kept": [round(fits[1], 2), round(fits[-1], 2)],
              "turned_over": int(over.sum()),
              "open_edges_added": TR._open_edges(weld(a.V)[1][a.F]) - gaps,
              "through_each_other_before_mm": before, "through_each_other_after_mm": after}
    out = replace(a, V=V)
    after = Front(out, sc, at)
    report["look"] = look(m.a, after, m.b)
    shown = [_teeth_shown(f, mesh, sc) for f, mesh in ((A, a), (after, out))]
    report["look"] |= {"teeth_shown": shown, "passed": report["look"]["passed"] and shown[1] <= shown[0] + 0.3}
    return out, report


def look(before: Front, after: Front, source: Front | None = None) -> dict:
    """Whether the lips look like lips, from the numbers alone: how much of the skin seen round the mouth is creased (%
    of its edges bent over 25 degrees, off the lip line), how much of it faces backwards, and how deep the line between
    the lips is against the two faces the shape comes from. ``passed`` False: a mess."""
    c0, c1 = before.creased(), after.creased()
    line = [1e3 * float(np.median(f.depth)) for f in (before, after)]
    least = min(line[0], 1e3 * float(np.median(source.depth)) * before.width / source.width) if source else line[0]
    return {"creased": [round(c0[0], 2), round(c1[0], 2)], "backwards": [round(c0[1], 3), round(c1[1], 3)],
            "line_deep_mm": [round(x, 2) for x in line],
            "passed": bool(c1[0] <= max(c0[0], CREASED) and c1[1] <= c0[1] + 0.05 and line[1] > 0.3 * least)}


def _teeth_shown(f: Front, body: BodyMesh, scale: float) -> float:
    """% of the view of the mouth where the file's other parts (teeth, tongue) stand before the skin."""
    rest = np.ones(len(body.F), bool)
    rest[f.rows] = False
    middle = f.right + f.width / 2 * f.x
    rest &= np.linalg.norm(body.V[body.F[:, 0]] * scale - middle, axis=1) < NEAR * f.width
    if not rest.any():
        return 0.0
    used, F = np.unique(body.F[rest], return_inverse=True)
    x, y = np.meshgrid(np.linspace(-0.6, 0.6, 121) * f.width, np.linspace(-0.4, 0.3, 71) * f.width)
    o = middle + x.reshape(-1, 1) * f.x + y.reshape(-1, 1) * f.y + f.width * f.z
    t, k, _ = S.query(body.V[used] * scale, F.reshape(-1, 3)).ray(o, np.tile(-f.z, (len(o), 1)), 2 * f.width)
    return round(100 * float(((k >= 0) & (-t > np.nan_to_num(f.front(o, 2 * f.width), nan=-9.0) + 1e-4)).mean()), 2)


def _front_depth(p: np.ndarray, A: Front, x: np.ndarray) -> np.ndarray:
    """How far forward the face is before each of ``x``, evened over the places ``p``: the slit does not show in it."""
    from scipy.spatial import KDTree

    plane = np.stack([A.x, A.y], 1)
    d, i = KDTree(p @ plane).query(x @ plane, k=8)
    w = 1 / (d + 1e-3) ** 2
    return (w * ((p - A.right) @ A.z)[i]).sum(1) / w.sum(1)


def _ease(x: np.ndarray) -> np.ndarray:
    """1 up to 0, 0 from 1 on, even in between."""
    x = np.clip(x, 0, 1)
    return 1 - x * x * (3 - 2 * x)


def _samples(m: MouthMap) -> tuple[np.ndarray, np.ndarray, dict[int, float]]:
    """(places on A's face, how far each has to move to take B's shape, m; how much of its height the upper (1) and the
    lower (-1) lip keeps to fit in): evenly spread as seen from the front, with none in the line itself, where the
    depth is the mouth's and not the lips'."""
    A, B, w = m.a, m.b, m.a.width
    u, h = np.meshgrid(np.arange(-1.0, 2.0, EVERY / w), np.arange(-0.9 * w, 0.7 * w, EVERY))
    o = A.right + u.reshape(-1, 1) * w * A.x + h.reshape(-1, 1) * A.y + w * A.z
    t, f, _ = A.query.ray(o, np.tile(-A.z, (len(o), 1)), 2 * w)
    p, n = o - t[:, None] * A.z, S.face_normals(A.V, A.F)[f]
    r = A.out(p)
    ok = (f >= 0) & (r < 1.5) & (n @ A.z > 0.15)
    p, r = p[ok], r[ok]
    u, t = A.place(p)
    ok = (np.abs(t) > BAND) | (u < 0) | (u > 1)
    lip = np.hypot((u - 0.5) / 0.5, t / np.where(t > 0, A.above, A.below))  # 1 at the lips' edge
    for which, apart in (((lip > 1.3) & (r < 1), 2 * EVERY), (r >= 1, 4 * EVERY)):  # fewer where little changes
        k = np.flatnonzero(ok & which)
        _, one = np.unique(np.floor(p[k] / apart).astype(int), axis=0, return_index=True)
        drop = np.ones(len(k), bool)
        drop[one] = False
        ok[k[drop]] = False
    p, r, u, t, lip = p[ok], r[ok], u[ok], t[ok], lip[ok]
    y = m.warp(p)
    cb, nb = B.V[B.F].mean(1), S.face_normals(B.V, B.F)
    rows = np.flatnonzero(B.out(cb) < 2.2)
    rows = rows[B.seen(cb[rows], nb[rows])]
    if len(rows) < 4 or (r < 1).sum() < 20 or (r >= 1).sum() < 20:
        raise ValueError("the lips have no surroundings to blend into: check the points")
    ub, tb = B.place(cb[rows])
    beside = (ub <= 0) | (ub >= 1)
    for sign in (1, -1):  # above the line only from above it
        g, half = t * sign >= 0, rows[(tb * sign > -3e-4) | beside]
        if g.any() and len(half):
            y[g] = S.query(B.V, B.F[half]).closest(y[g])[0]
    s, R, move = similarity(p[r >= 1], y[r >= 1])  # B's pose and size at the lips' surroundings
    q = (y - move) @ R / s
    ring = np.flatnonzero(r >= 1)  # the lips stand out of A's own cheeks and chin as far as they do of B's
    q -= (_field(p[ring], ((q - p) @ A.z)[ring, None] * A.z, STIFF)(p) @ A.z)[:, None] * A.z
    fits = {}
    for sign, own, new, room in ((1, A.above, B.above, A.top), (-1, A.below, B.below, MARGIN * w)):
        fits[sign] = min(1.0, (own + ROOM * room) / (new / m.scale))
        g = t * sign >= 0  # lips fuller than the face has room for are made less tall, not pushed into the nose
        q[g] += ((fits[sign] - 1) * A.place(q[g])[1])[:, None] * A.y
    # whole over the lips, fading over all of the skin from their edge outwards
    edge = r / np.maximum(lip, 1e-9)
    return p, _ease((r - edge) / (0.97 - edge))[:, None] * (q - p), fits


def _field(p: np.ndarray, d: np.ndarray, soft: float) -> Callable[[np.ndarray], np.ndarray]:
    """The smooth field of shifts closest to ``d`` at ``p``: a thin plate through space, bent no more than ``soft``
    allows. Smooth in space, so it cannot crease the skin, nor part the two lips where they touch."""
    n = len(p)
    H = np.c_[np.ones(n), p - p.mean(0)]
    A = np.block([[np.linalg.norm(p[:, None] - p[None], axis=2) - soft * np.eye(n), H], [H.T, np.zeros((4, 4))]])
    w = np.linalg.solve(A, np.r_[d, np.zeros((4, 3))])

    def shift(x: np.ndarray) -> np.ndarray:
        out = np.empty_like(x)
        for i in range(0, len(x), 20_000):
            y = x[i:i + 20_000]
            out[i:i + 20_000] = np.linalg.norm(y[:, None] - p[None], axis=2) @ w[:n] + np.c_[np.ones(len(y)), y - p.mean(0)] @ w[n:]
        return out

    return shift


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
