# SPDX-License-Identifier: GPL-3.0-or-later
"""The map from one body to another, from clicked anchors (docs/plans/match-points.md).

Body A's skin near the anchors is laid onto body B: a similarity and a smooth warp through the anchors (3D thin
plate), then a non-rigid fit to B's surface (in the spirit of Amberg et al. 2007) with the anchors held and bending
kept low. The laid-on copy is only a lookup: a point of A goes to where its copy sits, dropped onto B's surface.

A close fit does not prove the match is right: a copy can lie tight on B with its points slid sideways. So ``check``
measures it on the fold under each breast, at angles the fit was not guided by.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from . import fold as FO
from . import points as PT
from . import surface as S
from .mesh import BodyMesh, parts_under, weld

LIMIT_MM = 5.0  # owner 2026-12-22: any check point further off fails the match
FIT_EDGE = 0.006  # m, the laid-on copy's vertex spacing
MARGIN = 0.15  # m, skin further than this from every anchor is left out of the fit
STEPS = (0.05, 0.03, 0.02, 0.012, 0.008)  # m: the fit bends freely over lengths longer than this
TURN = 0.05  # m: how far a full unit of normal difference counts when looking for the matching skin
CREASE = 0.05  # m: the same for curvature (per unit of curvature times CREASE_SIZE)
CREASE_SIZE = 0.015  # m, folds and rounds of about this size are what the fit lines up
SLIDE = 1.0  # share of the pull that acts along the skin, towards the matching fold or round
MIN_SPOTS = 3  # held-back spots of the fold a breast needs to count as checked
FOLD_FROM = ("left_nipple", "right_nipple", "navel", "neck_notch")
NONE: tuple = ([], np.zeros((0, 3)), np.zeros((0, 3)))
FACING = 0.3  # least cosine between the two surfaces' normals for a pull


def similarity(p: np.ndarray, q: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """(s, R, t) with q ~ s R p + t (Umeyama 1991), never a mirror image."""
    cp, cq = p.mean(0), q.mean(0)
    U, D, Vt = np.linalg.svd((q - cq).T @ (p - cp))
    sign = np.array([1.0, 1.0, np.sign(np.linalg.det(U @ Vt)) or 1.0])
    R = (U * sign) @ Vt
    s = float((D * sign).sum() / max(((p - cp) ** 2).sum(), 1e-30))
    return s, R, cq - s * R @ cp


def thin_plate(p: np.ndarray, q: np.ndarray, soft: float = 1e-4) -> Callable[[np.ndarray], np.ndarray]:
    """The smoothest warp of space (kernel r) that takes points p to q, nearly exactly."""
    n = len(p)
    K = np.linalg.norm(p[:, None] - p[None], axis=2) - soft * n * np.eye(n)
    H = np.c_[np.ones(n), p]
    A = np.block([[K, H], [H.T, np.zeros((4, 4))]])
    w = np.linalg.lstsq(A, np.r_[q - p, np.zeros((4, 3))], rcond=None)[0]

    def warp(x: np.ndarray) -> np.ndarray:
        out = np.empty_like(x)
        for i in range(0, len(x), 100_000):
            y = x[i:i + 100_000]
            out[i:i + 100_000] = (y + np.linalg.norm(y[:, None] - p[None], axis=2) @ w[:n]
                                  + np.c_[np.ones(len(y)), y] @ w[n:])
        return out

    return warp


class Skin:
    """The part of a body file the points sit on: welded, in metres."""

    def __init__(self, body: BodyMesh, scale: float, at: np.ndarray):
        first, inv = weld(body.V)
        V = body.V[first] * scale
        F = inv[body.F]
        ok = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])
        _, face, _ = S.query(V, F[ok]).closest(at)
        faces = np.flatnonzero(ok)[face]
        keep = np.zeros(len(F), bool)
        keep[ok] = parts_under(V, F, faces)[ok]
        self.body, self.scale, self.weld = body, scale, inv
        self.faces = np.flatnonzero(keep)  # rows of body.F
        self.V, self.F = V, F[keep]
        self.query = S.query(V, self.F)
        self.N = S.vertex_normals(V, self.F)

    def turn_round(self) -> None:
        """Face the other way: some files wind their triangles inside out."""
        self.F = self.F[:, ::-1]
        self.query, self.N = S.query(self.V, self.F), -self.N

    def closest(self, p: np.ndarray, normals: np.ndarray | None = None):
        """(closest points, smooth normals there, distances). With ``normals``, a point whose nearest skin faces the
        other way (the far side of a fold) looks along its own normal too and takes the nearer match."""
        cl, f, bary = self.query.closest(p)
        n = self._normal(f, bary)
        d = np.linalg.norm(cl - p, axis=1)
        if normals is not None:
            i = np.flatnonzero(np.einsum("ij,ij->i", n, normals) < FACING)
            if len(i):
                for sgn in (1.0, -1.0):
                    t, tf, tb = self.query.ray(p[i], sgn * normals[i], 0.01)
                    hit = tf >= 0
                    j = i[hit]
                    nn = self._normal(tf[hit], tb[hit])
                    better = np.einsum("ij,ij->i", nn, normals[j]) > np.maximum(
                        np.einsum("ij,ij->i", n[j], normals[j]), FACING)
                    j, tt = j[better], t[hit][better]
                    cl[j], n[j], d[j] = p[j] + sgn * tt[:, None] * normals[j], nn[better], tt
        return cl, n, d

    def near(self, p: np.ndarray) -> np.ndarray:
        """The skin's vertex nearest each point."""
        _, f, bary = self.query.closest(p)
        return self.F[f][np.arange(len(f)), np.argmax(bary, 1)]

    def _normal(self, f, bary):
        n = np.einsum("mk,mkc->mc", bary, self.N[self.F[f]])
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def shape_marks(V: np.ndarray, F: np.ndarray, size: float) -> np.ndarray:
    """(n, 4) per vertex: the normal and the bend of the skin there (+ on a round, - in a fold), both averaged over
    about ``size``. Skin that turns and bends alike is taken as the same place, so a crease finds the crease."""
    from scipy.sparse import coo_matrix, diags

    n = len(V)
    e, _ = S.edges_of(F)
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    A = A + A.T + diags(np.ones(n))
    A = diags(1.0 / np.asarray(A.sum(1)).ravel()) @ A
    step = float(np.median(np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)))
    N = S.vertex_normals(V, F)
    P = V
    for _ in range(max(1, round((size / step) ** 2))):  # a random walk spreads with the square root of its steps
        P = A @ P
        N = A @ N
    N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    bend = np.einsum("ij,ij->i", V - P, N) / size  # height over the average round it
    return np.c_[N, np.clip(4 * bend, -1.5, 1.5)]


@dataclass
class BodyMap:
    """The map A -> B in metres. ``laid``: where the copy's vertices ended up."""

    a: Skin
    b: Skin
    V: np.ndarray
    F: np.ndarray
    laid: np.ndarray
    scale: float  # B's size over A's (from the anchors)
    warp: Callable[[np.ndarray], np.ndarray]
    stats: dict = field(default_factory=dict)
    guides: tuple = NONE  # (names, A's points, B's points) of the found fold that held the fit
    held: tuple = NONE  # the same at angles between, which nothing but ``check`` reads

    def __post_init__(self):
        self._q = S.query(self.V, self.F)
        self._n = S.vertex_normals(self.laid, self.F)

    def __call__(self, p: np.ndarray) -> np.ndarray:
        """Points of A's skin (m) to points of B's skin (m)."""
        cl, f, bary = self._q.closest(p)
        tri = self.F[f]
        x = np.einsum("mk,mkc->mc", bary, self.laid[tri]) + self.scale_turn(p - cl)
        n = np.einsum("mk,mkc->mc", bary, self._n[tri])
        return self.b.closest(x, n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12))[0]

    def scale_turn(self, d: np.ndarray) -> np.ndarray:
        return d @ self.stats["turn"].T


def lay(a: BodyMesh, b: BodyMesh, scale_a: float, scale_b: float, pa: np.ndarray, pb: np.ndarray,
        fold: list[int] | None = None, edge: float = FIT_EDGE,
        log: Callable[[str], None] = lambda _s: None) -> BodyMap:
    """Fit A onto B from the anchor pairs ``pa`` -> ``pb`` (metres). ``fold``: the rows of FOLD_FROM, from
    which the fold under each breast is found and held too."""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import splu
    from scipy.spatial import KDTree

    if len(pa) < PT.MIN_ANCHORS or len(pa) != len(pb):
        raise ValueError(f"at least {PT.MIN_ANCHORS} finished anchor pairs are needed, there are {len(pa)}")
    A, B = Skin(a, scale_a, pa), Skin(b, scale_b, pb)
    guides, held = NONE, NONE
    if fold is not None:
        sides = [(k.V, k.F, *p[fold]) for k, p in ((A, pa), (B, pb))]
        guides, held = FO.pairs(*sides), FO.pairs(*sides, FO.HELD)
        pa, pb = np.r_[pa, guides[1]], np.r_[pb, guides[2]]
    s, R, t = similarity(pa, pb)
    if s <= 0:
        raise ValueError("the anchors on the two bodies do not match at all")
    # the skin near the anchors, at the fit's own spacing
    near = KDTree(pa).query(A.V)[0] < MARGIN
    F = A.F[near[A.F].all(1)]
    if len(F) < 50:
        raise ValueError("too little skin round the anchors")
    P, _, F, *_ = S.split_long(A.V, np.arange(len(A.V)), F, np.ones(len(F), bool), 1.4 * edge)
    used, F = np.unique(F, return_inverse=True)
    V, F = S.thin(P[used], F.reshape(-1, 3), edge)
    cl, face, bary = S.query(V, F).closest(pa)
    warp0 = thin_plate(s * pa @ R.T + t, pb)

    def warp(p):
        return warp0(s * p @ R.T + t)

    x0 = warp(V)
    x = x0.copy()
    _, pn, _ = B.closest(x0)
    if np.median(np.einsum("ij,ij->i", pn, S.vertex_normals(x0, F))) < 0:  # one of the two files is inside out
        B.turn_round()
    n, k = len(V), len(pa)
    H = coo_matrix((bary.ravel(), (np.repeat(np.arange(k), 3), F[face].ravel())), shape=(k, n)).tocsr()
    want = pb - s * (pa - cl) @ R.T  # the thinned copy passes a little under the click
    _, area = S.laplacian(x0, F)
    bend = S.smoothness(x0, F)
    # B's skin round the anchors, evenly sampled, with its folds and rounds
    nb = KDTree(pb).query(B.V)[0] < 1.3 * MARGIN * s
    Fb = B.F[nb[B.F].all(1)]
    Pb, _, Fb, *_ = S.split_long(B.V, np.arange(len(B.V)), Fb, np.ones(len(Fb), bool), 0.75 * edge * s)
    used, Fb = np.unique(Fb, return_inverse=True)
    Pb, Fb = S.thin(Pb[used], Fb.reshape(-1, 3), 0.5 * edge * s)
    weigh = np.array([TURN, TURN, TURN, CREASE]) * s
    marks_b = shape_marks(Pb, Fb, CREASE_SIZE * s) * weigh
    seek = KDTree(np.c_[Pb, marks_b])
    hold = (H.T @ H) * (1e3 * area.mean())
    for length in STEPS:
        for _ in range(4):
            vn = S.vertex_normals(x, F)
            p, pn, d = B.closest(x, vn)
            ok = (np.einsum("ij,ij->i", vn, pn) > FACING) & (d < 0.04 * s)
            off = np.einsum("ij,ij->i", x - p, pn)[:, None] * pn  # onto the skin, free to slide ...
            like = Pb[seek.query(np.c_[x, shape_marks(x, F, CREASE_SIZE * s) * weigh])[1]]
            along = x - like
            along -= np.einsum("ij,ij->i", along, pn)[:, None] * pn
            off += SLIDE * along  # ... and drawn to where the skin turns and bends alike
            w = area * ok
            lhs = ((length * s) ** 4 * bend + diags(w + 1e-6 * area) + hold).tocsc()
            rhs = (w + 1e-6 * area)[:, None] * (x - x0 - np.where(ok[:, None], off, 0.0)) + 1e3 * area.mean() * (
                H.T @ (want - H @ x0))
            x = x0 + splu(lhs).solve(rhs)
        _, _, d = B.closest(x, S.vertex_normals(x, F))
        log(f"laying on: bending over {1e3 * length:g} mm, median gap {1e3 * np.median(d):.2f} mm")
    fn0, fn = S.face_normals(x0, F), S.face_normals(x, F)
    gap = B.closest(x, S.vertex_normals(x, F))[2]
    stats = {"turn": s * R, "vertices": n, "gap_median_mm": 1e3 * float(np.median(gap)) / s,
             "gap_p95_mm": 1e3 * float(np.percentile(gap, 95)) / s,
             "turned_over": int((np.einsum("ij,ij->i", fn0, fn) < 0).sum()), "scale": s}
    return BodyMap(A, B, V, F, x, s, warp, stats, guides, held)


def lay_match(a: BodyMesh, b: BodyMesh, match: dict) -> BodyMap:
    """``lay`` with a match's own points."""
    names, pa, pb = PT.pairs(match)
    return lay(a, b, match["a"]["scale"], match["b"]["scale"], pa, pb,
               [names.index(t) for t in FOLD_FROM] if set(FOLD_FROM) <= set(names) else None)


def check(m: BodyMap, limit_mm: float = LIMIT_MM) -> dict:
    """How far each held-back spot of the fold lands from the same spot found on B, in millimetres at A's size.
    ``warp_mm`` is the same for the smooth warp alone, before the fit to the surface. Without a clear fold on both
    bodies nothing was checked, and that does not pass; nor does a breast with fewer than MIN_SPOTS (``unchecked``)."""
    names, pa, pb = m.held
    unseen = [w for w in ("left", "right") if sum(n.startswith(w) for n in names) < MIN_SPOTS]
    if not len(names):
        return {"points": [], "worst_mm": None, "limit_mm": limit_mm, "passed": False, "unchecked": unseen}
    err = 1e3 * np.linalg.norm(m(pa) - pb, axis=1) / m.scale
    plain = 1e3 * np.linalg.norm(m.b.closest(m.warp(pa))[0] - pb, axis=1) / m.scale
    rows = [{"name": n, "off_mm": round(float(e), 2), "warp_mm": round(float(w), 2), "passed": bool(e <= limit_mm)}
            for n, e, w in zip(names, err, plain, strict=True)]
    return {"points": rows, "worst_mm": round(float(err.max()), 2), "limit_mm": limit_mm,
            "passed": bool((err <= limit_mm).all()) and not unseen, "unchecked": unseen}
