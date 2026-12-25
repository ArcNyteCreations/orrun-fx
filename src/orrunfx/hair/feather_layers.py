# SPDX-License-Identifier: GPL-3.0-or-later
"""Overlapping feathers that never cut through each other (docs/FEATHERS.md, docs/plans/feathers.md).

``scales.py`` does this for flat plates that turn about a hinge. A feather is a bent, cupped sheet, so here each one may rise and
roll at every station along its shaft; it never slides, its root never moves and it keeps its length.

1. **Order.** Of two that overlap, the one whose root is further upstream lies on top, as roof tiles do; feathers side by side go by
   ``side``. All pairs together give one height number per feather (least squares), so there can be no loops. ``layer`` comes first.
2. **Sharing.** Feathers that crowd each other all give way a little: one least-squares fit over every feather's rise and roll, with
   what lies under what as one-sided springs. So a row where one stands up settles, and does not climb over it one by one.
3. **Placing.** What is left is small and is put right for good: from the bottom up each feather is laid on those already placed (and the skin). At every station the smallest rise
   and roll that clears what is underneath is solved for exactly (two unknowns, a few lower bounds). Rolling comes cheaper than
   rising, so a row settles like slats and does not climb. The answer is spread along the shaft from the root out, never lowered,
   so what is clear stays clear and no kink appears.

Every need fades out beside a sheet's edge, so nothing jumps from frame to frame as one feather slides off another.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core import native
from .feather import EPS, smooth01, squared, tangents, unit

COLS = np.array([-1.0, -0.66, -0.33, 0.0, 0.33, 0.66, 1.0])  # sample places across a sheet, shares of its half width
ROLL_COST = 0.12  # of rolling against rising
MAX_ROLL = np.tan(np.radians(40.0))


@dataclass
class Sheets:
    """``S`` feathers at ``K`` even stations."""

    P: np.ndarray  # (S, K, 3)
    N: np.ndarray  # (S, K, 3), square to the shaft
    wide: np.ndarray  # (S, 2, K) m: how far the vane reaches to the left and right
    cup: np.ndarray  # (S,)

    def __post_init__(self):
        self.frame()

    def frame(self) -> None:
        self.T = tangents(self.P)
        self.N = squared(self.N, self.T)
        self.X = np.cross(self.T, self.N)
        self.L = np.linalg.norm(np.diff(self.P, axis=1), axis=2).sum(1)
        self.half = np.maximum(self.wide.max(1), 0.02 * self.L[:, None])  # (S, K) what COLS are shares of

    def samples(self, i: np.ndarray, st=None, co=slice(None)) -> np.ndarray:
        """(len(i), R, C, 3) points over the sheets of feathers ``i``, a row for each of :func:`_row_places`. ``st``,
        ``co``: only these stations and columns."""
        one, back = np.unique(i, return_inverse=True)
        return self._samples(one, st, COLS[co])[back]

    def _samples(self, i, st, cols) -> np.ndarray:
        def rows(a):
            if st is not None:
                return a[:, st]
            w = (at - low).reshape(-1, *([1] * (a.ndim - 2)))
            return a[:, low] * (1.0 - w) + a[:, low + 1] * w

        at = _row_places(self.P.shape[1])
        low = np.minimum(at.astype(int), self.P.shape[1] - 2)

        left, right = rows(self.wide[i, 0])[..., None], rows(self.wide[i, 1])[..., None]
        x = np.clip(cols[None, None] * np.maximum(left, right), -left, right)
        z = -self.cup[i][:, None, None] * x * x / self.L[i][:, None, None]
        return rows(self.P[i])[:, :, None] + x[..., None] * rows(self.X[i])[:, :, None] + z[..., None] * rows(self.N[i])[:, :, None]

    def beside(self, j: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Points ``p`` (m, q, 3) against sheet ``j`` (m,): (station, x, height over the sheet, how far outside it, normal there)."""
        got = beside(self.P, self.T, self.N, self.X, self.wide, self.cup, self.L, j, p.reshape(-1, 3)).reshape(*p.shape[:2], 7)
        return got[..., 0], got[..., 1], got[..., 2], got[..., 3], got[..., 4:]


def beside(P, T, N, X, wide, cup, L, j, q, use_native: bool | None = None) -> np.ndarray:
    """Points ``q`` (m * n, 3), n in a row for each sheet ``j`` (m,): (m * n, 7) rows of station, x, height over the sheet, how far
    outside it, normal there. Compiled when the core is there; this twin does the same sums in the same order."""
    if native.wants("feather_beside", use_native):
        core = native._core
        assert core is not None
        f = [np.ascontiguousarray(a, np.float64) for a in (P, T, N, X, wide, cup, L)]
        return core.feather_beside(*f, np.ascontiguousarray(j, np.int64), np.ascontiguousarray(q, np.float64))
    K = P.shape[1]
    each = len(q) // max(len(j), 1)
    out = np.empty((len(q), 7))
    for a in range(0, len(j), 512):
        jj = np.repeat(j[a : a + 512], each)
        out[a * each : (a + 512) * each] = _beside(P, T, N, X, wide, cup, L, jj, q[a * each : (a + 512) * each], K)
    return out


def _beside(P, T, N, X, wide, cup, L, j, q, K) -> np.ndarray:
    def dot(a, b):
        return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]

    def mix(A, c, w):
        v = A[j, c] * (1.0 - w)[:, None] + A[j, c + 1] * w[:, None]
        return v / np.maximum(np.sqrt(dot(v, v)), EPS)[:, None]

    d = q[:, None] - P[j]
    k = dot(d, d).argmin(1)
    ahead = dot(q - P[j, k], T[j, k]) >= 0.0
    c = np.minimum(np.where(ahead, k, np.maximum(k - 1, 0)), K - 2)
    e, d = P[j, c + 1] - P[j, c], q - P[j, c]
    s = c + dot(d, e) / np.maximum(dot(e, e), EPS)
    s = np.where((c > 0) & (s < c), c, np.where((c < K - 2) & (s > c + 1.0), c + 1.0, s))
    # the sheet turns and twists along the shaft, so the place straight over a point is not quite where the shaft is nearest
    for turn in range(3):
        c = np.minimum(np.maximum(s, 0.0).astype(np.int64), K - 2)
        w = np.minimum(np.maximum(s - c, 0.0), 1.0)
        a = P[j, c]
        e = P[j, c + 1] - a
        l2 = np.maximum(dot(e, e), EPS)
        n, side = mix(N, c, w), mix(X, c, w)
        r = q - a - w[:, None] * e
        x, z = dot(r, side), dot(r, n)
        if turn < 2:
            wider = np.maximum(dot(e, e) + x * dot(X[j, c + 1] - X[j, c], e), 0.25 * l2)
            s = c + w + dot(r - x[:, None] * side - z[:, None] * n, e) / wider
    past = (np.maximum(-s, 0.0) + np.maximum(s - (K - 1.0), 0.0)) * np.sqrt(l2)
    h = (x > 0.0).astype(int)
    reach = wide[j, h, c] * (1.0 - w) + wide[j, h, c + 1] * w
    m = np.minimum(np.abs(x), reach)
    return np.column_stack([c + w, x, z + cup[j] * (m * m) / L[j], np.maximum(np.abs(x) - reach, 0.0) + past, n])


# -- order ---------------------------------------------------------------------------------------------------------------------------
def neighbours(s: Sheets) -> np.ndarray:
    """(m, 2) pairs of feathers whose sheets come near each other, i < j."""
    from scipy.spatial import KDTree

    S, K = s.P.shape[:2]
    if S < 2:
        return np.zeros((0, 2), int)
    reach = s.half.max(1)
    step = s.L / (K - 1)
    pick = np.arange(0, K, 2) if K > 8 else np.arange(K)
    pts = s.P[:, pick].reshape(-1, 3)
    own = np.repeat(np.arange(S), len(pick))
    need = np.repeat(reach + step * (2 if K > 8 else 1), len(pick))
    tree = KDTree(pts)
    got = tree.query_pairs(2.0 * float(need.max()), output_type="ndarray")
    a, b = own[got[:, 0]], own[got[:, 1]]
    d = np.linalg.norm(pts[got[:, 0]] - pts[got[:, 1]], axis=1)
    ok = (a != b) & (d < need[got[:, 0]] + need[got[:, 1]])
    a, b = np.minimum(a, b)[ok], np.maximum(a, b)[ok]
    code = np.unique(a.astype(np.int64) * S + b)
    pairs = np.column_stack([code // S, code % S])
    # feathers that face apart (the two sides of a wing or a neck) don't lie on each other
    mid = s.N[:, K // 3]
    return pairs[(mid[pairs[:, 0]] * mid[pairs[:, 1]]).sum(1) > 0.1]


def _touching(s: Sheets, pairs: np.ndarray, gap: float) -> np.ndarray:
    """The pairs whose sheets lie over each other, seen from either."""
    keep = np.zeros(len(pairs), bool)
    st = np.arange(s.P.shape[1])
    for a in range(0, len(pairs), 4096):
        q = pairs[a : a + 4096]
        for i, j in ((q[:, 0], q[:, 1]), (q[:, 1], q[:, 0])):
            p = s.samples(i, st, slice(None, None, 3)).reshape(len(i), -1, 3)
            _, _, z, out, _ = s.beside(j, p)
            near = (out < 0.25 * s.half[j].max(1)[:, None] + gap) & (np.abs(z) < 0.5 * np.maximum(s.L[i], s.L[j])[:, None])
            keep[a : a + 4096] |= near.any(1)
    return pairs[keep]


def heights(s: Sheets, pairs: np.ndarray, side: float) -> np.ndarray:
    """One number per feather: of two neighbours the higher one lies on top."""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import cg

    S = len(s.P)
    if not len(pairs):
        return np.zeros(S)
    i, j = pairs.T
    K = s.P.shape[1]
    d = s.P[j, 0] - s.P[i, 0]
    T = unit(s.P[i, K // 2] - s.P[i, 0] + s.P[j, K // 2] - s.P[j, 0])
    X = unit(s.X[i, K // 3] + s.X[j, K // 3])
    L, W = 0.5 * (s.L[i] + s.L[j]), 0.5 * (s.half[i].max(1) + s.half[j].max(1))
    want = np.clip((d * T).sum(1) / L, -1, 1) + 0.12 * side * np.clip((d * X).sum(1) / W, -1, 1)  # height i - height j
    A = coo_matrix((np.ones(len(i)), (i, j)), shape=(S, S))
    A = A + A.T
    D = diags(np.asarray(A.sum(1)).ravel() + 1e-6) - A
    rhs = np.bincount(i, want, S) - np.bincount(j, want, S)
    M = diags(1.0 / np.maximum(D.diagonal(), EPS))
    return cg(D.tocsr(), rhs, rtol=1e-7, maxiter=400, M=M)[0]


def rank(s: Sheets, side: float = 1.0, layer: np.ndarray | None = None, gap: float = 5e-4) -> np.ndarray:
    """Each feather's place from the bottom up: ``layer`` first, then the heights."""
    pairs = _touching(s, neighbours(s), gap)
    if layer is not None and len(pairs):
        pairs = pairs[layer[pairs[:, 0]] == layer[pairs[:, 1]]]
    h = np.round(heights(s, pairs, side), 9)
    order = np.lexsort((np.arange(len(h)), h, np.zeros(len(h)) if layer is None else layer))
    out = np.empty(len(h), int)
    out[order] = np.arange(len(h))
    return out


# -- placing -----------------------------------------------------------------------------------------------------------------------------
def rise_and_roll(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each row of needs ``q`` (n, C) (-inf: none) the least h and g with h + COLS g >= q: cost h^2 + ROLL_COST g^2.
    Exact: the answer has none, one or two needs met with nothing to spare, so all of those are tried."""
    n, C = q.shape
    h, g = np.zeros(n), np.zeros(n)
    todo = np.flatnonzero(q.max(1) > 0)
    if not len(todo):
        return h, g
    Q = q[todo]
    fine = np.isfinite(Q)
    Q0 = np.where(fine, Q, 0.0)
    one = 1.0 / (1.0 + COLS**2 / ROLL_COST)
    H, G, ok = [Q0 * one], [Q0 * one * COLS / ROLL_COST], [fine & (Q > 0)]
    a, b = np.triu_indices(C, 1)
    gg = (Q0[:, b] - Q0[:, a]) / (COLS[b] - COLS[a])
    H.append(Q0[:, a] - COLS[a] * gg)
    G.append(gg)
    ok.append(fine[:, a] & fine[:, b])
    HH, GG, OK = np.concatenate(H, 1), np.concatenate(G, 1), np.concatenate(ok, 1)
    size = np.abs(Q0).max(1)[:, None]
    for c in range(C):
        OK &= HH + COLS[c] * GG >= Q[:, c : c + 1] - 1e-9 * size - 1e-15
    cost = np.where(OK, HH**2 + ROLL_COST * GG**2, np.inf)
    k = cost.argmin(1)
    r = np.arange(len(todo))
    h[todo], g[todo] = HH[r, k], GG[r, k]
    return h, g


def _along(a: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Needs (n, K) spread along a shaft: nowhere less than ``a`` past the root, 0 at the root, without kinks."""
    pad = np.pad(a, ((0, 0), (1, 1)), mode="edge")
    top = np.maximum(np.maximum(pad[:, :-2], pad[:, 1:-1]), pad[:, 2:])
    pad = np.pad(top, ((0, 0), (1, 1)), mode="edge")
    soft = 0.25 * pad[:, :-2] + 0.5 * pad[:, 1:-1] + 0.25 * pad[:, 2:]
    t = u[None, :] / np.maximum(u[:, None], EPS)  # (at, from) -> how far along towards the station in need
    grow = np.where(t <= 1.0, t * (2.0 - t), np.maximum(1.0 - 0.3 * (t - 1.0), 0.0))
    grow[0] = 0.0
    rise = (np.maximum(soft, 0.0)[:, :, None] * grow[None]).max(1)
    drop = np.minimum(soft, 0.0) * smooth01(u / 0.2)[None]
    return np.where(rise > 0, rise, drop)


def _keep_length(P: np.ndarray, N: np.ndarray, was: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shafts (n, K, 3) back at their old stations ``was`` (n, K) along the new line."""
    d = np.linalg.norm(np.diff(P, axis=1), axis=2)
    s = np.concatenate([np.zeros((len(P), 1)), np.cumsum(d, 1)], 1)
    K = P.shape[1]
    k = np.clip((s[:, None, :] <= was[:, :, None]).sum(2) - 1, 0, K - 2)
    r = np.arange(len(P))[:, None]
    t = ((was - s[r, k]) / np.maximum(d[r, k], EPS))[..., None]
    f = np.clip(t, 0.0, 1.0)
    Q = P[r, k] + t * (P[r, k + 1] - P[r, k])
    step = unit(np.diff(Q, axis=1)) * np.diff(was, axis=1)[..., None]  # (cutting corners made it a little shorter)
    Q = np.concatenate([P[:, :1], P[:, :1] + np.cumsum(step, 1)], 1)
    return Q, N[r, k] * (1 - f) + N[r, k + 1] * f


def _ease(out: np.ndarray, half: np.ndarray) -> np.ndarray:
    """How much less a place ``out`` metres beside a sheet of half width ``half`` asks for: little close by, so that an edge that runs
    in between two samples is clear where it enters, then quickly nothing."""
    return 0.25 * out + 2.0 * np.maximum(out - 0.1 * half, 0.0)


def _row_places(K: int) -> np.ndarray:
    """Where along a sheet it is sampled: every station, half-way between them, and closer still at the tip, whose outline turns in."""
    return np.concatenate([np.arange(K), np.arange(K - 1) + 0.5, [K - 1.75, K - 1.25]])


def _at_stations(q: np.ndarray, K: int) -> np.ndarray:
    """Needs at the rows of ``Sheets.samples`` as needs at the K stations: a row in between counts for both beside it."""
    out = q[:, :K].copy()
    half, tip = q[:, K : 2 * K - 1], q[:, 2 * K - 1 :].max(1)
    np.maximum(out[:, :-1], half, out=out[:, :-1])
    np.maximum(out[:, 1:], half, out=out[:, 1:])
    np.maximum(out[:, -2:], tip[:, None], out=out[:, -2:])
    return out


def _needs(s: Sheets, i: np.ndarray, j: np.ndarray, gap: float, slot: np.ndarray, q: np.ndarray) -> None:
    """What feathers ``i`` need to clear the ``j`` under them, into ``q[slot]`` (n, K, C)."""
    K, C = s.P.shape[1], len(COLS)
    # my points over the lower sheet
    at = _row_places(K)
    p = s.samples(i).reshape(len(i), len(at) * C, 3)
    _, _, z, out, n = s.beside(j, p)
    row = np.repeat(at.astype(int), C)
    cos = (s.N[i][:, row] * n).sum(-1)
    face = smooth01((cos - 0.05) / 0.3)
    half = s.half[j].max(1)[:, None]
    need = np.where(face > 0, ((gap - z) / np.maximum(cos, 0.35) - _ease(out, half)) * face, -np.inf)
    need = np.where(out > 0.3 * half + gap, -np.inf, need)
    np.maximum.at(q, slot, _at_stations(need.reshape(len(i), -1, C), K))
    # its points under my sheet: they bound the two stations and the two columns round them
    p = s.samples(j).reshape(len(j), len(row), 3)
    at, x, z, out, n = s.beside(i, p)
    cos = (s.N[j][:, row] * n).sum(-1)
    face = smooth01((cos - 0.05) / 0.3)
    half = s.half[i].max(1)[:, None]
    need = (gap + z) * face - _ease(out, half)
    ok = (face > 0) & (out < 0.3 * half + gap) & (need > -half)
    r, c = np.nonzero(ok)
    at, x, need = at[r, c], x[r, c], need[r, c]
    k = np.minimum(at.astype(int), K - 2)
    mine, up = slot[r], i[r]
    for kk in (k, k + 1):
        xs = np.clip(x / s.half[up, kk], -1.0, 1.0)
        m = np.clip(np.searchsorted(COLS, xs, side="right") - 1, 0, C - 2)
        for cc in (m, m + 1):
            np.maximum.at(q, (mine, kk, cc), need)


KNOTS = (0.3, 0.65, 1.0)  # where along a shaft the shared fit bends it
HOLD, HOLD_ROLL = 0.02, 0.04  # how stiff a feather is there, to rising and to rolling, against the springs' 1
SLACK = 1.5  # the shared fit aims for this many gaps, so little is left to place


def _basis(u: np.ndarray) -> np.ndarray:
    """(..., len(KNOTS)) smooth rises with value and slope 0 at the root."""
    k = np.concatenate([[0.0], KNOTS])
    out = []
    for m in range(1, len(k)):
        up = smooth01((u - k[m - 1]) / (k[m] - k[m - 1]))
        out.append(up if m == len(k) - 1 else up - smooth01((u - k[m]) / (k[m + 1] - k[m])))
    return np.stack(out, -1)


def _springs(s: Sheets, i: np.ndarray, j: np.ndarray, gap: float, mine: bool):
    """One-sided springs between upper feathers ``i`` and lower ``j``, sampled on one of them: (feather, station share, x share and
    how much a rise there counts, for both), and the clearance each lacks."""
    K = s.P.shape[1]
    st, co = np.arange(K - 1, 1, -2), np.array([0, 1, 3, 5, 6])
    a, b = (i, j) if mine else (j, i)
    p = s.samples(a, st, co).reshape(len(a), -1, 3)
    at, x, z, out, n = s.beside(b, p)
    cos = (np.repeat(s.N[a][:, st], len(co), axis=1) * n).sum(-1)
    face = smooth01((cos - 0.05) / 0.3)
    half = s.half[b].max(1)[:, None]
    need = (gap + (-z if mine else z)) * face - _ease(out, half)
    r, c = np.nonzero((need > -0.3 * half) & (face > 0) & (out < 0.3 * half + gap))
    A, B = a[r], b[r]
    k = st[c // len(co)]
    full = s.half[A, k] * COLS[co][c % len(co)]
    ua, xa = k / (K - 1.0), np.clip(full, -s.wide[A, 0, k], s.wide[A, 1, k]) / s.half[A].max(1)
    ub, xb = at[r, c] / (K - 1.0), np.clip(x[r, c] / s.half[B].max(1), -1, 1)
    f = face[r, c]
    one, two = (A, ua, xa, f * cos[r, c]), (B, ub, xb, f)
    return (one, two, need[r, c]) if mine else (two, one, need[r, c])


def _share(s: Sheets, up: np.ndarray, low: np.ndarray, gap: float, max_lift: float, skin) -> None:
    """Every feather gives way a little (step 2), in place."""
    from scipy.sparse import csr_matrix, diags
    from scipy.sparse.linalg import cg

    S, K = s.P.shape[:2]
    M = len(KNOTS)
    rows, cols, vals, lack = [], [], [], []
    n = 0

    def put(row, who, u, x, much):
        b = _basis(u) * much[:, None]
        for part, w in ((0, 1.0), (1, x)):
            rows.append(np.repeat(row, M))
            cols.append((who[:, None] * 2 * M + part * M + np.arange(M)).ravel())
            vals.append((b * np.reshape(w, (-1, 1))).ravel())

    for mine in (True, False):
        for a in range(0, len(up), 8192):
            hi, lo, need = _springs(s, up[a : a + 8192], low[a : a + 8192], gap, mine)
            row = n + np.arange(len(need))
            put(row, *hi)
            put(row, lo[0], lo[1], lo[2], -lo[3])
            lack.append(need)
            n += len(need)
    if skin is not None:
        st = np.arange(K - 1, 1, -2)
        p = s.samples(np.arange(S), st, slice(None, None, 3))
        need = (gap - skin(p.reshape(-1, 3)).reshape(p.shape[:3])) * smooth01(st / (K - 1.0) / 0.12)[None, :, None]
        f, k, c = np.nonzero(need > -0.3 * s.half.max(1)[:, None, None])
        put(n + np.arange(len(f)), f, st[k] / (K - 1.0), COLS[::3][c] * s.half[f, st[k]] / s.half[f].max(1), np.ones(len(f)))
        lack.append(need[f, k, c])
        n += len(f)
    if not n:
        return
    b = np.concatenate(lack)
    if not (b > 0).any():
        return
    A = csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, S * 2 * M))
    hold = np.tile(np.r_[np.full(M, HOLD), np.full(M, HOLD_ROLL)], S)
    y = np.zeros(S * 2 * M)
    on = b > 0
    for _ in range(12):  # Newton steps: which springs push changes until it settles
        Q = A[on]
        H = Q.T @ Q + diags(hold)
        step = cg(H, Q.T @ b[on], x0=y, rtol=1e-4, maxiter=60, M=diags(1.0 / H.diagonal()))[0]
        now = b - A @ step > 0
        y = step
        if (now != on).mean() < 1e-3:
            break
        on = now
    y = y.reshape(S, 2, M)
    B = _basis(np.linspace(0.0, 1.0, K))
    was = np.linspace(0.0, 1.0, K)[None] * s.L[:, None]
    h, g = y[:, 0] @ B.T, y[:, 1] @ B.T
    lim = np.sin(np.radians(max_lift)) * was
    _move(s, np.arange(S), np.clip(h, -lim, lim), np.clip(g, -lim, lim), s.half.max(1)[:, None], was)


CLEAR = 0.15  # so much of the gap may be missing
EXTRA = 0.12  # how far the last laying may still raise a feather in one go, as a slope
PILED = 0.1  # what is this deep in others (share of its length) after the shared fit is a pile, not a layer


def _lacks(s: Sheets, up: np.ndarray, low: np.ndarray, gap: float) -> np.ndarray:
    """(S,) how far (m) each feather still has to rise off those under it."""
    S, K = s.P.shape[:2]
    q = np.full((S, K, len(COLS)), -np.inf)
    for a in range(0, len(up), 8192):
        _needs(s, up[a : a + 8192], low[a : a + 8192], gap, up[a : a + 8192], q)
    return q[:, 1:].max((1, 2))


def _move(s: Sheets, me: np.ndarray, h: np.ndarray, g: np.ndarray, W: np.ndarray, was: np.ndarray) -> None:
    """Raise feathers by ``h`` (n, K) and roll them so that ``g`` more is gained at ``W`` to the right."""
    P = s.P[me] + h[..., None] * s.N[me]
    X = s.X[me] + np.clip(g / W, -MAX_ROLL, MAX_ROLL)[..., None] * s.N[me]
    X = squared(X, tangents(P))
    N = np.cross(X, tangents(P))
    P, N = _keep_length(P, N, was)
    T = tangents(P)
    N = squared(N, T)
    s.P[me], s.T[me], s.N[me], s.X[me] = P, T, N, np.cross(T, N)


def separate(s: Sheets, order: np.ndarray, gap: float = 5e-4, max_lift: float = 35.0, skin=None, share: int = 6,
             passes: int = 4) -> np.ndarray:
    """Lay the feathers on each other from the bottom up, in place. ``skin``: a MeshQuery they stay outside of. Returns (S,) how
    deep each still sits in what is under it (m; 0 for clear ones): only ``max_lift`` (degrees) and heaps can leave that."""
    S, K = s.P.shape[:2]
    C = len(COLS)
    u = np.linspace(0.0, 1.0, K)

    def stacked():
        pairs = _touching(s, neighbours(s), gap)
        a, b = pairs.T
        return np.where(order[a] > order[b], a, b), np.where(order[a] > order[b], b, a)

    was = np.linspace(0.0, 1.0, K)[None] * s.L[:, None]
    reach = np.sin(np.radians(max_lift)) * was
    up, low = stacked()
    lack = np.full(S, np.inf)  # (not looked at yet)
    if len(up) or skin is not None:
        for _ in range(share):
            _share(s, up, low, SLACK * gap, max_lift, skin)
        up, low = stacked()  # (they have moved)
        lack = _lacks(s, up, low, gap)
    # where a coat runs together from all sides, feathers lie in a heap that no order of layers makes flat: nothing is laid on those, or
    # the heap would lift everything round it
    piled = np.isfinite(lack) & (lack > PILED * s.L)
    all_up, all_low = up, low
    if piled.any():
        up, low = up[~piled[low]], low[~piled[low]]
    by = np.argsort(order[up], kind="stable")
    up, low = up[by], low[by]
    level = np.zeros(S, int)
    for i, j in zip(up.tolist(), low.tolist(), strict=True):
        if level[j] >= level[i]:
            level[i] = level[j] + 1
    lv = level[up]
    by = np.argsort(lv, kind="stable")
    up, low, lv = up[by], low[by], lv[by]
    top = int(level.max(initial=0))
    cut = np.searchsorted(lv, np.arange(top + 2))
    who = np.argsort(level, kind="stable")
    wcut = np.searchsorted(level[who], np.arange(top + 2))
    left = np.zeros(S)
    fade = smooth01(u / 0.12)[None, :, None]
    moved = np.zeros(S, bool)  # since what lies on it was last laid
    ground = np.full((S, K, C), -np.inf)  # what the skin asks
    for turn in range(max(passes, 1) + 1):
        again = moved.copy() if turn else lack > CLEAR * gap
        again[up[moved[low]]] = True
        moved[:] = False
        if skin is not None and (again.any() or not turn):
            f = np.flatnonzero(again) if turn else np.arange(S)
            p = s.samples(f)
            q = _at_stations(gap - skin(p.reshape(-1, 3)).reshape(p.shape[:3]), K)
            ground[f] = np.where(q > -3.0 * gap - 0.5 * s.half[f][..., None], q * fade, -np.inf)
            if not turn:
                again |= ground[:, 1:].max((1, 2)) > CLEAR * gap
        for v in range(top + 1):
            pick = slice(cut[v], cut[v + 1])
            i, j = up[pick], low[pick]
            again[i[moved[j]]] = True  # something under it moved just now
            if 0 < turn < passes:
                again[i[piled[i]]] = False  # once is enough in a heap
            me = who[wcut[v] : wcut[v + 1]]
            me = me[again[me]]
            if not len(me):
                continue
            q = ground[me]
            use = again[i]
            if use.any():
                _needs(s, i[use], j[use], gap, np.searchsorted(me, i[use]), q)  # (who is sorted by number within a level)
            q[:, 0] = -np.inf  # the root stays
            if turn == passes:  # only looking
                here = again[all_up] & (level[all_up] == v) & piled[all_low]
                if here.any():
                    _needs(s, all_up[here], all_low[here], gap, np.searchsorted(me, all_up[here]), q)
                    q[:, 0] = -np.inf
                left[me] = np.maximum((q - gap)[:, 1:].max((1, 2)), 0.0)
                continue
            busy = q.max((1, 2)) > CLEAR * gap
            if not busy.any():
                continue
            me, q = me[busy], q[busy]
            moved[me] = True
            h, g = rise_and_roll(q.reshape(-1, C))
            W = s.half[me]
            g = np.clip(g.reshape(-1, K), -MAX_ROLL * W, MAX_ROLL * W)
            h = np.maximum(h.reshape(-1, K), (q - COLS * g[..., None]).max(2))
            h = np.where(np.isfinite(h), h, 0.0)
            A, B = _along(h - g, u), _along(h + g, u)
            A, B = (np.minimum(k, np.minimum(reach, EXTRA * was)[me]) for k in (A, B))
            _move(s, me, 0.5 * (A + B), 0.5 * (B - A), W, was[me])
    return left
