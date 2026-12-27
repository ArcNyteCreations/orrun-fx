# SPDX-License-Identifier: GPL-3.0-or-later
"""From the simulated tissue back to the character's own skin.

The skin is bound to the tissue pieces it lies in and moves with them, so at rest it is the imported mesh to the bit.
``Relax`` then smooths how the skin moved, only where a fold squeezed it, and keeps the skin's own detail."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.spatial import KDTree

from .geom import outsides


WIDE = 3  # how many times more smoothing what the flesh adds gets in a crease than the skin's own folds
LUMP = (0.001, 0.004)  # [m] what sticks out of the smoothed addition by less is the flesh's shape; by more, a crumple
OVER = 0.002  # [m] skin and fat that stay over a bone's point
SPREAD = 0.035  # [m] how far round it the skin is lifted with it
ROUND_IT = 0.012  # [m] bone this near to a point that came out is covered with it
EVEN = 0.015  # [m] how far round a point its lift is evened out
LONGEST = 2.5  # times its own length an edge of the shown skin may be pulled


class Bind:
    """Points carried by the tissue pieces round them. Each piece moves a point as if the point were part of it; the pieces
    near a point share it, more for the nearer ones, so neighbouring points move alike however fine the skin is."""

    NEAR = 40  # pieces looked at round a point
    WIDE = 0.8  # how much farther than the nearest piece one may lie and still count, in grid cells

    def __init__(self, points, x, tet, inward=None, reach: float = 1.2, soft: float = 0.6):
        """``inward``: the way into the body at each point; where two skins touch it says which one a point is on. ``reach``: how
        far outside its piece a point may lie (in piece sizes) and still be covered, fading out over the last ``soft``."""
        points, x, tet = np.asarray(points, float), np.asarray(x, float), np.asarray(tet)
        a = x[tet]
        edges = np.stack([a[:, j] - a[:, 0] for j in (1, 2, 3)], 2)
        inv, middle = np.linalg.inv(edges), a.mean(1)
        h = float(np.median(np.abs(np.linalg.det(edges)))) ** (1 / 3)
        tree = KDTree(middle)
        probe = points if inward is None else points + 0.4 * h * np.asarray(inward, float)
        # nodes with another one beside them: a wall between two skins, or between parts that slide
        beside = np.zeros(len(x), bool)
        beside[np.unique(KDTree(x).query_pairs(0.6 * h, output_type="ndarray"))] = True
        wall = beside[tet].any(1)
        k, best, rows, cols, vals = min(self.NEAR, len(tet)), np.empty(len(points)), [], [], []
        for at in range(0, len(points), 20000):
            p, q = points[at:at + 20000], probe[at:at + 20000]
            far, near = (z.reshape(len(p), k) for z in tree.query(q, k))
            u = np.einsum("nkij,nkj->nki", inv[near], q[:, None] - a[near, 0])
            first = np.concatenate([1 - u.sum(2, keepdims=True), u], 2).min(2).argmax(1)  # the piece the point is of
            use = np.ones(near.shape, bool)
            w = np.nonzero(wall[near].any(1))[0]
            if len(w):
                use[w] = self._one_side(tet[near[w]], first[w])
            u = np.einsum("nkij,nkj->nki", inv[near], p[:, None] - a[near, 0])
            u = np.concatenate([1 - u.sum(2, keepdims=True), u], 2)
            best[at:at + 20000] = np.where(use, u.min(2), -np.inf).max(1)
            far = np.where(use, far, np.inf)
            share = np.maximum(1 - (far - far.min(1, keepdims=True)) / (self.WIDE * h), 0) ** 2
            share /= share.sum(1, keepdims=True)
            n, c = np.nonzero(share)
            rows.append(np.repeat(n + at, 4))
            cols.append(tet[near[n, c]].ravel())
            vals.append((share[n, c, None] * u[n, c]).ravel())
        self.rest, self.x = points, x
        self.W = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(points), len(x)))
        t = np.clip((best + reach) / soft, 0, 1)
        self.cover = t * t * (3 - 2 * t)  # 0 where the tissue does not reach .. 1
        self.covered = self.cover > 0
        P = self.W.multiply(self.cover[:, None]).tocsr()  # what presses on a point goes to the nodes that carry it
        P.data = np.maximum(P.data, 0)
        self.back = (sp.diags(1 / np.maximum(np.asarray(P.sum(1)).ravel(), 1e-12)) @ P).T.tocsr()

    @staticmethod
    def _one_side(nodes, first) -> np.ndarray:
        """Which of each point's pieces hang together with its ``first`` one: not those across a wall."""
        n, k = nodes.shape[:2]
        on = np.zeros((n, k), bool)
        on[np.arange(n), first] = True
        order = np.argsort(nodes.reshape(n, -1), 1)
        flat = np.take_along_axis(nodes.reshape(n, -1), order, 1)
        group = np.empty((n, 4 * k), int)  # the same number for the same node
        np.put_along_axis(group, order, np.c_[np.zeros(n, int), (np.diff(flat, axis=1) != 0).cumsum(1)], 1)
        row = np.repeat(np.arange(n), 4 * k)
        for _ in range(3):
            hit = np.zeros((n, 4 * k), bool)
            m = np.repeat(on, 4, 1)
            hit[row[m.ravel()], group[m]] = True
            on = np.take_along_axis(hit, group, 1).reshape(n, k, 4).any(2)
        return on

    def __call__(self, x, off=None):
        """Where the points are when the tissue nodes are at ``x``. ``off``: where the points go that the tissue does not cover;
        by default they stay."""
        off = self.rest if off is None else np.asarray(off, float)
        return off + self.cover[:, None] * (self.rest + self.W @ (np.asarray(x, float) - self.x) - off)


class Over:
    """Keeps the shown skin over the points of a joint's bones: a kneecap, an elbow. The tissue there is thinner than its pieces are
    large, and smoothing a sharp bend draws the skin in, so a bent knee's cap came through."""

    THIN = 0.015  # [m] bone deeper than this at rest is left to the flesh
    COVER = 0.02  # [m] skin this near to such bone at rest is what must stay over it
    ROUND = 0.04  # [m] and skin this near may be lifted with it

    def __init__(self, rest, faces, weld, bones: list):
        """``weld``: the number of each point's place (a texture seam has two points at one). ``bones``: (part, points) at rest."""
        rest, self.weld, self.faces = np.asarray(rest, float), weld, np.asarray(faces)
        self.bones = []
        for part, v in bones:
            v = np.asarray(v, float)
            v = v[KDTree(rest).query(v)[0] < self.THIN]
            v = v[:: max(1, len(v) // 400)]
            if not len(v):
                continue
            far, _i = KDTree(v).query(rest)
            top, on = np.nonzero(far < self.COVER)[0], np.nonzero(far < self.ROUND)[0]
            if len(top) < 3:  # one tip near a skin of large triangles: no skin round it to go by
                continue
            f = np.asarray(faces)[np.isin(faces, on).any(1)]
            deep = -self._height(v, rest, top, f)  # how deep each point lies at rest: one that is nearer to the skin than OVER stays so
            self.bones.append((part, v, np.clip(deep, 0.0, OVER), top, on, f))

    def _normals(self, x, f) -> np.ndarray:
        fn = np.cross(x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]])
        at, n = self.weld[f].ravel(), np.zeros((int(self.weld.max()) + 1, 3))
        for k in range(3):
            n[:, k] = np.bincount(at, np.repeat(fn[:, k], 3), len(n))
        return n / np.maximum(np.linalg.norm(n, axis=1), 1e-20)[:, None]

    def _height(self, q, x, top, f) -> np.ndarray:
        """How high each point stands over the skin round it [m]; far below where no skin is near."""
        far, j = KDTree(x[top]).query(q, 3)
        n = self._normals(x, f)[self.weld[top[j]]]
        w = 1 / np.maximum(far, 1e-4)
        high = (np.einsum("qkc,qkc->qk", q[:, None] - x[top[j]], n) * w).sum(1) / w.sum(1)
        return np.where(far[:, 0] < SPREAD, high, -1.0)

    def __call__(self, x, pose, rounds: int = 8) -> np.ndarray:
        """The skin ``x`` lifted off the bones. ``pose``: part -> (turn, shift) from rest."""
        for part, v, thick, top, on, f in self.bones:
            R, t = pose[part]
            q, even = v @ R.T + t, None
            high = self._height(q, x, top, f) + thick > 2e-4
            if not high.any():
                continue
            # in a bent elbow's crook pressed skin lies near a bone and faces any way, so ask the closed skin which points came out
            far = outsides((x, self.faces), q[high])
            if not far.any():
                continue
            of = KDTree(q[high][far > 0]).query(q)[0] < ROUND_IT
            thick = thick[of] * min(far.max() / OVER, 1)  # comes in little by little, so a moving skin never jumps
            most, was = far.max() + 2 * OVER, x[on]
            q = q[of]
            for _ in range(rounds):
                need = self._height(q, x, top, f) + thick
                w = need > 2e-4
                if not w.any():
                    break
                near = KDTree(q[w]).query_ball_point(x[on], SPREAD)
                lift = np.zeros(len(on))
                for i, k in enumerate(near):
                    if k:
                        d = ((x[on[i]] - q[w][k]) ** 2).sum(1) / SPREAD**2
                        lift[i] = (need[w][k] * np.maximum(1 - d, 0) ** 2).max()
                if even is None:  # how much each point listens to those round it, so the lift has no steps
                    d = KDTree(x[on]).sparse_distance_matrix(KDTree(x[on]), EVEN, output_type="coo_matrix")
                    even = sp.csr_matrix(((1 - (d.data / EVEN) ** 2) ** 2, (d.row, d.col)), d.shape)
                    even = sp.diags(1 / np.asarray(even.sum(1)).ravel()) @ even
                x = x.copy()
                d = x[on] + even @ (lift[:, None] * self._normals(x, f)[self.weld[on]]) - was
                x[on] = was + d * np.minimum(1, most / np.maximum(np.linalg.norm(d, axis=1), 1e-9))[:, None]
        return x


class Relax:
    """Smooths a moved skin where it is squeezed, keeping its own detail (offsets from the smoothed rest skin)."""

    def __init__(self, rest, faces, reach: float = 0.02, low: float = 0.02, high: float = 0.15):
        """``reach`` [m]: how far the smoothing looks. ``low``, ``high``: how far a point may stick out of the smoothed skin,
        as a share of ``reach``, before it is smoothed a little, and fully."""
        rest = np.asarray(rest, float)
        _, first, self.weld = np.unique(np.round(rest, 6), axis=0, return_index=True, return_inverse=True)
        self.weld = self.weld.ravel()
        self.rest, self.first = rest[first], first
        f = self.weld[np.asarray(faces)]
        self.f = f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
        n = len(self.rest)
        e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        ln = np.linalg.norm(self.rest[e[:, 0]] - self.rest[e[:, 1]], axis=1)
        self.edges, first = np.unique(np.sort(e, 1), axis=0, return_index=True)
        self.longest = LONGEST * ln[first]
        k = np.arange(len(self.edges))
        self.of = sp.csr_matrix((np.ones(2 * len(k), np.int8), (self.edges.T.ravel(), np.r_[k, k])), shape=(n, len(k)))  # a point's edges
        A = sp.coo_matrix((1 / np.maximum(np.r_[ln, ln], 1e-4), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
        size = np.asarray(A.sum(1)).ravel()
        self.S = sp.diags(0.5 / np.maximum(size, 1e-12)) @ A + sp.diags(np.where(size > 0, 0.5, 1.0))
        usual = float(np.median(ln))
        self.steps = int(np.clip(2 * (reach / usual) ** 2, 4, 200))
        # each step spreads as far as a point's own edges are long. A head's fine mesh sets the number of steps, and the coarse
        # elbow was smoothed twice as wide as meant, until its bone came through: points with longer edges go slower. By the
        # share and not its square, which would keep the reach the same but left sharp folds in coarse shoulders and knees
        own = np.bincount(np.r_[e[:, 0], e[:, 1]], np.r_[ln, ln], n) / np.maximum(np.bincount(e.ravel(), minlength=n), 1)
        slow = np.minimum(1.0, usual / np.maximum(own, 1e-6))
        self.S = (sp.diags(1 - slow) + sp.diags(slow) @ self.S).tocsr()
        self.low, self.high = low * reach, high * reach
        self.nb = np.asarray(A.argmax(1)).ravel()  # the neighbour that turns the frame
        smooth = self._smooth(self.rest)
        self.offset = np.einsum("nji,nj->ni", self._frame(smooth), self.rest - smooth)

    def together(self, n) -> np.ndarray:
        """Unit normals from area-weighted ones, the same for points at one place: a texture seam splits the skin there."""
        n = np.stack([np.bincount(self.weld, n[:, k]) for k in range(3)], 1)[self.weld]
        return n / np.maximum(np.linalg.norm(n, axis=1), 1e-20)[:, None]

    def _smooth(self, p, steps=None):
        for _ in range(self.steps if steps is None else steps):
            p = self.S @ p
        return p

    def _frame(self, p):
        """(n, 3, 3) turning frame of every point, columns: normal, along one edge, across."""
        f = self.f
        fn = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
        n = np.stack([np.bincount(f.ravel(), np.repeat(fn[:, k], 3), len(p)) for k in range(3)], 1)
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-20)[:, None]
        t = p[self.nb] - p
        t -= (t * n).sum(1)[:, None] * n
        t /= np.maximum(np.linalg.norm(t, axis=1), 1e-20)[:, None]
        return np.stack([n, t, np.cross(n, t)], 2)

    def __call__(self, moved, amount: float = 1.0):
        """The moved skin with its squeezed folds smoothed; everywhere else it comes back untouched."""
        moved = np.asarray(moved, float)
        p = moved[self.first]
        s = self._smooth(p)
        turn = self._frame(s)
        shift = s + np.einsum("nij,nj->ni", turn, self.offset) - p
        # smoothing also shrinks what is round, as the point of a bent elbow: that part of what it takes inward is given back
        n = turn[:, :, 0]
        shift += np.minimum(np.maximum(-(self._smooth(shift) * n).sum(1), 0), np.maximum(-(shift * n).sum(1), 0))[:, None] * n
        w = np.clip((np.linalg.norm(shift, axis=1) - self.low) / (self.high - self.low), 0, 1)
        if not (w > 0).any() or amount <= 0:
            return moved
        w = self._smooth(w, self.steps // 4 + 1)  # the ground round a fold takes part, so the smoothing has no edge
        w = amount * np.minimum(2 * w, 1)
        shift *= (w * w * (3 - 2 * w))[:, None]
        return moved + (shift + self._hold(p + shift))[self.weld]

    def settle(self, moved, plain, amount: float = 1.0):
        """The skin the simulation ``moved``, without the crumples of its coarse pieces. ``plain``: the rig's own skin in the same
        pose. In a sharp crease (elbow, knee, armpit) the pieces buckle, and smoothing what they show only rounds the crumples into
        lumps. What flesh adds to the plain skin, the bulge and the flattening, is broad: so there it is smoothed as an addition, wide,
        and laid on the plain skin, itself smoothed where the rig folds it. Elsewhere the simulation's skin is untouched."""
        moved, plain = np.asarray(moved, float), np.asarray(plain, float)
        if amount <= 0:
            return moved
        base = self(plain)[self.first]
        d = moved[self.first] - base
        shift = self._smooth(d, self.steps * WIDE) - d
        w = np.clip((np.linalg.norm(shift, axis=1) - LUMP[0]) / (LUMP[1] - LUMP[0]), 0, 1)
        if not (w > 0).any():
            return moved
        w = np.minimum(2 * self._smooth(w, self.steps), 1)  # the ground round a crumple takes part
        shift *= (amount * w * w * (3 - 2 * w))[:, None]
        p = moved[self.first]
        return moved + (shift + self._hold(p + shift))[self.weld]

    def _hold(self, p, rounds: int = 100) -> np.ndarray:
        """What brings the edges that are too long back to ``LONGEST``: at the bottom of a deep fold the smoothed skin turns so
        fast from point to point that its own detail, laid back on it, would tear it. Both ends give way, and the next edges
        take a share if they must, so it spreads out."""
        out, look = p.copy(), np.arange(len(self.edges))
        for _ in range(rounds):
            e = self.edges[look]
            d = out[e[:, 1]] - out[e[:, 0]]
            ln = np.linalg.norm(d, axis=1)
            w = ln > 1.001 * self.longest[look]
            if not w.any():
                break
            bad, e = look[w], e[w]
            d = (0.5 * (1 - self.longest[bad] / ln[w]))[:, None] * d[w]
            at, back = np.unique(e.T.ravel(), return_inverse=True)
            d, back = np.concatenate([d, -d]), back.ravel()
            out[at] += np.stack([np.bincount(back, d[:, k]) for k in range(3)], 1) / np.bincount(back)[:, None]
            look = np.unique(self.of[at].indices)
        return out - p
