# SPDX-License-Identifier: GPL-3.0-or-later
"""Metal that tears: thin sheets whose mesh refines where they are about to give and opens along a crack.

After Pfaff et al., "Adaptive Tearing and Cracking of Thin Sheets" (SIGGRAPH 2014), written from the paper, on top of
the plastic sheets of ``crumple.py``:

* The stretch of every triangle is measured against the sheet as it was made. Where it nears the material's
  ``tear_strain`` the triangles are split (longest edge first), so a crack finds a fine mesh under it.
* Each corner gathers the stretch round it as a tensor. Past ``tear_strain``, and while the metal is still being pulled
  (a dent that has been stretched far but rests does not tear), the sheet opens there along the edges nearest to square
  with the pull. The corner beside it, at the new crack's tip, then carries more and needs less to give: the crack runs on
  from there, rather than others starting beside it or fraying its open sides.
* Cutting frees corners: one that no longer joins the triangles on its two sides becomes two.

Metal does not ring on like a drum skin: what a hit leaves is its bends, and the shaking is taken out (``settle``).

Splitting halves an edge's rest length and carries over what the metal has been through (plastic stretch, folds), so
splitting alone moves nothing; mass, momentum and area are kept exactly. The measuring and the cutting run on the host in
plain numpy, in a fixed order, so runs repeat."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import warp as wp
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree  # ty: ignore[missing-module-member]

from ..core.tri_edges import edges_and_quads
from .crumple import CrumpleSheets

REFINE_AT = 0.3  # share of the tear strain from which triangles are split
PULLED = 0.5  # share of the yield strain that has to be in the metal for it to count as being pulled
TIP, FLANK = 0.4, 4.0  # what tears a corner at a crack's tip and one on its open sides, x the tear strain: the mesh is too
# coarse for the peak at a tip, and without the two a hole frays all round where metal splits in a few long cracks
APART = 20.0  # smallest sides between a corner that starts a crack and the cracks there are (nearer ones run on instead)
SCRAP = 12  # triangles: torn off parts smaller than this are crumbs: still there, but neither drawn nor counted
SETTLE = 0.02  # s, in which a sheet's shaking falls to a third: bends stay, ringing does not
SETTLE_EVERY = 8  # small steps
MOST_CORNERS = 60_000  # in all sheets together; past this they still tear, but refine no further


def _made_for(groups: int) -> SimpleNamespace:
    return SimpleNamespace(groups=groups, frames=None, parts=None, longest=None)


class TearingSheets(CrumpleSheets):
    """``CrumpleSheets`` whose specs may carry ``tear`` (times the material's tear strain; 0: never) and ``tear_size``
    (m, the smallest triangle side splitting makes)."""

    ckpt_borrowed = ("e_colours", "b_colours")  # made again from e_col and b_col: a checkpoint cannot resize a list
    every = 1  # small steps between two looks at the stretch

    def __init__(self, sheets: list[dict], device: str, *args, **kw):
        super().__init__(sheets, device, *args, **kw)
        n = len(sheets)
        self.s_limit = np.array([s["material"].tear_strain * float(s.get("tear", 0.0)) for s in sheets])
        self.s_size = np.array([float(s.get("tear_size", 0.0)) for s in sheets])
        self.s_mass = np.array([s["material"].density * s["thickness"] for s in sheets])  # kg/m^2
        self.s_flex = np.array([s["material"].youngs * s["thickness"] ** 3 / (12 * (1 - s["material"].poisson ** 2)) for s in sheets])
        self.s_kappa = np.array([2 * s["material"].yield_stress / (s["material"].youngs * s["thickness"]) for s in sheets])
        self.s_moment = np.array([s["material"].yield_stress * s["thickness"] ** 2 / 4 for s in sheets])
        self.names = [s["name"] for s in sheets]
        per_edge = [getattr(self, k).numpy() for k in ("e_comp", "e_y0", "e_hard")]
        self.v_sheet, self.f_sheet = np.zeros(self.count, np.int64), np.zeros(len(self.faces), np.int64)
        for i, name in enumerate(self.names):
            a, c, f0, nf = self.ranges[name]
            self.v_sheet[a : a + c] = i
            self.f_sheet[f0 : f0 + nf] = i
        es = self.v_sheet[self.edges[:, 0]]
        self.s_edge = np.array([[p[es == i][0] for p in per_edge] for i in range(n)], np.float32)
        self.made = self._x0 + self.origin  # (V, 3) every corner on the sheet as it was made
        self.crack = np.zeros(self.count, np.int8)  # per corner: 1 the tip of a crack, 2 on its open sides
        self.e_col = np.zeros(len(self.edges), np.int32)
        self.b_col = np.zeros(len(self.quads), np.int32)
        for col, groups in ((self.e_col, self.e_colours), (self.b_col, self.b_colours)):
            for c, g in enumerate(groups):
                col[g.numpy()] = c
        # how the hinges' measured stiffness and yield angle compare with the textbook ones, per sheet
        k, per = self._hinge_formula(self.quads)
        qs = self.v_sheet[self.quads[:, 0]]
        kb, ty = 1.0 / self.b_comp.numpy(), self.theta_y.numpy()
        mid = lambda a, i: float(np.median(a[qs == i])) if (qs == i).any() else 1.0  # noqa: E731
        self.s_bend = np.array([mid(kb / k, i) for i in range(n)])
        self.s_bend_yield = np.array([mid(ty / per, i) for i in range(n)])
        self.lost_fold, self.lost_work = np.zeros(n), np.zeros(n)  # what cut hinges had taken up
        self.topology = 0  # counts changes of the mesh; 0: as built
        # what is worked out from the mesh, with the ``topology`` it was worked out for. In a type checkpoints don't walk
        # into: a sim put back a frame must not take these for its own
        self._made_for = _made_for(0)
        self._sides()
        self._home = {k: getattr(self, k) for k in ("ranges", "count", "faces", "edges", "quads", "v_sheet", "f_sheet", "made", "crack",
                                                    "e_col", "b_col", "fe", "qe", "count")}
        self._home_arrays = {k: getattr(self, k).numpy().copy() for k in _DEVICE}
        self._home_types = {k: getattr(self, k).dtype for k in _DEVICE}

    # -- the mesh ---------------------------------------------------------------------------------------------
    def _hinge_formula(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x, s = self.made, self.v_sheet[q[:, 0]]
        a, b, c, d = (x[q[:, k]] for k in range(4))
        le = np.linalg.norm(b - a, axis=1)
        both = 0.5 * (np.linalg.norm(np.cross(b - a, c - a), axis=1) + np.linalg.norm(np.cross(b - a, d - a), axis=1))
        return 3 * le**2 * self.s_flex[s] / np.maximum(both, 1e-12), self.s_kappa[s] * 2 * both / np.maximum(3 * le, 1e-12)

    def _sides(self) -> None:
        """Which edge each triangle side is, and which edges have a hinge."""
        f, n = self.faces, max(self.count, 1)
        a, b = f, f[:, [1, 2, 0]]
        key = np.minimum(a, b) * n + np.maximum(a, b)
        ek = self.edges[:, 0] * n + self.edges[:, 1]
        order = np.argsort(ek)
        self.fe = order[np.searchsorted(ek[order], key)]
        self.qe = np.flatnonzero(np.bincount(self.fe.ravel(), minlength=len(self.edges)) == 2)

    def _frames(self) -> tuple[np.ndarray, ...]:
        """Per triangle, on the sheet as it was made: two axes, the matrix that turns corners into stretch, its area and
        the matrix from the strain of its three sides to its strain tensor."""
        got = self._made_for.frames
        if got is not None and got[0] == self.topology:
            return got[1]
        p = self.made[self.faces]
        e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
        l1 = np.linalg.norm(e1, axis=1)
        t1 = e1 / l1[:, None]
        nn = np.cross(e1, e2)
        area = 0.5 * np.linalg.norm(nn, axis=1)
        t2 = np.cross(nn / (2 * area)[:, None], t1)
        bx, by = (e2 * t1).sum(1), (e2 * t2).sum(1)
        inv = np.zeros((len(p), 2, 2))
        inv[:, 0, 0], inv[:, 0, 1], inv[:, 1, 1] = 1 / l1, -bx / (l1 * by), 1 / by
        u = p[:, [1, 2, 0]] - p
        u /= np.linalg.norm(u, axis=2, keepdims=True)
        c, s = np.einsum("fki,fi->fk", u, t1), np.einsum("fki,fi->fk", u, t2)
        rosette = np.linalg.inv(np.stack([c * c, 2 * c * s, s * s], 2))
        self._made_for.frames = (self.topology, (t1, t2, inv, area, rosette))
        return self._made_for.frames[1]

    def stretch(self) -> tuple[np.ndarray, np.ndarray]:
        """Per triangle: its largest stretch as a share of what tears it (0 where nothing pulls it), and that pull's
        direction on the sheet as it was made (0 where nothing pulls it)."""
        t1, t2, inv, _, rosette = self._frames()
        x = self.x.numpy().astype(float)
        pa, pb, pc = (np.take(x, self.faces[:, k], 0) for k in range(3))
        e1, e2 = pb - pa, pc - pa
        g1, g2 = e1 * inv[:, 0, 0, None], e1 * inv[:, 0, 1, None] + e2 * inv[:, 1, 1, None]  # (inv is upper triangular)
        dot = lambda a, b: a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1] + a[:, 2] * b[:, 2]  # noqa: E731
        aa, bb, off = dot(g1, g1), dot(g2, g2), dot(g1, g2)
        half, diff = 0.5 * (aa + bb), 0.5 * (aa - bb)
        big = np.sqrt(np.maximum(half + np.hypot(diff, off), 0.0)) - 1.0
        lim = self.s_limit[self.f_sheet]
        r, d = np.zeros(len(big)), np.zeros((len(big), 3))
        on = np.flatnonzero((lim > 0) & (big > 0))  # the rest is looked at only where something may be pulled
        share = big[on] / lim[on]
        if not len(on) or share.max() < REFINE_AT:
            r[on] = share  # (at most this much, and nothing happens below REFINE_AT)
            return r, d
        a = 0.5 * np.arctan2(off[on], diff[on])
        cs, sn = np.cos(a), np.sin(a)
        fe = self.fe[on]
        long = np.stack([np.sqrt(dot(u, u)) for u in (e1[on], (pc - pb)[on], e2[on])], 1)
        side = long / self.rest_len.numpy()[fe] - 1.0
        s = np.einsum("fij,fj->fi", rosette[on], side)
        now = s[:, 0] * cs * cs + 2 * s[:, 1] * cs * sn + s[:, 2] * sn * sn
        e = self.s_edge[self.f_sheet[on]]
        yields = e[:, 1] + e[:, 2] * self.e_plastic.numpy()[fe].mean(1)
        r[on] = np.where(now > PULLED * yields, share, 0.0)
        d[on] = t1[on] * cs[:, None] + t2[on] * sn[:, None]
        return r, d

    # -- stepping ---------------------------------------------------------------------------------------------
    def step(self, dt: float) -> None:
        self._groups()
        super().step(dt)
        if self.count and self.step_count % self.every == 0:
            self.tear()
        if self.count and self.step_count % SETTLE_EVERY == 0:
            self.settle(SETTLE_EVERY * dt)

    def _parts(self) -> tuple[np.ndarray, int]:
        """Which connected part each corner is in, and how many there are."""
        got = self._made_for.parts
        if got is None or got[0] != self.topology:
            i, j = self.edges.T
            n, part = connected_components(coo_matrix((np.ones(len(i), np.int8), (i, j)), shape=(self.count, self.count)), directed=False)
            got = self._made_for.parts = (self.topology, part, n)
        return got[1], got[2]

    def settle(self, dt: float) -> None:
        """Take the shaking out of sheets that can tear: each part's motion falls to what it would be as one stiff piece, so
        flying and tumbling are left alone. A held part comes to rest against what holds it."""
        part, n = self._parts()
        v, x = self.v.numpy().astype(float), self.x.numpy().astype(float)
        inv = self.inv_m.numpy().astype(float)
        m = np.where(inv > 0, 1.0 / np.maximum(inv, 1e-30), 0.0)
        hold = np.zeros(self.count, bool)
        hold[self.weld_v.numpy()[self.weld_broken.numpy() == 0]] = True
        held = np.zeros(n, bool)
        held[part[hold]] = True
        w = np.where(held[part] & ~hold, 0.0, m)  # a held part moves as the corners that are held do
        add = lambda a: np.stack([np.bincount(part, a[:, k], n) for k in range(a.shape[1])], 1)  # noqa: E731
        mass = np.maximum(np.bincount(part, w, n), 1e-30)[:, None]
        c, mean = add(w[:, None] * x) / mass, add(w[:, None] * v) / mass
        r = x - c[part]
        spin = add(w[:, None] * np.cross(r, v - mean[part]))
        rr = add(w[:, None] * (r[:, :, None] * r[:, None, :]).reshape(-1, 9)).reshape(-1, 3, 3)
        size = np.trace(rr, axis1=1, axis2=2)
        inertia = (size * (1 + 1e-6) + 1e-20)[:, None, None] * np.eye(3) - rr
        omega = np.linalg.solve(inertia, spin[:, :, None])[:, :, 0]
        stiff = mean[part] + np.cross(omega[part], r)
        keep = np.where(self.s_limit > 0, np.exp(-dt / SETTLE), 1.0)[self.v_sheet][:, None]
        self.v.assign((stiff + keep * (v - stiff)).astype(np.float32))

    def _groups(self) -> None:
        if self._made_for.groups == self.topology:
            return
        for name, col in (("e_colours", self.e_col), ("b_colours", self.b_col)):
            order = np.argsort(col, kind="stable")
            cut = np.flatnonzero(np.diff(col[order])) + 1
            setattr(self, name, [wp.array(g.astype(np.int32), dtype=wp.int32, device=self.device)
                                 for g in np.split(order, cut) if len(g)])  # fmt: skip
        self._made_for.groups = self.topology

    def tear(self) -> bool:
        """Split and open the sheets where they have to; True when the mesh changed."""
        r, d = self.stretch()
        if not len(r) or r.max() < REFINE_AT:
            return False
        split = self._to_split(r)
        if len(split):
            self._change(split=split)
            r, d = self.stretch()
        cuts = self._to_cut(r, d)
        if len(cuts):
            self._change(cuts=cuts)
        return bool(len(split) or len(cuts))

    def _to_split(self, r: np.ndarray) -> np.ndarray:
        """Edges to halve: from every triangle that is too coarse for its stretch, on to its neighbour's longest edge until
        two agree (Rivara), so no triangle is cut across a short side and none has two edges halved at once."""
        if self.count >= MOST_CORNERS:
            return np.zeros(0, np.int64)
        got = self._made_for.longest
        if got is None or got[0] != self.topology:
            ln = np.linalg.norm(self.made[self.edges[:, 0]] - self.made[self.edges[:, 1]], axis=1)
            # ties broken by the edge's number, the same way from both sides
            rank = np.empty(len(ln), np.int64)
            rank[np.lexsort((np.arange(len(ln)), np.round(ln, 9)))] = np.arange(len(ln))
            k = np.argmax(rank[self.fe], axis=1)
            got = self._made_for.longest = (self.topology, ln, self.fe[np.arange(len(self.fe)), k])
        _, ln, longest = got
        hot = np.flatnonzero((r > REFINE_AT) & (ln[longest] > 2 * self.s_size[self.f_sheet] * 0.999))
        if not len(hot):
            return hot
        two = np.full((len(ln), 2), -1, np.int64)  # the triangles at each edge
        flat = self.fe.ravel()
        order = np.argsort(flat, kind="stable")
        first = np.r_[True, np.diff(flat[order]) != 0]
        two[flat[order[first]], 0] = order[first] // 3
        two[flat[order[~first]], 1] = order[~first] // 3
        at = hot
        while True:
            e = longest[at]
            other = np.where(two[e, 0] == at, two[e, 1], two[e, 0])
            on = (other >= 0) & (longest[np.maximum(other, 0)] != e)
            if not on.any():
                return np.unique(e)
            at = np.where(on, other, at)

    def _to_cut(self, r: np.ndarray, d: np.ndarray) -> np.ndarray:
        """Edges the sheet opens along now. No two corners next to each other in one go: the second would tear on a pull
        that the first has just let go."""
        if r.max() < TIP:
            return np.zeros(0, np.int64)
        area = self._frames()[3]
        near = np.unique(self.faces[r >= TIP])  # (an average over the triangles round it reaches that only here)
        at = np.full(self.count, -1, np.int64)
        at[near] = np.arange(len(near))
        fs = np.flatnonzero((at[self.faces] >= 0).any(1))
        per = (area[fs] * r[fs])[:, None, None] * d[fs][:, :, None] * d[fs][:, None, :]
        to = at[self.faces[fs]].T.ravel()
        on = to >= 0
        add = lambda a: np.bincount(to[on], np.tile(a, 3)[on], len(near))  # noqa: E731
        t, w = np.stack([add(per[:, i, j]) for i in range(3) for j in range(3)], 1).reshape(-1, 3, 3), add(area[fs])
        val, vec = np.linalg.eigh(t / w[:, None, None])
        over = val[:, 2] / np.array([1.0, TIP, FLANK])[self.crack[near]]
        hot = np.flatnonzero(over >= 1.0)
        if not len(hot):
            return hot
        hot = hot[np.lexsort((near[hot], -over[hot]))]
        at = near[hot]
        fresh = (self.crack[at] == 0) & (over[hot] < FLANK)
        if fresh.any():
            reach = APART * np.maximum(self.s_size[self.v_sheet[at]], 1e-6)
            old = np.flatnonzero(self.crack)
            far = np.ones(len(at), bool)
            if len(old):
                far = cKDTree(self.made[old]).query(self.made[at])[0] > reach
            for i in np.flatnonzero(fresh & far):  # the hardest pulled first
                if far[i]:
                    far[i + 1 :] &= np.linalg.norm(self.made[at[i + 1 :]] - self.made[at[i]], axis=1) > reach[i]
            hot = hot[~fresh | far]
        hinged = np.zeros(len(self.edges), bool)
        hinged[self.qe] = True
        ends = np.concatenate([self.edges, self.edges[:, ::-1]])
        order = np.argsort(ends[:, 0], kind="stable")
        begin = np.searchsorted(ends[order, 0], np.arange(self.count + 1))
        taken: set[int] = set()
        out = []
        for h in hot:
            v = int(near[h])
            mine = order[begin[v] : begin[v + 1]]
            about = ends[mine, 1]
            if v in taken or taken.intersection(about.tolist()):
                continue
            e = mine % len(self.edges)
            u = self.made[about] - self.made[v]
            u /= np.linalg.norm(u, axis=1)[:, None]
            off = np.abs(u @ vec[h, :, 2]) + np.where(hinged[e], 0.0, 9.0)  # 0: square with the pull
            i = int(np.argmin(off))
            if off[i] > 0.8:
                continue
            picks = [e[i]]
            if hinged[e].all():  # inside the sheet a cut needs two sides to open
                back = np.where(u @ u[i] < -0.2, off, 9.0)
                j = int(np.argmin(back))
                if back[j] > 0.8:
                    continue
                picks.append(e[j])
            out += picks
            taken.add(v)
        return np.unique(np.array(out, np.int64))

    # -- changing the mesh ------------------------------------------------------------------------------------
    def _change(self, split=None, cuts=None) -> None:
        """Halve the edges ``split``, or open the sheet along the edges ``cuts``. Everything an edge or a hinge remembers
        is carried on the triangles' sides across the change, then put back on the new mesh's edges and hinges."""
        fe, nq = self.fe, len(self.edges)
        on_edge = {k: getattr(self, k).numpy()[fe] for k in ("rest_len", "e_plastic")} | {"e_col": self.e_col[fe]}
        for k in ("rest_ang", "theta_y", "b_plastic", "b_work"):
            a = np.zeros(nq, np.float32)
            a[self.qe] = getattr(self, k).numpy()
            on_edge[k] = a[fe]
        a = np.full(nq, -1, np.int32)
        a[self.qe] = self.b_col
        on_edge["b_col"] = a[fe]
        self.s, self.f = on_edge, self.faces.copy()
        corner = {k: getattr(self, k).numpy() for k in ("x", "x_prev", "v", "ignore")}
        corner |= {"made": self.made, "v_sheet": self.v_sheet, "crack": self.crack}
        welds = {k: getattr(self, k).numpy() for k in _WELD}
        if split is not None:
            corner = self._halve(split, corner)
        else:
            corner, welds = self._open(cuts, corner, welds)
        side, f = self.s, self.f
        del self.s, self.f
        self._settle(f, side, corner, welds)

    def _halve(self, split, corner) -> dict:
        n, s, f = self.count, self.s, self.f
        a, b = self.edges[split].T
        new = np.full(len(self.edges), -1, np.int64)
        new[split] = n + np.arange(len(split))
        same = (corner["ignore"][a] == corner["ignore"][b]).all(1)[:, None]
        mid = {k: 0.5 * (corner[k][a] + corner[k][b]) for k in ("x", "x_prev", "v", "made")}
        # halfway along a crack's open side is on it too; elsewhere a new corner has seen no crack
        side = np.bincount(self.fe.ravel(), minlength=len(self.edges))[split] == 1
        mid |= {"crack": np.where(side & (corner["crack"][a] > 0) & (corner["crack"][b] > 0), 2, 0)}
        mid |= {"v_sheet": corner["v_sheet"][a], "ignore": np.where(same, corner["ignore"][a], -1)}
        corner = {k: np.concatenate([corner[k], mid[k].astype(corner[k].dtype)]) for k in corner}
        m = new[self.fe]
        t, k = np.nonzero(m >= 0)  # at most one side of a triangle (_to_split)
        m, k1, k2 = m[t, k], (k + 1) % 3, (k + 2) % 3
        old = {q: (v[t, k], v[t, k1], v[t, k2]) for q, v in s.items()}  # its halved side, the next one, the last one
        across = np.sqrt(np.maximum(2 * old["rest_len"][1] ** 2 + 2 * old["rest_len"][2] ** 2 - old["rest_len"][0] ** 2, 1e-16)) / 2
        inner = {"rest_len": across, "e_plastic": sum(old["e_plastic"]) / 3, "e_col": -1, "b_col": -1, "theta_y": -1.0}
        va, vb, vc = f[t, k], f[t, k1], f[t, k2]
        f[t] = np.stack([va, m, vc], 1)
        self.f = np.concatenate([f, np.stack([m, vb, vc], 1)])
        self.f_sheet = np.concatenate([self.f_sheet, self.f_sheet[t]])
        for q, v in s.items():
            half, nxt, last = old[q]
            if q in ("rest_len", "b_work"):
                half = half / 2
            keep = half
            if q in ("e_col", "b_col", "theta_y"):  # new or changed: found again below
                half = np.full_like(half, -1)
                keep = half
                if q != "e_col":
                    nxt = last = half
            i = np.broadcast_to(np.asarray(inner.get(q, 0.0), v.dtype), half.shape)
            v[t] = np.stack([keep, i, last], 1)
            s[q] = np.concatenate([v, np.stack([half, nxt, i], 1).astype(v.dtype)])
        return corner

    def _open(self, cuts, corner, welds) -> tuple[dict, dict]:
        n, s, f = self.count, self.s, self.f
        hinge = np.full(len(self.edges), -1, np.int64)
        hinge[self.qe] = np.arange(len(self.qe))
        for total, k in ((self.lost_fold, "b_plastic"), (self.lost_work, "b_work")):
            np.add.at(total, self.v_sheet[self.edges[cuts, 0]], getattr(self, k).numpy()[hinge[cuts]])
        gone = np.zeros(len(self.edges), bool)
        gone[cuts] = True
        # corners of triangles that still share an uncut edge there are one
        flat = self.fe.ravel()
        order = np.argsort(flat, kind="stable")
        one = np.flatnonzero((np.diff(flat[order]) == 0) & ~gone[flat[order[:-1]]])
        p, q = order[one], order[one + 1]
        nxt = lambda h: h - h % 3 + (h + 1) % 3  # noqa: E731
        i, j = np.concatenate([p, p, nxt(p), nxt(p)]), np.concatenate([q, nxt(q), q, nxt(q)])
        fl = f.ravel()
        ok = fl[i] == fl[j]
        i, j = i[ok], j[ok]
        _, part = connected_components(coo_matrix((np.ones(len(i), np.int8), (i, j)), shape=(len(fl), len(fl))), directed=False)
        end = np.zeros(n, bool)
        end[self.edges[cuts].ravel()] = True
        at = np.flatnonzero(end[fl])
        pair = np.stack([fl[at], part[at]], 1)
        first = {}  # corner -> its first part, which keeps its number
        made: dict[tuple[int, int], int] = {}
        source = []
        for h, (v, c) in zip(at.tolist(), pair.tolist(), strict=True):
            if first.setdefault(v, c) == c:
                continue
            if (v, c) not in made:
                made[v, c] = n + len(source)
                source.append(v)
            f[h // 3, h % 3] = made[v, c]
        corner["crack"] = np.where(end, 1, corner["crack"]).astype(np.int8)
        corner["crack"][source] = 2  # both halves of a corner that came apart (the copies are taken from it)
        corner = {k: np.concatenate([a, a[source]]) if source else a for k, a in corner.items()}
        # both copies of a held corner stay held, each with half its strength
        twice = [(k, n + i) for i, v in enumerate(source) for k in np.flatnonzero(welds["weld_v"] == v)]
        for k, v in twice:
            welds["weld_limit"][k] /= 2
            welds = {name: np.concatenate([a, a[k : k + 1]]) for name, a in welds.items()}
            welds["weld_v"][-1] = v
        both = gone[self.fe]
        for k in ("e_col", "b_col"):
            s[k][both] = -1
        s["theta_y"][both] = -1.0
        return corner, welds

    def _settle(self, f, side, corner, welds) -> None:
        """Number the corners and triangles sheet by sheet and make every array of the new mesh."""
        vo, fo = np.argsort(corner["v_sheet"], kind="stable"), np.argsort(self.f_sheet, kind="stable")
        to = np.empty(len(vo), np.int64)
        to[vo] = np.arange(len(vo))
        corner = {k: a[vo] for k, a in corner.items()}
        f, side = to[f[fo]], {k: a[fo] for k, a in side.items()}
        self.f_sheet, self.v_sheet, self.made = self.f_sheet[fo], corner.pop("v_sheet"), corner.pop("made")
        self.crack = corner.pop("crack")
        self.faces, self.count = f, len(vo)
        self.edges, self.quads = edges_and_quads(f)
        self._sides()
        self.topology += 1
        area = self._frames()[3]
        mass = np.bincount(f.ravel(), np.repeat(area * self.s_mass[self.f_sheet] / 3, 3), self.count)
        put = lambda k, a: setattr(self, k, wp.array(a, dtype=self._home_types[k], device=self.device))  # noqa: E731
        for k, a in corner.items():
            put(k, a)
        put("inv_m", (1.0 / np.maximum(mass, 1e-12)).astype(np.float32))
        welds["weld_v"] = to[welds["weld_v"]].astype(np.int32)
        for k, a in welds.items():
            put(k, a)
        # back from the triangles' sides
        on = {}
        for k, a in side.items():
            on[k] = np.full(len(self.edges), 1 << 30 if "col" in k else 0, a.dtype)
            if "col" in k or k == "theta_y":  # -1 on either side: to be found again
                on[k][self.fe.ravel()] = a.ravel()
                np.minimum.at(on[k], self.fe.ravel(), a.ravel())
            else:
                on[k][self.fe.ravel()] = a.ravel()
        es, qs = self.v_sheet[self.edges[:, 0]], self.v_sheet[self.quads[:, 0]] if len(self.quads) else np.zeros(0, np.int64)
        put("ea", self.edges[:, 0].astype(np.int32))
        put("eb", self.edges[:, 1].astype(np.int32))
        put("rest_len", on["rest_len"])
        put("e_plastic", on["e_plastic"])
        for i, k in enumerate(("e_comp", "e_y0", "e_hard")):
            put(k, self.s_edge[es, i])
        put("e_lam", np.zeros(len(self.edges), np.float32))
        put("quad", self.quads.astype(np.int32))
        stiff, per = self._hinge_formula(self.quads)
        put("b_comp", (1.0 / (stiff * self.s_bend[qs])).astype(np.float32))
        ty = on["theta_y"][self.qe]
        put("theta_y", np.where(ty < 0, per * self.s_bend_yield[qs], ty).astype(np.float32))
        le = np.linalg.norm(self.made[self.quads[:, 1]] - self.made[self.quads[:, 0]], axis=1)
        put("moment_y", (self.s_moment[qs] * le).astype(np.float32))
        for k in ("rest_ang", "b_plastic", "b_work"):
            put(k, on[k][self.qe])
        put("b_lam", np.zeros(len(self.quads), np.float32))
        self.e_col = _recolour(self.edges, on["e_col"], self.count)
        self.b_col = _recolour(self.quads, on["b_col"][self.qe], self.count)
        nv, nf = np.bincount(self.v_sheet, minlength=len(self.names)), np.bincount(self.f_sheet, minlength=len(self.names))
        v0, f0 = np.cumsum(nv) - nv, np.cumsum(nf) - nf
        self.ranges = {k: (int(v0[i]), int(nv[i]), int(f0[i]), int(nf[i])) for i, k in enumerate(self.names)}

    def reset(self) -> None:
        for k, a in self._home.items():
            setattr(self, k, a)
        for k, a in self._home_arrays.items():
            setattr(self, k, wp.array(a, dtype=self._home_types[k], device=self.device))
        if self.topology:
            self.topology, self._made_for = 0, _made_for(-1)
        self.lost_fold[:] = 0
        self.lost_work[:] = 0
        super().reset()

    # -- reading ----------------------------------------------------------------------------------------------
    def velocities(self, name: str) -> np.ndarray:
        a, n, _, _ = self.ranges[name]
        return self.v.numpy()[a : a + n].astype(float)

    def triangles(self, name: str) -> np.ndarray:
        a, _, f0, nf = self.ranges[name]
        f = self.faces[f0 : f0 + nf]
        if not self.topology:
            return f - a
        part, _ = self._parts()
        size = np.bincount(part[f[:, 0]])
        return f[size[part[f[:, 0]]] >= min(SCRAP, int(np.amax(size)))] - a

    def torn(self, name: str) -> dict:
        """How far a sheet has torn: into how many parts, and the length of the edges that opened (m, both sides of a crack
        once)."""
        a, n, f0, nf = self.ranges[name]
        f = self.faces[f0 : f0 + nf] - a
        i, j = f[:, [0, 1]].ravel(), f[:, [1, 2]].ravel()
        _, part = connected_components(coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)), directed=False)
        parts = max(int((np.bincount(part[f[:, 0]]) >= SCRAP).sum()), 1)
        rim = np.bincount(self.fe[f0 : f0 + nf].ravel(), minlength=len(self.edges)) == 1
        ln = float(np.linalg.norm(np.diff(self.made[self.edges[rim]], axis=1), axis=2).sum())
        return {"parts": parts, "torn": 0.5 * max(ln - self._rim(name), 0.0)}

    def _rim(self, name: str) -> float:
        h = self._home
        _, _, f0, nf = h["ranges"][name]
        rim = np.bincount(h["fe"][f0 : f0 + nf].ravel(), minlength=len(h["edges"])) == 1
        return float(np.linalg.norm(np.diff(h["made"][h["edges"][rim]], axis=1), axis=2).sum())

    def dent(self, name: str) -> dict:
        i = self.names.index(name)
        out = super().dent(name)
        out["total_fold"] += float(self.lost_fold[i])
        out["bend_energy"] += float(self.lost_work[i])
        return out | self.torn(name)


_WELD = ("weld_v", "weld_target", "weld_limit", "weld_broken", "weld_force", "weld_event", "weld_body", "weld_local", "_weld_home")
_DEVICE = ("x", "x_prev", "v", "inv_m", "ignore", "ea", "eb", "rest_len", "e_comp", "e_y0", "e_hard", "e_plastic", "e_lam", "quad",
           "rest_ang", "b_comp", "theta_y", "moment_y", "b_plastic", "b_work", "b_lam", *_WELD)  # fmt: skip


def _recolour(rows: np.ndarray, col: np.ndarray, n: int) -> np.ndarray:
    """Colours for the rows that have none (-1): the lowest that no row sharing a corner has."""
    col = col.astype(np.int32).copy()
    busy = np.zeros(n, np.uint64)
    has = col >= 0
    for k in range(rows.shape[1]):
        np.bitwise_or.at(busy, rows[has, k], np.uint64(1) << col[has].astype(np.uint64))
    left = np.flatnonzero(~has)
    for i, row in zip(left.tolist(), rows[left].tolist(), strict=True):
        b = 0
        for v in row:
            b |= int(busy[v])
        c = (~b & (b + 1)).bit_length() - 1
        col[i] = c
        for v in row:
            busy[v] |= np.uint64(1 << c)
    return col
