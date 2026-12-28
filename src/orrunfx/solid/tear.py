# SPDX-License-Identifier: GPL-3.0-or-later
"""Cloth that rips when it is pulled too far and is cut by a moving blade (docs/CLOTH.md "Tearing and cutting"), and sheet
metal that rips (docs/DESTRUCTION.md, D4).

A rip is a line of the cloth's own triangle sides that come apart. The points along it are first moved onto the rip's line, in
the pattern and in the world alike, so it runs where the pull or the blade says and not in the zigzag of the mesh
(after the node snapping of Pfaff et al. 2014, "Adaptive Tearing and Cracking of Thin Sheets"; written from the paper).
The number of triangles never changes. A point whose triangles come apart becomes two; the new ones come from a store of spare points
made with the cloth, so no buffer on the graphics card grows.

* **Pulled**: the stretch round each point is gathered as a tensor. Past the fabric's own breaking stretch the cloth opens there, square to
  the pull. The end of a rip carries more than its neighbours and gives sooner, so a rip that has started runs on.
* **Cut**: a blade is the long axis of a box. Each triangle side is followed in the blade's own frame between two looks, so a fast
  swing misses nothing.

Everything runs on the host in a fixed order, so runs repeat."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PLAIN, TIP, FLANK = 0, 1, 2  # a point's kind: untouched, the end of a rip, on a rip's open side
GIVES = {TIP: 0.5, FLANK: 3.0}  # x the breaking stretch: the mesh is too coarse for the peak at a rip's end, and a loose edge should not fray away
APART = 6.0  # triangle sides between a new rip and the end of one there is (the nearer ones run on instead)
ROUNDS = 3  # points a rip may run on by in one look
MOST_STARTS = 4  # new rips in one look
RUNNING = 6  # looks after a rip last ran on in which its sheet is taken to be giving way there
FRESH = 2.0  # x the breaking stretch a new rip needs meanwhile: the pull is going out of the sheet, though not yet everywhere
SNAP = 0.45  # share of a side a point may be moved to meet the rip's line
THIN = 0.2  # a moved point may not leave a triangle smaller than this share of what it was
STROKE = 12  # looks without a cut after which the blade's path is forgotten


@dataclass
class Part:
    """One sheet that can tear: its points ``start`` to ``start + count``, then ``spare`` unused ones."""

    name: str
    start: int
    count: int
    spare: int
    limit: float  # stretch it breaks at (0.12 = 12 % longer); 0: only a blade parts it
    size: float  # triangle side [m]


class Tears:
    ckpt_borrowed = ("_ring",)  # made again from the triangles

    def __init__(self, model, parts: list[Part], rest: np.ndarray, density: np.ndarray):
        """``model``: the SolidModel, whose arrays this changes in place. ``rest``: (n, 3) the pattern's flat places (each panel flat in
        its own plane); ``density``: (triangles,) kg/m^2."""
        self.m = model
        self.parts = parts
        self.rest = np.asarray(rest, np.float64).copy()
        self.density = np.asarray(density, np.float64)
        n, nt = model.n, len(model.tri)
        self.of = np.full(nt, -1, np.int32)
        for k, p in enumerate(parts):
            self.of[(model.tri[:, 0] >= p.start) & (model.tri[:, 0] < p.start + p.count)] = k
        self.ids = np.flatnonzero(self.of >= 0)  # the triangles that may part
        self.kind = np.zeros(n, np.int8)
        self.used = np.zeros(len(parts), np.int32)
        self.host = np.arange(n, dtype=np.int32)  # the point each one split off from
        self.open = np.zeros((nt, 3), bool)  # side i (corner i to i + 1) has come apart
        self.mark = np.zeros(n, bool)  # points on the blade's path
        self.idle = 0
        self.ran = np.full(len(parts), RUNNING, np.int32)  # looks since a rip of each part last opened or ran on
        self.moved = False  # a point was moved within the cloth in this look
        self.held = model.mass == 0.0  # pinned to the world (the spares are too, until they are used)
        self._hinge_corners()
        self._remeasure(self.ids)
        self._ring: dict[int, list[int]] | None = None
        self.first = {k: np.array(getattr(self.m, k), copy=True) for k in ("tri", "tri_p", "hinge", "hinge_p", "mass")}
        self.first_rest = self.rest.copy()
        self.before = np.zeros((n, 3), np.float32)  # the cloth at the last look, for the blades
        self.looked = False  # whether there was one
        self.pulled: np.ndarray | None = None

    def reset(self) -> None:
        for k, a in self.first.items():
            getattr(self.m, k)[...] = a
        self.rest[...] = self.first_rest
        self.kind[:] = PLAIN
        self.used[:] = 0
        self.host[:] = np.arange(len(self.host))
        self.open[:] = False
        self.mark[:] = False
        self.idle = 0
        self.ran[:] = RUNNING
        self._ring = None
        self.looked = False

    def after_restore(self) -> None:
        self._ring = None

    # -- the mesh ---------------------------------------------------------------------------------------------------
    def _hinge_corners(self) -> None:
        """Each hinge as corners of its two triangles, so it follows them when points split."""
        m = self.m
        side: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for t in self.ids.tolist():
            for i in range(3):
                a, b = int(m.tri[t, i]), int(m.tri[t, (i + 1) % 3])
                side.setdefault((min(a, b), max(a, b)), []).append((t, i))
        rows, at = [], []
        for h, (o0, o1, a, b) in enumerate(m.hinge.tolist()):
            pair = side.get((min(a, b), max(a, b)), [])
            if len(pair) != 2:
                continue
            t0, t1 = (pair[0][0], pair[1][0]) if o0 in m.tri[pair[0][0]] else (pair[1][0], pair[0][0])
            c0, c1 = m.tri[t0].tolist(), m.tri[t1].tolist()
            rows.append((t0, c0.index(o0), c0.index(a), c0.index(b), t1, c1.index(o1)))
            at.append(h)
        self.hinge_at = np.array(at, np.int64)  # rows of model.hinge
        self.hinge_of = np.array(rows, np.int64).reshape(-1, 6)
        self.hinge_side = {(r[0], frozenset(r[2:4])): k for k, r in enumerate(rows)}

    @property
    def ring(self) -> dict[int, list[int]]:
        """Point -> its triangles, in order."""
        if self._ring is None:
            self._ring = {}
            for t, tri in zip(self.ids.tolist(), self.m.tri[self.ids].tolist(), strict=True):
                for v in tri:
                    self._ring.setdefault(v, []).append(t)
        return self._ring

    def _frames(self, ids: np.ndarray):
        """(u, w, twice the area, 2x2 inverse rest matrix) of triangles in the pattern."""
        P = self.rest[self.m.tri[ids]]
        e1, e2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
        nrm = np.cross(e1, e2)
        twice = np.linalg.norm(nrm, axis=1)
        u = e1 / np.maximum(np.linalg.norm(e1, axis=1), 1e-30)[:, None]
        w = np.cross(nrm / np.maximum(twice, 1e-30)[:, None], u)
        a, b, d = (e1 * u).sum(1), (e2 * u).sum(1), (e2 * w).sum(1)
        a, d = np.maximum(a, 1e-12), np.maximum(d, 1e-12)
        return u, w, twice, np.stack([1 / a, -b / (a * d), np.zeros_like(a), 1 / d], 1)

    def _remeasure(self, ids, before=None) -> None:
        """``before``: the ``_frames`` of these triangles before a point of theirs moved; metal keeps the shape it was bent to."""
        ids = np.asarray(ids, np.int64)
        u, w, twice, Di = self._frames(ids)
        if before is not None and len(self.m.tri_m) and (self.m.tri_m[ids, 0] > 0).any():
            u0, w0, _, D0 = before
            lasting = np.linalg.solve(D0.reshape(-1, 2, 2), self.m.tri_p[ids, :4].reshape(-1, 2, 2).astype(float))
            turn = np.stack([(u * u0).sum(1), (w * u0).sum(1), (u * w0).sum(1), (w * w0).sum(1)], 1).reshape(-1, 2, 2)
            kept = Di.reshape(-1, 2, 2) @ np.swapaxes(turn, 1, 2) @ lasting @ turn
            Di = np.where(self.m.tri_m[ids, :1] > 0, kept.reshape(-1, 4), Di)
        self.m.tri_p[ids, :4] = Di
        self.m.tri_p[ids, 4] = 0.5 * twice

    def _hinge_shape(self, rows: np.ndarray) -> np.ndarray:
        """Length over the area of both sides, which a hinge's stiffness goes with, and the length."""
        r = self.hinge_of[rows]
        T = self.m.tri
        a, b = self.rest[T[r[:, 0], r[:, 2]]], self.rest[T[r[:, 0], r[:, 3]]]
        o0, o1 = self.rest[T[r[:, 0], r[:, 1]]], self.rest[T[r[:, 4], r[:, 5]]]
        area = 0.5 * (np.linalg.norm(np.cross(b - a, o0 - a), axis=1) + np.linalg.norm(np.cross(b - a, o1 - a), axis=1))
        L = np.linalg.norm(b - a, axis=1)
        return np.stack([L / np.maximum(area, 1e-20), L], 1)

    def _masses(self) -> None:
        m, T = self.m, self.m.tri[self.ids]
        got = np.bincount(T.ravel(), np.repeat(self.density[self.ids] * m.tri_p[self.ids, 4] / 3.0, 3), m.n)
        mine = np.unique(T)
        free = ~self.held[mine]
        m.mass[mine[free]] = got[mine[free]]

    # -- one look ---------------------------------------------------------------------------------------------------
    def look(self, x: np.ndarray, v: np.ndarray, blades=(), pulled: np.ndarray | None = None) -> bool:
        """Rip and cut the cloth at ``x`` moving at ``v`` (both changed in place). ``blades``: (cuts these parts, half sizes, pose
        at the last look, pose now), a pose being (middle, 3x3 rotation). ``pulled`` (triangles,): only these are being pulled now;
        metal keeps a stretch that nothing pulls on any more. True when anything came apart or was moved."""
        touched: set[int] = set()
        self.moved = False
        self.pulled = pulled
        cut = self._cut(x, v, blades) if len(blades) and self.looked else set()
        touched |= cut
        self.idle = 0 if cut or self.moved else self.idle + 1
        if self.idle > STROKE:
            self.mark[:] = False
        self.ran += self.ran < RUNNING
        for k in range(ROUNDS):
            got = self._rip(x, v, start=k == 0)
            if not got:
                break
            touched |= got
        if touched or self.moved:
            self._finish()
        self.before[...] = x
        self.looked = True
        return bool(touched) or self.moved

    def _finish(self) -> None:
        m, r = self.m, self.hinge_of
        if len(r):
            h = np.stack([m.tri[r[:, 0], r[:, 1]], m.tri[r[:, 4], r[:, 5]], m.tri[r[:, 0], r[:, 2]], m.tri[r[:, 0], r[:, 3]]], 1)
            gone = m.hinge[self.hinge_at, 0] < 0
            m.hinge[self.hinge_at] = np.where(gone[:, None], -1, h)
        self._masses()

    def stretch(self, x: np.ndarray, ids: np.ndarray | None = None):
        """(points, how far each is stretched, along which way in the pattern) gathered from the triangles round them."""
        ids = self.ids if ids is None else ids
        T = self.m.tri[ids]
        u, w, twice, D = self._frames(ids)
        P = np.asarray(x, np.float64)[T]
        d1, d2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
        f1, f2 = d1 * D[:, 0:1], d1 * D[:, 1:2] + d2 * D[:, 3:4]
        a, b, c = (f1 * f1).sum(1), (f1 * f2).sum(1), (f2 * f2).sum(1)
        mean, dev = 0.5 * (a + c), np.sqrt(0.25 * (a - c) ** 2 + b * b)
        s1, s2 = np.sqrt(mean + dev) - 1.0, np.sqrt(np.maximum(mean - dev, 0.0)) - 1.0
        th = 0.5 * np.arctan2(2 * b, a - c)
        p1 = np.cos(th)[:, None] * u + np.sin(th)[:, None] * w
        p2 = -np.sin(th)[:, None] * u + np.cos(th)[:, None] * w
        if self.pulled is not None:
            s1, s2 = s1 * self.pulled[ids], s2 * self.pulled[ids]
        S = np.maximum(s1, 0)[:, None, None] * p1[:, :, None] * p1[:, None, :] + np.maximum(s2, 0)[:, None, None] * p2[:, :, None] * p2[:, None, :]
        pts, at = np.unique(T, return_inverse=True)
        at = at.reshape(-1)
        weight = np.repeat(twice, 3)
        total = np.bincount(at, weight, len(pts))
        G = np.stack([np.bincount(at, weight * np.repeat(S[:, i, j], 3), len(pts)) / total for i in range(3) for j in range(3)], 1)
        ev, vec = np.linalg.eigh(G.reshape(-1, 3, 3))
        return pts, ev[:, 2], vec[:, :, 2]

    def _limits(self, pts: np.ndarray) -> np.ndarray:
        lim = np.full(self.m.n, np.inf)
        for p in self.parts:
            if p.limit > 0:
                lim[p.start:p.start + p.count + p.spare] = p.limit
        k = self.kind[pts]
        return lim[pts] * np.where(k == TIP, GIVES[TIP], np.where(k == FLANK, GIVES[FLANK], 1.0))

    def _rip(self, x: np.ndarray, v: np.ndarray, start: bool) -> set[int]:
        if not any(p.limit > 0 for p in self.parts):
            return set()
        pts, s, way = self.stretch(x)
        over = s / self._limits(pts)
        cand = np.flatnonzero(over > 1.0)
        if not len(cand):
            return set()
        cand = cand[np.lexsort((pts[cand], -np.round(over[cand], 6)))]
        tips = np.flatnonzero(self.kind == TIP)
        done: set[int] = set()
        busy: set[int] = set()  # triangles changed in this round: their stretch is no longer what was measured
        starts = 0
        calm = self.ran.copy()  # as this look began: rips that start together may
        for c in cand.tolist():
            q = int(pts[c])
            ring = self.ring.get(q, [])
            if busy.intersection(ring):
                continue
            if self.kind[q] != TIP:
                if not start or starts >= MOST_STARTS:
                    continue
                part = self.parts[self.of[ring[0]]]
                if over[c] < FRESH and calm[self.of[ring[0]]] < RUNNING:
                    continue
                near = np.array([t for t in (*tips.tolist(), *done) if part.start <= t < part.start + part.count + part.spare], np.int64)
                if len(near) and np.linalg.norm(self.rest[near] - self.rest[q], axis=1).min() < APART * part.size:
                    continue
            got = self._open_at(q, way[c], x, v)
            if got:
                self.ran[self.of[ring[0]]] = 0
                starts += int(q not in tips)
                done |= got
                for g in got:
                    busy.update(self.ring.get(g, []))
        return done

    def _sides_at(self, q: int) -> dict[int, list[tuple[int, int]]]:
        """Point at the other end -> the (triangle, side) pairs of that side, of every side at ``q``."""
        out: dict[int, list[tuple[int, int]]] = {}
        for t in self.ring[q]:
            tri = self.m.tri[t].tolist()
            c = tri.index(q)
            out.setdefault(tri[(c + 1) % 3], []).append((t, c))
            out.setdefault(tri[(c + 2) % 3], []).append((t, (c + 2) % 3))
        return out

    def _open_at(self, q: int, way: np.ndarray, x: np.ndarray, v: np.ndarray) -> set[int]:
        """Part the cloth at ``q``, square to ``way``."""
        t0 = self.ring[q][0]
        P = self.rest[self.m.tri[t0]]
        nrm = np.cross(P[1] - P[0], P[2] - P[0])
        line = np.cross(nrm, way)
        line /= max(float(np.linalg.norm(line)), 1e-30)
        sides = self._sides_at(q)
        inner = {o: s for o, s in sides.items() if len(s) == 2 and not self.open[s[0]]}
        if not inner:
            return set()
        edge = len(inner) < len(sides)  # on a hem or at a rip's end: one side opens
        if self.kind[q] == TIP:  # away from the rip that ends here
            back = np.sum([self.rest[o] - self.rest[q] for o in sorted(set(sides) - set(inner))], axis=0)
            line = -line if float(back @ line) > 0 else line
        ends = sorted(inner)
        d = self.rest[ends] - self.rest[q]
        L = np.linalg.norm(d, axis=1)
        cos = d @ line / np.maximum(L, 1e-30)
        picks = [int(np.argmax(cos))] if self.kind[q] == TIP else [int(np.argmax(np.abs(cos)))] if edge else sorted({int(np.argmax(cos)), int(np.argmin(cos))})
        for k in picks:
            o = ends[k]
            if self.kind[o] == PLAIN and not self._on_edge(o):
                self._snap(o, self.rest[q] + line * float(d[k] @ line), x, v, SNAP * float(L[k]))
            self._part(*inner[o])
        out = self._split(q, x, v)
        for k in picks:
            out |= self._reached(ends[k], x, v)
        return out

    def _on_edge(self, q: int) -> bool:
        return any(len(s) == 1 or self.open[s[0]] for s in self._sides_at(q).values())

    def _reached(self, o: int, x: np.ndarray, v: np.ndarray) -> set[int]:
        """A rip has come to ``o``: its end, unless it met a hem or another rip there, and parts the cloth."""
        got = self._split(o, x, v)
        if not got:
            self.kind[o] = TIP
            return {o}
        return got

    def _part(self, one: tuple[int, int], two: tuple[int, int]) -> None:
        for t, i in (one, two):
            self.open[t, i] = True
            k = self.hinge_side.get((t, frozenset((i, (i + 1) % 3))))
            if k is not None:
                h = self.hinge_at[k]
                self.m.hinge[h] = -1
                self.m.hinge_p[h, 2:] = 0.0

    def _split(self, q: int, x: np.ndarray, v: np.ndarray) -> set[int]:
        """``q`` becomes as many points as the pieces its triangles have come apart into; {} when they still hold together."""
        ring = list(self.ring[q])
        piece = {t: t for t in ring}

        def root(t):
            while piece[t] != t:
                t = piece[t]
            return t

        for s in self._sides_at(q).values():
            if len(s) == 2 and not self.open[s[0]]:
                a, b = sorted((root(s[0][0]), root(s[1][0])))
                piece[b] = a
        roots = sorted({root(t) for t in ring})
        if len(roots) < 2:
            return set()
        k = int(self.of[ring[0]])
        p = self.parts[k]
        out = {q}
        for r in roots[1:]:
            if self.used[k] >= p.spare:
                break
            new = p.start + p.count + int(self.used[k])
            self.used[k] += 1
            for t in ring:
                if root(t) == r:
                    self.m.tri[t] = np.where(self.m.tri[t] == q, new, self.m.tri[t])
                    self.ring[q].remove(t)
                    self.ring.setdefault(new, []).append(t)
            x[new], v[new], self.rest[new] = x[q], v[q], self.rest[q]
            self.host[new] = self.host[q]
            self.held[new] = False
            self.mark[new] = self.mark[q]
            self.kind[new] = FLANK
            out.add(new)
        self.kind[q] = FLANK
        return out

    def _snap(self, q: int, to: np.ndarray, x: np.ndarray, v: np.ndarray, most: float) -> bool:
        """Move ``q`` within the cloth to the pattern place ``to`` (the cloth itself stays where it is). False when that is too far or
        would fold a triangle over."""
        gap = float(np.linalg.norm(to - self.rest[q]))
        if gap > most or self.held[q]:
            return False
        ids = np.array(self.ring[q], np.int64)
        old = self.rest[q].copy()
        T = self.m.tri[ids]
        P = self.rest[T]
        n0 = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        # where ``to`` lies: the triangle that holds it best, as shares of its corners
        best, share = -np.inf, None
        for t, tri in zip(range(len(ids)), T, strict=True):
            a, b, c = self.rest[tri]
            nn = float(n0[t] @ n0[t])
            s1 = float(np.cross(to - a, c - a) @ n0[t]) / nn
            s2 = float(np.cross(b - a, to - a) @ n0[t]) / nn
            low = min(1 - s1 - s2, s1, s2)
            if low > best:
                best, share = low, (tri, np.array([1 - s1 - s2, s1, s2]))
        if share is None or best < -0.02:
            return False
        self.rest[q] = to
        P = self.rest[T]
        n1 = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        if ((n1 * n0).sum(1) < THIN * (n0 * n0).sum(1)).any():
            self.rest[q] = old
            return False
        rows = np.flatnonzero(np.isin(self.hinge_of[:, 0], ids) | np.isin(self.hinge_of[:, 4], ids))
        self.rest[q] = old
        was, before = self._hinge_shape(rows), self._frames(ids)
        self.rest[q] = to
        now = self._hinge_shape(rows)
        h = self.hinge_at[rows]
        self.m.hinge_p[h, 1] = now[:, 1]
        self.m.hinge_p[h, 2:] *= (now[:, 0] / np.maximum(was[:, 0], 1e-20))[:, None]
        self._remeasure(ids, before)
        tri, w = share
        x[q], v[q] = w @ x[tri], w @ v[tri]
        self.moved = True
        return True

    # -- blades -----------------------------------------------------------------------------------------------------
    def _cut(self, x: np.ndarray, v: np.ndarray, blades) -> set[int]:
        crossed: dict[tuple[int, int], tuple[float, float]] = {}
        for which, half, (c0, R0), (c1, R1) in blades:
            ids = self.ids[np.isin(self.of[self.ids], [k for k, p in enumerate(self.parts) if p.name in which])]
            if not len(ids):
                continue
            order = np.argsort(np.asarray(half, float), kind="stable")  # through its thickness, across, along
            ax = np.eye(3)[order[::-1]]  # rows: along, across, through
            pts = np.unique(self.m.tri[ids])
            was = (self.before[pts] - c0) @ R0 @ ax.T
            now = (x[pts].astype(np.float64) - c1) @ R1 @ ax.T
            long, wide = float(half[order[2]]), float(half[order[1]])
            near = (np.minimum(was[:, 0], now[:, 0]) < long) & (np.maximum(was[:, 0], now[:, 0]) > -long)
            if not near.any():
                continue
            lead = -np.sign(float((now - was)[near, 1].mean())) * wide  # the side of it that goes first
            at = np.full(self.m.n, -1, np.int64)
            at[pts] = np.arange(len(pts))
            sides = np.stack([self.m.tri[ids], np.roll(self.m.tri[ids], -1, 1)], 2).reshape(-1, 2)
            lo, hi = at[sides.min(1)], at[sides.max(1)]
            p0, q0 = was[lo][:, 1:] - (lead, 0.0), was[hi][:, 1:] - (lead, 0.0)
            p1, q1 = now[lo][:, 1:] - (lead, 0.0), now[hi][:, 1:] - (lead, 0.0)
            hit, tau, s = _meets(p0, q0, p1, q1)
            along = (1 - tau) * ((1 - s) * was[lo, 0] + s * was[hi, 0]) + tau * ((1 - s) * now[lo, 0] + s * now[hi, 0])
            for j in np.flatnonzero(hit & (np.abs(along) <= long)).tolist():
                crossed.setdefault((int(ids[j // 3]), j % 3), (float(tau[j]), float(s[j])))
        if not crossed:
            return set()
        # each crossed side gives its nearer end to the cut, moved onto it
        want: dict[int, tuple[float, np.ndarray]] = {}
        for (t, i), (_tau, s) in crossed.items():
            if self.open[t, i]:
                continue
            a, b = int(self.m.tri[t, i]), int(self.m.tri[t, (i + 1) % 3])
            lo, hi = min(a, b), max(a, b)
            q, far = (lo, s) if s < 0.5 else (hi, 1 - s)
            if q not in want or far < want[q][0]:
                want[q] = (far, (1 - s) * self.rest[lo] + s * self.rest[hi])
        for q in sorted(want):
            if not self.mark[q] and self.kind[q] == PLAIN and (not self._on_edge(q) or self._along_edge(q, want[q][1])):
                size = float(np.sqrt(4.0 * self.m.tri_p[self.ring[q], 4].max()))
                self._snap(q, want[q][1], x, v, size)
        self.mark[sorted(want)] = True
        # the blade's path runs along the sides between its points
        ends: set[int] = set()
        for q in sorted(want):
            for o, both in sorted(self._sides_at(q).items()):
                if self.mark[o] and len(both) == 2 and not self.open[both[0]] and not any(self._shortcut(t, i) for t, i in both):
                    self._part(*both)
                    ends |= {q, o}
        out: set[int] = set()
        for q in sorted(ends):
            out |= self._reached(q, x, v)
        return out

    def _shortcut(self, t: int, i: int) -> bool:
        """Whether the path went round by the triangle's third corner instead of along this side of it."""
        T = self.m.tri[t]
        if not self.mark[T].all():
            return False
        L = np.linalg.norm(self.rest[T] - self.rest[np.roll(T, -1)], axis=1)
        return int(np.argmax(L)) == i

    def _along_edge(self, q: int, to: np.ndarray) -> bool:
        """Whether moving a hem's point to ``to`` keeps it on the hem."""
        d = to - self.rest[q]
        L = float(np.linalg.norm(d))
        if L < 1e-9:
            return True
        for o, s in self._sides_at(q).items():
            if len(s) == 1:
                e = self.rest[o] - self.rest[q]
                if float(np.linalg.norm(np.cross(e, d))) < 1e-3 * L * float(np.linalg.norm(e)):
                    return True
        return False


def _meets(p0, q0, p1, q1):
    """(whether, when, where along) each moving line piece p-q passes the origin of the plane, moving evenly from the first
    place to the second."""
    dp, dq = p1 - p0, q1 - q0

    def cross(a, b):
        return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]

    A, B, C = cross(dp, dq), cross(p0, dq) + cross(dp, q0), cross(p0, q0)
    n = len(A)
    hit, when, where = np.zeros(n, bool), np.full(n, np.inf), np.zeros(n)
    disc = B * B - 4 * A * C
    r = np.sqrt(np.maximum(disc, 0.0))
    big = -0.5 * (B + np.where(B >= 0, r, -r))
    with np.errstate(divide="ignore", invalid="ignore"):
        for tau in (big / A, C / big):
            ok = (disc >= 0) & np.isfinite(tau) & (tau >= 0.0) & (tau <= 1.0)
            t = np.where(ok, tau, 0.0)[:, None]
            p, q = p0 + t * dp, q0 + t * dq
            e = q - p
            L = (e * e).sum(1)
            s = -(p * e).sum(1) / np.maximum(L, 1e-30)
            ok &= (s >= 0.0) & (s <= 1.0) & (tau < when)
            hit |= ok
            when, where = np.where(ok, tau, when), np.where(ok, s, where)
    return hit, np.where(hit, when, 0.0), where
