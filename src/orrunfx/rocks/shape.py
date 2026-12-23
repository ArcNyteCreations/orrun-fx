# SPDX-License-Identifier: GPL-3.0-or-later
"""A rock's shape as a signed distance (docs/plans/rocks-and-ground.md).

1. **Body.** Boulders, slabs and pebbles are fragments: a box with the measured proportions 2 : sqrt 2 : 1, its faces
   tilted, corners cut by further planes until faces and corners average what real rock fragments have (Domokos et al.
   2020). Spires, stacks, arches, outcrops and cliffs are larger bodies.
2. **Joints.** The body is cut by three sets of cracks into blocks, each bed shifted against the next. A block whose
   middle is outside the body is gone, one near it may have fallen out or slid back, the rest wear round. Basalt
   breaks into cooling columns. (The idea of modelling rocky scenery by implicit blocks: Paris et al. 2020.)
3. **Beds** of uneven thickness and hardness: soft ones are cut back.
4. **Broken surface:** self-affine roughness of the type's Hurst exponent, faceted or worn, and pits.

Everything is a pure function of position and seed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from . import noise as N
from .types import TYPES, RockType

FORMS = {"boulder": "Boulder", "slab": "Slab", "pebble": "Pebble", "spire": "Spire", "stack": "Sea stack",
         "arch": "Arch", "outcrop": "Outcrop", "cliff": "Cliff wall", "columns": "Column group", "pile": "Rock pile"}
FRAGMENTS = ("boulder", "slab", "pebble")


@dataclass(frozen=True)
class RockSpec:
    form: str = "boulder"
    kind: str = "granite"
    seed: int = 1
    size: tuple = (2.0, 1.4, 1.0)  # metres
    cuts: float = 0.65  # corner cuts a fragment gets on average
    skew: tuple = (0.0, 0.0, 0.0)  # leans the shape, share of its size
    deform: float = 0.25  # large bends
    joints: float = 1.0  # metres between the widest cracks (outcrops, cliffs, stacks); 0: none
    missing: float = 0.35  # how many of the outer blocks have fallen out
    crack: float = 1.0  # x the type's
    layering: float = 1.0  # x the type's bed cut
    bed_size: float = 1.0  # x the type's bed thickness
    dip: float = 0.0  # degrees the beds lean
    strike: float = 0.0  # degrees the joints and beds are turned
    rough: float = 1.0  # x the type's
    round: float = 1.0  # x the type's
    pits: float = 1.0
    wear: float = 0.3  # weathering: rounds more, opens cracks, cuts beds further

    def __post_init__(self):
        if self.form not in FORMS:
            raise ValueError(f"no rock form {self.form!r} (one of {', '.join(FORMS)})")
        if self.kind not in TYPES:
            raise ValueError(f"no rock type {self.kind!r} (one of {', '.join(TYPES)})")
        if min(self.size) <= 0:
            raise ValueError("a rock's size must be above 0 on every axis")

    @property
    def type(self) -> RockType:
        return TYPES[self.kind]


def _rot(deg_z: float, deg_x: float) -> np.ndarray:
    a, b = math.radians(deg_z), math.radians(deg_x)
    rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    return rz @ rx


def smax(a, b, k):
    if k <= 0:
        return np.maximum(a, b)
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.maximum(a, b) + h * h * k * 0.25


def smin(a, b, k):
    return -smax(-a, -b, k)


def fragment(seed: int, size, cuts: float, tilt: float = 13.0) -> tuple[np.ndarray, np.ndarray]:
    """Unit normals and offsets of a rock fragment's faces: a box of ``size`` with leaning faces and cut corners."""
    rng = np.random.default_rng(seed * 7919 + 13)
    half = np.asarray(size, np.float64) / 2
    n, d = [], []
    for a in range(3):
        for s in (-1.0, 1.0):
            v = np.zeros(3)
            v[a] = s
            v += rng.normal(0, math.tan(math.radians(tilt)), 3) * (np.arange(3) != a)
            v /= np.linalg.norm(v)
            n.append(v)
            d.append(half[a] * rng.uniform(0.92, 1.0) * abs(v[a]))
    k = int(cuts) + int(rng.random() < cuts - int(cuts))
    signs = [np.array([x, y, z], float) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    for i in rng.permutation(8)[:k]:  # a plane that takes one corner off, or a whole edge
        t = rng.uniform(0.4, 1.1, 3)  # how far along each edge it cuts, share of the edge's half
        if rng.random() < 0.4:
            t[rng.integers(3)] = rng.uniform(4.0, 12.0)
        v = signs[i] / (half * t)
        ln = np.linalg.norm(v)
        corner = signs[i] * half
        n.append(v / ln)
        d.append(float((corner @ v - 1.0) / ln))
    n, d = np.array(n), np.array(d)
    a = n[4]  # it lies on its underside: turned until that face is level (Rodrigues, from the face's normal to -z)
    v = np.array([-a[1], a[0], 0.0])  # a x (0, 0, -1)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    n = n @ (np.eye(3) + K + K @ K / (1 - a[2])).T
    x = fragment_corners(n, d)[1]  # the leaning faces reach past the box: bring it to the size asked for
    lo, hi = x.min(0), x.max(0)
    grow = 2 * half / (hi - lo)
    d = d - n @ ((lo + hi) / 2)
    n = n / grow
    ln = np.linalg.norm(n, axis=1)
    return n / ln[:, None], d / ln


def fragment_corners(n: np.ndarray, d: np.ndarray) -> tuple[int, np.ndarray]:
    """(faces that show, corners) of the polyhedron the planes cut out."""
    pts, on = [], set()
    m = len(n)
    for i in range(m):
        for j in range(i + 1, m):
            for k in range(j + 1, m):
                A = n[[i, j, k]]
                if abs(np.linalg.det(A)) < 1e-6:
                    continue
                x = np.linalg.solve(A, d[[i, j, k]])
                if (n @ x <= d + 1e-9).all():
                    pts.append(x)
                    on.update((i, j, k))
    return len(on), np.array(pts)


@dataclass
class Rock:
    """The evaluated rock: ``distance(p, cell)`` and what the surface layers need (``bed``, ``crack_at``)."""

    spec: RockSpec
    planes: tuple = field(init=False)

    def __post_init__(self):
        s = self.spec
        t = s.type
        self.t = t
        self.dim = np.asarray(s.size, np.float64)
        self.scale = float(np.prod(self.dim) ** (1 / 3))
        self.frame = _rot(s.strike, s.dip).astype(np.float32)
        self.rng = np.random.default_rng(s.seed * 104729 + 7)
        self.off = self.rng.uniform(-50, 50, 3).astype(np.float32)
        self.fragment = s.form in FRAGMENTS
        self.worn = min(t.round * s.round * (1 + s.wear), 1.0)
        self.rough_size = t.rough * s.rough * min(self.scale, 3.0) * (1.0 if self.fragment else 0.8)
        if self.fragment:
            self.planes = fragment(s.seed, self.dim, s.cuts if s.form != "pebble" else 0.0)
        elif s.form == "pile":
            self.pieces = self._pile()
        self.joint = np.asarray(t.blocks) * max(s.joints, 0.0) if not self.fragment and s.form != "pile" else np.zeros(3)
        self.columns = (t.columns and s.form in ("stack", "cliff", "outcrop", "spire")) or s.form == "columns"
        unit = self.joint[2] if self.joint[2] > 0 else self.dim[2] * 0.6
        self._beds(unit * max(t.beds, 0.0) * s.bed_size)
        self.cut = t.bed_cut * s.layering * (1 + s.wear) * (unit if self.joint[2] > 0 else min(self.dim[2], 0.45 * min(self.dim[0], self.dim[1])))
        # half the thinnest part: nothing may be cut deeper than a share of it, so no arch or spire comes apart
        self.neck = float(min(self.dim[0], self.dim[1])) / 2
        if s.form == "arch":
            self.neck = min(self.neck, 0.14 * min(self.dim[0] / 2, self.dim[2]))
        self.cut = min(self.cut, 0.45 * self.neck) if not self.fragment else self.cut
        self.grid = None
        if np.min(self.joint) > 0 and not self.columns:  # large blocks, and small ones broken out of their faces
            self.grid = [self._blocks(1.0, 1), self._blocks(0.38, 2)]

    # -- parts ------------------------------------------------------------------------------------------------------
    def _pile(self):
        out = []
        r = self.rng
        n = 14
        for i in range(n):
            f = (1 - i / n) ** 0.5
            size = np.array([2, math.sqrt(2), 1.0]) * self.scale * 0.17 * r.uniform(0.6, 1.5)
            ang = r.uniform(0, 2 * math.pi)
            rad = math.sqrt(r.random()) * f
            h = (1 - rad) * r.uniform(0.0, 0.85) * (1 if i > n // 2 else 0.25)
            c = np.array([math.cos(ang) * rad * self.dim[0] / 2.4, math.sin(ang) * rad * self.dim[1] / 2.4,
                          h * self.dim[2] - self.dim[2] / 2 + size[2] / 2])
            R = _rot(r.uniform(0, 360), r.uniform(-25, 25))
            out.append((c.astype(np.float32), R.astype(np.float32),
                        *(a.astype(np.float32) for a in fragment(self.spec.seed * 31 + i, size, self.spec.cuts))))
        return out

    def _beds(self, thick: float):
        """Edges of the beds along the bed axis, and each bed's hardness (0 soft .. 1 hard)."""
        r = np.random.default_rng(self.spec.seed * 15485863 + 3)
        reach = float(np.linalg.norm(self.dim)) * 0.75 + 1e-6
        if thick <= 0:
            self.edges, self.hard = np.array([-reach, reach], np.float32), np.ones(1, np.float32)
            self.bed_mean = 0.0
            return
        n = int(min(2 * reach / thick * 1.6 + 8, 4000))
        v = self.t.bed_vary
        th = thick * np.exp(r.normal(0, v, n) - v * v / 2)
        e = np.concatenate([[0], np.cumsum(th)]) - reach * 1.1
        self.edges = e.astype(np.float32)
        self.hard = r.random(n).astype(np.float32)
        self.bed_mean = thick

    def bed(self, p):
        """(bed number, share of the way through it, its thickness) at points."""
        w = self._along(p)
        i = np.clip(np.searchsorted(self.edges, w, side="right") - 1, 0, len(self.hard) - 1)
        th = self.edges[i + 1] - self.edges[i]
        return i, np.clip((w - self.edges[i]) / th, 0, 1), th

    def _along(self, p):
        w = p @ self.frame[:, 2]
        if self.t.bed_wave > 0:
            lam = self.scale * 0.8
            w = w + np.float32(self.t.bed_wave * 0.16 * self.scale) * N.smooth(p * np.float32(1 / lam) + self.off, self.spec.seed + 5)
        return w

    def body(self, p) -> np.ndarray:
        s = self.spec
        h = (self.dim / 2).astype(np.float32)
        if any(s.skew):
            k = np.asarray(s.skew, np.float32)
            z = p[:, 2] / h[2]
            p = np.stack([p[:, 0] - k[0] * h[0] * z, p[:, 1] - k[1] * h[1] * z,
                          p[:, 2] - k[2] * h[2] * p[:, 0] / h[0]], 1)
        if s.deform > 0:
            lam = np.float32(1 / (0.7 * self.scale))
            a = np.float32(0.16 * s.deform * self.scale)
            q = p * lam + self.off
            p = p + a * np.stack([N.smooth(q, s.seed + 11), N.smooth(q + 31.7, s.seed + 12), N.smooth(q - 17.3, s.seed + 13)], 1)
        f = s.form
        if self.fragment:
            return self._fragment(p, h)
        if f == "pile":
            d = np.full(len(p), np.inf, np.float32)
            for c, R, n, o in self.pieces:
                q = (p - c) @ R
                k = 0.25 * self.worn * float(o.min())
                e = q @ n[0] - o[0]
                for i in range(1, len(n)):
                    e = smax(e, q @ n[i] - o[i], k)
                d = np.minimum(d, e)
            return d
        z = p[:, 2] / h[2]  # -1 .. 1
        if f in ("spire", "stack", "columns"):
            r = np.hypot(p[:, 0] / h[0], p[:, 1] / h[1])
            if f == "spire":
                prof = 0.95 - 0.38 * (z + 1) + 0.10 * np.sin(z * 4.1 + s.seed)
            elif f == "stack":
                prof = 0.86 - 0.10 * (z + 1) + 0.09 * np.sin(z * 3.3 + 1.7 * s.seed)
            else:
                prof = np.full_like(z, 0.95)
            m = np.float32(min(h[0], h[1]))
            return smax((r - np.maximum(prof, 0.05)) * m * 0.8, np.abs(p[:, 2]) - h[2], 0.35 * m * (f != "columns"))
        if f == "arch":
            wall = np.abs(p[:, 1]) - h[1] * (0.8 - 0.15 * z)
            top = np.hypot(p[:, 0] / h[0], (p[:, 2] + h[2]) / (2 * h[2]) * 0.98) - 0.98
            out = smax(wall, top * min(h[0], 2 * h[2]) * 0.8, 0.3 * h[1])
            hole = 1 - np.hypot(p[:, 0] / (0.5 * h[0]), (p[:, 2] + h[2]) / (2 * h[2]) / 0.6)
            out = smax(out, hole * min(0.5 * h[0], 1.2 * h[2]) * 0.8, 0.25 * h[1])
            return smax(out, -h[2] - p[:, 2], 0)
        if f == "outcrop":
            r = np.sqrt((p[:, 0] / h[0]) ** 2 + (p[:, 1] / h[1]) ** 2 + ((p[:, 2] + h[2]) / (2 * h[2])) ** 2)
            return smax((r - 1) * min(h[0], h[1], 2 * h[2]) * 0.8, -h[2] - p[:, 2], 0)
        # cliff: a wall whose face looks to -y and leans back a little, open behind
        lean = 0.12 * p[:, 2]
        q = np.stack([np.abs(p[:, 0]) - h[0], -(p[:, 1] + 0.35 * h[1]) + lean, p[:, 1] - h[1], np.abs(p[:, 2]) - h[2]])
        return smax(q[1], np.maximum(np.maximum(q[0], q[2]), q[3]), 0.2 * h[1])

    def _fragment(self, p, h) -> np.ndarray:
        n, o = self.planes
        k = 0.9 * self.worn * float(o.min())
        d = p @ n[0].astype(np.float32) - np.float32(o[0])
        for i in range(1, len(n)):
            d = smax(d, p @ n[i].astype(np.float32) - np.float32(o[i]), k)
        if self.spec.form == "pebble" or self.worn > 0.6:  # rolled in a river: towards an ellipsoid
            u = 1.0 if self.spec.form == "pebble" else (self.worn - 0.6) / 0.4 * 0.7
            r = np.sqrt(((p / h) ** 2).sum(1))
            g = np.sqrt(((p / (h * h)) ** 2).sum(1))
            d = d * np.float32(1 - 0.75 * u) + np.where(g > 1e-6, r * (r - 1) / np.maximum(g, 1e-6), -h.min()) * np.float32(0.75 * u)
        return d

    # -- joints ---------------------------------------------------------------------------------------------------------
    def _blocks(self, share: float, salt: int):
        """A block pattern: beds of uneven height, each cut across by its own uneven cracks (so cracks of one bed
        don't run on into the next), and each block's face: a plane near the body's surface, set back by its own amount."""
        g = self.joint * share
        r = np.random.default_rng(self.spec.seed * 7151 + salt)
        reach = np.linalg.norm(self.dim) / 2 + 2 * g
        v = 0.2 + 0.8 * self.t.irregular

        def cuts(a, rows):
            n = int(2 * reach[a] / g[a] * 1.35) + 6
            w = g[a] * np.exp(r.normal(0, v, (rows, n)) - v * v / 2)
            e = np.cumsum(w, 1)
            return e - e[:, -1:] / 2 + r.uniform(-0.5, 0.5, (rows, 1)) * g[a]

        ez = cuts(2, 1)[0]
        nz = len(ez) - 1
        ey = cuts(1, nz)
        ny = ey.shape[1] - 1
        if nz * ny * (2 * reach[0] / g[0] * 1.35 + 6) > 3_000_000:
            raise ValueError("that many cracks can't be built: raise the crack spacing or make the rock smaller")
        ex = cuts(0, nz * ny)
        nx = ex.shape[1] - 1
        lo = np.stack([ex[:, :-1].ravel(), np.repeat(ey[:, :-1].ravel(), nx), np.repeat(ez[:-1], ny * nx)], 1)
        hi = np.stack([ex[:, 1:].ravel(), np.repeat(ey[:, 1:].ravel(), nx), np.repeat(ez[1:], ny * nx)], 1)
        mid = (lo + hi) / 2
        # cracks rarely meet square: lean each set on the others
        lean = np.eye(3)
        lean[2, :2] = r.normal(0, 0.55 * self.t.irregular, 2)
        lean[1, 0] = r.normal(0, 0.55 * self.t.irregular)
        to = self.frame.astype(np.float64) @ lean  # q = p @ to
        back_ = np.linalg.inv(to)
        h = 0.2 * float(np.min(g))
        P = mid @ back_
        d = self.body(P.astype(np.float32)).astype(np.float64)
        near = np.abs(d) < 1.8 * np.linalg.norm(g)
        G = np.zeros((len(mid), 3))
        Q = P[near]
        for a in range(3):
            o = np.zeros(3)
            o[a] = h
            G[near, a] = self.body((Q + o).astype(np.float32)) - self.body((Q - o).astype(np.float32))
        G = G @ back_.T
        G /= np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-9)
        # broken faces like to follow the cracks: pull each towards the nearest crack direction
        k = np.abs(G).argmax(1)
        ax = np.zeros_like(G)
        ax[np.arange(len(G)), k] = np.sign(G[np.arange(len(G)), k])
        n = G + ax * r.uniform(0.5, 2.5, (len(G), 1)) + r.normal(0, 0.10, G.shape)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        thick = self.neck
        back = r.random(len(mid)) ** 2 * 0.45 * np.min(g)
        gone = r.random(len(mid)) < 0.55 * self.spec.missing
        back += gone * r.uniform(0.5, 1.1, len(mid)) * np.min(g) * (0.5 + self.spec.missing)
        back = np.minimum(back, 0.3 * thick)
        gap = r.random(len(mid)) ** 3  # most cracks are shut, a few stand open
        f32 = np.float32
        return {"ez": ez, "ey": ey, "ex": ex, "ny": ny, "nx": nx, "nz": nz, "g": g, "mid": mid.astype(f32),
                "half": ((hi - lo) / 2).astype(f32), "n": n.astype(f32), "d": (d + back).astype(f32), "gap": gap.astype(f32),
                "near": near, "to": to.astype(f32)}

    @staticmethod
    def _find(edges, row, x):
        """((cell, the neighbour cell on the nearer side), how far that is) of x among its row's edges."""
        n = edges.shape[1]
        big = float(edges[:, -1].max() - edges[:, 0].min()) + 1.0
        base = float(edges[:, 0].min())
        flat = ((edges - base) + np.arange(len(edges))[:, None] * big).ravel()
        x = np.clip(x, edges[row, 0], edges[row, -1])
        i = np.clip(np.searchsorted(flat, (x - base) + row * big, side="right") - 1 - row * n, 0, n - 2)
        lo, hi = edges[row, i], edges[row, i + 1]
        j = np.clip(i + np.where(x - lo < hi - x, -1, 1), 0, n - 2)
        return (i, j), np.maximum(np.minimum(x - lo, hi - x), 0).astype(np.float32)

    def _jointed(self, p, d0, B) -> np.ndarray:
        """The blocks at points: each the part of its cell behind its own face, joined to the solid rock no crack reaches."""
        g = B["g"]
        lam = np.float32(1 / (2.6 * g.max()))
        q = p + np.float32(0.26 * np.min(g)) * np.stack(
            [N.smooth(p * lam + self.off + 7.0 * a, self.spec.seed + 40 + a) for a in range(3)], 1)  # cracks are never straight
        q = q @ B["to"]
        open_ = np.float32(self.t.crack * self.spec.crack * (0.5 + self.spec.wear) * 1.6 * np.min(g))
        k = np.float32((0.05 + 0.3 * self.worn) * np.min(g))
        out = np.full(len(p), np.inf, np.float32)
        # a neighbour's block is at least as far as the crack to it: only points nearer to that crack than to what they
        # have found so far need to look (the answer is the same as looking at all eight)
        cz, gz = self._find(B["ez"][None], np.zeros(len(p), np.int64), q[:, 2])
        for fz in (0, 1):
            on = np.arange(len(p)) if fz == 0 else np.nonzero(gz < out)[0]
            kz = cz[fz][on]
            cy, gy = self._find(B["ey"], kz, q[on, 1])
            for fy in (0, 1):
                w = np.arange(len(on)) if fy == 0 else np.nonzero(gy < out[on])[0]
                oy = on[w]
                row = kz[w] * B["ny"] + cy[fy][w]
                cx, gx = self._find(B["ex"], row, q[oy, 0])
                for fx in (0, 1):
                    u = np.arange(len(oy)) if fx == 0 else np.nonzero(gx < out[oy])[0]
                    at = oy[u]
                    c = row[u] * B["nx"] + cx[fx][u]
                    m = q[at] - B["mid"][c]
                    a = np.abs(m) - B["half"][c]
                    box = np.maximum(np.maximum(a[:, 0], a[:, 1]), a[:, 2]) + open_ * B["gap"][c]
                    n = B["n"][c]
                    face = m[:, 0] * n[:, 0] + m[:, 1] * n[:, 1] + m[:, 2] * n[:, 2] + B["d"][c]
                    # far from its face's plane a block follows the body itself
                    face = np.where(B["near"][c], np.maximum(face, d0[at]), d0[at])
                    out[at] = np.minimum(out[at], smax(box, face, k))
        return np.minimum(out, d0 + np.float32(min(1.3 * np.min(g), 0.32 * self.neck)))

    def _column(self, p, d0) -> np.ndarray:
        """Cooling columns: cells of a jittered triangle lattice, each broken off at its own height, standing or
        fallen away as a whole, joined to the solid rock behind."""
        g = float(self.spec.joints * 0.6) if self.spec.joints > 0 else float(self.dim[0] * 0.12)
        qf = p @ self.frame
        sway = np.float32(0.1 * g) * np.stack([N.smooth(p * np.float32(0.35 / g) + self.off + 9.0 * a, self.spec.seed + 50 + a) for a in range(2)], 1)
        q = (qf[:, :2] + sway) / np.float32(g)
        jb = np.round(q[:, 1] / 0.8660254).astype(int)
        cs = []
        for dj in (-1, 0, 1):
            j = jb + dj
            ib = np.round(q[:, 0] - 0.5 * j).astype(int)
            for di in (-1, 0, 1):
                i = ib + di
                jx = (N.unit3(i, j, np.full(len(i), 5), self.spec.seed) - 0.5) * 0.5
                jy = (N.unit3(i, j, np.full(len(i), 6), self.spec.seed) - 0.5) * 0.5
                cs.append((i + 0.5 * j + jx, j * 0.8660254 + jy, i, j))
        cx, cy = (np.stack([c[a] for c in cs]).astype(np.float32) for a in (0, 1))
        ii, jj = (np.stack([c[a] for c in cs]) for a in (2, 3))
        near = np.argsort((cx - q[:, 0]) ** 2 + (cy - q[:, 1]) ** 2, axis=0)[:3]
        r_ = np.arange(len(q))
        out = np.full(len(p), np.inf, np.float32)
        open_ = np.float32(self.t.crack * self.spec.crack * (0.4 + self.spec.wear))
        for t in range(3):
            c = near[t]
            nx, ny, i, j = cx[c, r_], cy[c, r_], ii[c, r_], jj[c, r_]
            side = np.full(len(q), -np.inf, np.float32)
            for m in range(len(cs)):
                ex, ey = cx[m] - nx, cy[m] - ny
                ln = np.sqrt(ex * ex + ey * ey)
                v = ((q[:, 0] - (cx[m] + nx) / 2) * ex + (q[:, 1] - (cy[m] + ny) / 2) * ey) / np.maximum(ln, 1e-3)
                side = np.where(ln > 1e-3, np.maximum(side, v), side)
            u = N.unit3(i, j, np.full(len(i), 8), self.spec.seed)
            h = N.unit3(i // 2, j // 2, np.full(len(i), 9), self.spec.seed)  # neighbours break off together
            axis = np.stack([nx * g, ny * g, qf[:, 2]], 1).astype(np.float32) @ self.frame.T
            top = np.float32(self.dim[2] / 2 - (0.75 * h + 0.25 * u) * self.spec.missing * min(self.dim[2] * 0.6, 4 * g))
            dm = self.body(axis) * np.float32(0.7) + (u - 0.6) * np.float32(0.5 * g)
            tilt = ((q[:, 0] - nx) * (u - 0.5) + (q[:, 1] - ny) * (h - 0.5)) * np.float32(0.25 * g)
            e = np.maximum(dm, qf[:, 2] - top + tilt)
            out = np.minimum(out, smax((side + open_ * u) * np.float32(g), e, np.float32((0.04 + 0.12 * self.worn) * g)))
        low = np.float32(self.dim[2] / 2 - self.spec.missing * min(self.dim[2] * 0.6, 4 * g))
        return np.minimum(out, np.maximum(d0 + np.float32(min(1.2 * g, 0.3 * self.neck)), qf[:, 2] - low + np.float32(0.3 * g)))

    # -- all of it ------------------------------------------------------------------------------------------------------
    def shape(self, p) -> np.ndarray:
        """The rock without its broken-surface roughness."""
        p = np.asarray(p, np.float32)
        d = self.body(p)
        if self.columns:
            d = self._column(p, d)
        elif self.grid is not None:
            big = self._jointed(p, d, self.grid[0])
            d = np.maximum(big, self._jointed(p, d, self.grid[1]) - np.float32(0.1 * np.min(self.joint)))
        if self.cut > 0 and len(self.hard) > 1:
            i, u, th = self.bed(p)
            soft = 1 - self.hard[i]
            e = np.clip(np.minimum(u, 1 - u) * th / np.maximum(0.22 * th, 1e-6), 0, 1)
            d = d + np.float32(self.cut) * soft * soft * e * e * (3 - 2 * e)
        return d

    def surface(self, p, cell: float) -> np.ndarray:
        """Metres the broken surface stands out (or in) at points, without waves a cell can't hold."""
        s, t = self.spec, self.t
        p = np.asarray(p, np.float32)
        out = np.zeros(len(p), np.float32)
        top = max(self.scale if self.fragment else min(self.scale, 4 * max(np.max(self.joint), 0.3)), 4 * cell) * 0.8
        if self.rough_size > 0:
            out += np.float32(self.rough_size) * N.rough(p + self.off, s.seed + 101, top, 2.5 * cell, t.hurst, t.facet)
        size = t.pits * s.pits * self.scale
        if size > 3 * cell:
            v = N.smooth(p * np.float32(0.35 / size) + self.off, s.seed + 201)
            out -= np.float32(0.9 * size) * np.clip((v - 0.35) * 2.2, 0, 1) ** 1.5
        return out

    def distance(self, p, cell: float) -> np.ndarray:
        p = np.asarray(p, np.float32)
        d = self.shape(p)
        near = np.abs(d) < 3 * self.rough_size + self.t.pits * self.spec.pits * self.scale + 12 * cell
        if near.any():
            d = d.copy()
            d[near] -= self.surface(p[near], cell)
        return d

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        pad = 0.18 * self.spec.deform * self.scale + 2.5 * self.rough_size + 0.03 * self.scale
        h = self.dim / 2 * (1 + np.abs(np.asarray(self.spec.skew))) + pad
        if not self.fragment:
            h = h + 0.5 * (np.max(self.joint) if self.joint.size else 0)
        return -h, h


def with_(spec: RockSpec, **kw) -> RockSpec:
    return replace(spec, **kw)
