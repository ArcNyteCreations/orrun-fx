# SPDX-License-Identifier: GPL-3.0-or-later
"""Dust of breaking things as a cloud in the gas (Breakable.dust_cloud; docs/DESTRUCTION.md).

A crack holds dust by its area. Half of it leaves as the crack opens, the rest trails off the fresh faces over the next
half second, so falling pieces draw streaks. It goes into the gas's ``density``, one unit of density standing for
``KG`` of dust per cubic metre, and gives the air the pieces' speed. Ground
that ruptures barely moves: there the air driven out of the crack takes the dust up with it. A crack still shut keeps its dust until there is
air next to it, so what the gas gets is exactly what cracks gave."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from ..core.limits import index32


ENTRIES = ("gas_dust_find", "gas_dust_add", "gas_dust_push", "gas_dust_clear")
KG = 0.1  # kg/m^3 at density 1: ten-micron dust then dims light as the renderers draw density 1
PER_AREA = 0.7  # density times volume [m^3] a square metre of concrete's crack gives (0.07 kg/m^2)
AT_ONCE, TRAIL, DONE = 0.5, 0.35, 1.6  # share given as it opens, s the rest fades over, s until all is out
REACH = 4  # voxels a crack looks for open air in
AIR = 1.2  # kg/m^3
BLOW, GAP, JET = 4.0, 0.5, 0.5  # ground that ruptures drives air out of a crack: m/s, m^3 a square metre of crack, m it reaches
ACROSS = 50  # voxels along the thing that breaks, in a gas domain of the dust's own


def wanted(scene) -> bool:
    from ..simkit.device import sim_device

    if getattr(scene.settings, "rigid_engine", "slang") != "slang":
        return False  # Newton's bodies throw the plain dust points instead
    if not any(getattr(b, "dust_cloud", 0) > 0 for b in getattr(scene, "breakables", ())):
        return False
    try:
        sim_device()
    except Exception:  # noqa: BLE001 - no usable GPU driver: Newton takes the bodies then (core/simulation.py)
        return False
    return any(b.solver == "rigid" and b.dust_cloud > 0 and _share(b) > 0 for b in getattr(scene, "breakables", ()))


def _share(b) -> float:
    from ..destruction.materials import dust_share

    return b.dust_cloud * dust_share(b.material)


def domain(scene):
    """The air a scene's dust flies in when it has no gas domain of its own (None: it has one, or needs none)."""
    from ..destruction import fissure
    from ..destruction.build import floor_height, pit_of, world_mesh
    from ..scene.scene import GasDomain

    if scene.gas_domains or not wanted(scene):
        return None
    pts, sizes = [], []
    for b in scene.breakables:
        if b.solver != "rigid" or not b.dust_cloud > 0:
            continue
        v, f = world_mesh(b)[0], fissure.parse(b.fissure)
        if f is not None:  # the crack, not all the ground round it
            p = fissure.curve(f.path, f.width)
            v = np.concatenate([p - 2 * f.far, p + 2 * f.far, p - [0, 0, v[:, 2].max() - v[:, 2].min() + f.pit]])
        pts.append(v)
        sizes.append(float(np.ptp(v, axis=0).max()) if f is None else 6.0 * f.width)
    pts, size = np.concatenate(pts), max(sizes)
    lo, hi = pts.min(0), pts.max(0)
    pit = pit_of(scene)
    floor = floor_height(scene) if pit is None else pit.bottom
    lo, hi = lo - 1.5 * size, hi + 1.5 * size
    closed = ()
    if floor is not None and floor > lo[2]:
        lo[2], closed = floor, ("-z",)
    return GasDomain("dust", (float(lo[0]), float(lo[1]), float(lo[2])), (float(hi[0]), float(hi[1]), float(hi[2])),
                     voxel_size=float(np.clip(size / ACROSS, 0.01, 0.12)),
                     closed=closed, smoke_weight=KG / AIR, vorticity=0.4, dissipation=0.02, cooling=0.6, look="dust",
                     subgrid="deardorff", max_tiles=30_000)


def with_domain(scene):
    """``scene``, with the dust's own gas domain when it needs one."""
    from dataclasses import replace

    d = domain(scene)
    return scene if d is None else replace(scene, gas_domains=[d])


class CrackDust:
    """A force (it wakes the tiles round fresh cracks) and a reaction (it puts dust and momentum in) of a gas solver."""

    def __init__(self, rigid, seed: int = 0):
        self._in = SimpleNamespace(rigid=rigid, puff=None)  # (not a type checkpoints walk into)
        self.seed = int(seed)
        self.reset()

    def reset(self) -> None:
        n = len(self._in.rigid.cracks.dust)
        self.age = np.full(n, -1.0)  # s since the crack opened, -1 whole
        self.given = np.zeros(n)  # share of each crack's dust the gas has
        self.total = 0.0  # density times volume put in so far
        self._in.puff = None

    def owed(self) -> float:
        """What open cracks have let go by now that found no air yet, plus what the gas got: all dust given out."""
        return float((self._in.rigid.cracks.dust * self.given).sum())

    # -- hooks -------------------------------------------------------------------------------------------------------
    def boxes(self, pad: float) -> list:
        """Called first in a gas step: where dust comes out in it."""
        self._in.puff = self._points()
        if self._in.puff is None:
            return []
        x = self._in.puff.x
        side = max(4.0 * pad, 1e-3)
        cells = np.unique(np.floor(x / side), axis=0) * side
        return [(c - pad, c + side + pad) for c in cells]

    def __call__(self, solver, pl, dt: float) -> None:  # as a force it only wakes tiles
        return

    def _points(self):
        rigid = self._in.rigid
        c = rigid.cracks
        n = len(c.dust)
        if n > len(self.age):  # pieces broke again: new cracks
            self.age = np.concatenate([self.age, np.full(n - len(self.age), -1.0)])
            self.given = np.concatenate([self.given, np.zeros(n - len(self.given))])
        broken = rigid.glue.broken_mask()[:n]
        self.age[broken & (self.age < 0)] = 0.0
        want = np.where(self.age < 0, 0.0, np.where(self.age >= DONE, 1.0, 1.0 - (1.0 - AT_ONCE) * np.exp(-self.age / TRAIL)))
        k = np.flatnonzero((want > self.given + 1.0e-6) & (c.dust > 0))
        if not len(k):
            return None
        core = rigid.core
        x, q = core.read("x").reshape(-1, 3).astype(float), core.read("q").reshape(-1, 4).astype(float)
        v = core.read("v").reshape(-1, 6).astype(float)
        per = np.clip(np.ceil(c.area[k] / 0.002), 8, 48).astype(int)  # points a crack is stood for by
        i = np.repeat(k, per)
        rng = np.random.default_rng((self.seed, int(k[0]), len(i), int(1e6 * self.age[k].sum()) & 0xFFFFFFFF))
        # both faces of the crack give dust, each from its own piece
        two = (rng.random(len(i)) < 0.5) & (c.b[i] >= 0)
        body = np.where(two, c.b[i], c.a[i])
        nrm = c.normal[i]
        t = np.cross(nrm, np.where(np.abs(nrm[:, :1]) < 0.6, [[1.0, 0, 0]], [[0, 1.0, 0]]))
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        rad, ang = np.sqrt(c.area[i] / np.pi * rng.random(len(i))), 2 * np.pi * rng.random(len(i))
        off = (t * np.cos(ang)[:, None] + np.cross(nrm, t) * np.sin(ang)[:, None]) * rad[:, None]
        # (pieces start unturned, so the crack's normal and spread are the same in both frames)
        local = np.where(two[:, None], c.anchor_b[i], c.anchor_a[i]) + off
        r, out = _turn(q[body], local), _turn(q[body], np.where(two[:, None], -nrm, nrm))
        amount = (want[k] - self.given[k]) * c.dust[k] / per
        speed = v[body, :3] + np.cross(v[body, 3:], r)
        # one jet a crack, up and to a side, so that its air moves as one: where, m^3 and m/s
        way = np.random.default_rng((self.seed, 1)).normal(size=(n, 3)) * [0.35, 0.35, 0.0] + [0.0, 0.0, 1.0]
        way /= np.linalg.norm(way, axis=1, keepdims=True)
        on = np.flatnonzero(c.blows[i])
        jet = (x[body[on]] + r[on] + way[i[on]] * (JET * rng.random((len(on), 1))),
               (np.repeat((want[k] - self.given[k]) * c.area[k] / per, per)[on] * GAP), BLOW * way[i[on]])
        return SimpleNamespace(k=i, jet=jet, share=np.repeat((want[k] - self.given[k]) / per, per), amount=np.repeat(amount, per),
                               x=x[body] + r, out=out, v=speed, jitter=rng.random((len(i), 3)))

    def react(self, solver, pl, dt: float) -> None:
        """The reaction: find air for each point, then add its dust and its push."""
        from ..simkit.prims import Kernels

        opened = self.age >= 0
        p, self._in.puff = self._in.puff, None
        g, r = solver.grid, solver.r
        if p is not None and g.n_active:
            r.k.update(Kernels.get(r.rp, "gas_dust.slang", ENTRIES))
            n = len(p.x)
            steps = r.buffer(4 * n)
            find = r.plan()
            find.add("gas_dust_find", n, g.addr, p=(r.buffer(0, p.x.astype(np.float32)),
                                                    r.buffer(0, (p.out * g.dx).astype(np.float32)), g["solid"], steps),
                     i=(n, REACH))
            pl.run()
            find.run()
            s = steps.to_numpy().view(np.int32)[:n]
            ok = s >= 0
            if ok.any():
                x = p.x[ok] + p.out[ok] * (s[ok, None] * g.dx)
                self._put(solver, pl, x, p.amount[ok], p.v[ok])
                if len(p.jet[0]):
                    self._push(solver, pl, *p.jet)
                np.add.at(self.given, p.k[ok], p.share[ok])
                self.total += float(p.amount[ok].sum())
        self.age[opened] += dt

    def clear(self, solver, pl) -> None:
        """After the pieces' new places are walls: smoke they moved over goes to the air beside them."""
        from ..simkit.prims import Kernels

        g, r = solver.grid, solver.r
        if self.total <= 0.0 or not g.n_active or getattr(solver, "cg", g) is not g:
            return
        r.k.update(Kernels.get(r.rp, "gas_dust.slang", ENTRIES))
        for _ in range(3):
            pl.add("gas_dust_clear", g.threads, g.addr, p=(g["density"], g["solid"], g["tmp_a"]))
            pl.add("gas_copy", g.threads, g.addr, p=(g["tmp_a"], g["density"]))

    def _put(self, solver, pl, x, amount, v) -> None:
        g, r = solver.grid, solver.r
        c = getattr(solver, "cg", None) or g  # smoke may live on finer voxels than the air
        vox = np.floor((x - np.array(c.origin)) / c.dx).astype(np.int64)
        cells, back = np.unique(vox, axis=0, return_inverse=True)
        add = np.bincount(back.ravel(), amount, len(cells)) / c.dx**3
        pl.add("gas_dust_add", len(cells), c.addr, p=(c["density"], r.buffer(0, cells.astype(np.int32)),
                                                       r.buffer(0, add.astype(np.float32))), i=(len(cells),))
        self._push(solver, pl, x, amount * KG / AIR, v)

    def _push(self, solver, pl, x, air, v) -> None:
        """Carry the air at ``x`` along as if ``air`` m^3 of it moving at ``v`` came in there."""
        g, r = solver.grid, solver.r
        vox = np.floor((x - np.array(g.origin)) / g.dx).astype(np.int64)
        m = air / g.dx**3  # over a voxel of air; half to each face
        faces, w, wv = [], [], []
        for a in range(3):
            for side in (0, 1):
                f = np.concatenate([vox, np.full((len(vox), 1), a)], 1)
                f[:, a] += side
                faces.append(f)
                w.append(0.5 * m)
                wv.append(0.5 * m * v[:, a])
        faces, back = np.unique(np.concatenate(faces), axis=0, return_inverse=True)
        rows = np.stack([np.bincount(back.ravel(), np.concatenate(z), len(faces)) for z in (w, wv)], 1)
        pl.add("gas_dust_push", len(faces), g.addr, p=(g["u"], g["v"], g["w"], r.buffer(0, index32(faces, "dust faces")),
                                                        r.buffer(0, rows.astype(np.float32))), i=(len(faces),))


def _turn(q, v):
    t = 2.0 * np.cross(q[:, :3], v)
    return v + q[:, 3:] * t + np.cross(q[:, :3], t)
