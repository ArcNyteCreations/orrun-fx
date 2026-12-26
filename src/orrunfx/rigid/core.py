# SPDX-License-Identifier: GPL-3.0-or-later
"""Rigid bodies and breakable bonds on the sims' Vulkan device (shaders/rigid.slang has the method).

``RigidCore(bodies, statics, bonds, ...)`` uploads the scene; ``step(dt)`` advances one substep. A substep is recorded
once per step length and resubmitted. Results repeat bit for bit: pairs come out sorted, the lists that threads fill
in any order are sorted before use, and bodies that touch are never solved at the same time.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..simkit import device as simdev
from ..simkit.prims import Bvh, Kernels, Scan, buffer
from ..simkit.readback import fetch
from .hull import Hull

PAIR = 80  # floats per pair (rigid.slang)
LATE = 24  # colours solved in turn
COLOUR_ROUNDS = 10
SWEEP_BODIES = 64  # up to this many are solved by one group of threads (rb_sweep), more by a dispatch per colour
TREE_BODIES = 512  # from this many on, pairs come from a bounding volume hierarchy, not from testing all
BATCH = 12  # most substeps in one submit (even, so the pair lists end where they began)
POINTERS = ("x q v xd lo q0 yx yq xt mass inertia force vprev slept quiet held island wake geom gsize verts faces loops loop edges "
            "aabb skip_at skip pair_n pair_at pair rev_n rev_at rev col args col_n order bond_at bond_of bond bdata blam "
            "broken broke_step load bforce peak events pair_mask bvh_lo bvh_hi counters crush hits cue_bond cue_body clock traits").split()  # fmt: skip
INFO = struct.Struct(f"<{len(POINTERS) + 3}Q4i4f4f4f2i2f1i1f")
PUSH = struct.Struct("<Qf3i")
ENTRIES = ("rb_aabb", "rb_alert", "rb_pair_mask", "rb_pair_count", "rb_pair_write", "rb_tree_count", "rb_tree_write", "rb_collide", "rb_wake_mark", "rb_wake_apply", "rb_predict",
           "rb_adj_clear", "rb_adj_count", "rb_adj_fill", "rb_adj_sort", "rb_colour", "rb_order_clear", "rb_order_count",
           "rb_order_args", "rb_order_fill", "rb_sweep", "rb_solve", "rb_late", "rb_dual_pair", "rb_dual_bond", "rb_break", "rb_end",
           "rb_debris_place", "rb_debris_emit", "rb_debris_move")
STATE = ("x", "lo", "q", "v", "force", "vprev", "slept", "quiet", "held", "island", "wake", "pair_at", "col", "blam", "broken",
         "broke_step", "load", "bforce", "peak", "clock", "counters")  # what a checkpoint has to hold
MAX_EVENTS = 65536
MAX_HITS = 512  # told in one step (rigid_crush.slang)
ASLEEP = 1  # held: at rest, until something touches it
GONE = 4  # held: not there, broken up or room for a part
WAITS = 8  # held: still until its cue


@dataclass
class Part:
    """One body or fixed shape: a convex solid, where its centre of mass is and how it moves."""

    hull: Hull
    position: np.ndarray  # of the centre of mass
    density: float = 1000.0
    rotation: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0, 1.0]))
    velocity: tuple = (0.0, 0.0, 0.0)
    friction: float = 0.5
    spin: tuple = (0.0, 0.0, 0.0)  # rad/s
    bounce: float = 0.0  # share of the speed it comes back with (the bouncier of two decides)
    damping: tuple = (0.0, 0.0)  # share of its speed and of its spin it loses in a second
    asleep: int = -1  # starts asleep, with every body of the same number, until something touches one of them


@dataclass
class Plane:
    """A fixed plane: everything on the side ``normal`` points to is free."""

    point: tuple = (0.0, 0.0, 0.0)
    normal: tuple = (0.0, 0.0, 1.0)
    friction: float = 0.5


def _from_z(n) -> np.ndarray:
    n = np.asarray(n, float) / np.linalg.norm(n)
    if n[2] < -0.999999:
        return np.array([1.0, 0.0, 0.0, 0.0])
    q = np.array([-n[1], n[0], 0.0, 1.0 + n[2]])
    return q / np.linalg.norm(q)


class RigidCore:
    ckpt_borrowed = ("bodies", "statics", "bonds", "breaker")  # built from the scene and the log of what broke again

    def __init__(self, bodies: list[Part], statics: list, bonds: Any = None, skip=(), gravity=(0.0, 0.0, -9.81), iterations: int = 8,
                 pairs: int | None = None, device=None, tree: bool | None = None, room: int = 0, bond_room: int = 0,
                 yields: bool = False):
        """``bonds``: a ``rigid.bonds.BondTable`` or None. ``skip``: (body, other geom, bond) triples whose shapes
        do not collide, for good (bond -1) or while that bond holds. ``tree``: find pairs through a
        tree (None: from TREE_BODIES bodies on); the pairs are the same either way. ``room``, ``bond_room``: bodies and
        bonds that may come later, when pieces break again (rigid.breaker); ``yields``: those may give before they break."""
        from ..simkit.vkreplay import Replay

        self.dev = device or simdev.sim_device()
        self.rp = Replay(self.dev)
        self.k = Kernels.get(self.rp, "rigid.slang", ENTRIES)
        self.bodies, self.statics = bodies, statics
        self.bonds: Any = bonds
        self.made = len(bodies)  # bodies from the start
        self.nb = self.made + (int(room) if bodies else 0)
        self.ng = self.nb + len(statics)
        self.nbond = (len(bonds) if bonds is not None else 0) + (int(bond_room) if bodies else 0)
        self.breaker: Any = None  # rigid.breaker.Breaker
        self.yields = yields or (self.bonds is not None and bool(self.bonds.give[:, 0].any()))  # bonds that change as they give (bdata)
        self.cues: Any = None  # the kernels of rigid_cues.slang, once something waits (set_cues)
        self.iterations = int(iterations)
        self.break_rounds = 2
        self.gravity = tuple(float(g) for g in gravity)
        self.margin = 1.0e-3
        self.alpha, self.gamma, self.rho0, self.ramp, self.rho_max = 0.9, 1.0, 2.0, 1.0, 200.0
        self.slip_rho, self.near = 1.0, 2.0e-3
        self.part = 0.0  # m/s: the fastest that depth two bodies start a step with goes out (0: no limit but alpha)
        self.max_spin, self.force_share = 500.0, 0.1
        self.cap = int(pairs or max(64, 16 * self.nb + 4 * len(statics)))
        self.ckpt, self.ckpt_sizes = np.zeros(0, np.uint8), []
        self.debris = None  # rigid.debris.RigidDebris
        self.shards = None  # rigid.shards.RigidShards
        self.whole: Any = None  # rigid.settle.Whole: things of several solids that never come apart
        self.tree = self.nb >= TREE_BODIES if tree is None else bool(tree) and self.nb > 0
        self.bvh: Any = None  # simkit.prims.Bvh over the bodies' boxes, see want_bvh
        self.parity = 0
        self.sweeps = self.nb <= SWEEP_BODIES
        self.any_asleep = False  # (kept by write): the kernels that wake bodies are left out while nobody sleeps
        self.colours = LATE  # solved in turn, see fit_colours
        self._recs: dict = {}
        self.b: dict = {}
        self._upload(skip)
        if self.tree:
            self.bvh = Bvh(self.rp, self.nb)
        self.info = buffer(self.dev, INFO.size)
        self._write_info()

    # -- buffers ---------------------------------------------------------------------------------------------------
    def _buf(self, name: str, arr, dtype) -> None:
        a = np.ascontiguousarray(np.asarray(arr, dtype)).ravel()
        self.b[name] = buffer(self.dev, max(16, a.nbytes), a if a.size else None)

    def _set(self, name: str, arr, dtype) -> bool:
        """New contents for a table: in place when it fits, else in a larger buffer (True: ``touch`` is due)."""
        a = np.ascontiguousarray(np.asarray(arr, dtype)).ravel()
        if name in self.b and a.nbytes <= self.b[name].size:
            self.write(name, a, dtype)
            return False
        slack = np.zeros(len(a) // 2 if name in self.b else 0, dtype)
        self._buf(name, np.concatenate([a, slack]), dtype)
        return True

    def set_shapes(self) -> bool:
        """The bodies' and fixed shapes' hulls, masses and rest poses from ``bodies`` and ``statics`` (a None: no body)."""
        nb, ng = self.nb, self.ng
        x, q = np.zeros((ng, 3), np.float32), np.tile(np.array([0, 0, 0, 1], np.float32), (ng, 1))
        geom, gsize = np.zeros((ng, 8), np.int32), np.zeros((ng, 8), np.float32)
        verts, faces, loops, loop, edges = [], [], [], [], []
        nv = nf = nl = ne = 0
        self.mass = np.ones(nb)
        self.inertia = np.tile(np.eye(3), (nb, 1, 1))
        self.v0 = np.zeros((nb, 6), np.float32)
        traits = np.tile(np.array([0.0, 1.0, 1.0, 0.0], np.float32), (ng, 1))
        spare = [None] * (nb - len(self.bodies))
        for i, g in enumerate([*self.bodies, *spare, *self.statics]):
            if g is None:
                continue
            gsize[i, 6] = g.friction
            if isinstance(g, Plane):
                x[i], q[i], geom[i, 6] = g.point, _from_z(g.normal), 1
                continue
            h = g.hull
            traits[i, :3] = g.bounce, 1.0 - g.damping[0], 1.0 - g.damping[1]
            x[i], q[i] = g.position, g.rotation
            geom[i, :6] = nv, len(h.verts), nf, len(h.planes), ne, len(h.edges)
            lo, hi = h.verts.min(0), h.verts.max(0)
            gsize[i, :3], gsize[i, 3:6], gsize[i, 7] = (lo + hi) / 2, (hi - lo) / 2, np.linalg.norm(h.verts, axis=1).max()
            verts.append(h.verts)
            faces.append(h.planes)
            edges.append(h.edges)
            for lp in h.loops:
                loops.append((nl, len(lp)))
                loop.append(lp)
                nl += len(lp)
            nv, nf, ne = nv + len(h.verts), nf + len(h.planes), ne + len(h.edges)
            if i < nb:
                self.mass[i] = g.density * h.volume
                self.inertia[i] = g.density * h.inertia
                self.v0[i, :3], self.v0[i, 3:] = g.velocity, g.spin
        self.x0, self.q0 = x, q
        self.n_loop = nl
        cat = lambda a, w: np.concatenate(a) if a else np.zeros((1, w))  # noqa: E731
        t = self.inertia
        new = [self._set("mass", self.mass, np.float32),
               self._set("inertia", np.stack([t[:, 0, 0], t[:, 1, 1], t[:, 2, 2], t[:, 0, 1], t[:, 0, 2], t[:, 1, 2]], 1), np.float32),
               self._set("geom", geom, np.int32), self._set("traits", traits, np.float32), self._set("gsize", gsize, np.float32),
               self._set("verts", cat(verts, 3), np.float32), self._set("faces", cat(faces, 4), np.float32),
               self._set("edges", cat(edges, 4), np.int32), self._set("loops", loops or [(0, 0)], np.int32),
               self._set("loop", np.concatenate(loop) if loop else [0], np.int32)]  # fmt: skip
        return any(new)

    def set_cues(self, body: np.ndarray, kick: np.ndarray, bond: np.ndarray) -> None:
        """Seconds at which bodies are let go (nan: they do not wait; inf: they never move) and the velocity (N, 6) each
        then gets; seconds at which bonds let go (inf: only when they break)."""
        waits = ~np.isnan(body)
        self.cue_body = np.full(self.nb, np.inf)  # bodies past the ones given (other objects) wait for nothing
        self.cue_body[: len(body)][waits] = body[waits]
        self.held0[: len(body)] = np.where(waits, WAITS, self.held0[: len(body)])
        rows = np.zeros((self.nb, 7), np.float32)
        rows[:, 0], rows[: len(body), 1:] = self.cue_body, kick
        self.write("cue_body", rows)
        b = np.full(self.b["cue_bond"].size // 4, np.inf, np.float32)
        b[: len(bond)] = bond
        self.write("cue_bond", b)
        self.write("held", self.held0, np.int32)
        self.cues = Kernels.get(self.rp, "rigid_cues.slang", ("rb_cue_bond", "rb_cue_body", "rb_clock"))
        self.touch()

    def set_skip(self, skip) -> bool:
        rows = sorted((min(i, j), max(i, j), b) for i, j, b in skip)
        at = np.searchsorted([r[0] for r in rows], np.arange(self.nb + 1)) if rows else np.zeros(self.nb + 1)
        return any([self._set("skip_at", at, np.int32), self._set("skip", [r[1:] for r in rows] or [(0, 0)], np.int32)])

    def set_bonds(self, data: np.ndarray) -> bool:
        """Who the bonds in ``bonds`` hold and how (``data``, their rows of bdata)."""
        m, n = self.nbond, len(self.bonds) if self.bonds is not None else 0
        who = np.zeros((max(m, 1), 4), np.int32)
        who[:, :2] = -1
        rows = np.zeros((max(m, 1), 36), np.float32)
        rows[:, 19:23] = 1.0
        ends: list = []
        if n:
            a, b = self.bonds.a, self.bonds.b
            who[:n, 0], who[:n, 1], who[:n, 2] = a, b, self.bonds.kind
            rows[:n] = data[:n]
            ends = sorted((int(e), c << 1 | side) for side, arr in enumerate((a, b)) for c, e in enumerate(arr) if e >= 0)
        at = np.searchsorted([e[0] for e in ends], np.arange(self.nb + 1)) if ends else np.zeros(self.nb + 1)
        return any([self._set("bond", who, np.int32), self._set("bdata", rows, np.float32), self._set("bond_at", at, np.int32),
                    self._set("bond_of", [e[1] for e in ends] or [0], np.int32)])

    def _upload(self, skip) -> None:
        nb, ng, m = self.nb, self.ng, self.nbond
        self.set_shapes()
        self.held0 = np.where(np.arange(nb) < self.made, 0, GONE).astype(np.int32)
        self.island0 = np.arange(nb, dtype=np.int32)
        first: dict[int, int] = {}
        for i, g in enumerate(self.bodies):
            if g is not None and g.asleep >= 0:
                self.held0[i], self.island0[i] = ASLEEP, first.setdefault(g.asleep, i)
                self.v0[i] = 0.0
        self.any_asleep = bool(first)
        self._buf("x", self.x0, np.float32)
        self._buf("q", self.q0, np.float32)
        self._buf("v", self.v0, np.float32)
        self._buf("xd", np.zeros((ng, 3)), np.float32)
        self._buf("lo", np.zeros((ng, 3)), np.float32)
        for name, w in (("q0", 4), ("yx", 3), ("yq", 4), ("xt", 7), ("force", 6), ("vprev", 3), ("slept", 6), ("quiet", 1),
                        ("crush", 2)):
            self._buf(name, np.zeros(max(nb, 1) * w), np.float32)
        self._buf("held", self.held0, np.int32)
        self._buf("island", self.island0, np.int32)
        self._buf("wake", np.zeros(nb), np.int32)
        self._buf("aabb", np.zeros(6 * ng), np.float32)
        self.set_skip(skip)
        for name in ("pair_n", "rev_n", "rev_at"):
            self._buf(name, np.zeros(nb + 1), np.uint32)
        self._pair_buffers()
        self._buf("col", -np.ones(2 * nb), np.int32)
        self._buf("args", np.zeros(4 * (LATE + 1)), np.uint32)
        self._buf("col_n", np.zeros(LATE + 1), np.uint32)
        self._buf("order", np.zeros(nb), np.int32)
        self.lam0 = np.zeros((max(m, 1), 8), np.float32)
        data = np.zeros((0, 36), np.float32)
        n = len(self.bonds) if self.bonds is not None else 0
        if n:
            data, self.lam0[:n] = self.bonds.rows(self.mass, self.inertia)
        self.data0 = data
        self.set_bonds(data)
        self.broken0 = (np.arange(m) >= n).astype(np.int32)
        self._buf("blam", self.lam0, np.float32)
        self._buf("broken", self.broken0, np.int32)
        self._buf("broke_step", -np.ones(m), np.int32)
        for name, w in (("load", 1), ("bforce", 3), ("peak", 1)):
            self._buf(name, np.zeros(max(m, 1) * w), np.float32)
        self._buf("events", np.zeros(4 * (MAX_EVENTS if m else 1)), np.int32)
        self._buf("pair_mask", np.zeros(0 if self.tree else nb * ((ng + 31) // 32)), np.uint32)
        self._buf("bvh_lo", np.zeros(3 * nb), np.float32)
        self._buf("bvh_hi", np.zeros(3 * nb), np.float32)
        self._buf("counters", np.zeros(8), np.int32)
        self._buf("hits", np.zeros(8 * MAX_HITS), np.float32)
        self._buf("cue_bond", np.full(max(m, 1), np.inf), np.float32)
        self._buf("cue_body", np.zeros(7 * max(nb, 1)), np.float32)
        self._buf("clock", np.zeros(4), np.float32)
        self.scan = Scan(self.rp, nb + 1)

    def _pair_buffers(self) -> None:
        self._buf("pair_at", np.zeros(2 * (self.nb + 1)), np.uint32)
        self._buf("pair", np.zeros(2 * self.cap * PAIR), np.float32)
        self._buf("rev", np.zeros(self.cap), np.int32)

    def _write_info(self) -> None:
        g = self.gravity
        raw = INFO.pack(*[self.b[n].device_address for n in POINTERS], self.debris.info.device_address if self.debris is not None else 0,
                        self.bvh.info.device_address if self.bvh is not None else 0,
                        self.shards.info.device_address if self.shards is not None else 0, self.nb, self.ng, self.nbond, self.cap, *g, self.margin,
                        self.alpha, self.gamma, self.rho0, self.ramp, self.rho_max, self.max_spin, self.force_share,
                        float(np.linalg.norm(g)) or 9.81, MAX_EVENTS if self.nbond else 0, self.n_loop, self.slip_rho, self.near, self.colours, self.part)  # fmt: skip
        self.info.copy_from_numpy(np.frombuffer(raw, np.uint8).copy())

    def want_bvh(self) -> None:
        """Build the tree of the bodies' boxes each step even when the pairs do not need it (debris asks it)."""
        if self.bvh is None and self.nb:
            self.bvh = Bvh(self.rp, self.nb)
            self.touch()

    def touch(self) -> None:
        """Settings changed (or buffers were replaced): write them before the next step."""
        for r in self._recs.values():
            r.free()
        self._recs.clear()
        self._write_info()

    # -- stepping ---------------------------------------------------------------------------------------------------
    def _recording(self, h: float, steps: int = 1):
        key = (h, self.parity, self.iterations, self.break_rounds, steps, self.any_asleep)
        rec = self._recs.get(key)
        if rec is not None:
            return rec
        rec = self.rp.record()
        for i in range(steps):
            self._record_step(rec, h, self.parity ^ (i & 1), i)
        rec.end()
        self._recs[key] = rec
        return rec

    def _record_step(self, rec, h: float, par: int, i: int = 0) -> None:
        k, nb, ng, m, cap = self.k, self.nb, self.ng, self.nbond, self.cap
        address = self.info.device_address

        def go(name: str, n: int, a: int = 0, b: int = 0, barrier: bool = True) -> None:
            rec.dispatch(k[name], n, PUSH.pack(address, h, par, a, b), barrier=barrier)

        def cue(name: str, n: int) -> None:
            rec.dispatch(self.cues[name], n, PUSH.pack(address, h, par, 0, 0))

        if self.cues is not None:
            if m:
                cue("rb_cue_bond", m)
            cue("rb_cue_body", nb)
        go("rb_aabb", ng)
        if self.bvh is not None:
            self.bvh.record_build(rec, self.b["bvh_lo"], self.b["bvh_hi"], nb)
        if self.any_asleep:
            go("rb_alert", nb)
        if self.tree:
            go("rb_tree_count", nb + 1)
        else:
            go("rb_pair_mask", nb * ((ng + 31) // 32))
            go("rb_pair_count", nb + 1)
        self.scan.record(rec, self.b["pair_n"], self.b["pair_n"], nb + 1)
        go("rb_tree_write" if self.tree else "rb_pair_write", nb + 1)
        go("rb_collide", cap)
        if self.any_asleep:
            go("rb_wake_mark", max(cap, nb))
            go("rb_wake_apply", nb)
        go("rb_predict", max(nb, m), barrier=False)  # (the next one clears a list of its own)
        go("rb_adj_clear", nb + 1)
        go("rb_adj_count", cap)
        self.scan.record(rec, self.b["rev_n"], self.b["rev_at"], nb + 1)
        go("rb_adj_clear", nb + 1)
        go("rb_adj_fill", cap)
        go("rb_adj_sort", nb)
        for r in range(COLOUR_ROUNDS):
            go("rb_colour", nb, r, r & 1, barrier=r < COLOUR_ROUNDS - 1)  # (nor does the clearing after it touch colours)
        half = COLOUR_ROUNDS & 1
        go("rb_order_clear", LATE + 1)
        go("rb_order_count", nb, 0, half)
        go("rb_order_args", 1)
        go("rb_order_fill", nb, 0, half)
        # a crack crosses a piece in microseconds: bonds that fail let go inside the step, and the rest is solved again
        # with their neighbours taking the load (a bond held at its strength for a whole step would pass on far more
        # momentum than it can)
        for _ in range(self.break_rounds if m else 1):
            if self.sweeps:
                go("rb_sweep", 1, self.iterations)
            for _ in range(0 if self.sweeps else self.iterations):
                for c in (*range(self.colours), LATE):
                    rec.dispatch_indirect(k["rb_solve"], self.b["args"], 16 * c, PUSH.pack(address, h, par, c, 0))
                rec.dispatch_indirect(k["rb_late"], self.b["args"], 16 * LATE, PUSH.pack(address, h, par, LATE, 0))
                go("rb_dual_pair", cap, barrier=not m)
                if m:
                    go("rb_dual_bond", m)
            if m:
                go("rb_break", m)
        if self.breaker is not None:
            rec.dispatch(self.breaker.k["rb_crush"], cap, PUSH.pack(address, h, par, 0, 0))
        go("rb_end", max(nb, 1))
        if self.whole is not None:
            self.whole.record(rec, address, h, par)
        if self.cues is not None:
            cue("rb_clock", 1)
        if self.debris is not None:
            go("rb_debris_place", 1)
            go("rb_debris_emit", m)
            go("rb_debris_move", max(self.debris.chunk_capacity, self.debris.dust_capacity))
        if self.shards is not None:
            self.shards.record(rec, lambda kernel, n: rec.dispatch(kernel, n, PUSH.pack(address, h, par, 0, 0)), i)

    def step(self, dt: float, steps: int = 1) -> None:
        """Advance ``steps`` substeps of ``dt``, several to a submit: many short ones leave the GPU's clock low."""
        if self.breaker is not None:
            self.breaker.step(float(dt), steps)
            return
        while self.nb and steps > 0:
            n = min(steps, BATCH)
            self.run(float(dt), n)
            steps -= n

    def run(self, h: float, steps: int) -> None:
        """One submit of ``steps`` substeps (at most BATCH)."""
        self._recording(h, steps).submit()
        self.parity ^= steps & 1

    def fit_colours(self, c: np.ndarray | None = None) -> None:
        """Record only as many colours as the bodies used lately, with some to spare (once a frame): on a GPU an empty
        dispatch costs as much as a small one. Bodies that need a later colour before the next frame are solved together."""
        if self.sweeps:
            return  # (an empty colour costs it nothing)
        c = self.read("counters", np.int32) if c is None else c
        need = min(LATE, max(int(c[5]), 0) + 2) if c[1] else LATE
        if need > self.colours or need < self.colours - 3:  # (re-recording costs more than a few empty dispatches)
            self.colours = min(LATE, 2 * math.ceil(need / 2))
            self.touch()

    def end_frame(self) -> None:
        """Once a frame: room for more contacts, and as many colours as the bodies use."""
        c = self.read("counters", np.int32)
        self.grow(c)
        self.fit_colours(c)

    def grow(self, c: np.ndarray | None = None) -> bool:
        """More room for pairs when the last steps came close to filling it (once a frame). True if it grew."""
        need = int((self.read("counters", np.int32) if c is None else c)[2])
        if need <= 0.7 * self.cap:
            return False
        old_at, old, cap = self.read("pair_at", np.uint32), self.read("pair"), self.cap
        self.cap = 2 * max(need, self.cap)
        self._pair_buffers()
        new = np.zeros((2, self.cap * PAIR), np.float32)
        new[:, : cap * PAIR] = old.reshape(2, cap * PAIR)
        self.write("pair", new)
        self.write("pair_at", old_at, np.uint32)
        self.touch()
        return True

    def state(self) -> tuple[str, ...]:
        return (*STATE, "bdata") if self.yields else STATE

    def before_checkpoint(self) -> None:
        """Copy what carries from step to step into numpy arrays the checkpoint keeps (its walk skips GPU buffers). Of the
        pairs and break events only the part in use, so a long shot's checkpoints stay small."""
        last = 1 - self.parity
        pairs = int(self.read("pair_at", np.uint32)[(last + 1) * (self.nb + 1) - 1])
        breaks = min(int(self.read("counters", np.int32)[0]), MAX_EVENTS)
        raws = [self.read(n, np.uint8) for n in self.state()]
        raws.append(self.read("pair").reshape(2, -1)[last, : pairs * PAIR].copy().view(np.uint8))
        raws.append(self.read("events", np.int32)[: 4 * breaks].copy().view(np.uint8))
        if self.breaker is not None:
            raws.append(np.array(sorted(self.breaker.keep), np.int64).view(np.uint8))
            raws.append(self.breaker.log().view(np.uint8).ravel())
        self.ckpt = np.concatenate(raws)
        self.ckpt_sizes = [int(r.nbytes) for r in raws]

    def after_restore(self) -> None:
        if not self.ckpt_sizes:
            return
        parts = np.split(np.ascontiguousarray(self.ckpt, np.uint8).ravel(), np.cumsum(self.ckpt_sizes)[:-1])
        if self.breaker is not None:  # the bodies and bonds the state is of
            log, of = parts.pop().copy().view(np.float64), dict(zip(self.state(), parts, strict=False))
            keep = parts.pop().copy().view(np.int64)
            self.breaker.follow(log, keep, *(of[n].copy().view(np.int32) for n in ("broken", "broke_step")))
        if len(fetch(self.dev, self.b["pair"])) != 2 * self.cap * PAIR * 4:  # the saved run had grown its pair list
            self._pair_buffers()
        for name, raw in zip(self.state(), parts, strict=False):
            self.write(name, raw, np.uint8)
        both = np.zeros((2, self.cap * PAIR), np.float32)
        used = parts[-2].copy().view(np.float32)
        both[1 - self.parity, : len(used)] = used
        self.write("pair", both)
        if self.nbond:
            self.write("events", parts[-1], np.uint8)
        self.touch()
        self.fit_colours()

    # -- state ------------------------------------------------------------------------------------------------------
    def read(self, name: str, dtype=np.float32) -> np.ndarray:
        return np.asarray(fetch(self.dev, self.b[name]), np.uint8).ravel().view(dtype).copy()

    def write(self, name: str, a: np.ndarray, dtype=np.float32) -> None:
        raw = np.ascontiguousarray(np.asarray(a, dtype)).ravel().view(np.uint8)
        if name == "held":
            self.any_asleep = bool((raw.view(np.int32) & 1).any())
        size = self.b[name].size
        if raw.nbytes < size:
            raw = np.concatenate([raw, np.zeros(size - raw.nbytes, np.uint8)])
        self.b[name].copy_from_numpy(raw.copy())

    def reset(self) -> None:
        nb, m = self.nb, self.nbond
        if self.breaker is not None:
            self.breaker.follow(np.zeros(0))
        for name, a, t in (("x", self.x0, np.float32), ("q", self.q0, np.float32), ("v", self.v0, np.float32),
                           ("island", self.island0, np.int32), ("col", -np.ones(2 * nb), np.int32),
                           ("blam", self.lam0, np.float32), ("broke_step", -np.ones(m), np.int32),
                           ("held", self.held0, np.int32), ("broken", self.broken0, np.int32)):  # fmt: skip
            self.write(name, a, t)
        for name in ("lo", "force", "vprev", "slept", "quiet", "wake", "pair_at", "load", "bforce", "peak", "events", "counters", "clock"):
            self.write(name, np.zeros(0))
        if self.yields and self.bonds is not None:
            self.set_bonds(self.data0)
        self.parity = 0
        self.fit_colours()

    def contacts(self) -> dict:
        """The last step's contact points: bodies ``a`` and ``b`` (-1: a fixed shape), the point in each one's own frame
        (``ra``, ``rb``), the ``normal`` from b to a, the ``gap`` at the start of the step and ``lam``, the force on a along
        the normal and two tangents times h^2 (0 = not touching)."""
        par = 1 - self.parity
        n = int(self.read("pair_at", np.uint32)[(par + 1) * (self.nb + 1) - 1])
        p = self.read("pair").reshape(2, self.cap, PAIR)[par, :n]
        ids = p[:, :4].view(np.int32)
        k, c = np.nonzero(np.arange(4)[None] < ids[:, 2:3])
        d = p[k, 16:].reshape(-1, 4, 16)[np.arange(len(k)), c] if len(k) else np.zeros((0, 16), np.float32)
        return {"a": ids[k, 0], "b": np.where(ids[k, 1] < self.nb, ids[k, 1], -1), "ra": d[:, 0:3], "rb": d[:, 3:6], "geom_b": ids[k, 1],
                "normal": p[k, 4:7], "gap": d[:, 6], "lam": d[:, 9:12]}

    def close(self) -> None:
        self.rp.close()
