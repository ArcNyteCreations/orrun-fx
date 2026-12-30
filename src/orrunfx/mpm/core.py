# SPDX-License-Identifier: GPL-3.0-or-later
"""The MPM solver on the sims' Vulkan device (``simkit/shaders/mpm.slang``): particle and grid buffers, one
recorded call (colliders' BVH, a copy of the particles, K substeps) replayed with ``simkit.vkreplay``.

The adapter (``solvers/mpm.py``) moves colliders in and reaction impulses out as numpy, a few
kilobytes per handover. Every result repeats bit for bit on the same GPU (fixed-point scatter; the block pool's
slot order never reaches a number).

A call ``run(dt)`` takes as many substeps as the explicit limit needs: the fastest elastic wave (snow's grows as
it packs, read back from the last call) and the fastest particle or collider may cross ``CFL`` of a cell per
substep. Recordings are kept per substep count. When the material spreads past the block pool, the call is
undone from its copy, the pool doubles and the call runs again.
"""

from __future__ import annotations

import math
import struct
from types import SimpleNamespace

import numpy as np

from ..simkit import device as simdev
from ..simkit.prims import Bvh, Kernels, Mesh, buffer
from ..simkit.readback import fetch
from ..simkit.vkreplay import MAX_GROUPS_X, Replay

ENTRIES = ("mpm_reset", "mpm_mark", "mpm_args", "mpm_p2g", "mpm_grid", "mpm_g2p", "mpm_save", "mpm_load",
           "mpm_clear_table")
SAVED = 27
BOX, PART = 24, 24
CHUNK = MAX_GROUPS_X * 64  # most threads one dispatch may have (64 per group)
CFL_WAVE = 0.3  # cells an elastic wave may cross per substep
CFL_MOVE = 0.3  # cells a particle may move per substep (the stencil is marked at the substep's start)
NONE = 0xFFFFFFFF
C_OVERFLOW, C_ACTIVE, C_SPEED, C_STIFF = 1, 0, 4, 5
MAX_BLOCKS = 1_000_000  # default budget of grid blocks (64 nodes, ~3 KB each with the hash): past it, an error
KEY_RANGE = 1 << 20  # block coordinates reach +-2^20 blocks from the origin on each axis
GONE = 0x80000000  # mat bit of a particle that left the grid (fell past kill_z)
WAIT_ONE = 0x1000  # with GONE: one more substep before it joins (mpm.slang)
MAX_RECORDINGS = 8


STATE = (("x", 3), ("v", 3), ("C", 9), ("F", 9), ("plast", 2))  # per particle, float32


def key_float(k: int) -> float:
    k = int(k) & 0xFFFFFFFF
    b = (k & 0x7FFFFFFF) if (k & 0x80000000) else (~k & 0xFFFFFFFF)
    return float(np.array([b], np.uint32).view(np.float32)[0])


def blocks_of(x: np.ndarray, origin, dx: float) -> np.ndarray:
    """The 4^3 grid blocks particles at ``x`` touch (their 3^3 stencils), as unique (k, 3) block coordinates."""
    if not len(x):
        return np.zeros((0, 3), np.int64)
    base = np.floor((x - np.asarray(origin)) / dx - 0.5).astype(np.int64)
    out = [np.unique(np.stack([(base[:, a] + (2 * ((o >> a) & 1))) >> 2 for a in range(3)], 1), axis=0)
           for o in range(8)]
    return np.unique(np.concatenate(out), axis=0)


class MpmCore:
    """Particles on a sparse grid of blocks (4^3 nodes of ``dx``) placed from ``origin``, with no box: a hash of the
    blocks the particles touch, wherever they are. ``kill_z``: particles that fall below it leave the grid (see
    ``gone``); ``max_blocks``: the most blocks the grid may grow to (an error names it past that).

    ``mats``: (M, 16) material records (materials.record); ``x``, ``v``: (n, 3); ``mat``: (n,) material slots;
    ``plast``: (n, 2) plastic state at the start. ``wave``: (M,) wave speed of each material at rest (m/s),
    ``late``: (n,) which of them wait outside the grid until ``wake`` lets them in (a pour).
    ``hardens``: (M,) whether its stiffness grows (snow: the wave speed scales with the square root).
    """

    def __init__(self, origin, dx: float, mats, x, v, mat, plast, wave, hardens=None, gravity=(0, 0, -9.81),
                 ground=None, ground_mu: float = 0.5, wall_mu: float = 0.3, kill_z: float = -1.0e30,
                 max_blocks: int = MAX_BLOCKS, dev=None, late=None):
        self.dev = dev if dev is not None else simdev.sim_device()
        self.rp = Replay(self.dev)
        self.k = Kernels.get(self.rp, "mpm.slang", ENTRIES)
        self.origin = np.asarray(origin, np.float64).reshape(3)
        self.dx = float(dx)
        self.kill_z = float(kill_z)
        self.max_blocks = int(max_blocks)
        if self.max_blocks < 1:
            raise ValueError("max_blocks must be at least 1")
        self.gravity = tuple(float(g) for g in gravity)
        self.ground = ground  # z of the ground, or None (a tank's floor is a box)
        self.ground_mu, self.wall_mu = float(ground_mu), float(wall_mu)
        self.mats = np.ascontiguousarray(mats, np.float32).reshape(-1, 16)
        self.wave = np.asarray(wave, np.float64).reshape(-1)
        self.hardens = np.zeros(len(self.wave), bool) if hardens is None else np.asarray(hardens, bool)
        x = np.ascontiguousarray(x, np.float32).reshape(-1, 3)
        self.n = len(x)
        self.pmass = float(np.max(self.mats[:, 3])) if len(self.mats) else 1.0
        self.mscale = float(2.0 ** 30 / max(self.pmass, 1e-30))
        self.iscale = float(2.0 ** 28 / max(self.pmass, 1e-30))
        mat = np.ascontiguousarray(mat, np.uint32).reshape(-1).copy()
        if late is not None and len(mat):
            mat[np.asarray(late, bool)] |= GONE
        self._x0 = (x.copy(), np.ascontiguousarray(v, np.float32).reshape(-1, 3).copy(),
                    np.ascontiguousarray(mat, np.uint32).reshape(-1).copy(),
                    np.ascontiguousarray(plast, np.float32).reshape(-1, 2).copy())
        dev = self.dev
        n = max(self.n, 1)
        self.bufs = {name: buffer(dev, 4 * n * w) for name, w in (("x", 3), ("v", 3), ("C", 9), ("F", 9),
                                                                  ("plast", 2), ("mat", 1), ("saved", SAVED),
                                                                  ("x0", 3))}
        self.bufs["mats"] = buffer(dev, 0, self.mats)
        self.bufs["counts"] = buffer(dev, 64)
        self._dummy = buffer(dev, 4096)
        # colliders (sized on first use)
        self.n_box = 0
        self.box_bvh = None
        self.n_parts = 0
        self.bricks = None
        self.mesh = None
        self.mesh_thick, self.mesh_mu = 0.0, 0.5
        self.n_tris = 0
        self.n_verts = 0
        self.feel_from = 0
        self.box_speed = 0.0
        self._recs: dict = {}
        self._mesh_built = False
        self.cap = 0
        self._pool = SimpleNamespace(cap=0, box=0, hcap=0)  # what is allocated: not walked by checkpoints, unlike cap
        # the particles' state in numpy for checkpoints (core/checkpoint.py): filled by before_checkpoint
        self.ckpt: dict[str, np.ndarray] = {name: np.zeros((self.n, w), np.float32) for name, w in STATE}
        self.ckpt["mat"] = np.ascontiguousarray(mat, np.uint32).reshape(-1).copy()  # GONE bits
        self.pushed = False  # an acceleration per particle (set_push) is on
        self.push = np.zeros((0, 3), np.float32)
        self.forced = None  # set_forces: the most the force objects add
        self._coming: list[tuple] = []  # what wake let in, until the next run
        self.substeps_run = 0
        self.calls = 0
        self.grows = 0
        self.last_substeps = 0
        self.max_speed = 0.0
        self.max_stiff = 1.0
        self.reset()

    # -- state ------------------------------------------------------------------------------------------------------
    def reset(self) -> None:
        x, v, mat, plast = self._x0
        n = max(self.n, 1)
        far = np.abs(np.floor((x - self.origin) / (4 * self.dx))) >= KEY_RANGE - 2 if len(x) else np.zeros(0, bool)
        if far.any():
            raise ValueError(f"MPM particles more than {KEY_RANGE - 2:,} grid blocks from the domain's origin "
                             "(use bigger cells or move the domain)")
        F = np.tile(np.eye(3, dtype=np.float32).reshape(1, 9), (n, 1))
        for name, arr in (("x", x), ("x0", x), ("v", v), ("mat", mat), ("plast", plast), ("F", F[: self.n]),
                          ("C", np.zeros((self.n, 9), np.float32))):
            if len(arr):
                self.bufs[name].copy_from_numpy(np.ascontiguousarray(arr).view(np.uint8).ravel())
        self.max_speed = float(np.max(np.linalg.norm(v, axis=1))) if len(v) else 0.0
        self.max_stiff = 1.0
        self._coming = []
        self.pushed, self.push = False, np.zeros((0, 3), np.float32)
        want = len(blocks_of(x, self.origin, self.dx))
        self._alloc_pool(max(self.cap, 2 * want + 64))
        self._clear_table()

    def _alloc_pool(self, cap: int) -> None:
        cap = int(min(cap, self.max_blocks))
        self.cap = cap
        if cap != self._pool.cap:
            self._pool.cap = cap
            self._pool.hcap = 1 << max(7, (2 * cap - 1).bit_length())  # power of two, at least twice the pool
            self.bufs["blocks"] = buffer(self.dev, 8 * cap)
            self.bufs["bentry"] = buffer(self.dev, 4 * cap)
            self.bufs["hkey"] = buffer(self.dev, 8 * self._pool.hcap)
            self.bufs["hslot"] = buffer(self.dev, 4 * self._pool.hcap)
            self.bufs["acc"] = buffer(self.dev, 8 * 4 * 64 * cap)
            self.bufs["gv"] = buffer(self.dev, 4 * 4 * 64 * cap)
            self._drop_recordings()
        self._write_info()

    def _drop_recordings(self) -> None:
        """Free the recorded calls (they hold the old buffers' addresses)."""
        for rec in self._recs.values():
            rec.free()
        self._recs.clear()

    def _addr(self, b) -> int:
        return (b if b is not None else self._dummy).device_address

    def _write_info(self) -> None:
        b = self.bufs
        ptrs = [b["x"], b["v"], b["C"], b["F"], b["plast"], b["mat"], b["mats"], b["hkey"], b["hslot"], b["bentry"],
                b["blocks"],
                b["counts"], b["acc"], b["gv"], b.get("boxes"), b.get("planes"), b.get("box_imp"),
                self.box_bvh.info if self.box_bvh is not None else None,
                self.bricks.info if self.bricks is not None else None, b.get("parts"),
                self.mesh.info if self.mesh is not None else None, b.get("mesh_vel"), b["saved"], b.get("tri_thick"),
                b.get("mesh_imp"), b.get("push")]
        g = self.ground
        raw = struct.pack("<26Q8i8f8f2fQ", *[self._addr(p) for p in ptrs], self.n, self.cap, self._pool.hcap - 1,
                          self.n_box, self.n_parts, 1 if self.n_tris else 0, self.feel_from, self.n_verts,
                          *[float(v) for v in self.origin], self.dx, 1.0 / self.dx, *self.gravity, self.mscale,
                          self.iscale, float(g) if g is not None else 0.0, self.ground_mu, self.wall_mu,
                          self.mesh_thick, self.mesh_mu, 1.0 if g is not None else 0.0,
                          max(self.kill_z, -3.0e38), 1.0 if self.pushed else 0.0,
                          self._addr(b["forces"]) if "forces" in b else 0)
        if "info" not in b:
            b["info"] = buffer(self.dev, 512)
        b["info"].copy_from_numpy(np.frombuffer(raw, np.uint8).copy())

    def _push(self, dt: float = 0.0, off: int = 0) -> bytes:
        return struct.pack("<Qfi", self.bufs["info"].device_address, float(dt), int(off))

    def _per_particle(self, rec, kernel: str, dt: float, count: int | None = None) -> None:
        count = self.n if count is None else count
        chunks = list(range(0, max(count, 1), CHUNK))
        for j, off in enumerate(chunks):
            rec.dispatch(self.k[kernel], min(CHUNK, max(count, 1) - off), self._push(dt, off),
                         barrier=j == len(chunks) - 1)

    def _clear_table(self) -> None:
        rec = self.rp.record()
        self._per_particle(rec, "mpm_clear_table", 0.0, self._pool.hcap)
        rec.end()
        rec.submit()
        self.bufs["counts"].copy_from_numpy(np.zeros(16, np.uint32).view(np.uint8))
        rec.free()
        self._clear_counts_reset()

    def _clear_counts_reset(self) -> None:
        c = np.zeros(16, np.uint32)
        c[12:15] = 1  # one group of the first reset (over no blocks)
        self.bufs["counts"].copy_from_numpy(c.view(np.uint8))

    # -- colliders --------------------------------------------------------------------------------------------------
    def set_boxes(self, boxes: np.ndarray, planes: np.ndarray | None = None) -> None:
        """(B, 24) records: centre 3, rotation 4 (x, y, z, w), half extents 3, velocity 3, angular velocity 3,
        friction, first plane, plane count, feels (1: a body that takes reaction impulses), 4 spare. ``planes``
        (P, 4): (n, d) of convex colliders in their own frame, n . p <= d inside."""
        boxes = np.ascontiguousarray(boxes, np.float32).reshape(-1, BOX)
        nb = len(boxes)
        if nb > self._pool.box:
            cap = self._pool.box = max(16, 1 << int(math.ceil(math.log2(nb))))
            self.bufs["boxes"] = buffer(self.dev, 4 * BOX * cap)
            self.bufs["box_imp"] = buffer(self.dev, 8 * 6 * cap)
            self.bufs["box_lo"] = buffer(self.dev, 12 * cap)
            self.bufs["box_hi"] = buffer(self.dev, 12 * cap)
            self.box_bvh = Bvh(self.rp, cap)
            self._drop_recordings()
        if nb != self.n_box:
            self._drop_recordings()
        self.n_box = nb
        planes = np.zeros((0, 4), np.float32) if planes is None else np.ascontiguousarray(planes, np.float32)
        if len(planes) and ("planes" not in self.bufs or self.bufs["planes"].size < planes.nbytes):
            self.bufs["planes"] = buffer(self.dev, max(planes.nbytes, 1024) * 2)
        if nb:
            self.bufs["boxes"].copy_from_numpy(boxes.view(np.uint8).ravel())
            if len(planes):
                self.bufs["planes"].copy_from_numpy(planes.view(np.uint8).ravel())
            lo, hi = box_bounds(boxes, planes, 0.5 * self.dx)
            self.bufs["box_lo"].copy_from_numpy(lo.view(np.uint8).ravel())
            self.bufs["box_hi"].copy_from_numpy(hi.view(np.uint8).ravel())
            r = np.linalg.norm(boxes[:, 7:10], axis=1)
            self.box_speed = float((np.linalg.norm(boxes[:, 10:13], axis=1) + np.linalg.norm(boxes[:, 13:16], axis=1)
                                    * r).max())
        else:
            self.box_speed = 0.0
        self._write_info()

    def box_impulses(self) -> np.ndarray:
        """(B, 6) impulse and angular impulse (about each box's centre) the material gave each box in the last
        call [N s, N m s]."""
        if not self.n_box:
            return np.zeros((0, 6))
        raw = fetch(self.dev, self.bufs["box_imp"]).view(np.int64)[: 6 * self.n_box]
        return (raw.astype(np.float64) / self.iscale).reshape(-1, 6)

    def set_parts(self, bricks, parts: np.ndarray) -> None:
        """Field parts: ``bricks`` a simkit SimBricks of their stores (or None), ``parts`` (J, 24): position 3,
        rotation 4, velocity 3, angular velocity 3, store, contact skin, friction, box lo 3, hi 3 (own frame)."""
        parts = np.ascontiguousarray(parts, np.float32).reshape(-1, PART)
        self.bricks = bricks
        if len(parts) and ("parts" not in self.bufs or self.bufs["parts"].size < parts.nbytes):
            self.bufs["parts"] = buffer(self.dev, max(parts.nbytes, 1024) * 2)
        if len(parts):
            self.bufs["parts"].copy_from_numpy(parts.view(np.uint8).ravel())
        self.n_parts = len(parts) if bricks is not None else 0
        self._write_info()

    def set_mesh(self, points, tris, vel, thickness, friction: float, feel_from: int | None = None) -> None:
        """One deforming mesh: points (V, 3), triangles (T, 3), point velocities (V, 3), contact skin per triangle
        (T,) or one for all [m]. Vertices from ``feel_from`` on take the impulses the material gives them
        (``mesh_impulses``: cloth, two way); the ones before only push (characters' skin)."""
        # writable copies: a solver may hand over a view, and the upload refuses read-only arrays
        points = np.array(points, np.float32).reshape(-1, 3)
        tris = np.array(tris, np.int32).reshape(-1, 3)
        vel = np.array(vel, np.float32).reshape(-1, 3)
        nt, nv = len(tris), len(points)
        thick = np.array(np.broadcast_to(np.asarray(thickness, np.float32), (nt,)), np.float32)
        self.feel_from = nv if feel_from is None else int(feel_from)
        if not nt:
            if self.n_tris:
                self._drop_recordings()
            self.n_tris = self.n_verts = 0
            self._write_info()
            return
        b = self.bufs
        grow = self.mesh is None or nt > self.mesh.capacity or points.nbytes > b["mesh_pts"].size \
            or tris.nbytes > b["mesh_tri"].size
        if grow:
            self.mesh = Mesh(self.rp, max(nt, 64) * 2)
            for name, nbytes in (("mesh_pts", points.nbytes), ("mesh_vel", vel.nbytes), ("mesh_tri", tris.nbytes),
                                 ("tri_thick", thick.nbytes), ("mesh_imp", 2 * points.nbytes)):
                b[name] = buffer(self.dev, max(nbytes, 1024) * 2)
        if grow or nt != self.n_tris or nv != self.n_verts:
            self._drop_recordings()
            self._mesh_built = False
        for name, arr in (("mesh_pts", points), ("mesh_vel", vel), ("mesh_tri", tris), ("tri_thick", thick)):
            b[name].copy_from_numpy(arr.view(np.uint8).ravel())
        self.n_tris, self.n_verts = nt, nv
        self.mesh_thick, self.mesh_mu = float(np.max(thick)), float(friction)
        self._mesh_speed = float(np.max(np.linalg.norm(vel, axis=1))) if len(vel) else 0.0
        self._write_info()

    def mesh_impulses(self) -> np.ndarray:
        """(V, 3) impulses [N s] the material gave each mesh vertex from ``feel_from`` on in the last call (0
        before it)."""
        if not self.n_tris:
            return np.zeros((0, 3))
        raw = fetch(self.dev, self.bufs["mesh_imp"]).view(np.int64)[: 3 * self.n_verts]
        out = (raw.astype(np.float64) / self.iscale).reshape(-1, 3)
        out[: self.feel_from] = 0.0
        return out

    # -- coupled fluids (docs/plans/sims-together.md) -------------------------------------------------------------------
    def set_push(self, acc: np.ndarray | None) -> None:
        """(n, 3) acceleration [m/s^2] the next calls give each particle on top of gravity (the water or air it is
        in), or None."""
        self.pushed = acc is not None and self.n > 0
        self.push = np.zeros((0, 3), np.float32)
        if self.pushed:
            self.push = np.ascontiguousarray(acc, np.float32).reshape(self.n, 3).copy()
            if "push" not in self.bufs:
                self.bufs["push"] = buffer(self.dev, 12 * self.n)
            self.bufs["push"].copy_from_numpy(self.push.view(np.uint8).ravel())
        self._write_info()

    def set_forces(self, records, rows: np.ndarray) -> None:
        """Feel force objects (docs/FORCES.md): ``records`` their buffer (coupling.forces.ForceField.buffer), ``rows`` (M, 4)
        per material: density and 1 / size of a grain, share of iron, density of the packed material."""
        self.k = {**self.k, **Kernels.get(self.rp, "mpm_force.slang", ("mpm_force",))}
        self.bufs["force_rows"] = buffer(self.dev, 0, np.ascontiguousarray(rows, np.float32))
        self.bufs["forces"] = buffer(self.dev, 32)
        # addresses of this run's buffers: held where a checkpoint does not carry them to another run
        self._force_links = SimpleNamespace(at=(int(records.device_address), int(self.bufs["force_rows"].device_address)))
        self.force_with(0, 0.0, 0.0)
        self._drop_recordings()
        self._write_info()

    def force_with(self, air: int, pull: float, speed: float) -> None:
        """For the next calls: which wind is taken from them here (mpm_force.slang ``air``: 0 none, 1 all, 2 what no gas brings), and the most they add:
        acceleration [m/s^2] and speed [m/s]."""
        self.forced = (float(pull), float(speed))
        self.bufs["forces"].copy_from_numpy(np.frombuffer(struct.pack("<2Q4i", *self._force_links.at, int(air), 0, 0, 0), np.uint8).copy())

    def add_velocity(self, dv: np.ndarray) -> None:
        """Give each particle a velocity change (what a coupled fluid did to it), between calls."""
        v = self.read("v") + np.asarray(dv, np.float32).reshape(self.n, 3)
        v[self.gone()] = 0.0
        self.write("v", v)
        if self.n:
            self.max_speed = float(np.sqrt((v.astype(np.float64) ** 2).sum(1).max()))

    # -- stepping ---------------------------------------------------------------------------------------------------
    def substeps_for(self, dt: float) -> int:
        """Substeps a call of ``dt`` seconds takes (see the module docstring)."""
        wave = 0.0
        for w, h in zip(self.wave, self.hardens, strict=True):
            wave = max(wave, w * (math.sqrt(max(self.max_stiff, 1.0)) if h else 1.0))
        g = math.sqrt(sum(x * x for x in self.gravity))
        if self.pushed:
            g += float(np.max(np.linalg.norm(self.push.astype(np.float64), axis=1)))
        if self.forced is not None:
            g += self.forced[0]
        speed = self.max_speed + (self.forced[1] if self.forced is not None else 0.0) + g * dt + max(self.box_speed, getattr(self, "_mesh_speed", 0.0) if self.n_tris else 0.0)
        if not math.isfinite(speed):  # something broke down, and the frame's end says so: get there
            speed = 0.0
        limit = min(CFL_WAVE * self.dx / max(wave, 1e-9), CFL_MOVE * self.dx / max(speed, 1e-9))
        return max(1, math.ceil(dt / limit - 1e-9))

    def _recording(self, k: int, dt: float):
        key = (k, float(dt))
        rec = self._recs.get(key)
        if rec is not None:
            return rec
        if len(self._recs) >= MAX_RECORDINGS:
            old = next(iter(self._recs))
            self._recs.pop(old).free()
        rec = self.rp.record()
        if self.n_box:
            assert self.box_bvh is not None  # made by set_boxes
            self.box_bvh.record_build(rec, self.bufs["box_lo"], self.bufs["box_hi"], self.n_box)
        if self.n_tris:
            assert self.mesh is not None  # made by set_mesh
            if self._mesh_built:
                self.mesh.record_refit(rec)
            else:
                self.mesh.record_build(rec, self.bufs["mesh_pts"], self.bufs["mesh_tri"], self.n_tris)
        self._per_particle(rec, "mpm_save", 0.0, max(self.n, 6 * self.n_box, self.n_verts if self.n_tris else 0))
        h = dt / k
        counts = self.bufs["counts"]
        if self.forced is not None:  # the particles' mass on the grid says which lie loose
            rec.dispatch_indirect(self.k["mpm_reset"], counts, 48, self._push(h))
            self._per_particle(rec, "mpm_mark", h)
            rec.dispatch(self.k["mpm_args"], 1, self._push(h))
            self._per_particle(rec, "mpm_p2g", h)
            self._per_particle(rec, "mpm_force", dt)
        for _ in range(k):
            rec.dispatch_indirect(self.k["mpm_reset"], counts, 48, self._push(h))
            self._per_particle(rec, "mpm_mark", h)
            rec.dispatch(self.k["mpm_args"], 1, self._push(h))
            self._per_particle(rec, "mpm_p2g", h)
            rec.dispatch_indirect(self.k["mpm_grid"], counts, 32, self._push(h))
            self._per_particle(rec, "mpm_g2p", h)
        rec.end()
        self._recs[key] = rec
        return rec

    def run(self, dt: float) -> int:
        """Advance ``dt`` seconds; returns the substeps taken."""
        if self.n == 0:
            return 0
        k = self.substeps_for(dt)
        self._let_in(k, dt)
        while True:
            rec = self._recording(k, dt)
            rec.submit()
            if self.n_tris and not self._mesh_built:
                self._mesh_built = True
                self._recs.pop((k, float(dt)), None)  # the next call refits the tree it built
                rec.free()
            c = fetch(self.dev, self.bufs["counts"]).view(np.uint32)[:8]
            if not c[C_OVERFLOW]:
                break
            self._undo_call()
            if self.cap >= self.max_blocks:
                raise RuntimeError(f"MPM: the material needs more than max_blocks = {self.max_blocks:,} grid blocks "
                                   f"(~{self.max_blocks * 3 // 1024:,} MB); raise max_blocks on the MPM Container or "
                                   "use bigger cells. The particles are as they were before this frame.")
            self._alloc_pool(2 * self.cap)
            self._clear_table()  # the new hash starts empty (fresh memory is not EMPTY keys)
            self.grows += 1
        self.max_speed = key_float(c[C_SPEED]) if c[C_SPEED] else 0.0  # (0: nothing moved; the key of 0 is not a number)
        self.max_stiff = key_float(c[C_STIFF]) if c[C_STIFF] else 1.0
        self.substeps_run += k
        self.last_substeps = k
        self.calls += 1
        return k

    def _undo_call(self) -> None:
        rec = self.rp.record()
        self._per_particle(rec, "mpm_load", 0.0)
        rec.end()
        rec.submit()
        rec.free()
        self._clear_table()

    # -- results ----------------------------------------------------------------------------------------------------
    def read(self, name: str) -> np.ndarray:
        w = {"x": 3, "v": 3, "C": 9, "F": 9, "plast": 2}[name]
        return fetch(self.dev, self.bufs[name]).view(np.float32)[: self.n * w].reshape(self.n, w).copy()

    def write(self, name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, np.float32).reshape(self.n, -1)
        self.bufs[name].copy_from_numpy(a.view(np.uint8).ravel())

    def before_checkpoint(self) -> None:
        """Copy the particles' state into numpy arrays, which the checkpoint keeps."""
        self.ckpt = {name: self.read(name) for name, _ in STATE}
        self.ckpt["mat"] = self.read_mat()

    def after_restore(self) -> None:
        """Write the restored state back to the GPU, with the block pool the checkpoint had."""
        for name, _ in STATE:
            self.write(name, self.ckpt[name])
        if self.n:
            self.bufs["mat"].copy_from_numpy(np.ascontiguousarray(self.ckpt["mat"], np.uint32).view(np.uint8).ravel())
        self.set_push(self.push if self.pushed else None)
        self._drop_recordings()
        self._mesh_built = False  # its tree is built again on this device by the next call
        self._alloc_pool(self.cap)
        self._clear_table()

    def read_mat(self) -> np.ndarray:
        """Material slot of each particle, with the GONE bit of those that left the grid."""
        return fetch(self.dev, self.bufs["mat"]).view(np.uint32)[: self.n].copy()

    def gone(self) -> np.ndarray:
        """Which particles left the grid (fell past ``kill_z``): they stay where they crossed it, still."""
        return (self.read_mat() & GONE) != 0

    def block_bounds(self) -> tuple[np.ndarray, np.ndarray] | None:
        """World box round the particles on the grid, or None with none (all still wait to pour, or fell off)."""
        x = self.read("x")[~self.gone()] if self.n else np.zeros((0, 3))
        return (x.min(0), x.max(0)) if len(x) else None

    def wake(self, first: int, x: np.ndarray, v: np.ndarray, slot: int, early: np.ndarray) -> None:
        """Let the waiting particles from ``first`` on into the grid in the next ``run``, each ``early`` seconds into it at ``x`` with
        velocity ``v``, of material ``slot``."""
        if not len(x):
            return
        if slot >= WAIT_ONE:
            raise ValueError(f"MPM: only the first {WAIT_ONE:,} bodies can pour")
        self._coming.append((int(first), np.asarray(x, np.float64), np.asarray(v, np.float64), int(slot), np.asarray(early, np.float64)))
        self.max_speed = max(self.max_speed, float(np.max(np.linalg.norm(v, axis=1))))

    def _let_in(self, k: int, dt: float) -> None:
        """The particles ``wake`` named, for a run of ``k`` substeps: each joins at the start of the substep it comes in, as far back
        along its fall as it is early, so a stream is whole and even."""
        if not self._coming:
            return
        h, g = dt / k, np.asarray(self.gravity)
        enc = self.dev.create_command_encoder()
        for first, x, v, slot, early in self._coming:
            n = np.clip(np.floor(early / h), 0, k - 1)
            back = (early - n * h)[:, None]
            x = np.ascontiguousarray(x - (v - 0.5 * g * back) * back, np.float32)
            v = np.ascontiguousarray(v - g * back, np.float32)
            mat = (n.astype(np.uint32) * np.uint32(WAIT_ONE) | np.where(n > 0, np.uint32(GONE), np.uint32(0)) | np.uint32(slot)).astype(np.uint32)
            for name, a, w in (("x", x, 3), ("x0", x, 3), ("v", v, 3), ("mat", mat, 1)):
                enc.upload_buffer_data(self.bufs[name], 4 * w * first, a.reshape(-1).view(np.uint8))
        self.dev.submit_command_buffer(enc.finish())
        self._coming = []

    def active_blocks(self) -> int:
        return int(min(fetch(self.dev, self.bufs["counts"]).view(np.uint32)[2], self.cap))

    def close(self) -> None:
        self._recs.clear()
        self.rp.close()


def wall_boxes(lo, hi, mu: float, thick: float = 0.1, top: bool = True) -> np.ndarray:
    """Static box records (``set_boxes``) walling in ``lo``..``hi`` from outside: floor, four sides and (``top``) a
    lid, ``thick`` thick, friction ``mu``. The grid has no walls of its own; a tank, a test rig or a container that
    should hold the material gives it these."""
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    c, h, t = (lo + hi) / 2, (hi - lo) / 2, float(thick)
    walls = []
    for ax in range(3):
        if ax == 2 and not top:
            sides = (-1,)
        else:
            sides = (-1, 1)
        for sgn in sides:
            p = c.copy()
            p[ax] = (lo[ax] - t) if sgn < 0 else (hi[ax] + t)
            e = h + 2 * t
            e[ax] = t
            walls.append((p, e))
    out = np.zeros((len(walls), 24), np.float32)
    for i, (p, e) in enumerate(walls):
        out[i, 0:3], out[i, 6], out[i, 7:10], out[i, 16] = p, 1.0, e, mu
    return out


def box_bounds(boxes: np.ndarray, planes: np.ndarray, pad: float) -> tuple[np.ndarray, np.ndarray]:
    """World boxes (float3 packed) round each collider (its box's corners rotated), padded."""
    c, q, h = boxes[:, 0:3].astype(np.float64), boxes[:, 3:7].astype(np.float64), boxes[:, 7:10].astype(np.float64)
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                  np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                  np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)
    ext = np.einsum("bij,bj->bi", np.abs(R), h)
    lo = (c - ext - pad).astype(np.float32)
    hi = (c + ext + pad).astype(np.float32)
    return np.ascontiguousarray(lo), np.ascontiguousarray(hi)
