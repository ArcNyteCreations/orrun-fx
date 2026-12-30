# SPDX-License-Identifier: GPL-3.0-or-later
"""The liquid solver on the sims' Vulkan device (``simkit/shaders/flip.slang``): FLIP / APIC water on a sparse
MAC grid with no domain box (docs/LIQUID.md).

Grid blocks of 4^3 cells are found through a GPU hash table of block coordinates, so the grid follows the water
anywhere and costs memory only where it is: two puddles a kilometre apart cost what two side by side do. A call
``run(dt)`` is recorded once (colliders' BVH, a copy of the particles, K substeps, each with its whole pressure
solve) and replayed with ``simkit.vkreplay``; the solve's conjugate-gradient iterations stop on the GPU when the
divergence left is under ``tol`` (later iterations are dispatched with 0 groups). When the water spreads past the
block pool, the call is undone from its copy, the pool (and hash table) doubles and the call runs again.

Every result repeats bit for bit on the same GPU: fixed-point scatter, and every sum of the solve is a fixed-point
total of per-block partials (the order blocks were claimed in never reaches a number).
"""

from __future__ import annotations

import math
import os
import struct
from types import SimpleNamespace

import numpy as np

from ..mpm.core import box_bounds, key_float
from ..simkit import device as simdev
from ..simkit.prims import Bvh, Kernels, Mesh, buffer
from ..simkit.readback import fetch
from ..simkit.vkreplay import MAX_GROUPS_X, Replay

ENTRIES = ("fl_reset", "fl_mark", "fl_args", "fl_nbr", "fl_p2g", "fl_faces", "fl_cells", "fl_sum", "fl_cg_init",
           "fl_cg_q", "fl_cg_a", "fl_cg_x", "fl_cg_b", "fl_cg_d", "fl_cg_end", "fl_project", "fl_box_force", "fl_g2p", "fl_save",
           "fl_p2g_sheet", "fl_sheet_water", "fls_mark", "fls_p2g", "fls_faces", "fls_fill", "fls_g2p",
           "fl_load", "fl_clear_table", "fl_rearm", "fl_vis_fill", "fl_vis_w", "fl_vis_s", "fl_vis_init", "fl_vis_start",
           "fl_vis_q", "fl_vis_x", "fl_vis_b", "fl_vis_d", "fl_vis_end", "fl_vis_wall", "fl_ten_blur", "fl_ten_n", "fl_ten_k", "fl_ten_skin",
           "fm_claim", "fm_link", "fm_reset", "fm_none", "fm_clear", "fm_coarse", "fm_down", "fm_up", "fm_last", "fm_cells",
           "fm_beta", "fm_x", "fm_check", "ft_done")
SAVED = 16
BOX, PART = 24, 24
CHUNK = MAX_GROUPS_X * 64
ACC = 10
LIQUID, SPRAY, DEAD = 0, 1, 2
C_ACTIVE, C_OVERFLOW, C_PREV, C_ITERS, C_SPEED = 0, 1, 2, 3, 4
C_LIQ, C_RESET, C_CG, C_CGT, C_ONE, C_UNCONV, C_SPRAY, C_DEAD, C_VITERS = 7, 12, 16, 20, 24, 28, 29, 30, 31
C_GRID, C_EIGHTH, C_BROKEN = 8, 32, 36
MG_LAST, MG_NODE, MG_LINK = 5, 12, 18  # flip.slang: the coarsest grid of the pressure solve, floats and ints a node
MG_ROUNDS = 40  # rounds a multigrid solve records (deep water takes under 20)
N_COUNTS = 40
MAX_RECORDINGS = 16  # by substeps a call: a splash runs through many, and recording one takes longer than running it
SUBMIT = 4  # most substeps in one submit
RHO_AIR = 1.2  # kg/m^3: spray drag
CD_DROP = 0.47  # drag coefficient of a droplet
STATE = (("x", 3), ("v", 3), ("C", 9), ("flag", 1))
INFO_FMT = "<36Q10iQ26fQifQ2iQQ"
VIS, TEN = 25, 6  # flip.slang: floats per cell for viscosity and surface tension
SACC, SFL, SMAT = 14, 19, 4  # flip.slang: per cell and per material of the MPM material in the water
WATER_VISCOSITY = 1.0e-3  # Pa s, 20 C: the drag on grains


def blocks_of(x: np.ndarray, origin, dx: float) -> np.ndarray:
    """The 4^3 cell blocks particles at ``x`` claim (cells floor - 2 .. floor + 3), as unique (k, 3) coordinates."""
    if not len(x):
        return np.zeros((0, 3), np.int64)
    c = np.floor((np.asarray(x, np.float64) - np.asarray(origin)) / dx).astype(np.int64)
    lo, hi = (c - 2) >> 2, (c + 3) >> 2
    out = [np.unique(np.stack([np.where((o >> a) & 1, hi[:, a], lo[:, a]) for a in range(3)], 1), axis=0)
           for o in range(8)]
    return np.unique(np.concatenate(out), axis=0)


def pow2(n: int) -> int:
    return 1 << max(4, int(math.ceil(math.log2(max(int(n), 1)))))


class FlipCore:
    """Water particles ``x``, ``v`` (n, 3) on cells of ``dx`` (eight particles a cell).

    ``ground``: z of a ground plane, or None. ``kill_z``: particles below it stop for good (water that fell off
    the world). ``flip``: share of FLIP in the PIC/FLIP blend. ``tol``: the pressure solve stops when no cell's
    volume changes by more than ``tol`` per substep. ``max_iter``: most CG iterations a substep records.
    ``viscosity`` [Pa s] (0: none, water slips along walls), ``tension`` [N/m] (0: none) and the ``contact_angle``
    [degrees, through the liquid] its surface meets walls at. ``multigrid``: the pressure solve corrects each round on
    coarser grids too, so deep water takes a tenth of the rounds (the same answer to ``tol``, not to the bit).
    """

    def __init__(self, dx: float, x, v, density: float = 1000.0, gravity=(0, 0, -9.81), ground=None,
                 kill_z: float | None = None, flip: float = 0.9, tol: float = 1e-4, max_iter: int = 300,
                 cfl: float = 1.0, most_rate: float = 0.0, kappa: float = 0.5, spray_phi: float = 0.3, origin=None, dev=None,
                 viscosity: float = 0.0, tension: float = 0.0, contact_angle: float = 90.0, multigrid: bool = False):
        self.dev = dev if dev is not None else simdev.sim_device()
        self.rp = Replay(self.dev)
        self.k = Kernels.get(self.rp, "flip.slang", ENTRIES)
        self.dx = float(dx)
        if not self.dx > 0:
            raise ValueError("liquid cell size must be more than 0")
        x = np.ascontiguousarray(x, np.float32).reshape(-1, 3)
        self.n = len(x)
        if origin is None:
            origin = np.floor(x.min(0) / (4 * self.dx)) * 4 * self.dx if self.n else np.zeros(3)
        self.origin = np.asarray(origin, np.float64).reshape(3)
        self.density = float(density)
        self.gravity = tuple(float(g) for g in gravity)
        self.ground = ground
        self.kill_z = -1e30 if kill_z is None else float(kill_z)
        self.flip, self.tol, self.max_iter, self.cfl = float(flip), float(tol), int(max_iter), float(cfl)
        self.most_rate = float(most_rate)  # substeps a second at most, however fast the water (0: no limit)
        self.kappa, self.spray_phi = float(kappa), float(spray_phi)
        g = math.sqrt(sum(a * a for a in self.gravity)) or 9.81
        self.viscosity, self.tension = float(viscosity), float(tension)
        self.contact_angle = float(contact_angle)
        self.multigrid = bool(multigrid) and os.environ.get("ORRUNFX_WATER_GRIDS") != "0"  # ("0": the plain solve)
        self.ten_passes = (0,)
        self.relax = 2.0 * math.sqrt(self.dx / g)  # s: packed cells spread back over this
        self.rho_dx3 = self.density * self.dx ** 3
        pmass = self.rho_dx3 / 8.0
        self.mscale = float(2.0 ** 30 / pmass)
        self.iscale = float(2.0 ** 28 / pmass)
        self.still_drag = 3.0 / 8.0 * CD_DROP * RHO_AIR / self.density / (0.25 * self.dx)  # 1/m, a droplet in still air
        self.drag = self.still_drag  # 0 while a gas solver gives the spray its drag (gas/mixture.py)
        self._x0 = (x.copy(), np.ascontiguousarray(v, np.float32).reshape(-1, 3).copy())
        n = max(self.n, 1)
        self.bufs = {}
        self._alloc_particles(n)
        self.bufs["counts"] = buffer(self.dev, 4 * N_COUNTS)
        self.bufs["sums"] = buffer(self.dev, 32)
        self.bufs["scal"] = buffer(self.dev, 16)
        self._dummy = buffer(self.dev, 4096)
        self.n_box = 0
        self.box_bvh = None
        self.n_parts = 0
        self.bricks = None
        self.mesh = None
        self.mesh_thick = 0.0
        self.n_tris = self.n_verts = 0
        self.n_sheet = 0
        self.sheet_scale = 1.0
        self.sed = None  # MPM material in the water: (MpmCore, solid share, 1 / grain size, porous) per material
        self.n_sed = 0
        self._sed_solid = False
        self.ocean = None  # open water round this one: flip/patches.py's Patches
        self.taps = None  # water coming in and going out (flip/taps.py)
        self.heat = None  # liquid that cools and hardens (flip/heat.py)
        self.least_rate = 0.0  # substeps a second at least
        self._idle: tuple | None = None  # (boxes, cloth points, grains) told that there is no water round them
        self.box_speed = 0.0
        self._mesh_speed = 0.0
        self._recs: dict = {}
        self._mesh_built = False
        self.cap = 0
        self._pool = SimpleNamespace(cap=0, box=0, hcap=0)
        self.ckpt = {name: np.zeros((self.n, w), np.float32) for name, w in STATE}
        self.substeps_run = self.calls = self.grows = self.last_substeps = 0
        self.last_vis_iters = self.last_iters = self.unconverged = self.spray = self.dead = self.broken = 0
        self.liquid_cells = 0
        self._last_dt = 0.0
        self.max_speed = 0.0
        self.reset()

    # -- state ------------------------------------------------------------------------------------------------------
    def _alloc_particles(self, n: int) -> None:
        for name, w in (("x", 3), ("v", 3), ("C", 9), ("flag", 1), ("saved", SAVED)):
            self.bufs[name] = buffer(self.dev, 4 * max(n, 1) * w)

    def grow(self, n: int) -> None:
        """Room for ``n`` particles (never fewer than now); the new ones are out of the water until they are used."""
        n = int(n)
        if n <= self.n:
            return
        old = {name: self.read(name) for name, _ in STATE} if self.n else {}
        self._alloc_particles(n)
        had, self.n = self.n, n
        for name, w in STATE:
            full = np.full((n, w), DEAD, np.uint32) if name == "flag" else np.zeros((n, w), np.float32)
            if had:
                full[:had] = old[name].reshape(had, w)
            self.write(name, full)
        if self.heat is not None:
            self.heat.fit()
        self._drop_recordings()
        self._write_info()

    def reset(self) -> None:
        x, v = self._x0
        if len(x) != self.n:  # it has grown since (``grow``): the rest are spare
            self.write("flag", np.full(self.n, DEAD, np.uint32))
        for name, arr in (("x", x), ("v", v), ("C", np.zeros((len(x), 9), np.float32)),
                          ("flag", np.zeros((len(x), 1), np.uint32))):
            if len(arr):
                part = np.ascontiguousarray(arr)
                if len(x) != self.n:
                    part = np.concatenate([part, self.read(name).reshape(self.n, -1)[len(x):]])
                self.bufs[name].copy_from_numpy(part.view(np.uint8).ravel())
        self.max_speed = float(np.max(np.linalg.norm(v, axis=1))) if len(v) else 0.0
        if self.heat is not None:
            self.heat.reset()
        want = len(blocks_of(x, self.origin, self.dx))
        self._alloc_pool(max(self.cap, 2 * want + 64))
        self._clear_table()

    def _alloc_pool(self, cap: int) -> None:
        cap = int(cap)
        self.cap = cap
        if cap != self._pool.cap:
            self._pool.cap = cap
            dev, b = self.dev, self.bufs
            hcap = pow2(4 * cap)
            self._pool.hcap = hcap
            b["keys"] = buffer(dev, 8 * hcap)
            b["vals"] = buffer(dev, 4 * hcap)
            for name, nb in (("bcoord", 12), ("bhash", 4), ("nbr", 24), ("partial", 4), ("acc", 8 * ACC * 64),
                             ("u", 12 * 64), ("uold", 12 * 64), ("fflag", 4 * 64), ("phi", 4 * 64),
                             ("cflag", 4 * 64), ("cg", 24 * 64)):
                b[name] = buffer(dev, nb * cap)
            if self.viscosity > 0:
                b["vis"] = buffer(dev, 4 * VIS * 64 * cap)
            if self.tension > 0:
                b["ten"] = buffer(dev, 4 * TEN * 64 * cap)
            if self.multigrid:
                for name, size in (("mg_node", 4 * MG_NODE * 12 * cap), ("mg_link", 4 * MG_LINK * 3 * cap),
                                   ("mg_parent", 12 * cap), ("mg_keys", 8 * hcap), ("mg_vals", 4 * hcap), ("mg_count", 16)):
                    b[name] = buffer(dev, size)
                info = [b[k].device_address for k in ("mg_node", "mg_link", "mg_parent", "mg_keys", "mg_vals", "mg_count")]
                b["mg_info"] = buffer(dev, 64)
                b["mg_info"].copy_from_numpy(np.frombuffer(struct.pack("<8Q", *info, 0, 0), np.uint8).copy())
            if self.taps is not None:
                self.taps.fit_cells()
            if self.heat is not None:
                self.heat.fit()
            for name in ("sed_acc", "sed_f"):
                b.pop(name, None)  # made again, at this size, when there is material in the water
            self._drop_recordings()
        self._write_info()

    def _drop_recordings(self) -> None:
        for rec in self._recs.values():
            rec.free()
        self._recs.clear()

    def _addr(self, b) -> int:
        return (b if b is not None else self._dummy).device_address

    def _write_info(self) -> None:
        b = self.bufs
        self._write_sediment()
        ptrs = [b["x"], b["v"], b["C"], b["flag"], b["keys"], b["vals"], b["bcoord"], b["bhash"], b["nbr"],
                b["counts"], b["acc"], b["u"], b["uold"], b["fflag"], b["phi"], b["cflag"], b["cg"], b["partial"],
                b["sums"], b["scal"], b.get("boxes"), b.get("planes"), b.get("box_imp"),
                self.box_bvh.info if self.box_bvh is not None else None,
                self.bricks.info if self.bricks is not None else None, b.get("parts"),
                self.mesh.info if self.mesh is not None else None, b.get("mesh_vel"), b["saved"], b.get("tri_thick"),
                b.get("sheet_x"), b.get("sheet_j"), b.get("sed_info"), b.get("sheet_out"), b.get("vis"), b.get("ten")]
        wall = math.radians(self.contact_angle)
        g = self.ground
        raw = struct.pack(INFO_FMT, *[self._addr(p) for p in ptrs], self.n, self.cap, self._pool.hcap - 1,
                          self.n_box, self.n_parts, 1 if self.n_tris else 0, 1 if g is not None else 0,
                          self._pool.hcap, self.n_sheet, self.n_sed, self._addr(b.get("foam_info")),
                          *[float(v) for v in self.origin], self.dx, 1.0 / self.dx, *self.gravity,
                          self.mscale, self.iscale, float(g) if g is not None else 0.0, self.rho_dx3, self.flip,
                          self.kill_z, self.tol, self.drag, self.density, self.kappa, self.spray_phi, self.mesh_thick, self.relax,
                          self.sheet_scale, self.viscosity / self.density, self.tension / self.density,
                          math.cos(wall), math.sin(wall),
                          self._addr(b.get("ocean_info")), 1 if self.ocean is not None else 0, self.still_drag,
                          self._addr(b.get("mg_info")),
                          len(self.taps.flows) if self.taps is not None else 0, 1 if self.heat is not None else 0,
                          self._addr(b.get("tap_info")), self._addr(b.get("heat_info")))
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
        self._per_particle(rec, "fl_clear_table", 0.0, self._pool.hcap)
        if self.multigrid:
            self._per_particle(rec, "fm_clear", 0.0, self._pool.hcap)
        rec.end()
        rec.submit()
        rec.free()

    # -- colliders (same records as the MPM core: orrunfx.mpm.core) -------------------------------------------------
    def set_boxes(self, boxes: np.ndarray, planes: np.ndarray | None = None) -> None:
        """(B, 24) box records (centre 3, rotation 4, half extents 3, velocity 3, angular velocity 3, friction,
        first plane, plane count, feels, 4 spare); ``planes`` (P, 4) of convex colliders in their own frame."""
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
        """(B, 6) impulse and angular impulse (about each box's centre) the water gave each box in the last call."""
        if not self.n_box:
            return np.zeros((0, 6))
        raw = fetch(self.dev, self.bufs["box_imp"]).view(np.int64)[: 6 * self.n_box]
        return (raw.astype(np.float64) / self.iscale).reshape(-1, 6)

    def set_sheet(self, points, impulses) -> None:
        """Cloth points in the water (a porous sheet): where they are, and the impulse each one's drag gave the
        water since the last call (spread over the next call's substeps as a force)."""
        points = np.ascontiguousarray(points, np.float32).reshape(-1, 3)
        imp = np.ascontiguousarray(impulses, np.float32).reshape(-1, 3)
        n = len(points)
        b = self.bufs
        if n and ("sheet_x" not in b or b["sheet_x"].size < points.nbytes):
            for name, nb in (("sheet_x", 12), ("sheet_j", 12), ("sheet_out", 16)):
                b[name] = buffer(self.dev, max(nb * n, 1024) * 2)
            self._drop_recordings()
        if n != self.n_sheet:
            self._drop_recordings()
        if n:
            b["sheet_x"].copy_from_numpy(points.view(np.uint8).ravel())
            b["sheet_j"].copy_from_numpy(imp.view(np.uint8).ravel())
        self.n_sheet = n
        self._write_info()

    def sheet_water(self) -> tuple[np.ndarray, np.ndarray]:
        """Per sheet point over the last call: how full of water its place was on average (0 to 1), and the water's mean
        velocity there while it did."""
        if not self.n_sheet:
            return np.zeros(0), np.zeros((0, 3))
        raw = fetch(self.dev, self.bufs["sheet_out"]).view(np.float32)[: 4 * self.n_sheet].reshape(-1, 4).astype(np.float64)
        cnt = raw[:, 3]
        u = np.where(cnt[:, None] > 0, raw[:, :3] / np.maximum(cnt, 1e-9)[:, None], 0.0)
        return cnt / max(self.last_substeps, 1), u

    # -- sand, snow, mud, jelly in the water (docs/plans/sims-together.md) --------------------------------------------
    def set_sediment(self, core, smats=None, dv0=None) -> None:
        """The MPM core whose particles share the water's cells (None: none). ``smats`` (M, 4) per material: solid
        share of a particle's volume, 1 / grain size [1/m], 1 if porous, 0. ``dv0`` (n, 3) or None: a velocity to
        take off before the exchange (the push the material was given in advance). Read in place on the GPU; the
        velocity the water gives each particle is ``sediment_dv`` after ``run``."""
        n = 0 if core is None else int(core.n)
        if n != self.n_sed or (core is not None and self.sed is not core):
            self._drop_recordings()
        self.sed, self.n_sed = (core, n) if n else (None, 0)
        if n:
            assert core is not None
            b = self.bufs
            smats = np.ascontiguousarray(smats, np.float32).reshape(-1, SMAT)
            solid = bool((smats[:, 2] < 0.5).any())
            if solid != self._sed_solid:
                self._sed_solid = solid
                self._drop_recordings()
            if "sed_dv" not in b or b["sed_dv"].size < 12 * n:
                b["sed_dv"], b["sed_dv0"] = buffer(self.dev, 12 * n), buffer(self.dev, 12 * n)
                self._drop_recordings()
            b["sed_mats"] = buffer(self.dev, 0, smats)
            d = np.zeros((n, 3), np.float32) if dv0 is None else np.ascontiguousarray(dv0, np.float32).reshape(n, 3)
            b["sed_dv0"].copy_from_numpy(d.view(np.uint8).ravel())
        self._write_info()

    def _write_sediment(self) -> None:
        if not self.n_sed or self.sed is None:
            return
        b, c = self.bufs, self.sed
        for name, nb in (("sed_acc", 8 * SACC * 64), ("sed_f", 4 * SFL * 64)):
            if name not in b:
                b[name] = buffer(self.dev, nb * self.cap)
        # points per particle and axis, at most 0.8 water cells apart: there the weights of evenly spread points add up
        # to 1 within 1.2 % (sinc(1 / 0.8)^3 of the quadratic B-spline)
        sub = min(max(int(math.ceil(0.5 * c.dx / (0.8 * self.dx) - 1e-6)), 1), 4)
        raw = struct.pack("<9Q2i2f", *[self._addr(p) for p in (
            c.bufs["x"], c.bufs["v"], c.bufs["mat"], c.bufs["mats"], b["sed_mats"], b["sed_dv"], b["sed_dv0"],
            b["sed_acc"], b["sed_f"])], self.n_sed, sub, 0.5 * c.dx, WATER_VISCOSITY)
        if "sed_info" not in b:
            b["sed_info"] = buffer(self.dev, 128)
        b["sed_info"].copy_from_numpy(np.frombuffer(raw, np.uint8).copy())

    def sediment_dv(self) -> np.ndarray:
        """(n, 3) velocity the water gave each MPM particle in the last call, ``dv0`` included."""
        return fetch(self.dev, self.bufs["sed_dv"]).view(np.float32)[: 3 * self.n_sed].reshape(-1, 3).copy()

    def set_still_air(self, on: bool) -> None:
        """Whether spray feels still air here (off while a gas solver does its air). Fine foam spray always does."""
        drag = self.still_drag if on else 0.0
        if drag != self.drag:
            self.drag = drag
            self._write_info()

    def set_parts(self, bricks, parts: np.ndarray) -> None:
        parts = np.ascontiguousarray(parts, np.float32).reshape(-1, PART)
        self.bricks = bricks
        if len(parts) and ("parts" not in self.bufs or self.bufs["parts"].size < parts.nbytes):
            self.bufs["parts"] = buffer(self.dev, max(parts.nbytes, 1024) * 2)
        if len(parts):
            self.bufs["parts"].copy_from_numpy(parts.view(np.uint8).ravel())
        self.n_parts = len(parts) if bricks is not None else 0
        self._write_info()

    def set_mesh(self, points, tris, vel, thickness) -> None:
        """One deforming mesh the water stays out of (characters' skin, cloth): one way."""
        points = np.ascontiguousarray(points, np.float32).reshape(-1, 3)
        tris = np.ascontiguousarray(tris, np.int32).reshape(-1, 3)
        vel = np.ascontiguousarray(vel, np.float32).reshape(-1, 3)
        nt, nv = len(tris), len(points)
        thick = np.array(np.broadcast_to(np.asarray(thickness, np.float32), (nt,)), np.float32)  # a writable copy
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
                                 ("tri_thick", thick.nbytes)):
                b[name] = buffer(self.dev, max(nbytes, 1024) * 2)
        if grow or nt != self.n_tris or nv != self.n_verts:
            self._drop_recordings()
            self._mesh_built = False
        for name, arr in (("mesh_pts", points), ("mesh_vel", vel), ("mesh_tri", tris), ("tri_thick", thick)):
            b[name].copy_from_numpy(arr.view(np.uint8).ravel())
        self.n_tris, self.n_verts = nt, nv
        self.mesh_thick = float(np.max(thick))
        self._mesh_speed = float(np.max(np.linalg.norm(vel, axis=1))) if len(vel) else 0.0
        self._write_info()

    # -- stepping ---------------------------------------------------------------------------------------------------
    def substeps_for(self, dt: float) -> int:
        """Substeps a call of ``dt`` takes: no particle or collider crosses more than ``cfl`` cells per substep,
        but no more than ``most_rate`` a second."""
        g = math.sqrt(sum(x * x for x in self.gravity))
        speed = self.max_speed + g * dt + max(self.box_speed, self._mesh_speed if self.n_tris else 0.0,
                                              self.ocean.speed if self.ocean is not None else 0.0,
                                              self.taps.speed if self.taps is not None else 0.0)
        if not math.isfinite(speed):  # something broke down, and the frame's end says so: get there
            speed = 0.0
        k = max(1, math.ceil(max(dt * speed / (self.cfl * self.dx), dt / self.tension_dt()) - 1e-9))
        k = max(k, math.ceil(dt * self.least_rate - 1e-9))
        return min(k, max(1, math.ceil(dt * self.most_rate - 1e-9))) if self.most_rate > 0 else k

    def tension_dt(self) -> float:
        """Longest step the shortest capillary wave on the grid allows (Brackbill et al. 1992)."""
        return math.sqrt(self.density * self.dx ** 3 / (4.0 * math.pi * self.tension)) if self.tension > 0 else math.inf

    def _record_pressure(self, rec, h: float) -> None:
        self._cells(rec, "fl_cells", h, C_GRID)
        self._cells(rec, "fl_sum", h, C_CGT)
        self._cells(rec, "fl_cg_init", h, C_ONE)
        if self.multigrid:
            self._record_multigrid(rec, h)
            return
        for _ in range(self.max_iter):
            self._cells(rec, "fl_cg_q", h, C_CG)
            self._cells(rec, "fl_sum", h, C_CGT)
            self._cells(rec, "fl_cg_a", h, C_ONE)
            self._cells(rec, "fl_cg_x", h, C_CG)
            self._cells(rec, "fl_sum", h, C_CGT)
            self._cells(rec, "fl_cg_b", h, C_ONE)
            self._cells(rec, "fl_cg_d", h, C_CG)
        self._record_project(rec, h)

    def _record_multigrid(self, rec, h: float) -> None:
        """Conjugate gradients with a V-cycle over five coarser grids as the preconditioner (flip.slang fm_*)."""
        def grid(kernel: str, n: int) -> None:
            self._cells(rec, kernel, h, C_EIGHTH if n == 1 else C_CGT, n)

        rec.dispatch(self.k["fm_none"], 1, self._push(h))
        self._cells(rec, "fm_claim", h, C_CGT)
        self._cells(rec, "fm_link", h, C_CGT)
        for n in range(1, MG_LAST + 1):
            grid("fm_coarse", n)
        for r in range(min(self.max_iter, MG_ROUNDS)):
            for n in range(1, MG_LAST + 1):
                grid("fm_down", n)
            grid("fm_up", MG_LAST)
            grid("fm_last", MG_LAST)
            for n in range(MG_LAST - 1, 0, -1):
                grid("fm_up", n)
            self._cells(rec, "fm_cells", h, C_CG)
            self._cells(rec, "fl_sum", h, C_CGT)
            self._cells(rec, "fm_beta", h, C_ONE, 1 if r == 0 else 0)
            self._cells(rec, "fl_cg_d", h, C_CG)
            self._cells(rec, "fl_cg_q", h, C_CG)
            self._cells(rec, "fl_sum", h, C_CGT)
            self._cells(rec, "fl_cg_a", h, C_ONE)
            self._cells(rec, "fm_x", h, C_CG)
            self._cells(rec, "fm_check", h, C_ONE)
        self._cells(rec, "fm_reset", h, C_RESET)
        self._record_project(rec, h)

    def _record_project(self, rec, h: float) -> None:
        rec.dispatch(self.k["fl_cg_end"], 1, self._push(h))
        self._cells(rec, "fl_project", h, C_GRID)
        if self.n_box:
            self._per_particle(rec, "fl_box_force", h, self.n_box * 6 * 1024)

    def _record_viscosity(self, rec, h: float) -> None:
        rec.dispatch(self.k["fl_rearm"], 1, self._push(h))
        self._cells(rec, "fl_vis_fill", h, C_GRID)
        self._cells(rec, "fl_vis_w", h, C_GRID)
        self._cells(rec, "fl_vis_s", h, C_GRID)
        self._cells(rec, "fl_vis_init", h, C_GRID)
        self._cells(rec, "fl_sum", h, C_CGT)
        self._cells(rec, "fl_vis_start", h, C_ONE)
        for _ in range(self.max_iter):
            self._cells(rec, "fl_vis_s", h, C_CG, 1)
            self._cells(rec, "fl_vis_q", h, C_CG)
            self._cells(rec, "fl_sum", h, C_CGT)
            self._cells(rec, "fl_cg_a", h, C_ONE)
            self._cells(rec, "fl_vis_x", h, C_CG)
            self._cells(rec, "fl_sum", h, C_CGT)
            self._cells(rec, "fl_vis_b", h, C_ONE)
            self._cells(rec, "fl_vis_d", h, C_CG)
        rec.dispatch(self.k["fl_cg_end"], 1, self._push(h))
        self._cells(rec, "fl_vis_end", h, C_GRID)
        rec.dispatch(self.k["fl_rearm"], 1, self._push(h))

    def _cells(self, rec, kernel: str, h: float, args: int, off: int = 0) -> None:
        rec.dispatch_indirect(self.k[kernel], self.bufs["counts"], 4 * args, self._push(h, off))

    def _keep(self, key, rec):
        if len(self._recs) >= MAX_RECORDINGS:
            self._recs.pop(next(iter(self._recs))).free()
        rec.end()
        self._recs[key] = rec
        return rec

    def _start(self):
        """What a call does once, before its substeps: colliders' trees, and the particles saved for a retry."""
        rec = self._recs.get("start")
        if rec is not None:
            return rec
        rec = self.rp.record()
        if self.n_box:
            assert self.box_bvh is not None
            self.box_bvh.record_build(rec, self.bufs["box_lo"], self.bufs["box_hi"], self.n_box)
        if self.n_tris:
            assert self.mesh is not None
            if self._mesh_built:
                self.mesh.record_refit(rec)
            else:
                self.mesh.record_build(rec, self.bufs["mesh_pts"], self.bufs["mesh_tri"], self.n_tris)
        self._per_particle(rec, "fl_save", 0.0, max(self.n, 6 * self.n_box, 4 * self.n_sheet, 3 * self.n_sed))
        if self.heat is not None:
            self.heat.record_save(rec)
        return self._keep("start", rec)

    def _walls_now(self) -> None:
        """The colliders' trees, built ahead of the call's own start (water is filled in round them)."""
        rec = self.rp.record()
        if self.n_box:
            assert self.box_bvh is not None
            self.box_bvh.record_build(rec, self.bufs["box_lo"], self.bufs["box_hi"], self.n_box)
        if self.n_tris:
            assert self.mesh is not None
            self.mesh.record_build(rec, self.bufs["mesh_pts"], self.bufs["mesh_tri"], self.n_tris)
        rec.end()
        rec.submit()
        rec.free()

    def _recording(self, k: int, h: float):
        """``k`` substeps of ``h`` seconds."""
        rec = self._recs.get((k, h))
        if rec is not None:
            return rec
        rec = self.rp.record()
        for _ in range(k):
            if self.ocean is not None:
                self.ocean.record(rec)
            if self.taps is not None:
                self.taps.record_in(rec, h)
            self._cells(rec, "fl_reset", h, C_RESET)
            self._per_particle(rec, "fl_mark", h)
            if self.n_sed and self._sed_solid:
                self._per_particle(rec, "fls_mark", h, self.n_sed)
            rec.dispatch(self.k["fl_args"], 1, self._push(h))
            self._cells(rec, "fl_nbr", h, C_RESET)
            if self.taps is not None:
                self.taps.record_out(rec, h)
            self._per_particle(rec, "fl_p2g", h)
            if self.heat is not None:
                self.heat.record_in(rec, h)
            if self.n_sheet:
                self._per_particle(rec, "fl_p2g_sheet", h, self.n_sheet)
            if self.n_sed:
                self._per_particle(rec, "fls_p2g", h, self.n_sed)
            self._cells(rec, "fl_faces", h, C_GRID)
            if self.heat is not None:
                self.heat.record_flow(rec, h)
            if self.n_sed:
                self._cells(rec, "fls_faces", h, C_GRID)
                for off in (0, 1, 2):
                    self._cells(rec, "fls_fill", h, C_GRID, off)
            if self.tension > 0:
                for off in self.ten_passes:
                    self._cells(rec, "fl_ten_blur", h, C_GRID, off)
                self._cells(rec, "fl_ten_n", h, C_GRID)
                self._cells(rec, "fl_ten_k", h, C_GRID)
            self._record_pressure(rec, h)
            if self.viscosity > 0:
                self._record_viscosity(rec, h)
                self._record_pressure(rec, h)
                self._cells(rec, "fl_vis_wall", h, C_GRID)
            if self.taps is not None:
                self._cells(rec, "ft_done", h, C_GRID)
            if self.tension > 0:
                self._cells(rec, "fl_ten_skin", h, C_GRID)
            if self.n_sheet:
                self._per_particle(rec, "fl_sheet_water", h, self.n_sheet)
            if self.n_sed:
                self._per_particle(rec, "fls_g2p", h, self.n_sed)
            self._per_particle(rec, "fl_g2p", h)
        return self._keep((k, h), rec)

    def run(self, dt: float) -> int:
        """Advance ``dt`` seconds; returns the substeps taken."""
        if self.taps is not None:
            self.taps.aim(dt)
        if self.ocean is not None and not self.ocean.begin(dt):  # nothing in the sea: no water to simulate
            self.last_substeps = self.last_iters = self.spray = 0
            self.max_speed = 0.0
            now = (self.n_box, self.n_sheet, self.n_sed)
            if self._idle != now:  # what the water last did to them is over
                for name, n in zip(("box_imp", "sheet_out", "sed_dv"), now, strict=True):
                    if n:
                        self.bufs[name].copy_from_numpy(np.zeros(self.bufs[name].size, np.uint8))
                self._clear_table()  # (no blocks: nothing is near the water)
                self._idle = now
            self.ocean.end(dt)
            if self.taps is not None:
                self.taps.skip()
            return 0
        if self.n == 0:
            return 0
        self._idle = None
        k = self.substeps_for(dt)
        if self.n_sheet and self.sheet_scale != 1.0 / k:
            self.sheet_scale = 1.0 / k
            self._write_info()
        if self.taps is not None:
            self.taps.begin(dt, k)
        if self.heat is not None:
            self.heat.write()
        while True:
            start = self._start()
            start.submit()
            if self.n_tris and not self._mesh_built:
                self._mesh_built = True
                self._recs.pop("start").free()
            for at in range(0, k, SUBMIT):  # (Windows resets a GPU that works on one submit for 2 s)
                self._recording(min(SUBMIT, k - at), float(dt) / k).submit()
            c = fetch(self.dev, self.bufs["counts"]).view(np.uint32)[:N_COUNTS]
            if not c[C_OVERFLOW]:
                if self.taps is None or not self.taps.more():
                    break
                self._undo_call()
                self.taps.make_room()
                continue
            self._undo_call()
            self._alloc_pool(2 * self.cap)
            self._clear_table()  # the new hash starts empty (fresh memory is not EMPTY keys)
            self.grows += 1
        self.max_speed = key_float(c[C_SPEED]) if c[C_SPEED] else 0.0  # (0: every particle is out of the water)
        self.last_iters = int(c[C_ITERS])
        self.unconverged = int(c[C_UNCONV])
        self.last_vis_iters = int(c[C_VITERS])
        self.spray = int(c[C_SPRAY])
        self.dead += int(c[C_DEAD])
        self.broken += int(c[C_BROKEN])
        self.liquid_cells = int(c[C_LIQ])
        self.substeps_run += k
        self.last_substeps = k
        self._last_dt = float(dt)
        self.calls += 1
        if self.heat is not None:
            self.heat.time += dt
        if self.taps is not None:
            self.taps.end(dt, k)
        if self.ocean is not None:
            self.ocean.end(dt)
        return k

    def _undo_call(self) -> None:
        rec = self.rp.record()
        self._per_particle(rec, "fl_load", 0.0)
        if self.heat is not None:
            self.heat.record_load(rec)
        rec.end()
        rec.submit()
        rec.free()
        self._clear_table()
        if self.ocean is not None:
            self.ocean.rewind()
        if self.taps is not None:
            self.taps.rewind()

    # -- results ----------------------------------------------------------------------------------------------------
    def read(self, name: str) -> np.ndarray:
        w = dict(STATE)[name]
        raw = fetch(self.dev, self.bufs[name])
        a = raw.view(np.uint32 if name == "flag" else np.float32)[: self.n * w].reshape(self.n, w).copy()
        return a[:, 0] if name == "flag" else a

    def write(self, name: str, arr: np.ndarray) -> None:
        dt = np.uint32 if name == "flag" else np.float32
        a = np.ascontiguousarray(arr, dt).reshape(self.n, dict(STATE)[name])
        if not self.n:
            return  # an open sea with nothing in it has no simulated water
        self.bufs[name].copy_from_numpy(a.view(np.uint8).ravel())

    def read_phi(self) -> tuple[np.ndarray, np.ndarray]:
        """The phase field of the active blocks: cell coordinates (m, 3) and phase (m,)."""
        nb = int(min(fetch(self.dev, self.bufs["counts"]).view(np.uint32)[C_PREV], self.cap))
        bc = fetch(self.dev, self.bufs["bcoord"]).view(np.int32)[: 3 * nb].reshape(nb, 3)
        phi = fetch(self.dev, self.bufs["phi"]).view(np.float32)[: 64 * nb]
        loc = np.stack(np.meshgrid(np.arange(4), np.arange(4), np.arange(4), indexing="ij"), -1)
        loc = loc.transpose(2, 1, 0, 3).reshape(64, 3)  # local index = x + 4 y + 16 z
        cells = (bc[:, None, :] * 4 + loc[None]).reshape(-1, 3)
        return cells, phi.copy()

    def read_pressure(self) -> tuple[np.ndarray, np.ndarray]:
        """Pressure [Pa] of the last substep in the liquid cells: cell coordinates (m, 3) and pressure (m,) (the
        solve's unknown is P dt / rho)."""
        cells, _ = self.read_phi()
        nb = len(cells) // 64
        cg = fetch(self.dev, self.bufs["cg"]).view(np.float32)[: 6 * 64 * nb].reshape(-1, 6)
        liq = (fetch(self.dev, self.bufs["cflag"]).view(np.uint32)[: 64 * nb] & 1) != 0
        h = self._last_dt / max(self.last_substeps, 1)
        return cells[liq], cg[liq, 0] * self.density / h

    def block_bounds(self) -> tuple[np.ndarray, np.ndarray] | None:
        """World box round the active blocks (where the water is), or None with none."""
        nb = int(min(fetch(self.dev, self.bufs["counts"]).view(np.uint32)[C_PREV], self.cap))
        if nb == 0:
            return None
        bc = fetch(self.dev, self.bufs["bcoord"]).view(np.int32)[: 3 * nb].reshape(nb, 3)
        return self.origin + bc.min(0) * 4 * self.dx, self.origin + (bc.max(0) + 1) * 4 * self.dx

    def cell_centre(self, cells: np.ndarray) -> np.ndarray:
        return self.origin + (np.asarray(cells, np.float64) + 0.5) * self.dx

    def liquid_volume(self) -> float:
        """Water volume from the phase field [m^3] (each cell's phase, at most 1)."""
        _, phi = self.read_phi()
        return float(np.minimum(phi, 1.0).sum()) * self.dx ** 3

    def before_checkpoint(self) -> None:
        self.ckpt = {name: self.read(name) for name, _ in STATE}
        if self.heat is not None:
            self.heat.before_checkpoint()

    def after_restore(self) -> None:
        if 4 * self.n > self.bufs["flag"].size:  # saved by a run whose water had grown
            self._alloc_particles(self.n)
        for name, _ in STATE:
            self.write(name, self.ckpt[name])
        self._drop_recordings()
        self._mesh_built = False
        self._idle = None
        if self.heat is not None:
            self.heat.after_restore()
        self._alloc_pool(self.cap)
        self._clear_table()

    def active_blocks(self) -> int:
        return int(min(fetch(self.dev, self.bufs["counts"]).view(np.uint32)[C_PREV], self.cap))

    def close(self) -> None:
        self._recs.clear()
        self.rp.close()
