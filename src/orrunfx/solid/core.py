# SPDX-License-Identifier: GPL-3.0-or-later
"""The unified solid solver on the sims' Vulkan device (docs/plans/unified-solid-solver.md).

``SolidCore(model)`` uploads a ``SolidModel`` and ``step(dt)`` advances it: each call is recorded once per
(substeps, settings) and resubmitted with simkit.vkreplay, so a frame costs one vkQueueSubmit of CPU. Every
energy of a vertex is evaluated in one fused dispatch per Newton step (shaders/solid.slang).

Results repeat bit for bit: contact lists are sorted before use, cross-thread sums are fixed point.
"""

from __future__ import annotations

import struct
from typing import Any

import numpy as np

from ..simkit import device as simdev
from ..simkit.prims import Kernels, Mesh, buffer
from ..simkit.readback import fetch
from ..simkit.vkreplay import MAX_GROUPS_X
from .model import SHAPE, SolidModel, adjacency, edges_of

LIST = 16  # contacts a vertex, triangle or edge can list to start with; they grow (_longer_lists)
MOST_LISTED = 128
LOOK_EVERY = 0.02  # [s] of the shot between looks at whether they are long enough
MATES = 4  # points a vertex can be sewn to (solid.slang)
REBUILT = ("vt", "tv", "ee", "shape_grid", "co_ap")  # filled again before every use, or never changed: no checkpoint keeps them
ENTRIES = ("sd_air", "sd_begin", "sd_part", "sd_recentre", "sd_reset_lists", "sd_detect", "sd_detect_edges", "sd_detect_tris", "sd_sort",
           "sd_duals", "sd_duals_begin", "sd_end", "sd_react", "nt_grad", "nt_sum", "nt_matvec", "nt_update", "nt_dir", "nt_left",
           "nt_trial", "nt_energy", "nt_tri", "sd_advance", "sd_body_on")
METAL_ENTRIES = ("sd_yield",)
COARSE_ENTRIES = ("nt_co_sum", "nt_co_solve", "nt_co_add", "nt_co_rows", "nt_co_many", "nt_stitch")
STITCH = 4  # points of a seam solved together at most (solid.slang)
COARSE_ROWS = 4_000_000  # rows of A P worked out in one go (12 bytes each)
RIDE_ENTRIES = ("nt_ride_points", "nt_ride_grad", "nt_ride_spread", "nt_ride_matvec", "nt_ride_update", "nt_ride_move",
                "nt_ride_place", "nt_ride_energy", "nt_ride_shapes")  # built only for cloth that carries rigid pieces

# The Solid struct of solid.slang, in order (a test compares the two). "p" = device address, "i" int, "f" float.
FIELDS = (
    ("x", "p"), ("xs", "p"), ("v", "p"), ("vprev", "p"), ("y", "p"), ("xd", "p"), ("xc1", "p"), ("xc2", "p"),
    ("mass", "p"), ("fext", "p"), ("kin_a", "p"), ("kin_b", "p"), ("sub", "p"), ("vadj_ptr", "p"), ("vadj", "p"),
    ("vadj_kind", "p"), ("tri", "p"), ("tri_p", "p"), ("tri_lock", "p"), ("tri_m", "p"), ("hinge", "p"), ("hinge_p", "p"), ("hinge_q", "p"), ("tet", "p"), ("tet_p", "p"),
    ("tet_f", "p"), ("act", "p"), ("swell", "p"), ("rest", "p"), ("mate", "p"),
    ("spring", "p"), ("spring_p", "p"), ("spring_d", "p"), ("pin_of", "p"), ("pin_p", "p"), ("pin_d", "p"),
    ("shape", "p"), ("touch", "p"), ("shape_grid", "p"), ("cmesh", "p"), ("cmesh_vel", "p"), ("cmesh_fric", "p"),
    ("fric", "p"), ("body_h", "p"), ("body_way", "p"), ("smesh", "p"), ("edge", "p"),
    ("vedge_ptr", "p"), ("vedge", "p"), ("vt_n", "p"), ("vt", "p"), ("tv_n", "p"), ("tv", "p"), ("ee_n", "p"),
    ("ee", "p"), ("bound_key", "p"), ("bound", "p"), ("grid_v", "p"), ("grid_imp", "p"), ("react_fx", "p"),
    ("cmesh_imp", "p"), ("stat", "p"), ("rad", "p"), ("drag", "p"), ("air", "p"), ("nr", "p"), ("nz", "p"), ("np", "p"),
    ("nap", "p"), ("ndx", "p"), ("minv", "p"), ("partial", "p"), ("scal", "p"), ("nx0", "p"), ("tri_h", "p"),
    ("react_v", "p"), ("part", "p"), ("bricks", "p"), ("ride", "p"), ("rb", "p"),
    ("co_vi", "p"), ("co_vw", "p"), ("co_ptr", "p"), ("co_list", "p"), ("co_inv", "p"), ("co_r", "p"), ("co_z", "p"), ("co_c", "p"), ("co_ap", "p"), ("st_of", "p"), ("st_v", "p"), ("st_h", "p"), ("st_inv", "p"), ("go", "p"),
    ("n", "i"), ("n_tri", "i"), ("n_edge", "i"), ("n_shape", "i"), ("n_cmesh", "i"), ("self_contact", "i"),
    ("gdx", "i"), ("gdy", "i"), ("gdz", "i"), ("n_part", "i"), ("carry", "i"), ("lists", "i"),
    ("n_ride", "i"), ("planes", "i"), ("n_rpt", "i"), ("n_coarse", "i"), ("n_stitch", "i"),
    ("gx", "f"), ("gy", "f"), ("gz", "f"), ("h", "f"), ("ox", "f"), ("oy", "f"), ("oz", "f"), ("grid_dx", "f"),
    ("radius", "f"), ("query", "f"), ("contact_k", "f"), ("contact_kd", "f"), ("mu", "f"), ("eps_u", "f"),
    ("gamma", "f"), ("grid_drag", "f"), ("avbd_beta", "f"), ("avbd_alpha", "f"),
    ("avbd_gamma", "f"), ("rho_max", "f"), ("fx_scale", "f"), ("gx_scale", "f"), ("rest_min", "f"), ("cmesh_mu", "f"),
    ("cmesh_glides", "i"), ("cmesh_fast", "f"), ("done", "f"), ("rest_flat", "f"),
)
_FMT = "<" + "".join({"p": "Q", "i": "i", "f": "f"}[t] for _, t in FIELDS)
_PUSH = struct.Struct("<Qfiiiif")
GO = 24  # different sizes of dispatch in a Newton step (solid.slang GO)
RIDE, RB, TOUCH = 20, 128, 38  # floats per rider, per rigid piece, and per vertex that may touch one (solid.slang)
LET_GO = -1024  # solid.slang: a vertex its piece let go, still in or against it
FX_SCALE = float(2**32)  # reactions: impulses up to ~2e9 N s at 2^-32 resolution
GX_SCALE = float(2**32)


def coarse_weights(m: SolidModel, x: np.ndarray, most: int) -> tuple[np.ndarray, np.ndarray]:
    """Up to ``most`` coarse nodes over the cloth of ``m``: per vertex the 4 nearest along the cloth (-1: none) and their weights.
    Each connected piece gets its share by its number of vertices, spread by taking the vertex furthest from the others."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components, dijkstra

    n = m.n
    ids, wts = np.full((n, 4), -1, np.int32), np.zeros((n, 4), np.float32)
    pairs = np.concatenate([m.tri[:, [0, 1]], m.tri[:, [1, 2]], m.tri[:, [2, 0]], np.asarray(m.spring, np.int64).reshape(-1, 2)])
    if not len(m.tri):
        return ids, wts
    pairs = np.unique(np.sort(pairs, 1), axis=0)
    away = np.maximum(np.linalg.norm(x[pairs[:, 0]] - x[pairs[:, 1]], axis=1), 1e-6)
    graph = csr_matrix((away, (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    count, piece = connected_components(graph, directed=False)
    size = np.bincount(piece, minlength=count)
    share = np.minimum(np.maximum(most * size // max(size[size >= 8].sum(), 1), 1), np.maximum(size // 4, 1)) * (size >= 8)
    base = 0
    for c in np.argsort(-size, kind="stable"):
        k = min(int(share[c]), most - base)
        if k < 1:
            break
        v = np.flatnonzero(piece == c)
        g = graph[v][:, v]
        first = int(np.argmax(dijkstra(g, directed=False, indices=0)))
        d = [dijkstra(g, directed=False, indices=first)]
        while len(d) < k:
            d.append(dijkstra(g, directed=False, indices=int(np.argmax(np.min(d, 0)))))
        d = np.array(d).T
        near = np.argsort(d, 1, kind="stable")[:, : min(5, k)]
        dn = np.take_along_axis(d, near, 1)
        w = np.ones((len(v), 1)) if k == 1 else np.maximum(1 - dn[:, :-1] / np.maximum(dn[:, -1:], 1e-9), 1e-6) ** 2
        q = w.shape[1]
        ids[v, :q], wts[v, :q] = near[:, :q] + base, w / w.sum(1, keepdims=True)
        base += k
    return ids, wts


def mates(n: int, sewn) -> np.ndarray:
    """Per vertex the points it is sewn to, -1 past the last (a corner where several seams meet keeps the first MATES)."""
    out, count = np.full((n, MATES), -1, np.int32), np.zeros(n, int)
    for a, b in () if sewn is None else np.asarray(sewn, int).reshape(-1, 2):
        for p, q in ((a, b), (b, a)):
            if count[p] < MATES:
                out[p, count[p]] = q
                count[p] += 1
    return out


def stitched(m: SolidModel) -> tuple[np.ndarray, np.ndarray]:
    """The points ``m.sewn`` ties together, in sets of up to STITCH: per vertex STITCH * set + place (-1: in none), and the sets (-1: no more)."""
    root = np.arange(m.n)
    size = np.ones(m.n, int)

    def top(v):
        while root[v] != v:
            v = root[v]
        return v

    for a, b in np.asarray(m.sewn if m.sewn is not None else np.zeros((0, 2)), np.int64).reshape(-1, 2):
        a, b = top(a), top(b)
        if a != b and size[a] + size[b] <= STITCH:
            root[b] = a
            size[a] += size[b]
    of = np.full(m.n, -1, np.int32)
    tops = [v for v in range(m.n) if root[v] == v and size[v] > 1]
    sets = np.full((len(tops), STITCH), -1, np.int32)
    place = {v: g for g, v in enumerate(tops)}
    for v in range(m.n):
        g = place.get(top(v), -1)
        if g >= 0:
            i = int((sets[g] >= 0).sum())
            sets[g, i], of[v] = v, STITCH * g + i
    return of, sets


class SolidCore:
    COARSE_EVERY = 0.03  # s: how old the coarse matrix may get
    COARSE_LEFT = 1.0e-5  # m: how far off a solve may leave the cloth (r.m.s.) before the coarse matrix is made again at once
    # a loose piece whose speed changes by more than KNOCK [m/s] in one substep gets two more Newton steps, up to KNOCK_ROUNDS times, while
    # they still move a piece by more than KNOCK_LEFT [m]
    KNOCK, KNOCK_LEFT, KNOCK_ROUNDS = 0.05, 1.0e-6, 4
    LINE_SEARCH = (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0)

    """One solid on the sims' device. Settings (attributes, read at the next ``step``): ``newton_steps``,
    ``cg_iterations``, ``contact_k``, ``contact_kd``, ``query``, ``gamma``, ``avbd_*``, ``grid_drag``."""

    def __init__(self, model: SolidModel, device=None, lists: int = LIST):
        from ..simkit.vkreplay import Replay

        self.m = model
        self.dev = device or simdev.sim_device()
        self.rp = Replay(self.dev)
        self.k = Kernels.get(self.rp, "solid.slang", ENTRIES)
        # contacts kept per vertex, triangle and edge. Where a triangle has more, chance decides which stay, and two runs of
        # one shot drift apart: a dense skin folding in small pieces needs more than cloth does
        self.lists = int(lists)
        self.newton_steps = 2
        self.cg_iterations = 40
        self.contact_k = 1.0e4
        self.contact_kd = 1.0e-2
        self.query = 2.0 * model.radius
        self.tears = False  # the cloth may come apart: ``retopo`` after the model's triangles changed
        self.eps_u = 1.0e-4
        self.gamma = 0.45
        self.avbd_beta = 1.0e5
        self.avbd_alpha = 0.95
        self.avbd_gamma = 0.99
        self.rho_max = 1.0e9
        self.grid_drag = 0.0
        self.sheet_air = False  # some drag is a sheet's in air (set_air)
        self.cmesh_mu = model.mu
        self.cmesh_fast = 0.0
        self.cmesh_glides = False  # the points given are where the body starts the next call: it moves on with every substep
        self.gravity_on = 1.0
        self.friction_scale = 1.0
        self.carry = False  # set_kinematic rows of free vertices say where their bones carry them (flesh on a rig)
        self.rest_min = 0.0  # self contact ignores pairs closer than this at rest [m]
        self.rest_flat = False  # and those that lie closer in the flat cut (``contact_rest``) than two layers may come
        self.part = 0  # with carry: rounds of keeping facing skins apart while their bones carry them (sd_part)
        self.redetect = False  # with carry: find contacts again before every Newton step after the first
        self.slide = False  # keep near things apart by planes, not by a ball round each vertex: layers and bodies slide freely
        self.advance = 2  # with planes: times the first guess is carried on past its bound (sd_advance)
        self.coarse = 0  # at most this many nodes of a coarse level that moves whole areas at once (nt_co_*); 0 = none
        self.n_coarse = self.n_stitch = 0
        self.asleep = np.zeros(model.n, bool)  # the points hold() keeps still
        self.near = 0.0  # [m] the linear solve stops once it is about this near (r.m.s.); 0: once nothing is left to gain
        self.coarse_every = self.COARSE_EVERY  # 0: made again on every call, for cloth whose stiffness changes fast (seams closing)
        self._coarse_age = 1.0e9  # seconds since the coarse matrix was made, and the substep it was made for
        self._coarse_h = 0.0
        self._recs: dict = {}
        self._dirty = True
        self.ckpt = np.zeros(0, np.uint8)  # the GPU buffers at the last checkpoint (before_checkpoint)
        self.ckpt_index: list = []
        self._upload()

    # -- buffers ---------------------------------------------------------------------------------------------------
    def _buf(self, name, arr, dtype):
        a = np.ascontiguousarray(np.asarray(arr, dtype)).ravel()
        self.b[name] = buffer(self.dev, max(16, a.nbytes), a if a.size else None)

    def _upload(self) -> None:
        m = self.m
        n = m.n
        self.b: dict = {}
        x = m.x.astype(np.float32)
        for k in ("x", "xs", "y", "xd", "xc1", "xc2", "kin_a", "kin_b"):
            self._buf(k, x, np.float32)
        self._buf("rest", x if m.contact_rest is None else m.contact_rest, np.float32)
        self._buf("mate", mates(max(n, 1), m.sewn), np.int32)
        self._buf("v", m.v, np.float32)
        self._buf("vprev", m.v, np.float32)
        self._fresh = True  # first step: vprev one gravity step behind, so the first guess falls with gravity
        self._buf("mass", m.mass, np.float32)
        self._buf("fext", np.zeros((n, 3)), np.float32)
        self.vadj_ptr, vadj, vkind = adjacency(m)
        self._buf("vadj_ptr", self.vadj_ptr, np.int32)
        self._buf("vadj", vadj, np.int32)
        self._buf("vadj_kind", vkind, np.int32)
        if len(m.tet_f) != len(m.tet):  # tets filled in by hand: plain tissue
            m.tet_f = np.zeros((len(m.tet), 8), np.float32)
        self._buf("tri_lock", self._locks(), np.float32)
        self._buf("tri_m", self._metal(), np.float32)
        for k in ("tri", "tri_p", "hinge", "hinge_p", "hinge_q", "tet", "tet_p", "tet_f", "spring", "spring_p"):
            arr = getattr(m, k)
            self._buf(k, arr, np.int32 if arr.dtype.kind in "iu" else np.float32)
        groups = int(m.tet_f[:, 6].max()) + 1 if len(m.tet_f) else 1
        self._buf("act", np.zeros(groups), np.float32)
        self._buf("swell", np.zeros(groups), np.float32)
        self.n_muscle = groups
        sd = np.zeros((len(m.spring), 2), np.float32)
        sd[:, 1] = m.spring_p[:, 1] if len(m.spring) else 0.0
        self._buf("spring_d", sd, np.float32)
        pin_of = np.full(n, -1, np.int32)
        pp = np.zeros((len(m.pins), 8), np.float32)
        for q, (v, t, k) in enumerate(m.pins):
            pin_of[v] = q
            pp[q, :3], pp[q, 3], pp[q, 4] = t, k, v
            pp[q, 5] = 1.0e3 * max(float(m.mass[v]), 1e-6) / 1e-6  # rho floor ~ m / h^2 at a 1 ms step
        self.pin_p = pp
        self.pins_on = np.ones(len(m.pins), bool)
        self._buf("pin_of", pin_of, np.int32)
        self._buf("pin_p", pp, np.float32)
        pd = np.zeros((len(m.pins), 4), np.float32)
        pd[:, 3] = pp[:, 5]
        self._buf("pin_d", pd, np.float32)
        self.shapes = np.asarray(m.shapes, np.float32).reshape(-1, SHAPE)
        self._buf("shape", np.tile(self.shapes, (3, 1)), np.float32)  # now, at the Newton step's start, as set
        self._buf("touch", np.zeros((1, TOUCH)), np.float32)  # set_riders
        self._buf("shape_grid", m.grids if len(m.grids) else np.zeros(16), np.float32)
        self.edges, vptr, vedge = edges_of(m.tri, n)
        self._buf("edge", self.edges, np.int32)
        self._buf("vedge_ptr", vptr, np.int32)
        self._buf("vedge", vedge, np.int32)
        nt, ne = len(m.tri), len(self.edges)
        for k, count in (("vt", n), ("tv", nt), ("ee", ne)):
            self._buf(f"{k}_n", np.zeros(count), np.int32)
            self._buf(k, np.zeros(count * self.lists), np.int32)
        self._listed = 0.0  # time since the lists were last looked at [s]
        self._buf("bound_key", np.zeros(n), np.uint32)
        self._buf("bound", np.full(n, 1e30), np.float32)
        self._buf("react_fx", np.zeros(6 * len(self.shapes)), np.int64)
        self._buf("stat", np.zeros(8), np.uint32)
        for k in ("nr", "nz", "np", "nap", "ndx"):
            self._buf(k, np.zeros((n, 3)), np.float32)
        self._buf("minv", np.zeros(9 * n), np.float32)
        self._buf("partial", np.zeros(n // 64 + 2), np.float32)
        self._buf("scal", np.zeros(16), np.float32)
        self._buf("go", np.zeros(9 * GO), np.uint32)
        self._sizes: dict[tuple[int, int], int] = {}  # group counts -> row of `go`
        self._buf("nx0", np.zeros((n, 3)), np.float32)
        self._buf("tri_h", np.zeros(21 * max(len(m.tri), 1)), np.float32)
        self._buf("react_v", np.zeros(4 * max(n, 1)), np.float32)
        self._buf("rad", np.tile([m.radius, m.radius, 0.0], (n, 1)) if m.radii is None else m.radii, np.float32)
        self._buf("drag", m.drag if m.drag is not None else np.zeros(n), np.float32)
        self._buf("air", np.zeros((n, 8)), np.float32)
        self._buf("sub", np.zeros(4 * 64), np.float32)
        self._buf("grid_v", np.zeros(3), np.float32)
        self._buf("grid_imp", np.zeros(3), np.int64)
        self._buf("cmesh_vel", np.zeros(3), np.float32)
        self._buf("cmesh_fric", np.full(1, -1.0), np.float32)
        self._buf("fric", np.ones(max(n, 1)), np.float32)
        self._buf("body_h", np.zeros(9 * max(n, 1)), np.float32)
        self._buf("body_way", np.zeros(4 * max(n, 1)), np.float32)
        self._buf("cmesh_imp", np.zeros(3), np.int64)
        self.smesh = None
        if nt and m.self_contact:
            self.smesh = Mesh(self.rp, nt)
            self._buf("smesh_tri", m.tri, np.int32)
            self._smesh_built = False
        self.cmesh = None
        self.n_cmesh = 0
        self._buf("part", np.zeros(SHAPE), np.float32)
        self.bricks = None
        self.n_part = 0
        self._buf("ride", np.zeros(RIDE), np.float32)
        self._buf("rb", np.zeros(RB), np.float32)
        self.n_ride = self.n_rpt = 0
        self.n_cmesh_pts = 0
        self.grid: dict[str, Any] | None = None
        for k in ("co_vi", "co_vw", "co_ptr", "co_list", "co_inv", "co_r", "co_z", "co_c", "co_ap", "st_of", "st_v", "st_h", "st_inv"):
            self._buf(k, np.zeros(4), np.float32)
        self.n_coarse = self.n_stitch = 0
        self.info = buffer(self.dev, 12 * 128)

    def _metal(self) -> np.ndarray:
        """Per triangle what it yields at (SolidModel.add_metal); zeros for everything that is not metal."""
        m, count = self.m, max(len(self.m.tri), 1)
        out = np.zeros((count, 4), np.float32)
        out[: len(m.tri_m)] = m.tri_m
        self.metal = bool((out[:, 0] > 0).any())
        if self.metal:
            Kernels.get(self.rp, "solid.slang", METAL_ENTRIES)
        return out

    def _locks(self) -> np.ndarray:
        m = self.m
        if len(m.tri_lock) and len(m.tri_lock) < len(m.tri):
            raise ValueError("cloth that locks (chainmail) can't tear")
        return m.tri_lock if len(m.tri_lock) else np.zeros((max(len(m.tri), 1), 2), np.float32)

    def _coarse_nodes(self) -> None:
        """Spread the coarse nodes over the cloth as it is now."""
        ids, w = coarse_weights(self.m, self.positions(), self.coarse)
        k = self.n_coarse = int(ids.max(initial=-1)) + 1
        self._coarse_h = 0.0
        self._dirty = True
        if not k:
            return
        Kernels.get(self.rp, "solid.slang", COARSE_ENTRIES)
        for name, size in (("co_inv", 9 * k * k), ("co_c", 9 * k * k), ("co_r", 3 * k), ("co_z", 3 * k), ("co_ap", 3 * self.m.n * self._coarse_columns())):
            self._buf(name, np.zeros(size), np.float32)
        self._coarse_lists(ids, w)
        of, sets = stitched(self.m)
        self.n_stitch = len(sets)
        for name, a, t in (("st_of", of, np.int32), ("st_v", sets, np.int32), ("st_h", np.zeros(9 * sets.size), np.float32), ("st_inv", np.zeros(9 * STITCH * sets.size), np.float32)):
            self._buf(name, a, t)

    def _coarse_lists(self, ids: np.ndarray, w: np.ndarray) -> None:
        k = self.n_coarse
        at = np.flatnonzero(ids.ravel() >= 0)
        order = at[np.argsort(ids.ravel()[at], kind="stable")]
        self._buf("co_vi", ids, np.int32)
        self._buf("co_vw", w, np.float32)
        self._buf("co_ptr", np.concatenate([[0], np.cumsum(np.bincount(ids.ravel()[at], minlength=k))]), np.int32)
        self._buf("co_list", order, np.int32)

    def coarse_again(self) -> None:
        """The run starts over: so do the coarse nodes and their matrix, or it would not repeat itself."""
        self._coarse_h = -1.0

    def _coarse_read(self) -> tuple[np.ndarray, np.ndarray]:
        ids, w = (fetch(self.dev, self.b[a]).view(t)[: 4 * self.m.n].reshape(-1, 4).copy() for a, t in (("co_vi", np.int32), ("co_vw", np.float32)))
        return ids, w

    def _coarse_start(self, h: float) -> None:
        """The first matrix: the cloth's own stiffness as it lies, before any contact is known."""
        m = self.m
        n, nt, big = m.n, len(m.tri), max(m.n, len(m.tri), len(self.edges), 1)
        rec = self.rp.record()
        if self.cmesh is not None:  # the gradient looks for the body: its tree must be there
            self.cmesh.record_build(rec, self.b["cmesh_pts"], self.b["cmesh_tri"], self.n_cmesh)
        rec.dispatch(self.k["sd_reset_lists"], big, self._push(h, 0, 0, big))
        rec.dispatch(self.k["nt_grad"], n, self._push(h, 0, 0, n))
        rec.dispatch(self.k["nt_tri"], nt, self._push(h, 0, 0, nt))
        rec.end()
        rec.submit()
        self._coarse_matrix(h)
        rec.free()

    def _coarse_misled(self) -> bool:
        """Did the last solve end far from solved? The coarse matrix is then of a cloth that has changed since (a seam shut, a
        layer landed), and keeping it makes the cloth speed up a little more on every substep until its seams burst."""
        return self._left() > self.COARSE_LEFT

    def _left(self) -> float:
        """How far the last solve ended from solved: what a vertex would still move (mass-weighted, metres r.m.s.)."""
        return float(fetch(self.dev, self.b["scal"]).view(np.float32)[12])

    def _knocked(self, r: np.ndarray, h: float) -> bool:
        """Has a loose piece just been thrown off the way it was going (solid.slang RB_CX, RB_C)?"""
        off = r[:, 21:24] - r[:, 14:17]
        turn = np.abs(np.sum(r[:, 24:28] * r[:, 17:21], axis=1))
        spin = 2.0 * np.arccos(np.clip(turn, 0.0, 1.0))
        return bool((np.linalg.norm(off, axis=1) > self.KNOCK * h).any() or (0.02 * spin > self.KNOCK * h).any())

    def _coarse_invert(self, C: np.ndarray, h: float) -> None:
        C = 0.5 * (C + C.T)
        d = np.diag(C).copy()
        d = np.where(d > 0, d, d.max(initial=0.0) or 1.0)  # a node with nothing free to move: its push is 0
        s = 1.0 / np.sqrt(d)
        C = C * s[:, None] * s
        C[np.diag_indices_from(C)] += 1e-5  # areas that hang on nothing
        try:
            np.linalg.cholesky(C)
            inv = np.linalg.inv(C)
        except np.linalg.LinAlgError:  # rounding left it bent the wrong way somewhere: as it is, it would push cloth uphill
            e, V = np.linalg.eigh(C)
            inv = V / np.maximum(e, 1e-5) @ V.T
        self.b["co_inv"].copy_from_numpy((inv * s[:, None] * s).astype(np.float32).ravel())
        self._coarse_h, self._coarse_age = h, 0.0

    def _coarse_columns(self) -> int:
        """How many columns of the coarse matrix are worked out in one go."""
        return max(1, min(3 * self.n_coarse, COARSE_ROWS // max(self.m.n, 1)))

    def _coarse_matrix(self, h: float) -> None:
        """P^T A P with the Hessian the last Newton step left behind."""
        key, n, k = ("coarse", float(h), self.n_coarse), self.m.n, self.n_coarse
        rec = self._recs.get(key)
        if rec is None:
            rec = self.rp.record()
            for c in range(0, 3 * k, some := self._coarse_columns()):
                some = min(some, 3 * k - c)
                rec.dispatch(self.k["nt_co_rows"], n * some, self._push(h, 0, c, n, some))
                rec.dispatch(self.k["nt_co_many"], 64 * k * some, self._push(h, 0, c, n, some))
            rec.end()
            self._recs[key] = rec
        rec.submit()
        self._coarse_invert(fetch(self.dev, self.b["co_c"]).view(np.float32)[: 9 * k * k].reshape(3 * k, 3 * k).astype(float), h)

    def _topology(self) -> None:
        """Make again what goes with which points the triangles join."""
        m = self.m
        self.vadj_ptr, vadj, vkind = adjacency(m)
        self._buf("vadj_ptr", self.vadj_ptr, np.int32)
        self._buf("vadj", vadj, np.int32)
        self._buf("vadj_kind", vkind, np.int32)
        self._buf("tri_lock", self._locks(), np.float32)
        self._buf("tri_m", self._metal(), np.float32)
        for k in ("tri", "tri_p", "hinge", "hinge_p"):
            self._buf(k, getattr(m, k), np.int32 if getattr(m, k).dtype.kind in "iu" else np.float32)
        self.edges, vptr, vedge = edges_of(m.tri, m.n)
        self._buf("edge", self.edges, np.int32)
        self._buf("vedge_ptr", vptr, np.int32)
        self._buf("vedge", vedge, np.int32)
        ne = len(self.edges)
        self._buf("ee_n", np.zeros(ne), np.int32)
        self._buf("ee", np.zeros(ne * self.lists), np.int32)
        if self.smesh is not None:
            self._buf("smesh_tri", m.tri, np.int32)
            self._smesh_built = False
        self._drop_recordings()
        self._dirty = True

    def read_metal(self) -> None:
        """The shapes metal has been bent and stretched to, back into the model."""
        m = self.m
        for k in ("tri_m", "tri_p", "hinge_p"):
            a = getattr(m, k)
            a[...] = self.b[k].to_numpy().view(np.float32)[: a.size].reshape(a.shape)

    def retopo(self, x: np.ndarray, v: np.ndarray, host: np.ndarray, rest: np.ndarray) -> None:
        """The cloth came apart (solid/tear.py): the model's triangles, hinges and masses changed in place, points moved within the
        cloth and new ones took over from ``host``. ``rest``: where ``rest_min`` measures between."""
        before = self.read("vprev")
        self._topology()
        if self.n_coarse:  # a new point moves with its host's nodes
            ids, w = self._coarse_read()
            self._coarse_lists(ids[host], w[host])
        for name, a in (("x", x), ("v", v), ("vprev", before[host]), ("mass", self.m.mass), ("rest", rest)):
            self.b[name].copy_from_numpy(np.array(a, np.float32).ravel())
        self.set_drag(self.m.drag if self.m.drag is not None else np.zeros(self.m.n, np.float32))

    def _write_info(self) -> None:
        m = self.m
        b = self.b
        dummy = b["stat"].device_address
        vals = []
        g = self.grid
        plain = {
            "n": m.n, "n_tri": len(m.tri), "n_edge": len(self.edges), "n_shape": len(self.shapes),
            "n_cmesh": self.n_cmesh, "self_contact": int(self.smesh is not None),
            "gdx": g["dims"][0] if g else 0, "gdy": g["dims"][1] if g else 0, "gdz": g["dims"][2] if g else 0,
            "n_part": self.n_part, "carry": int(self.carry), "lists": self.lists, "n_ride": self.n_ride, "planes": int(self.planes), "n_rpt": self.n_rpt, "n_coarse": self.n_coarse, "n_stitch": self.n_stitch, "gx": m.gravity[0], "gy": m.gravity[1], "gz": m.gravity[2], "h": 0.0,
            "ox": g["origin"][0] if g else 0.0, "oy": g["origin"][1] if g else 0.0,
            "oz": g["origin"][2] if g else 0.0, "grid_dx": g["dx"] if g else 0.0, "radius": m.radius,
            "query": self.query, "contact_k": self.contact_k, "contact_kd": self.contact_kd, "mu": m.mu,
            "eps_u": self.eps_u, "gamma": self.gamma, "grid_drag": self.grid_drag if g else 0.0,
            "avbd_beta": self.avbd_beta, "avbd_alpha": self.avbd_alpha,
            "avbd_gamma": self.avbd_gamma, "rho_max": self.rho_max, "fx_scale": FX_SCALE, "gx_scale": GX_SCALE,
            "rest_min": self.rest_min, "cmesh_mu": self.cmesh_mu, "cmesh_glides": int(self.cmesh_glides), "cmesh_fast": self.cmesh_fast, "done": self._done(), "rest_flat": float(self.rest_flat),
        }
        for name, t in FIELDS:
            if t == "p":
                if name == "smesh":
                    vals.append(self.smesh.info.device_address if self.smesh is not None else dummy)
                elif name == "cmesh":
                    vals.append(self.cmesh.info.device_address if self.cmesh is not None else dummy)
                elif name == "bricks":
                    vals.append(self.bricks.info.device_address if self.bricks is not None else dummy)
                else:
                    vals.append(b[name].device_address)
                continue
            vals.append(plain[name])
        raw = struct.pack(_FMT, *vals)
        self.info.copy_from_numpy(np.frombuffer(raw, np.uint8).copy())

    # -- inputs ----------------------------------------------------------------------------------------------------
    def set_shapes(self, shapes: np.ndarray) -> None:
        """New poses/velocities for the analytic colliders (same count)."""
        s = np.asarray(shapes, np.float32).reshape(-1, SHAPE)
        if len(s) != len(self.shapes):
            raise ValueError("shape count changed")
        self.shapes = s
        if len(s):
            self.b["shape"].copy_from_numpy(np.tile(s, (3, 1)).ravel())

    def replace_shapes(self, shapes: np.ndarray, grids: np.ndarray | None = None) -> None:
        """Other colliders than before: bodies came near or went (``grids``: SolidModel.grids of the modeled ones)."""
        self.shapes = np.asarray(shapes, np.float32).reshape(-1, SHAPE)
        self._buf("shape", np.tile(self.shapes, (3, 1)), np.float32)
        self._buf("react_fx", np.zeros(6 * len(self.shapes)), np.int64)
        if grids is not None:
            self._buf("shape_grid", grids, np.float32)
        self._drop_recordings()
        self._dirty = True

    def set_field_parts(self, bricks, parts: np.ndarray | None) -> None:
        """Field parts (FS4) read from their bricks in the contact solve: ``bricks`` a simkit ``SimBricks``,
        ``parts`` SHAPE floats each (``model.field_part_record``). None or no rows clears them."""
        p = np.zeros((0, SHAPE), np.float32) if parts is None else np.asarray(parts, np.float32).reshape(-1, SHAPE)
        if bricks is None or not len(p):
            if self.n_part:
                self.n_part, self.bricks = 0, None
                self._write_info()
            return
        moved = self.b["part"].size < p.nbytes
        if moved:
            self._buf("part", p.ravel(), np.float32)
        else:
            self.b["part"].copy_from_numpy(p.ravel())
        if moved or bricks is not self.bricks or len(p) != self.n_part:
            self.bricks, self.n_part = bricks, len(p)
            self._write_info()

    def set_collider_mesh(self, points: np.ndarray, tris: np.ndarray | None = None, velocity=None, friction=None) -> None:
        """The body under the cloth (characters, posed bodies, hair volumes): new points every call, a body that
        changes shape included. ``tris`` only when the triangles change (first call), with ``friction`` per point (below 0 or
        None: ``cmesh_mu``)."""
        pts = np.ascontiguousarray(points, np.float32).reshape(-1, 3)
        vel = np.zeros_like(pts) if velocity is None else np.ascontiguousarray(velocity, np.float32).reshape(-1, 3)
        if tris is not None or self.cmesh is None:
            if tris is None:
                raise ValueError("first collider mesh needs its triangles")
            t = np.ascontiguousarray(tris, np.int32).reshape(-1, 3)
            self.cmesh = Mesh(self.rp, len(t))
            self._buf("cmesh_pts", pts, np.float32)
            self._buf("cmesh_tri", t, np.int32)
            self._buf("cmesh_vel", vel, np.float32)
            self._buf("cmesh_fric", np.full(len(pts), -1.0) if friction is None else friction, np.float32)
            self._buf("cmesh_imp", np.zeros(3 * len(pts)), np.int64)
            self.n_cmesh, self.n_cmesh_pts = len(t), len(pts)
            self._cmesh_built = False
            self._drop_recordings()
        else:
            if len(pts) != self.n_cmesh_pts:
                raise ValueError("collider mesh point count changed; pass tris again")
            self.b["cmesh_pts"].copy_from_numpy(pts.ravel())
            self.b["cmesh_vel"].copy_from_numpy(vel.ravel())
        self.cmesh_fast = float(np.sqrt(np.max(np.einsum("ij,ij->i", vel, vel), initial=0.0)))
        self._dirty = True

    def set_kinematic(self, start: np.ndarray, end: np.ndarray) -> None:
        """Where kinematic (mass 0) vertices are at the start and end of the next call (all vertices' rows)."""
        self.b["kin_a"].copy_from_numpy(np.ascontiguousarray(start, np.float32).ravel())
        self.b["kin_b"].copy_from_numpy(np.ascontiguousarray(end, np.float32).ravel())

    def hold(self, points: np.ndarray, v: np.ndarray) -> None:
        """Hold the points marked in ``points`` (n,) where they are now, and no others but those without mass; ``v``: every
        point's velocity from here on. What moves still meets the held ones. A point on a rigid piece that is solved with the cloth
        stays with its piece: held too, it would pull on that no more, and the piece would sink."""
        pin_of = self.b["pin_of"].to_numpy().view(np.int32)[: self.m.n]
        points = points & ~((pin_of < -1) & (pin_of > LET_GO))
        x = self.positions()
        self.set_kinematic(x, x)
        self.b["mass"].copy_from_numpy(np.where(points, 0.0, self.m.mass).astype(np.float32))
        self.asleep, self._dirty = points.copy(), True  # (_done)
        self.write_state(None, v)
        self.coarse_again()

    def set_activation(self, a: np.ndarray) -> None:
        """How hard each muscle pulls, 0..1 per muscle number (``SolidModel.set_fibres``), from the next call on."""
        self.b["act"].copy_from_numpy(np.array(np.broadcast_to(a, (self.n_muscle,)), np.float32))

    def set_swell(self, share: np.ndarray) -> None:
        """How much larger than their own volume each muscle's pieces want to be (a share, per muscle number), from the next
        call on: what holds a muscle squeezed between its neighbours at its volume."""
        self.b["swell"].copy_from_numpy(np.array(np.broadcast_to(share, (self.n_muscle,)), np.float32))

    def set_spring_rest(self, rest: np.ndarray, k: np.ndarray | None = None,
                        damping: np.ndarray | None = None) -> None:
        """New rest lengths for the springs (seams closing while sewing); new stiffness and damping too (snaps shutting and
        opening)."""
        self.m.spring_p[:, 0] = np.asarray(rest, np.float32).reshape(-1)
        if k is not None:
            self.m.spring_p[:, 1] = np.asarray(k, np.float32).reshape(-1)
        if damping is not None:
            self.m.spring_p[:, 2] = np.asarray(damping, np.float32).reshape(-1)
        if len(self.m.spring):
            self.b["spring_p"].copy_from_numpy(np.ascontiguousarray(self.m.spring_p, np.float32).ravel())

    def set_triangle_rest(self, inv: np.ndarray) -> None:
        """New rest shapes (inverse edges in the triangle's plane, (T, 2, 2)): cloth eased from its start into its cut. Weights
        and stiffness stay those of the shape it was built with."""
        self.m.tri_p[:, :4] = np.asarray(inv, np.float32).reshape(-1, 4)
        self.b["tri_p"].copy_from_numpy(np.ascontiguousarray(self.m.tri_p, np.float32).ravel())

    def set_rest(self) -> None:
        """The model's tets and triangles have new rest shapes (``tet_p``, ``tri_p`` changed in place): the next call pulls to them."""
        for k in ("tet_p", "tri_p"):
            if len(getattr(self.m, k)):
                self.b[k].copy_from_numpy(np.ascontiguousarray(getattr(self.m, k), np.float32).ravel())

    def set_locks(self, lock: np.ndarray) -> None:
        """New stretch limits per triangle (Solid.set_lock: size, stiffness; 0 = none)."""
        self.m.tri_lock = np.asarray(lock, np.float32).reshape(-1, 2)
        self.b["tri_lock"].copy_from_numpy(np.ascontiguousarray(self._locks(), np.float32).ravel())

    def set_external_forces(self, f: np.ndarray | None) -> None:
        f = np.zeros((self.m.n, 3), np.float32) if f is None else np.ascontiguousarray(f, np.float32).reshape(-1, 3)
        self.b["fext"].copy_from_numpy(f.ravel())

    def set_drag(self, c: np.ndarray) -> None:
        """Per-vertex linear air drag [N s/m]."""
        self.b["drag"].copy_from_numpy(np.array(np.broadcast_to(c, (self.m.n,)), np.float32))  # writable copy

    def set_air(self, u: np.ndarray | None, c: np.ndarray) -> None:
        """How much of each vertex's drag [N s/m] is a sheet's in air moving at ``u`` (None: still): along the sheet a tenth of
        it acts. The drag's pull towards moving air, ``c u``, is an outside force (``set_external_forces``)."""
        a = np.zeros((self.m.n, 8), np.float32)
        a[:, 3] = c
        if u is not None:
            a[:, :3] = u
        self.b["air"].copy_from_numpy(a.ravel())
        if bool(np.any(c)) != self.sheet_air:
            self.sheet_air = not self.sheet_air
            self._drop_recordings()

    def set_pin_targets(self, targets: np.ndarray) -> None:
        self.pin_p[:, :3] = np.asarray(targets, np.float32).reshape(-1, 3)
        if len(self.pin_p):
            self.b["pin_p"].copy_from_numpy(self.pin_p.ravel())

    def set_pins_on(self, on: np.ndarray, let_go: np.ndarray | None = None) -> None:
        """Which pins hold (all do from the start), and which vertices their rigid piece lets go for good (it was
        ``set_riders`` that held them). Where two pins that hold share a vertex, the later one has it. A pin that starts
        to hold starts without the push it ended on."""
        on = np.asarray(on, bool)
        start = on & ~self.pins_on
        self.pins_on = on.copy()
        if let_go is not None and len(let_go):
            ride = self.b["ride"].to_numpy().view(np.float32).reshape(-1, RIDE).copy()
            ride[np.isin(ride[:, 1].astype(np.int64), let_go), 1] = -1.0  # a point of the piece's surface from now on
            self.b["ride"].copy_from_numpy(ride.ravel())
        pin_of = self.b["pin_of"].to_numpy().view(np.int32)[: self.m.n].copy()
        pin_of[pin_of > -1] = -1
        if let_go is not None:
            pin_of[np.asarray(let_go, np.int64)] += LET_GO
        free = (pin_of == -1) | (pin_of <= LET_GO)
        for q in np.flatnonzero(on):
            v = int(self.pin_p[q, 4])
            if free[v]:
                pin_of[v] = q
        self.b["pin_of"].copy_from_numpy(pin_of)
        if start.any():
            pd = self.b["pin_d"].to_numpy().view(np.float32).reshape(-1, 4).copy()
            pd[:len(on)][start, :3], pd[:len(on)][start, 3] = 0.0, self.pin_p[start, 5]
            self.b["pin_d"].copy_from_numpy(pd.ravel())

    def set_riders(self, counts, body: np.ndarray, vertex: np.ndarray, local: np.ndarray) -> None:
        """Rigid pieces solved together with the cloth (solid.slang "Rigid pieces"): rider ``i`` is the point ``local[i]``
        (from the centre of mass, in the piece's frame) of piece ``body[i]`` (sorted), and holds cloth vertex
        ``vertex[i]`` there; -1 is a point of the piece's surface that meets the colliders. ``counts``: riders per
        piece. A held vertex loses its pin."""
        Kernels.get(self.rp, "solid.slang", RIDE_ENTRIES)
        rows = np.zeros((max(len(body), 1), RIDE), np.float32)
        rows[:len(body), 0], rows[:len(body), 1], rows[:len(body), 2:5] = body, vertex, local
        self._buf("ride", rows, np.float32)
        self._buf("rb", np.zeros((max(len(counts), 1), RB)), np.float32)
        self._buf("touch", np.zeros((self.m.n, TOUCH)), np.float32)
        self.n_ride, self.n_rpt = len(counts), len(body)
        pin_of = self.b["pin_of"].to_numpy().view(np.int32)[: self.m.n].copy()
        pin_of[pin_of < -1] = -1  # what other pieces held before
        held = np.asarray(vertex) >= 0
        pin_of[np.asarray(vertex)[held]] = -2 - np.asarray(body)[held]
        self.b["pin_of"].copy_from_numpy(pin_of)
        self._drop_recordings()
        self._dirty = True

    def rider_pull(self) -> np.ndarray:
        """(riders, 3) [N]: how hard the cloth pulled its piece at each held vertex in the last substep."""
        return self.b["ride"].to_numpy().view(np.float32).reshape(-1, RIDE)[: self.n_rpt, 17:20].astype(float)

    def set_grid(self, origin, dx: float, dims, velocity: np.ndarray, drag: float) -> None:
        """A coupled fluid's node velocities (dims x, y, z; x fastest): drag towards them, the opposite impulse
        collects in ``grid_impulse()``."""
        dims = tuple(int(d) for d in dims)
        vel = np.ascontiguousarray(velocity, np.float32).reshape(-1, 3)
        if self.grid is None or self.grid["dims"] != dims:
            self._buf("grid_v", vel, np.float32)
            self._buf("grid_imp", np.zeros(3 * len(vel)), np.int64)
            self._drop_recordings()
        else:
            self.b["grid_v"].copy_from_numpy(vel.ravel())
        self.grid = {"origin": tuple(float(o) for o in origin), "dx": float(dx), "dims": dims}
        self.grid_drag = float(drag)
        self._dirty = True

    # -- checkpoints (core/checkpoint.py) ----------------------------------------------------------------------------
    def before_checkpoint(self) -> None:
        """Copy every GPU buffer into one numpy array the checkpoint keeps: positions, velocities, the AVBD duals and
        warm starts all carry from substep to substep, so a resumed run is bit for bit the one that never stopped.
        One array and a flat index (name, size, ...), since buffers made on the first step (the contact grid) are
        not in a freshly built core, which a checkpoint path per buffer would need."""
        raws = [(name, np.asarray(fetch(self.dev, buf), np.uint8).ravel()) for name, buf in self.b.items() if name not in REBUILT]
        self.ckpt = np.concatenate([r for _, r in raws]) if raws else np.zeros(0, np.uint8)
        self.ckpt_index = [x for name, r in raws for x in (name, int(r.nbytes))]

    def after_restore(self) -> None:
        """Write the checkpoint's buffers back (a new buffer where the size changed) and rebuild what points at them."""
        level = self.n_coarse, self.n_stitch, self._coarse_h, self._coarse_age
        if self.tears:  # the model's triangles are the checkpoint's now
            self._topology()
        self.n_coarse, self.n_stitch, self._coarse_h, self._coarse_age = level  # its nodes and matrix are among the buffers below
        if self.n_coarse:
            Kernels.get(self.rp, "solid.slang", COARSE_ENTRIES)
            self._buf("co_ap", np.zeros(3 * self.m.n * self._coarse_columns()), np.float32)
        if self.n_ride:
            Kernels.get(self.rp, "solid.slang", RIDE_ENTRIES)
        index = list(getattr(self, "ckpt_index", []))
        blob = np.ascontiguousarray(getattr(self, "ckpt", np.zeros(0, np.uint8)), np.uint8).ravel()
        off = 0
        for name, n in zip(index[0::2], index[1::2], strict=True):
            raw = blob[off:off + int(n)].copy()
            off += int(n)
            if name in REBUILT:  # a checkpoint from before they were left out
                continue
            buf = self.b.get(name)
            if buf is not None and buf.size == raw.nbytes:
                buf.copy_from_numpy(raw)
            else:
                self.b[name] = buffer(self.dev, max(16, raw.nbytes), raw if raw.size else None)
        self._make_lists()  # as long as they had grown: what they hold is found again before it is used
        self._drop_recordings()
        self._dirty = True

    # -- stepping ---------------------------------------------------------------------------------------------------
    def _drop_recordings(self) -> None:
        for r in self._recs.values():
            r.free()
        self._recs.clear()
        self._sizes.clear()

    @property
    def planes(self) -> bool:
        return self.slide or self.n_ride > 0

    def _push(self, h: float, sub: int, off: int, count: int, it: int = 0, omega: float = 1.0) -> bytes:
        return _PUSH.pack(self.info.device_address, float(h), int(sub), int(off), int(count), int(it), float(omega))

    def _recording(self, substeps: int, h: float, piece: str = "all"):
        """The commands of these substeps. ``piece``: one substep in pieces, "open" (up to where its solve would end), "more" (two
        more Newton steps, as often as they are needed) and "close"."""
        key = (piece, substeps, float(h), self.newton_steps, self.cg_iterations, self.redetect,
               self.part, self.n_ride, self.n_coarse, self.planes, self.advance, self.cmesh_glides and self.cmesh_fast > 0.0,
               bool(self.cmesh is not None and not self._cmesh_built),
               bool(self.smesh is not None and not self._smesh_built))
        rec = self._recs.get(key)
        if rec is not None:
            return rec, key
        m = self.m
        n, nt, ne = m.n, len(m.tri), len(self.edges)
        nsp, npin = len(m.spring), len(m.pins)
        rec = self.rp.record()
        if piece == "more":
            for it in range(2):
                self._record_redetect(rec, h, 0, n, nt, ne)
                self._record_newton(rec, h, 0, n)
                if nsp + npin:
                    rec.dispatch(self.k["sd_duals"], nsp + npin, self._push(h, 0, nsp, nsp + npin, self.newton_steps + it))
        if piece in ("more", "close"):
            if piece == "close":
                self._record_close(rec, h, 0, n)
            rec.end()
            self._recs[key] = rec
            return rec, key
        glides = self.cmesh is not None and self.cmesh_glides and self.cmesh_fast > 0.0
        if glides:
            rec.dispatch(self.k["sd_body_on"], self.n_cmesh_pts, self._push(h, 0, 0, self.n_cmesh_pts))
        if self.cmesh is not None:
            if self._cmesh_built:
                self.cmesh.record_refit(rec)
            else:
                self.cmesh.record_build(rec, self.b["cmesh_pts"], self.b["cmesh_tri"], self.n_cmesh)
        for s in range(substeps):
            if glides and s:
                rec.dispatch(self.k["sd_body_on"], self.n_cmesh_pts, self._push(h, s, 0, self.n_cmesh_pts))
                self.cmesh.record_refit(rec)
            if nsp + npin:
                rec.dispatch(self.k["sd_duals_begin"], nsp + npin, self._push(h, s, nsp, nsp + npin))
            if self.sheet_air:
                rec.dispatch(self.k["sd_air"], n, self._push(h, s, 0, n))
            rec.dispatch(self.k["sd_begin"], n, self._push(h, s, 0, n))
            if self.planes:
                rec.dispatch(self.k["sd_advance"], n, self._push(h, s, 0, n, 0))
                rec.dispatch(self.k["sd_recentre"], n, self._push(h, s, 0, n, 1))
            if self.smesh is not None:
                part = self.part if self.carry else 0
                if part:
                    rec.dispatch(self.k["sd_part"], n, self._push(h, s, 0, n, 0))
                if self._smesh_built or s > 0:
                    self.smesh.record_refit(rec)
                else:
                    self.smesh.record_build(rec, self.b["xd" if self.carry or self.planes else "xs"], self.b["smesh_tri"], nt)
                if part:
                    for _ in range(part):
                        rec.dispatch(self.k["sd_part"], n, self._push(h, s, 0, n, 1))
                        rec.dispatch(self.k["sd_part"], n, self._push(h, s, 0, n, 2))
                    rec.dispatch(self.k["sd_part"], n, self._push(h, s, 0, n, 3))
                    self.smesh.record_refit(rec)
            self._record_detect(rec, h, s, n, nt, ne)
            if self.planes:
                for a in range(1 + (self.advance if self.smesh is not None or self.cmesh is not None else 0)):
                    if a:
                        self._record_redetect(rec, h, s, n, nt, ne)
                    rec.dispatch(self.k["sd_advance"], n, self._push(h, s, 0, n, 1))
                    if self.n_ride:
                        rec.dispatch(self.k["nt_ride_move"], 64 * self.n_ride, self._push(h, s, 0, self.n_ride, -1))
                        rec.dispatch(self.k["nt_ride_place"], self.n_rpt, self._push(h, s, 0, self.n_rpt))
                        self._record_ride_shapes(rec, h, s, 1)
            for it in range(self.newton_steps):
                if (it and self.redetect and self.carry or self.planes) and (self.smesh is not None or self.cmesh is not None):
                    self._record_redetect(rec, h, s, n, nt, ne)
                self._record_newton(rec, h, s, n)
                if nsp + npin:
                    rec.dispatch(self.k["sd_duals"], nsp + npin, self._push(h, s, nsp, nsp + npin, it))
            if piece == "all":
                self._record_close(rec, h, s, n)
        rec.end()
        self._recs[key] = rec
        return rec, key

    def _record_close(self, rec, h: float, s: int, n: int) -> None:
        rec.dispatch(self.k["sd_react"], n, self._push(h, s, 0, n))
        rec.dispatch(self.k["sd_end"], n, self._push(h, s, 0, n))
        if self.metal:
            nt, nh = len(self.m.tri), len(self.m.hinge)
            rec.dispatch(self.k["sd_yield"], nt, self._push(h, s, 0, nt, 0))
            if nh:
                rec.dispatch(self.k["sd_yield"], nh, self._push(h, s, 0, nh, 1))

    def _record_redetect(self, rec, h: float, s: int, n: int, nt: int, ne: int) -> None:
        """Contacts and bounds again, round where the solve has got to."""
        rec.dispatch(self.k["sd_recentre"], n, self._push(h, s, 0, n))
        if self.smesh is not None:
            self.smesh.record_refit(rec)
        self._record_detect(rec, h, s, n, nt, ne, 1)

    def _record_detect(self, rec, h: float, s: int, n: int, nt: int, ne: int, again: int = 0) -> None:
        big = max(n, nt, ne, 1)
        rec.dispatch(self.k["sd_reset_lists"], big, self._push(h, s, 0, big, again))
        rec.dispatch(self.k["sd_detect"], n, self._push(h, s, 0, n))
        if self.smesh is not None and ne:
            rec.dispatch(self.k["sd_detect_edges"], ne, self._push(h, s, 0, ne))
        if self.smesh is not None and self.planes:
            rec.dispatch(self.k["sd_detect_tris"], nt, self._push(h, s, 0, nt))
        rec.dispatch(self.k["sd_sort"], max(n, nt), self._push(h, s, 0, max(n, nt)))

    def _record_ride_shapes(self, rec, h: float, s: int, it: int) -> None:
        """The shapes of the pieces solved with the cloth go where those are now (``it`` 0: a Newton step starts there)."""
        if self.n_ride and len(self.shapes):
            rec.dispatch(self.k["nt_ride_shapes"], len(self.shapes), self._push(h, s, 0, len(self.shapes), it))

    def _done(self) -> float:
        """``near`` as the bound on h^2 r.z the shader checks. r.z is about the error's energy, and no less than its mass part, m e^2 / h^2.
        Counted with a light vertex's mass, or thin cloth in a pile of heavy would stop far off."""
        free = self.m.mass[(self.m.mass > 0) & ~self.asleep] if len(self.asleep) == self.m.n else self.m.mass[self.m.mass > 0]
        return float(self.near**2 * len(free) * np.percentile(free, 10)) if len(free) else 0.0

    def _go(self, k, threads: int) -> int:
        """The row of ``go`` that holds this dispatch's group counts."""
        groups = max(1, -(-int(threads) // k.group[0]))
        size = min(groups, MAX_GROUPS_X), -(-groups // MAX_GROUPS_X)
        row = self._sizes.setdefault(size, len(self._sizes))
        if row >= GO:
            raise ValueError("too many sizes of dispatch in a Newton step")
        return row

    def _record_newton(self, rec, h: float, s: int, n: int) -> None:
        """One Gauss-Newton step: gradient + block preconditioner, at most ``cg_iterations`` of PCG, truncated update. Rounds and trials that are no
        longer needed cost next to nothing: the shader sets their dispatches to no groups (``go``)."""
        k = self.k
        nb, nr = self.n_ride, self.n_rpt  # rigid pieces in the same solve, and the points on them

        def do(name, threads, count, it=0, omega=1.0, barrier=True, part=None):
            """``part``: 0 = in a round of the linear solve, 1 = in a trial of the line search."""
            push = self._push(h, s, 0, count, it, omega)
            if part is None:
                rec.dispatch(k[name], threads, push, barrier=barrier)
            else:
                rec.dispatch_indirect(k[name], self.b["go"], 12 * (GO * part + self._go(k[name], threads)), push, barrier=barrier)

        def ride(name, threads, count, it=0, omega=1.0, part=None):
            if nb:
                do(name, threads, count, it, omega, part=part)

        self._record_ride_shapes(rec, h, s, 0)
        rec.dispatch(k["nt_grad"], n, self._push(h, s, 0, n))
        if len(self.m.tri):
            rec.dispatch(k["nt_tri"], len(self.m.tri), self._push(h, s, 0, len(self.m.tri)))
        nc = self.n_coarse
        if nc and self.n_stitch:
            do("nt_stitch", self.n_stitch, self.n_stitch)

        def coarse(it):
            if nc:
                part = 0 if it else None
                do("nt_co_sum", 64 * nc, nc, part=part)
                do("nt_co_solve", 3 * nc, 3 * nc, part=part)
                do("nt_co_add", n, n, it, part=part)

        coarse(0)
        ride("nt_ride_points", nr, nr)
        ride("nt_ride_grad", 64 * nb, nb)
        ride("nt_ride_spread", nr, nr)
        rec.dispatch(k["nt_sum"], 1, self._push(h, s, 0, n, 0))
        for _ in range(self.cg_iterations):
            do("nt_matvec", n, n, part=0)
            ride("nt_ride_points", nr, nr, 1, part=0)
            ride("nt_ride_matvec", 64 * nb, nb, part=0)
            do("nt_sum", 1, n, 1, part=0)
            do("nt_update", n, n, barrier=not nb, part=0)
            ride("nt_ride_update", nb, nb, part=0)
            coarse(1)
            do("nt_sum", 1, n, 2, part=0)
            do("nt_dir", n, n, barrier=not nb, part=0)
            ride("nt_ride_update", nb, nb, 1, part=0)
            ride("nt_ride_spread", nr, nr, part=0)
        if nc or nb:
            rec.dispatch(k["nt_left"], n, self._push(h, s, 0, n))
            rec.dispatch(k["nt_sum"], 1, self._push(h, s, 0, n, 5))
        # backtracking line search on the incremental potential (first trial that does not raise it; 0 = stay)
        rec.dispatch(k["nt_sum"], 1, self._push(h, s, 0, n, 3))
        for j, a in enumerate(self.LINE_SEARCH):
            do("nt_trial", n, n, j, a, part=1)
            ride("nt_ride_move", 64 * nb, nb, j, a, part=1)
            ride("nt_ride_place", nr, nr, j, part=1)
            if nb and len(self.shapes):
                do("nt_ride_shapes", len(self.shapes), len(self.shapes), 1, part=1)
            do("nt_energy", n, n, 1, barrier=not nb, part=1)
            ride("nt_ride_energy", 64 * nb, nb, part=1)
            do("nt_sum", 1, n, 4, part=1)
        full = np.zeros((3 * GO, 3), np.uint32)
        full[:, 2] = 1
        for size, row in self._sizes.items():
            full[2 * GO + row, :2] = size
        self.b["go"].copy_from_numpy(full.ravel())

    def _longer_lists(self) -> None:
        """What a full list leaves out is only held back by its bounds, with no push: pressed on, it creeps closer until rounding
        lets it through. So once a list was too short, all get longer."""
        want = int(fetch(self.dev, self.b["stat"]).view(np.uint32)[0])
        if want <= self.lists or self.lists >= MOST_LISTED:
            return
        self.lists = min(8 * -(-5 * want // 32), MOST_LISTED)  # a quarter more, in eights
        self._make_lists()
        self._drop_recordings()
        self._dirty = True

    def _make_lists(self) -> None:
        for k, count in (("vt", self.m.n), ("tv", len(self.m.tri)), ("ee", len(self.edges))):
            self._buf(k, np.zeros(count * self.lists), np.int32)

    def step(self, dt: float, substeps: int = 1) -> None:
        """Advance ``dt`` in ``substeps`` equal substeps (kinematic vertices move kin_a -> kin_b over the call)."""
        if substeps > 64:
            raise ValueError("at most 64 substeps per call")
        h = dt / substeps
        self._listed += dt
        if self._listed >= LOOK_EVERY and self.smesh is not None:
            self._longer_lists()
            self._listed = 0.0
        if self._fresh:
            self._fresh = False
            v = self.read("v")
            self.b["vprev"].copy_from_numpy((v - np.asarray(self.m.gravity, np.float32) * h * self.gravity_on).ravel())
        sub = np.zeros((64, 4), np.float32)
        sub[:substeps, 0] = (np.arange(substeps) + 1) / substeps
        sub[:, 1] = self.gravity_on
        sub[:, 2] = self.friction_scale
        self.b["sub"].copy_from_numpy(sub.ravel())
        coarse = self.coarse > 0 and not self.carry
        if coarse and (self._coarse_h == -1.0 or not self.n_coarse and self._coarse_h == 0.0):
            self._drop_recordings()
            self._coarse_nodes()
            if not self.n_coarse:
                self._coarse_h = 1.0  # nothing to move: don't look again
        if self._dirty:
            self._write_info()
            self._dirty = False
        coarse = coarse and self.n_coarse > 0
        if coarse and self._coarse_h == 0.0:
            self._coarse_start(h)
        knocks = self.n_ride > 0 and substeps == 1
        rec, key = self._recording(substeps, h, "open" if knocks else "all")
        rec.submit()
        if knocks:
            # a piece that takes a knock (a ring landing, a prong hitting its buckle) needs more Newton steps in that substep:
            # stopped early, it is thrown off sideways with the cloth that holds it
            was = None
            for _ in range(self.KNOCK_ROUNDS):
                now = fetch(self.dev, self.b["rb"]).view(np.float32).reshape(-1, 128)[: self.n_ride].copy()
                if not self._knocked(now, h) or (was is not None and np.abs(now[:, 21:28] - was[:, 21:28]).max() < self.KNOCK_LEFT):
                    break  # (no knock, or the last steps didn't move the pieces any more)
                was = now
                self._recording(1, h, "more")[0].submit()
            self._recording(1, h, "close")[0].submit()
        self._coarse_age += dt
        if coarse and (self._coarse_age >= self.coarse_every or abs(h / self._coarse_h - 1) > 0.2 or self._coarse_misled()):
            # now, while the contacts are at hand
            self._coarse_matrix(h)
        first = key[-2] or key[-1]
        if first:  # BVHs built: later calls refit
            if self.cmesh is not None:
                self._cmesh_built = True
            if self.smesh is not None:
                self._smesh_built = True
            self._recs.pop(key)
            rec.free()

    def touch(self) -> None:
        """Settings changed: write them before the next step."""
        self._dirty = True

    # -- results ----------------------------------------------------------------------------------------------------
    def read(self, name: str) -> np.ndarray:
        n = self.m.n
        return fetch(self.dev, self.b[name]).view(np.float32)[: 3 * n].reshape(n, 3).copy()

    def positions(self) -> np.ndarray:
        return self.read("x")

    def velocities(self) -> np.ndarray:
        return self.read("v")

    def write_state(self, x: np.ndarray | None = None, v: np.ndarray | None = None) -> None:
        if x is not None:
            self.b["x"].copy_from_numpy(np.ascontiguousarray(x, np.float32).ravel())
        if v is not None:
            vv = np.ascontiguousarray(v, np.float32).ravel()
            self.b["v"].copy_from_numpy(vv)
            self.b["vprev"].copy_from_numpy(vv)
            self._fresh = True

    def _take(self, name: str, count: int, scale: float) -> np.ndarray:
        raw = fetch(self.dev, self.b[name]).view(np.int64)[:count].copy()
        self.b[name].copy_from_numpy(np.zeros(max(count, 2), np.int64))
        return raw.astype(np.float64) / scale

    def shape_impulses(self) -> np.ndarray:
        """(shapes, 6): impulse and angular impulse (about each shape's centre) the solid gave each two-way
        collider since the last call; resets."""
        k = len(self.shapes)
        return self._take("react_fx", 6 * k, FX_SCALE).reshape(k, 6) if k else np.zeros((0, 6))

    def vertex_shape_impulses(self) -> tuple[np.ndarray, np.ndarray]:
        """Per vertex: the impulse it gave two-way shapes since the last call (n, 3) and which shape (n,; -1 none,
        the last one it touched); resets."""
        n = self.m.n
        raw = fetch(self.dev, self.b["react_v"]).view(np.float32)[: 4 * n].reshape(n, 4).copy()
        self.b["react_v"].copy_from_numpy(np.zeros(4 * max(n, 1), np.float32))
        return raw[:, :3].astype(np.float64), raw[:, 3].astype(np.int64) - 1

    def body_impulses(self) -> np.ndarray:
        """(collider mesh points, 3): impulse the solid gave each body vertex since the last call; resets."""
        k = self.n_cmesh_pts
        return self._take("cmesh_imp", 3 * k, FX_SCALE).reshape(k, 3) if k else np.zeros((0, 3))

    def grid_impulse(self) -> np.ndarray:
        """(nodes, 3): momentum the solid gave the coupled grid since the last call; resets."""
        if self.grid is None:
            return np.zeros((0, 3))
        k = int(np.prod(self.grid["dims"]))
        return self._take("grid_imp", 3 * k, GX_SCALE).reshape(k, 3)

    def close(self) -> None:
        self._drop_recordings()
        self.rp.close()
