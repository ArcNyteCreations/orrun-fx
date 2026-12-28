# SPDX-License-Identifier: GPL-3.0-or-later
"""The "metal" solver: thin metal sheets that dent, fold and tear out of their welds (docs/DESTRUCTION.md, D4).

The sheets are solved by the app's one solid solver (orrunfx.solid, SolidModel.add_metal). A rigid body near a sheet is
solved together with it: this solver moves its own copy of the body through the sync step, and hands back what the sheet
changed about its flight, which the body's own solver adds at once (ForceBatch.shift). Pushed back a step later instead,
as cloth does it, a ram on a plate is given more than it brought and flies off.

Metal that only bends needs few small steps, for each is solved to the end. Stopping a ram takes a few thousandths of a
second, and steps longer than that swallow the energy that should bend the metal, so they get short while something hits.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from typing import Any

import numpy as np
import warp as wp
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..coupling.interfaces import BoxColliders, ForceBatch, moving_near
from ..destruction.sheets import SHEETS, plate_mesh, sheet_material
from ..scene.scene import MetalSheet, Scene
from ..solid.model import quat_matrix
from .metal_bolts import anchored, own_body, plan

SUBSTEPS = 8  # a frame, for sheets that nothing hits (fewer than the handovers: they skip some)
HIT_STEPS = 96  # a frame, while something does
HIT_SPEED = 0.3  # m/s: slower than this, a body is set down, not thrown
NEWTON, ROUNDS, COARSE = 4, 60, 64  # per small step; coarse nodes carry a bend along a long blade
CONTACT = 1.0e6  # N/m; the dent does not depend on it (docs/plans/metal-on-the-solver.md)
WELD = 2.0e-4  # m a weld that can let go gives before it does
HOLD_REACH = 0.03  # m from a solid that a held point still belongs to it
HIT_WAY = 0.005  # m a fast body may move in one small step where metal can tear: it rips under the edge of what hits it
GRID_POINTS = 100_000  # at most about this many in one solid's distance grid
MOST_PIECES = 48  # bodies solved together with the sheets at once; the nearest ones
SCRAP = 12  # triangles: smaller torn off parts are crumbs: still there, but neither drawn nor counted
SPARE = 1.0  # points a sheet that can tear has in store, as a share of its own
ASIDE = (0.0, 0.0, 1.0e4)  # where they wait
EDGES = ("left", "right", "top", "bottom")
MAX_VERTICES = 40_000


def welded_edges(spec: str) -> set[str]:
    if spec is not None and not isinstance(spec, str):
        raise ValueError(f"welded must be text (all, none or {', '.join(EDGES)}), got {spec!r}")
    s = (spec or "none").replace(" ", "").lower()
    if s in ("", "none"):
        return set()
    if s == "all":
        return set(EDGES)
    out = set(s.split(","))
    bad = out - set(EDGES)
    if bad:
        raise ValueError(f"welded: unknown edge(s) {sorted(bad)}; use all, none or {', '.join(EDGES)}")
    return out


def check_sheet(m: MetalSheet) -> None:
    if not 0 <= m.tear <= 100 or not 0 <= m.tear_size <= 1:
        raise ValueError(f"metal sheet {m.name!r}: tear must be from 0 to 100 and tear_size from 0 to 1 m")
    if m.material not in SHEETS:
        raise ValueError(f"metal sheet {m.name!r}: material must be one of {sorted(SHEETS)}")
    if m.shape not in ("plate", "mesh"):
        raise ValueError(f"metal sheet {m.name!r}: shape must be plate or mesh")
    if m.shape == "mesh":
        v = np.asarray(m.points, float).reshape(-1, 3)
        f = np.asarray(m.triangles, np.int64).reshape(-1, 3)
        if len(v) < 3 or len(f) < 1 or f.min() < 0 or f.max() >= len(v) or not np.isfinite(v).all():
            raise ValueError(f"metal sheet {m.name!r}: a mesh sheet needs points and triangles that name them")
        if len(v) > MAX_VERTICES:
            raise ValueError(f"metal sheet {m.name!r} has {len(v):,} vertices; the limit is {MAX_VERTICES:,}")
        if any(not 0 <= int(i) < len(v) for i in m.weld_points):
            raise ValueError(f"metal sheet {m.name!r}: a weld point names a vertex that does not exist")
        if not 1e-4 <= m.thickness <= 0.05:
            raise ValueError(f"metal sheet {m.name!r}: thickness must be 0.1 mm to 5 cm")
        if m.weld_strength < 0:
            raise ValueError(f"metal sheet {m.name!r}: weld_strength can't be negative")
        return
    w, h = m.size
    if not (w > 0 and h > 0):
        raise ValueError(f"metal sheet {m.name!r}: size must be positive")
    if not 1e-4 <= m.thickness <= 0.05:
        raise ValueError(f"metal sheet {m.name!r}: thickness must be 0.1 mm to 5 cm")
    if not 0.005 <= m.resolution <= max(w, h):
        raise ValueError(f"metal sheet {m.name!r}: resolution must be 5 mm to the sheet's size")
    side = fineness(m)
    n = (math.ceil(w / side) + 1) * (math.ceil(h / side) + 1)
    if n > MAX_VERTICES:
        raise ValueError(f"metal sheet {m.name!r} would have {n:,} vertices; the limit is {MAX_VERTICES:,}"
                         " (raise resolution, or tear_size)")
    if m.weld_strength < 0:
        raise ValueError(f"metal sheet {m.name!r}: weld_strength can't be negative")
    welded_edges(m.welded)


def rip_share(thickness: float, side: float) -> float:
    """The share of the metal's tearing stretch at which triangles ``side`` across rip. Metal thins and gives in a band about as
    narrow as it is thick; a triangle many times wider has hardly stretched by then, and one that waited for the full stretch
    would take up many times the work a rip takes. As ship collision analysis has it (Germanischer Lloyd's rupture strain for
    shell elements, 0.056 + 0.54 thickness / side), as a share of the quarter that mild steel stretches."""
    return min(1.0, (0.056 + 0.54 * thickness / side) / 0.25)


def _rotation(deg) -> np.ndarray:
    """Matrix for XYZ Euler angles in degrees (X applied first), as the other objects use."""
    rx, ry, rz = (math.radians(a) for a in deg)
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    X = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Z @ Y @ X


def fineness(m: MetalSheet) -> float:
    """The side of a sheet's triangles [m]: one that can tear is as fine from the start as its cracks are to be, or, where the
    sheet is large and nobody asked for a size, as fine as MAX_VERTICES allows."""
    if m.tear <= 0:
        return m.resolution
    if m.tear_size:
        return min(m.resolution, m.tear_size)
    side, (w, h) = 0.25 * m.resolution, m.size
    while side < m.resolution and (math.ceil(w / side) + 1) * (math.ceil(h / side) + 1) > MAX_VERTICES:
        side *= 1.02
    return min(side, m.resolution)


def sheet_mesh(m: MetalSheet) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """World vertices, triangles and welded vertex ids. A welded edge clamps its two outer rows of vertices:
    one row alone only pins the edge and it bends like a hinge there."""
    if m.shape == "mesh":
        v = np.asarray(m.points, float).reshape(-1, 3)
        world = v @ _rotation(m.rotation).T + np.asarray(m.position, float)
        return world, np.asarray(m.triangles, np.int64).reshape(-1, 3), np.asarray(m.weld_points, np.int64)
    w, h = m.size
    m = replace(m, resolution=fineness(m))
    v, f = plate_mesh(w, h, m.resolution)
    edges = welded_edges(m.welded)
    nx = max(2, int(math.ceil(w / m.resolution)))
    ny = max(2, int(math.ceil(h / m.resolution)))
    band = 1.01 * max(w / nx, h / ny)
    mask = np.zeros(len(v), bool)
    if "left" in edges:
        mask |= v[:, 0] <= -w / 2 + band
    if "right" in edges:
        mask |= v[:, 0] >= w / 2 - band
    if "bottom" in edges:
        mask |= v[:, 1] <= -h / 2 + band
    if "top" in edges:
        mask |= v[:, 1] >= h / 2 - band
    world = v @ _rotation(m.rotation).T + np.asarray(m.position, float)
    return world, f, np.nonzero(mask)[0]


class MetalSheetSolver:
    SLEEP_SPEED = 1.0e-3  # m/s: every vertex slower than this counts as still
    QUIET_TIME = 0.5  # s

    max_dt: float | None = None  # its longest step [s] (coupling/scheduler.py)

    def __init__(self, name: str = "metal", substeps: int = SUBSTEPS):
        self.name = name
        self.substeps = substeps
        self.sheets: list[MetalSheet] = []
        self.core: Any = None  # SolidCore, once there are sheets
        self._x0: Any = None  # where the bodies start, once they are known
        self._q0: Any = None
        self.kept = ""  # (before_checkpoint)

    def build(self, scene: Scene, device: str) -> None:
        from ..destruction.build import floor_height
        from ..solid.model import S_PLANE, SolidModel, shape_record
        from ..solid.tear import Part, Tears

        self.device = device
        self.sheets = [m for m in scene.metal_sheets if m.solver == self.name]
        self.gravity = np.asarray(scene.settings.gravity, float)
        m: Any = SolidModel(np.zeros((0, 3)), np.zeros(0), self_contact=False, gravity=tuple(self.gravity), mu=0.4)
        self.ranges: dict[str, tuple[int, int, int, int]] = {}  # name -> first point, points, first triangle, triangles
        self.folds: dict[str, tuple[int, int]] = {}
        self.faces: dict[str, np.ndarray] = {}
        self.welds: dict[str, np.ndarray] = {}
        radii, still, pins, limit, parts, density, wide = [], [], [], [], [], [], {}
        for s in self.sheets:
            check_sheet(s)
            v, f, welds = sheet_mesh(s)
            made = len(v)
            spare = int(SPARE * made) if s.tear > 0 else 0  # points for where it comes apart
            v = np.concatenate([v, np.tile(ASIDE, (spare, 1))])
            mat, first, folds = sheet_material(s.material), len(m.tri), len(m.hinge)
            start = m.add_metal(v, f, s.thickness, mat.density, mat.youngs, mat.poisson, mat.yield_stress, mat.ultimate, mat.tear_strain)
            m.v[start:] = s.velocity
            self.ranges[s.name] = start, made, first, len(f)
            density += [mat.density * s.thickness] * len(f)
            side = wide[s.name] = float(np.linalg.norm(v[f[:, 0]] - v[f[:, 1]], axis=1).mean())
            if spare:
                parts.append(Part(s.name, start, made, spare, s.tear * mat.tear_strain * rip_share(s.thickness, side), side))
            self.folds[s.name] = folds, len(m.hinge) - folds
            self.faces[s.name] = f
            self.welds[s.name] = welds + start
            if s.weld_strength > 0:  # a weld that can let go is a stiff spring: how far it gives is how hard it is pulled
                spacing = fineness(s) if s.shape == "plate" else side
                for i in welds + start:
                    m.add_pin(int(i), k=s.weld_strength * spacing / WELD)
                limit += [s.weld_strength * spacing] * len(welds)
                pins += list(welds + start)
            else:
                still.append(welds + start)
            radii.append(np.full(len(v), 0.5 * s.thickness, np.float32))
        stiff = [f / WELD for f in limit]
        self.bolts = plan(scene, {n: m.x[a : a + c].astype(float) for n, (a, c, _, _) in self.ranges.items()},
                          {s.name: s.thickness for s in self.sheets}, wide) if self.sheets else []
        soft = {s.name for s in self.sheets if s.weld_strength > 0}
        self.on_weld: dict[int, str] = {}  # a bolt through a weld -> the welded sheet
        for i, b in enumerate(self.bolts):  # through a sheet where that is welded: the weld holds the bolt
            for s in b.points:  # a weld that can let go: the bolt takes hold beside it
                a, n, _, _ = self.ranges[s]
                if s in soft and np.isin(b.points[s] + a, self.welds[s]).any():
                    taken = [o.points[s] for o in self.bolts if o is not b and s in o.points]
                    loose = np.setdiff1d(np.arange(n), np.concatenate([self.welds[s] - a, *taken]))
                    if not len(loose):
                        raise ValueError(f"joint {b.joints[0]!r}: sheet {s!r} has no point beside its weld for the bolt; lower its resolution")
                    b.points[s] = loose[[np.argmin(np.linalg.norm(m.x[a + loose] - b.at, axis=1))]]
            free = {s: np.setdiff1d(ids, self.welds[s] - self.ranges[s][0]) for s, ids in b.points.items()}
            if sum(map(len, free.values())) == sum(map(len, b.points.values())):
                continue
            if b.body and not b.still:
                raise ValueError(f"joint {b.joints[0]!r}: the sheet is welded where the bolt goes through; join {b.body!r} to the world instead")
            if not b.still:  # it goes where that sheet's weld goes
                self.on_weld[i] = next(s for s, ids in free.items() if len(ids) < len(b.points[s]))
            b.points, b.still = {s: ids for s, ids in free.items() if len(ids)}, True
        keep = [i for i, b in enumerate(self.bolts) if b.points]
        self.on_weld = {n: self.on_weld[i] for n, i in enumerate(keep) if i in self.on_weld}
        self.bolts = [self.bolts[i] for i in keep]
        self.bolt_points = [np.concatenate([self.ranges[s][0] + ids for s, ids in b.points.items()]) for b in self.bolts]
        self.bolt_pins = np.full(len(self.bolts), -1)  # a bolt into something still that can break: its first pin
        for i, (b, ids) in enumerate(zip(self.bolts, self.bolt_points, strict=True)):
            if b.still and b.limit:
                self.bolt_pins[i] = len(pins)
                for v in ids:
                    m.add_pin(int(v), k=b.limit / WELD / len(ids))
                pins += list(ids)
                stiff += [b.limit / WELD / len(ids)] * len(ids)
                limit += [np.inf] * len(ids)  # (they let go together)
            elif b.still:
                still.append(ids)
        self.pins = np.array(pins, np.int64)  # the points of the welds and bolts that can let go, and the pull each lets go at [N]
        self.limit = np.array(limit, float)
        self.stiff = np.array(stiff, float)
        self.held = np.unique(np.concatenate(still)).astype(np.int64) if still else np.zeros(0, np.int64)
        m.mass[self.held] = 0.0
        m.v[self.held] = 0.0
        self.tears = Tears(m, parts, m.x, np.array(density)) if parts else None
        if radii:
            r = np.concatenate(radii)
            m.radius = float(r.max())
            m.radii = np.stack([r, r, np.zeros_like(r)], 1)
        self.floor = shape_record(S_PLANE, (0.0, 0.0, floor_height(scene)))
        m.shapes = self.floor[None]
        self.start_model = m
        self.weight = np.bincount(m.tri.ravel(), np.repeat(np.array(density) * m.tri_p[:, 4] / 3.0, 3), m.n)
        self.start_x = m.x.astype(float)
        self.anchored = anchored(scene)
        self.fixed: set[int] = set()  # rows of those
        self.frame_dt = 1.0 / scene.settings.fps
        self.sleep_on = bool(getattr(scene.settings, "sleep", False))
        self._start()

    def _start(self) -> None:
        from ..solid.core import SolidCore

        if self.core is not None:
            self.core.close()
        self._cols: dict[str, Any] = {}  # BoxColliders
        self.rows: list[tuple[str, int]] = []  # each body's source and its place there; one that comes later goes to the end
        self._at: dict[str, np.ndarray] = {}  # and the other way round: source -> its bodies' rows
        self._owed = 0.0  # s that passed with nothing near the sheets and no step taken
        self._back: dict | None = None  # what a checkpoint kept, until the next step takes it up
        self._order: list[str] = []
        self._start_of: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._pieces: list[int] = []  # rows of the colliders that are solved with the sheets now
        self._shift: Any = None
        self._x0 = None
        self._hulls: dict[int, int] = {}
        self._grids: list[np.ndarray] = []
        self.asleep, self._quiet, self.frames_asleep = False, 0.0, 0
        self.holder: dict[str, int] | None = None  # sheet -> the body that holds it, found once the bodies are known
        self.inside: set[int] = set()  # bodies the sheets start inside: parts of the same thing, which they don't hit
        self.holds = np.ones(len(self.pins), bool)
        self.bolted = np.ones(len(self.bolts), bool)
        self.grips: list[tuple[np.ndarray, int]] = []  # points that go where a body goes: (points, its row)
        self.row_of: dict[str, int] = {}  # a solid's name -> its row among the colliders
        self.walls: list[int] = []  # rows of the still ones near: animated boxes, solids fixed to the world
        self.loose = {i: own_body(b) for i, b in enumerate(self.bolts) if not b.still and not b.body}
        self.rides, self.bodies, self._riding = None, [], []
        self._targets = self.start_x[self.pins].copy()
        self.core = None
        self.topology = 0  # counts the changes of the mesh
        self._flow = np.zeros(len(self.start_model.tri), np.float32)  # each triangle's lasting stretch at the last look
        if self.tears is not None:
            self.tears.reset()
            self.start_model.tri_m[:, 2] = 0.0
        if self.sheets:
            c = self.core = SolidCore(self.start_model)
            c.newton_steps, c.cg_iterations, c.coarse, c.contact_k = NEWTON, ROUNDS, COARSE, CONTACT
            c.tears = self.tears is not None

    def reset(self) -> None:
        self._start()

    # -- bodies that hit the sheets --------------------------------------------------------------------
    def set_colliders(self, source: str, colliders: BoxColliders) -> None:
        if source not in self._order:
            self._order.append(source)
        self._cols[source] = colliders
        # the bodies' own solver steps before this one and moves these arrays along: what a sync step starts from is kept
        self._start_of[source] = colliders.transform.numpy().astype(float).copy(), colliders.velocity.numpy().astype(float).copy()
        if self.asleep and moving_near(colliders, self._bounds(), self.SLEEP_SPEED, 2.0 * self.frame_dt):
            self.asleep = False
            self._quiet = 0.0

    def _bounds(self) -> tuple[np.ndarray, np.ndarray]:
        x = np.concatenate([self.positions(s.name) for s in self.sheets])
        return x.min(0), x.max(0)

    def _take_bodies(self) -> None:
        """Every source's bodies as they are at the start of this sync step."""
        for s in self._order:
            had = len(self._at.get(s, ()))
            more = self._cols[s].count - had
            if more > 0:
                self._at[s] = np.concatenate([self._at.get(s, np.zeros(0, np.int64)), len(self.rows) + np.arange(more)])
                self.rows += [(s, had + i) for i in range(more)]
        n = len(self.rows)

        def of(width: int, get) -> np.ndarray:
            out = np.zeros((n, width))
            for s in self._order:
                out[self._at[s]] = get(s, self._cols[s])
            return out

        pose, vel = of(7, lambda s, c: self._start_of[s][0]), of(6, lambda s, c: self._start_of[s][1])
        self._end = of(7, lambda s, c: c.transform.numpy())
        self.half = of(3, lambda s, c: c.half_extents.numpy())
        self.mass = of(1, lambda s, c: c.mass.numpy()[:, None] if c.mass is not None else 0.0)[:, 0]
        self.x, self.q, self.v, self.w = pose[:, :3], pose[:, 3:], vel[:, :3], vel[:, 3:]
        self._shift, self._push = np.zeros((n, 12)), np.zeros(3)
        self.gone = {int(self._at[s][i]) for s in self._order for i in self._cols[s].gone}
        had = 0 if self._x0 is None else len(self._x0)
        if had < n:  # where the bodies start
            self._x0 = np.concatenate([self._x0, self.x[had:]]) if had else self.x.copy()
            self._q0 = np.concatenate([self._q0, self.q[had:]]) if had else self.q.copy()
            if had and self.holder is not None:  # what is left of a broken piece belongs where that one did
                names = self._names()
                base = lambda ks: {names[k].split("/")[0] for k in ks} - {""}  # noqa: E731
                kin, still = base(self.inside), base(self.fixed)
                self.inside |= {k for k in range(had, n) if names[k].split("/")[0] in kin}
                self.fixed |= {k for k in range(had, n) if names[k].split("/")[0] in still}

    def _names(self) -> list[str]:
        out = [""] * len(self.rows)
        for s in self._order:
            for k, name in zip(self._at[s].tolist(), self._cols[s].names, strict=False):
                out[k] = name
        return out

    def _immovable(self, near: list[int]) -> list[int]:
        """Which of these no sheet can move: animated ones, and solids fixed to the world, their pieces as long as they hang on."""
        out = [k for k in near if self.mass[k] <= 0]
        for s in self._order:
            mine = [k for k in near if k in self.fixed and k not in out and self.rows[k][0] == s]
            if mine:
                held = self._cols[s].held() if self._cols[s].held is not None else np.ones(self._cols[s].count, bool)
                out += [k for k in mine if held[self.rows[k][1]]]
        return sorted(out)

    def _shape(self, k: int) -> np.ndarray:
        """Body ``k`` as the solver's collider: a box, or its convex solid as a distance grid."""
        from ..solid.model import S_BOX, S_GRID, shape_record

        source, i = self.rows[k]
        c = self._cols[source]
        if c.planes is not None:
            if k not in self._hulls:
                self._hulls[k] = len(self._grids)
                a, n = c.plane_range.numpy()[i]
                self._grids.append(_hull_grid(c.planes.numpy()[a : a + n]))
            sh = shape_record(S_GRID, self.x[k], self.q[k])
            sh[20] = sum(len(g) for g in self._grids[: self._hulls[k]]) // 16
            return sh
        return shape_record(S_BOX, self.x[k], self.q[k], size=self.half[k])

    def _near(self, dt: float) -> tuple[list[int], bool]:
        """The bodies that can reach a sheet in this sync step, and whether one of them comes at it fast."""
        if not len(self.x):
            return [], False
        lo, hi = self._bounds()
        size = np.linalg.norm(self.half, axis=1)
        gap = np.linalg.norm(np.maximum(0.0, np.maximum(lo - self.x, self.x - hi)), axis=1) - size
        speed = np.linalg.norm(self.v, axis=1) + np.linalg.norm(self.w, axis=1) * size
        reach = 0.01 + 2.0 * speed * dt
        near = np.flatnonzero(gap < np.where(np.isin(np.arange(len(gap)), self._pieces), 2.0, 1.0) * reach + 0.02)
        near = near[np.argsort(gap[near], kind="stable")][:MOST_PIECES]
        return sorted(int(k) for k in near), bool((speed[near] > HIT_SPEED).any())

    def _ride(self, near: list[int], walls: list[int]) -> None:
        """Solve these bodies together with the sheets from here on, and keep the sheets out of these ``walls``."""
        if near == self._pieces and walls == self.walls and (self.rides is not None or not (near or self.loose)):
            for b, k in zip(self.bodies, near, strict=False):
                b.x, b.q, b.v, b.w = self.x[k].copy(), self.q[k].copy(), self.v[k].copy(), self.w[k].copy()
            return
        self._make_bodies(near, walls)
        shapes = [self.floor] + [self._shape(k) for k in (*near, *walls)]
        for i, sh in enumerate(shapes[1 : 1 + len(near)]):
            sh[18], sh[19] = i + 1, i + 2
        if self.rides is not None:
            self.core.set_riders(self.rides.counts, self.rides.body, self.rides.vertex, self.rides.local)
        elif self.core.n_ride:
            self.core.set_riders([], np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros((0, 3)))
        self.core.replace_shapes(np.stack(shapes), np.concatenate(self._grids) if self._grids else None)

    def _make_bodies(self, near: list[int], walls: list[int]) -> None:
        """The bodies solved with the sheets, and what the bolts tie to them. They meet only the sheets here: the floor and each
        other they meet in their own solver, which would else count that twice."""
        from ..solid.rigid import Body, RideSet

        self._pieces, self.walls = near, walls
        self.bodies = []
        for k in near:
            h, m = self.half[k], self.mass[k]
            inertia = np.diag(m / 3.0 * (np.sum(h * h) - h * h))
            self.bodies.append(Body(k, self.x[k].copy(), self.q[k].copy(), self.v[k].copy(), self.w[k].copy(), m, inertia,
                                    np.zeros(3), False, ridden=True))
        self.bodies += self.loose.values()
        held = []
        self._riding = []  # (bolt, its points on one sheet)
        for i, b in enumerate(self.bolts):
            if b.still or not self.bolted[i]:
                continue
            k = self.row_of.get(b.body, -1) if b.body else -1
            row = near.index(k) if b.body and k in near else len(near) + list(self.loose).index(i) if i in self.loose else -1
            if row < 0:
                continue
            x0, R = (self._x0[k], quat_matrix(self._q0[k])) if b.body else (b.at, np.eye(3))
            for s, ids in b.points.items():
                ids = ids + self.ranges[s][0]
                held += [(row, int(v), (self.start_x[v] - x0) @ R) for v in ids]
                self._riding.append((i, ids))
        self.rides = RideSet(self.bodies, list(range(len(self.bodies))), held) if self.bodies else None

    # -- time ------------------------------------------------------------------------------------------
    def step(self, dt: float) -> None:
        self.step_many(dt, 1)

    def step_many(self, dt: float, n: int) -> None:
        """One sync step of ``n * dt``: in as many small steps as what happens needs."""
        if self.core is None or self.asleep:
            return
        span = dt * n
        self._take_bodies()
        if self.holder is None:
            self._find_holders()
        if self._back is not None:
            self._take_back()
        near, fast = self._near(span)
        tied = {self.row_of[b.body] for i, b in enumerate(self.bolts) if b.body in self.row_of and not b.still and self.bolted[i]}
        near = [k for k in near if k not in self.inside and k not in tied and k not in self.gone]
        alone = not (near or tied or self.grips or self.loose or self._pieces or self.walls)
        if alone and self._owed + span < 0.999 * self.frame_dt / SUBSTEPS:
            self._owed += span  # nothing to answer to: the sheets' own steps are longer than the handovers
            return
        if self._owed:
            if not alone:
                self._alone(self._owed, 1)
            else:
                span, n = span + self._owed, 1
            self._owed = 0.0
        walls = self._immovable(near)
        near = sorted({k for k in near if k not in walls} | tied)
        count = max(n, math.ceil(span / self.frame_dt * HIT_STEPS)) if fast else n
        if fast and self.tears is not None:
            count = max(count, math.ceil(span * float(np.linalg.norm(self.v[near + walls], axis=1).max(initial=0.0)) / HIT_WAY))
        h = span / count
        self._ride(near, walls)
        led = self._carry(span)
        if self.rides is None and not (np.any(self.v[walls]) or np.any(self.w[walls])) and (led is None or not len(self.pins)):
            self._alone(span, count)
            return
        for i in range(count):
            if led is not None:
                to = led[0] + (led[1] - led[0]) * ((i + 1) / count)
                self.core.set_kinematic(led[0] + (led[1] - led[0]) * (i / count), to)
                self._aim(to)
            s = self.core.shapes.copy()
            if self.rides is not None:
                rows = self.rides.begin(h, self.gravity)
                self.core.b["rb"].copy_from_numpy(rows.ravel())
                for j, b in enumerate(self.bodies[: len(near)]):
                    s[j + 1, 1:4], s[j + 1, 4:8] = b.xp, b.qp
                    s[j + 1, 11:14], s[j + 1, 14:17] = (b.xp - b.x) / h, b.w
            for j, k in enumerate(walls, 1 + len(near)):
                s[j, 1:4], s[j, 4:8] = self._moved(k, (i + 1) * h)
                s[j, 11:14], s[j, 14:17] = self.v[k], self.w[k]
            self.core.set_shapes(s)
            self.core.step(h, 1)
            if self.rides is not None:
                self.rides.end(h, self.core.b["rb"].to_numpy().view(np.float32).reshape(-1, rows.shape[1])[: len(rows)])
            self._let_go()
            self._tear()
        self._hand_back(span, h, count)

    def _alone(self, span: float, count: int) -> None:
        self.core.step(span, count)
        self._let_go()
        self._tear()

    def _aim(self, to: np.ndarray) -> None:
        """The welds and bolts that give, on what a solid holds, pull towards where it is now."""
        mine = [np.isin(self.pins, held) for held, _ in self.grips]
        if len(self.pins) and np.any(mine):
            on = np.any(mine, 0)
            self._targets[on] = to[self.pins[on]]
            self.core.set_pin_targets(self._targets)

    def _moved(self, k: int, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Where body ``k`` is ``t`` into this sync step as it flies now."""
        from ..solid.model import quat_mul
        from ..solid.rigid import quat_from_rotvec

        return self.x[k] + t * self.v[k], quat_mul(quat_from_rotvec(self.w[k] * t), self.q[k])

    # -- sheets held by a solid, and welds that let go -------------------------------------------------------
    def _find_holders(self) -> None:
        """A mesh sheet's held points belong to the solid they start in or beside (a blade's tang in its grip): the heaviest one
        of those, for the pieces of a grip shift against each other while their glue settles, and stiff steel held by two of
        them would pull kilonewtons out of that. No solid near: the world holds them."""
        self.holder, self.grips, self.fixed = {}, [], set()
        if not len(self.x):
            return
        names = self._names()
        for i, b in enumerate(self.bolts):  # into a breakable: the piece nearest to it
            mine = [k for k, n in enumerate(names) if b.body and (n == b.body or n.split("/")[0] == b.body)]
            if mine:
                k = min(mine, key=lambda k: self._depth(k, b.at[None])[0])
                if b.still:
                    self.grips.append((self.bolt_points[i], k))
                else:
                    self.row_of.setdefault(names[k], k)
                    b.body = names[k]
        self.fixed = {k for k, n in enumerate(names) if n in self.anchored or n.split("/")[0] in self.anchored}
        x = self.start_x
        weight = np.where(self.mass > 0, self.mass, np.inf)
        for s in self.sheets:
            a, n, _, _ = self.ranges[s.name]
            if s.shape != "mesh":
                continue
            depth = np.stack([self._depth(k, x[a : a + n]) for k in range(len(self.x))])
            self.inside |= {int(k) for k in np.flatnonzero(depth.min(1) < -1e-4)}
            held = self.welds[s.name] - a
            if len(held):
                by = np.flatnonzero(depth[:, held].min(1) < HOLD_REACH)
                if len(by):
                    k = int(by[np.argmax(weight[by])])
                    self.holder[s.name] = k
                    self.grips.append((self.welds[s.name], k))
                    self.inside |= {int(j) for j in by}
        for i, s in self.on_weld.items():
            if s in self.holder:
                self.grips.append((self.bolt_points[i], self.holder[s]))

    def _depth(self, k: int, p: np.ndarray) -> np.ndarray:
        """How far points are from body ``k``'s faces; below 0: inside."""
        q = (p - self.x[k]) @ quat_matrix(self.q[k])
        source, i = self.rows[k]
        c = self._cols[source]
        if c.planes is None:
            return (np.abs(q) - self.half[k]).max(1)
        a, n = c.plane_range.numpy()[i]
        pl = c.planes.numpy()[a : a + n].astype(float)
        return (q @ pl[:, :3].T - pl[:, 3]).max(1)

    def _carry(self, span: float) -> tuple[np.ndarray, np.ndarray] | None:
        """The points a solid holds go where it goes in this sync step: their places at its start and at its end."""
        if not self.grips:
            return None
        now = self.core.positions().astype(float)
        end = now.copy()
        for held, k in self.grips:
            local = (self.start_x[held] - self._x0[k]) @ quat_matrix(self._q0[k])
            if (self._end[k] != np.concatenate([self.x[k], self.q[k]])).any():  # where its own solver has taken it
                end[held] = self._end[k, :3] + local @ quat_matrix(self._end[k, 3:]).T
            else:
                x, q = self._moved(k, span)
                end[held] = x + local @ quat_matrix(q).T
        self.core.set_kinematic(now, end)
        return now, end

    def _let_go(self) -> None:
        """Welds and bolts pulled harder than they hold are gone."""
        off, freed = np.zeros(len(self.pins), bool), []
        if self.holds.any():
            pull = self.stiff[:, None] * (self._targets - self.core.positions()[self.pins]) * self.holds[:, None]
            off = self.holds & (np.linalg.norm(pull, axis=1) > self.limit)
            for i in np.flatnonzero((self.bolt_pins >= 0) & self.bolted):
                a, start = self.bolt_pins[i], 0
                for ids in self.bolts[i].points.values():
                    if np.linalg.norm(pull[a + start : a + start + len(ids)].sum(0)) > self.bolts[i].limit:
                        off[a : a + len(self.bolt_points[i])] = True
                        self.bolted[i] = False
                    start += len(ids)
        if self._riding and self.rides is not None:
            pull = np.zeros((self.start_model.n, 3))
            on = self.rides.vertex >= 0
            pull[self.rides.vertex[on]] = self.core.rider_pull()[on]
            for i, ids in self._riding:
                limit = self.bolts[i].limit
                if self.bolted[i] and limit and np.linalg.norm(pull[ids].sum(0)) > limit:
                    self.bolted[i] = False
                    freed.append(self.bolt_points[i])
        if off.any() or freed:
            self.holds &= ~off
            self.core.set_pins_on(self.holds, np.concatenate(freed) if freed else None)

    def _tear(self) -> None:
        """Open the sheets where they are pulled past what the metal stands (solid/tear.py)."""
        t = self.tears
        if t is None:
            return
        m, core = self.start_model, self.core
        now = core.b["tri_m"].to_numpy().view(np.float32).reshape(-1, 4)[: len(m.tri), 2].copy()
        pulled, self._flow = now > self._flow, now  # it stretches on: a dent that rests does not rip
        if not pulled.any():
            return
        x, v = core.positions(), core.velocities()
        stiff = m.hinge_p[:, 2].copy()
        core.read_metal()
        if not t.look(x, v, pulled=pulled):
            return
        if t.moved:  # a fold's angle at the yield moment goes against its stiffness
            q = core.b["hinge_q"].to_numpy().view(np.float32).copy()
            rows = q[: 6 * len(m.hinge)].reshape(-1, 6)
            on = m.hinge_p[:, 2] > 0
            rows[on, 1] *= stiff[on] / m.hinge_p[on, 2]
            core.b["hinge_q"].copy_from_numpy(q)
        core.retopo(x, v, t.host, t.rest.astype(np.float32))
        self.topology += 1

    def _hand_back(self, span: float, h: float, count: int) -> None:
        """What the sheets changed about each body's flight: where it is and how it moves, less where it would be with no sheet."""
        from ..solid.model import quat_mul
        from ..solid.rigid import quat_from_rotvec, rotvec_of

        push = np.zeros(3)
        for b in self.bodies[: len(self._pieces)]:
            k = b.index
            v = self.v[k] + span * self.gravity
            x = self.x[k] + span * self.v[k] + 0.5 * h * h * count * (count + 1) * self.gravity  # as implicit steps fall
            q = quat_mul(quat_from_rotvec(self.w[k] * span), self.q[k])
            dq = quat_mul(b.q, np.array([-q[0], -q[1], -q[2], q[3]]))
            d = np.concatenate([b.x - x, rotvec_of(dq / np.linalg.norm(dq)), b.v - v, b.w - self.w[k]])
            if np.abs(d[6:]).max() > 1e-5 or np.abs(d[:6]).max() > 1e-6:
                self._shift[k] = d
                push -= self.mass[k] * d[6:9] / span
        if self.holder:
            self._push = push

    def reaction_forces(self, source: str) -> ForceBatch | None:
        cols = self._cols.get(source)
        if cols is None or self._shift is None:
            return None
        rows = self._at.get(source, np.zeros(0, np.int64))  # (without pieces that came since the step: they are at the end)
        zero = np.zeros((len(rows), 3), np.float32)
        force, more = zero.copy(), np.zeros(len(rows), np.float32)
        # a solid moves with the sheet it holds: it carries the sheet's mass, and takes its weight and what hits it. (Handed the
        # pull of its held points instead, a step late, a light grip rocked harder every step under a long blade.)
        carried: dict[int, float] = {}
        for name, k in (self.holder or {}).items():
            carried[k] = carried.get(k, 0.0) + float(self.weight[self._points(name)].sum())
        for k, m in carried.items():
            if self.rows[k][0] == source and self.mass[k] > 0:
                i = self.rows[k][1]
                more[i] += m
                force[i] += m * self.gravity + self._push * m / sum(carried.values())
        shift = self._shift[rows].copy()
        self._shift[rows] = 0.0
        return ForceBatch(wp.array(force, dtype=wp.vec3, device=self.device), wp.array(zero, dtype=wp.vec3, device=self.device),
                          added_mass=wp.array(more, dtype=float, device=self.device) if more.any() else None,
                          shift=shift if shift.any() else None)

    def end_frame(self, frame_dt: float) -> None:
        """Once a frame: when every sheet has been still for QUIET_TIME the solver sleeps and its steps cost nothing; a moving
        body wakes it at the next handover (docs/SPARSE_SOLVERS.md)."""
        if self._owed and self.core is not None:
            self._alone(self._owed, 1)
            self._owed = 0.0
        if not self.sleep_on or self.core is None:
            return
        if self.asleep:
            self.frames_asleep += 1
            return
        v = self.core.velocities()
        self._quiet = self._quiet + frame_dt if np.linalg.norm(v, axis=1).max() < self.SLEEP_SPEED and not self._pieces else 0.0
        if self._quiet >= self.QUIET_TIME:
            self.asleep = True
            self.core.write_state(None, np.zeros_like(v))

    # -- checkpoints (core/checkpoint.py) ---------------------------------------------------------------
    # What goes with the bodies that are near is not there in a fresh build: kept as one text, and made again from it.
    ckpt_borrowed = ("_cols", "_start_of", "_order", "rows", "_at", "x", "q", "v", "w", "half", "mass", "gone", "_end", "_shift", "_push", "_x0", "_q0",
                     "_hulls", "_grids", "holder", "inside", "fixed", "grips", "row_of", "_pieces", "walls", "loose", "rides", "bodies", "_riding", "_back")

    def before_checkpoint(self) -> None:
        self.kept = ""
        if self.core is None or self.holder is None:
            return
        out: dict[str, Any] = {"order": self._order, "rows": self.rows, "x0": self._x0, "q0": self._q0, "holder": self.holder, "inside": self.inside,
                               "fixed": self.fixed, "grips": self.grips, "row_of": self.row_of, "pieces": self._pieces, "walls": self.walls,
                               "ridden": self.rides is not None, "loose": [(i, b.x, b.q, b.v, b.w) for i, b in self.loose.items()]}
        if self.rides is not None:
            out["rides"] = self.rides.kept()
        self.kept = json.dumps(out, default=lambda a: sorted(a) if isinstance(a, set) else a.tolist())

    def after_restore(self) -> None:
        self._back = json.loads(self.kept) if self.kept else None
        if self._back is None:
            return
        b = self._back
        self._order = list(b["order"])
        self.rows = [(s, int(i)) for s, i in b["rows"]]
        self._at = {s: np.array([k for k, r in enumerate(self.rows) if r[0] == s], np.int64) for s in self._order}
        self._x0, self._q0 = np.array(b["x0"], float).reshape(-1, 3), np.array(b["q0"], float).reshape(-1, 4)
        self.holder, self.inside, self.fixed = b["holder"], set(b["inside"]), set(b["fixed"])
        self.grips = [(np.array(p, np.int64), k) for p, k in b["grips"]]
        self.row_of, self._hulls, self._grids = b["row_of"], {}, []
        for i, x, q, v, w in b["loose"]:
            o = self.loose[i]
            o.x, o.q, o.v, o.w = (np.array(a, float) for a in (x, q, v, w))

    def _take_back(self) -> None:
        """The first step after a restore: the bodies are known again."""
        b, self._back = self._back, None
        assert b is not None
        self._make_bodies(b["pieces"], b["walls"])
        if self.rides is not None and "rides" in b:
            for to, a in zip(self.rides.kept(), b["rides"], strict=True):
                to[...] = np.array(a, float).reshape(to.shape)

    # -- read-out -------------------------------------------------------------------------------------
    def _points(self, name: str) -> np.ndarray:
        a, n, _, _ = self.ranges[name]
        out = np.arange(a, a + n)
        if self.tears is not None:
            for p, used in zip(self.tears.parts, self.tears.used, strict=True):
                if p.name == name:
                    out = np.arange(a, a + n + int(used))
        return out

    def positions(self, name: str | None = None) -> np.ndarray:
        x = self.core.positions().astype(float)
        return x if name is None else x[self._points(name)]

    def velocities(self, name: str) -> np.ndarray:
        return self.core.velocities()[self._points(name)].astype(float)

    def triangles(self, name: str) -> np.ndarray:
        """A sheet's triangles; scraps torn off it are left out."""
        a, _, first, count = self.ranges[name]
        f = self.start_model.tri[first : first + count].astype(np.int64) - a
        if not self.topology:
            return self.faces[name]
        part = self._parts(f)
        size = np.bincount(part)
        return f[size[part] >= min(SCRAP, int(size.max()))]

    @staticmethod
    def _parts(f: np.ndarray) -> np.ndarray:
        """Which connected part each triangle is in."""
        n = int(f.max()) + 1
        i, j = f[:, [0, 1]].ravel(), f[:, [1, 2]].ravel()
        return connected_components(coo_matrix((np.ones(len(i), np.int8), (i, j)), shape=(n, n)), directed=False)[1][f[:, 0]]

    def torn(self, name: str) -> dict:
        """How far a sheet has torn: into how many parts, and how long its cracks are (m)."""
        a, _, first, count = self.ranges[name]
        if self.tears is None or not self.topology:
            return {"parts": 1, "torn": 0.0}
        f = self.start_model.tri[first : first + count]
        p = self.tears.rest[f]
        side = np.linalg.norm(np.roll(p, -1, 1) - p, axis=2)
        return {"parts": max(int((np.bincount(self._parts(f - a)) >= SCRAP).sum()), 1),
                "torn": 0.5 * float(side[self.tears.open[first : first + count]].sum())}

    def made_points(self, name: str) -> np.ndarray:
        """Where the corners the sheet was made with are now (a sheet that tears gets more: they come after)."""
        a, n, _, _ = self.ranges[name]
        return self.positions()[a : a + n]

    def made_triangles(self, name: str) -> np.ndarray:
        """The triangles the sheet was made with."""
        return self.faces[name]

    def dent(self, name: str) -> dict:
        """How bent the sheet is for good: the largest and summed fold (rad), the largest lasting stretch, the energy that
        went into the folds (J), and how far it now sits from flat (m)."""
        m = self.start_model
        a, n = self.folds[name]
        fold = self.core.b["hinge_q"].to_numpy().view(np.float32).reshape(-1, 6)[a : a + n]
        _, _, f0, nf = self.ranges[name]
        flow = self.core.b["tri_m"].to_numpy().view(np.float32).reshape(-1, 4)[f0 : f0 + nf, 2]
        moment = m.hinge_p[a : a + n, 1] * m.hinge_p[a : a + n, 2] * fold[:, 1]
        x = self.positions(name)
        off = (x - x.mean(0)) @ np.linalg.svd(x - x.mean(0), full_matrices=False)[2][2]
        return {"max_fold": float(fold[:, 3].max(initial=0.0)), "total_fold": float(fold[:, 3].sum()),
                "plastic_stretch": float(flow.max(initial=0.0)), "bend_energy": float((moment * fold[:, 3]).sum()),
                "out_of_plane": float(np.abs(off).max()), **self.torn(name)}

    def welds_broken(self) -> int:
        return int((~self.holds & np.isfinite(self.limit)).sum()) if self.core is not None else 0

    def bolt_state(self) -> dict:
        """Per joint of the scene that holds a sheet: how many bolts it has and how many of them broke."""
        out: dict[str, dict] = {}
        for b, on in zip(self.bolts, self.bolted, strict=True):
            for name in b.joints:
                one = out.setdefault(name, {"bonds": 0, "broken": 0})
                one["bonds"] += 1
                one["broken"] += int(not on)
        return out

    def joint_points(self) -> np.ndarray:
        """Where the bolts that hold are now."""
        x = self.core.positions() if self.core is not None else self.start_x
        at = [x[ids].mean(0) for ids, on in zip(self.bolt_points, self.bolted, strict=True) if on]
        return np.array(at, np.float32).reshape(-1, 3)

    def stats(self) -> dict:
        out = {"sheets": {m.name: self.dent(m.name) for m in self.sheets}, "welds_broken": self.welds_broken()}
        if self.bolts:
            out["joints"] = self.bolt_state()
        if self.sleep_on:
            out["sleep"] = {"asleep": self.asleep, "frames_asleep": self.frames_asleep}
        return out

    def state_arrays(self) -> list:
        return [] if self.core is None else [self.core.positions(), self.core.velocities()]

    def close(self) -> None:
        if self.core is not None:
            self.core.close()
            self.core = None


def _hull_grid(planes: np.ndarray) -> np.ndarray:
    """A convex solid given by its planes n . p <= d as the solver's distance grid."""
    from scipy.spatial import ConvexHull, HalfspaceIntersection

    from ..solid.model import distance_grid

    # the point farthest inside, from which its corners can be found
    from scipy.optimize import linprog

    A = np.hstack([planes[:, :3], np.linalg.norm(planes[:, :3], axis=1)[:, None]])
    inside = linprog([0, 0, 0, -1.0], A_ub=A, b_ub=planes[:, 3], bounds=[(None, None)] * 3 + [(0, None)]).x[:3]
    pts = HalfspaceIntersection(np.hstack([planes[:, :3], -planes[:, 3:]]).astype(float), inside).intersections
    hull = ConvexHull(pts)
    tris = hull.simplices.copy()
    p = pts[tris]
    out = np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), hull.equations[:, :3]) < 0
    tris[out] = tris[out][:, ::-1]
    size = np.ptp(pts, 0)
    cell = max(min(size.max() / 24, size.min() / 8), float(np.prod(size) / GRID_POINTS) ** (1 / 3))  # a long bar's faces need fine cells
    return distance_grid(pts, tris, math.ceil(size.max() / cell))
