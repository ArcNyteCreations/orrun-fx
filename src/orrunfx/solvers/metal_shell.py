# SPDX-License-Identifier: GPL-3.0-or-later
"""The "metal" solver: thin metal sheets that dent, fold and tear out of their welds (docs/DESTRUCTION.md, D4).

It wraps :class:`orrunfx.destruction.crumple.CrumpleSheets` (an XPBD shell with plastic hinges) as a solver
adapter. Rigid bodies hit the sheets through the coupler: the sheets take the rigid solver's boxes as
colliders and push the reaction back next sync step (lagged two-way), so a ram dents a plate and is slowed by
it. Thin plates need small steps, so the solver runs 192 substeps a frame (a multiple of every other solver's).
"""

from __future__ import annotations

import math

import numpy as np
import warp as wp

from ..coupling.interfaces import BoxColliders, ForceBatch, box_planes, moving_near
from ..destruction.crumple import SHEETS, CrumpleSheets, plate_mesh, sheet_material
from ..scene.scene import MetalSheet, Scene

SUBSTEPS = 192
ITERATIONS = 16
# Modeled (mesh) sheets are often long and thin, like a blade: Gauss-Seidel passes carry a bend along them too
# slowly, and a 0.7 m spring-steel blade came out 16 to 75 times too soft at 192 x 16. Many small steps of one
# pass each converge instead ("small steps", Macklin et al. 2019): at 6144 x 1 the blade rings at 9.6 Hz
# against 9.5 Hz from beam theory. Plates keep their old settings.
ADDED_MASS = True  # holders carry the sheets they hold (CrumpleSheets.reaction)
MESH_SUBSTEPS = 6144
MESH_ITERATIONS = 1
TEAR_SUBSTEPS, TEAR_ITERATIONS = 768, 4  # plates that tear: the same work in smaller steps, so a crack can run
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
    n = (math.ceil(w / m.resolution) + 1) * (math.ceil(h / m.resolution) + 1)
    if n > MAX_VERTICES:
        raise ValueError(f"metal sheet {m.name!r} would have {n:,} vertices; the limit is {MAX_VERTICES:,}"
                         " (raise resolution)")
    if m.weld_strength < 0:
        raise ValueError(f"metal sheet {m.name!r}: weld_strength can't be negative")
    welded_edges(m.welded)


def _rotation(deg) -> np.ndarray:
    """Matrix for XYZ Euler angles in degrees (X applied first), as the other objects use."""
    rx, ry, rz = (math.radians(a) for a in deg)
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    X = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Z @ Y @ X


def sheet_mesh(m: MetalSheet) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """World vertices, triangles and welded vertex ids. A welded edge clamps its two outer rows of vertices:
    one row alone only pins the edge and it bends like a hinge there."""
    if m.shape == "mesh":
        v = np.asarray(m.points, float).reshape(-1, 3)
        world = v @ _rotation(m.rotation).T + np.asarray(m.position, float)
        return world, np.asarray(m.triangles, np.int64).reshape(-1, 3), np.asarray(m.weld_points, np.int64)
    w, h = m.size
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
    def __init__(self, name: str = "metal", substeps: int = SUBSTEPS, iterations: int = ITERATIONS):
        self.name = name
        self.substeps = substeps
        self.iterations = iterations
        self.sheets: list[MetalSheet] = []
        self._sources: dict[str, BoxColliders] = {}
        self._order: list[str] = []
        self._read_at = -1

    def build(self, scene: Scene, device: str) -> None:
        from ..destruction.build import floor_height

        self.device = device
        self.sheets = [m for m in scene.metal_sheets if m.solver == self.name]
        if any(m.shape == "mesh" for m in self.sheets) and (self.substeps, self.iterations) == (SUBSTEPS, ITERATIONS):
            self.substeps, self.iterations = MESH_SUBSTEPS, MESH_ITERATIONS
        tears = any(m.tear > 0 for m in self.sheets)
        if tears and (self.substeps, self.iterations) == (SUBSTEPS, ITERATIONS):
            self.substeps, self.iterations = TEAR_SUBSTEPS, TEAR_ITERATIONS
        specs = []
        for m in self.sheets:
            check_sheet(m)
            v, f, welds = sheet_mesh(m)
            specs.append({"name": m.name, "vertices": v, "faces": f, "thickness": m.thickness,
                          "material": sheet_material(m.material), "welds": welds, "weld_strength": m.weld_strength,
                          "weld_spacing": m.resolution, "velocity": m.velocity, "tear": m.tear,
                          "tear_size": m.tear_size or 0.25 * m.resolution})
        mesh = any(m.shape == "mesh" for m in self.sheets)
        if tears:
            from ..destruction.tear import TearingSheets as Sheets
        else:
            Sheets = CrumpleSheets
        # what tears a sheet comes at it fast: the two trade pushes inside the sheet's small steps, as for modeled sheets
        self.core = Sheets(specs, device, floor_height(scene), scene.settings.gravity, iterations=self.iterations,
                           sub_coupled=mesh or tears)
        self.core.held_by_solids = mesh
        if tears:
            setattr(self.core, "every", max(1, self.substeps // TEAR_SUBSTEPS))  # noqa: B010 - only the tearing ones have it
        self.frame_dt = 1.0 / scene.settings.fps
        self.sleep_on = bool(getattr(scene.settings, "sleep", False))
        self.asleep = False
        self._quiet = 0.0
        self.frames_asleep = 0

    SLEEP_SPEED = 1.0e-3  # m/s: every vertex slower than this counts as still
    QUIET_TIME = 0.5  # s

    def end_frame(self, frame_dt: float) -> None:
        """Once a frame (host): when every sheet has been still for QUIET_TIME the solver sleeps and its steps
        cost nothing; a moving collider wakes it at the next handover (docs/SPARSE_SOLVERS.md)."""
        if not self.sleep_on or not self.core.count:
            return
        if self.asleep:
            self.frames_asleep += 1
            return
        v = self.core.v.numpy()
        self._quiet = self._quiet + frame_dt if np.linalg.norm(v, axis=1).max() < self.SLEEP_SPEED else 0.0
        if self._quiet >= self.QUIET_TIME:
            self.asleep = True
            self.core.v.zero_()
            x = self.core.positions()
            self._bounds = (x.min(0), x.max(0))

    def reset(self) -> None:
        self.asleep = False
        self._quiet = 0.0
        self.frames_asleep = 0
        self.core.reset()
        self._sources.clear()
        self._order.clear()
        self._read_at = -1

    def step(self, dt: float) -> None:
        if self.asleep:
            return  # nothing moves; the last reactions stand (reaction_forces reads per step count)
        self.core.step(dt)

    def graph_safe(self) -> bool:
        return False  # colour lists and weld bookkeeping live on the host

    # -- coupling -------------------------------------------------------------------------------------
    def set_colliders(self, source: str, colliders: BoxColliders) -> None:
        """Boxes from every source are pushed together; reactions are split back per source."""
        if source not in self._order:
            self._order.append(source)
        self._sources[source] = colliders
        if self.asleep and moving_near(colliders, self._bounds, self.SLEEP_SPEED, 2.0 * self.frame_dt):
            self.asleep = False  # something moving is about to reach a sheet: solve again from this handover on
            self._quiet = 0.0
        cols = [self._sources[s] for s in self._order]
        if len(cols) == 1:
            self.core.set_boxes(cols[0])
            return
        dev = self.device
        cat = lambda key, dtype: wp.array(  # noqa: E731
            np.concatenate([getattr(c, key).numpy() for c in cols]), dtype=dtype, device=dev)
        n = sum(c.count for c in cols)
        planes, ranges, start = [], [], 0
        for c in cols:  # every source's shapes as planes: real ones where given, else its boxes
            if c.planes is not None:
                pl, pr = c.planes.numpy(), c.plane_range.numpy().copy()
            else:
                half = c.half_extents.numpy()
                pl = np.asarray([q for h in half for q in box_planes(h)], np.float32)
                pr = np.array([(6 * k, 6) for k in range(len(half))], np.int32)
            pr[:, 0] += start
            start += len(pl)
            planes.append(pl)
            ranges.append(pr)
        self.core.set_boxes(BoxColliders(n, cat("transform", wp.transform), cat("half_extents", wp.vec3),
                                         cat("velocity", wp.spatial_vector), wp.zeros(n, dtype=wp.int32, device=dev),
                                         planes=wp.array(np.concatenate(planes), dtype=wp.vec4, device=dev),
                                         plane_range=wp.array(np.concatenate(ranges), dtype=wp.vec2i, device=dev)))

    def reaction_forces(self, source: str) -> ForceBatch | None:
        cols = self._sources.get(source)
        if cols is None:
            return None
        if self._read_at != self.core.step_count:  # one reading per sync step, shared by all sources
            self._f, self._t = self.core.reaction()
            self._read_at = self.core.step_count
        f, t = getattr(self, "_f", None), getattr(self, "_t", None)
        if f is None:
            return None
        start = 0
        for s in self._order:
            if s == source:
                break
            start += self._sources[s].count
        fs = np.zeros((cols.count, 3), np.float32)
        ts = np.zeros((cols.count, 3), np.float32)
        got = f[start:start + cols.count]
        fs[: len(got)], ts[: len(got)] = got, t[start:start + len(got)]
        # indexed like the colliders, which is the source's body index (as the fluid's reactions are)
        added = None
        carried = self.core.carried
        if ADDED_MASS and carried is not None and carried[start:start + cols.count].any():
            # a solid holding a sheet (a grip holding its blade) moves it along: give it that mass, or the
            # sheet's pull handed over a sync step late rocks a light holder harder each step
            am = np.zeros(cols.count, np.float32)
            got_m = carried[start:start + cols.count]
            am[: len(got_m)] = got_m
            added = wp.array(am, dtype=float, device=self.device)
        return ForceBatch(wp.array(fs, dtype=wp.vec3, device=self.device), wp.array(ts, dtype=wp.vec3, device=self.device),
                          added_mass=added)

    # -- read-out -------------------------------------------------------------------------------------
    def positions(self, name: str | None = None) -> np.ndarray:
        return self.core.positions(name)

    def triangles(self, name: str) -> np.ndarray:
        return self.core.triangles(name)

    def made_points(self, name: str) -> np.ndarray:
        """Where the corners the sheet was made with are now (a sheet that tears gets more: they come after)."""
        home = getattr(self.core, "_home", None)
        x = self.core.positions(name)
        return x if home is None else x[: home["ranges"][name][1]]

    def made_triangles(self, name: str) -> np.ndarray:
        """The triangles the sheet was made with."""
        home = getattr(self.core, "_home", None)
        if home is None:
            return self.core.triangles(name)
        a, _, f0, nf = home["ranges"][name]
        return home["faces"][f0 : f0 + nf] - a

    def stats(self) -> dict:
        out = {"sheets": {m.name: self.core.dent(m.name) for m in self.sheets},
               "welds_broken": self.core.welds_broken()}
        if self.sleep_on:
            out["sleep"] = {"asleep": self.asleep, "frames_asleep": self.frames_asleep}
        return out

    def state_arrays(self) -> list:
        return [self.core.x, self.core.v] if self.core.count else []
