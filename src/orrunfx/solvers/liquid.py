# SPDX-License-Identifier: GPL-3.0-or-later
"""Water in the simulation: the scene's ``LiquidBody`` objects on the FLIP liquid solver (``orrunfx.flip.core``,
docs/LIQUID.md), on the sims' Vulkan device.

There is no domain box: the grid follows the water. What holds it is colliders: the tank (five static boxes), the
ground plane (z = 0, when a body asks for it and there is no tank), and the coupled solvers' colliders:
- rigid -> liquid, lagged: boxes and fracture pieces are walls the water pushes back (buoyancy, splashes, a crate
  carried along), its pressure summed per body over the handover and handed back as forces, with the water a light
  body has to move along (``_added_mass``: foam floats instead of being thrown out);
- mpm -> liquid, both ways ("mixture" rule, files of format 24 and newer): sand, snow, mud and jelly share the
  water's cells (coupling/sediment.py: drag, one pressure, buoyancy, displacement);
- anim -> liquid, field -> liquid, character -> liquid, one way: animated boxes, field parts (as bricks) and
  characters' skin push the water.

Called once per coupling handover; each call takes the substeps its CFL limit needs. Nothing here is Warp but the
force batches handed back.
"""

from __future__ import annotations

import io
import math
from dataclasses import fields
from numbers import Real
from types import SimpleNamespace
from typing import Any, cast

import numpy as np

from ..scene.scene import FLOWS, LIQUID_SHAPES, RIVER_FLOWS, TAP_FLOWS, LiquidBody, Scene
from .mpm import _box_records

MAX_CELLS_PER_BODY = 200_000_000


SLEEP_SPEED = 0.1  # of sqrt(g dx): an RMS speed under this counts as at rest
SLEEP_AFTER = 1.0  # seconds at rest before the water sleeps
SLEEP_CHECK = 0.25  # seconds between rest checks (each reads the velocities back)
ADDED = 0.7  # a cube that speeds up in water takes along this share of its volume of it; a plate, of its area to the 3/2
MAX_HOLD = 1.0 / 60.0  # longest step between handovers of the water's forces [s]
SPRAY = "::spray"  # surface_stores' key of a body's spray droplets: its name and this
FOAM = "::foam"  # and of its foam and bubbles
RIVER = "::river"  # and of a river's height map, where it is not simulated in full
SEA = "::sea"  # and of the open sea drawn round an ocean tank
CAPS = "::caps"  # the foam on it (flip/whitecaps.py)
FOAM_COLOUR = (0.86, 0.9, 0.92)
SURFACE_KERNEL = 4.0  # spacings: a wide, well-smoothed kernel (FLIP's surface particles are noisier than MPM's;
# 2 spacings left grain-sized lumps on moving water, docs/LIQUID.md "Look"). LiquidBody's surface_smooth 0.9 goes with it, and
# surface_radius 1.2 spacings: the wide kernel's smoothing pulls the surface in, that keeps still water's level
MAX_SURFACE_LEVELS = 8  # levels of a water's stores (the film reads 9 at most; spray across 10 m made 10)
SPRAY_RADIUS = 0.4  # spacings: a droplet's radius (0.2 cells: millimetres at a 1 cm cell)


# what every body of water in one Liquid Solver shares
ONE_WATER = ("density", "flip", "viscosity", "tension", "contact_angle", "foam", "foam_life", "foam_speed", "foam_rise",
             "foam_most", "foam_spray", "foam_bubbles", "step_cells", "most_steps", "surface_radius", "surface_smooth",
             "surface_detail", "least_steps", "material", "temperature", "ambient", "convection", "emissivity", "contact")
MOLTEN = 0.001  # Pa s: how thick a hot liquid is at least, for there to be something that thickens as it sets (metals 0.001 to 0.007)


def shared_water(scene: Scene) -> dict:
    """The settings more water needs to join the scene's (empty: there is none yet). Its floor too: one water that has the
    ground plane gives it to all."""
    first = next((b for kinds in (("body",), ("inflow",)) for b in scene.liquid_bodies if b.flow in kinds), None)
    return {k: getattr(first, k) for k in (*ONE_WATER, "ground", "kill_height")} if first is not None else {}


def body_of(name: str) -> str:
    """The water a surface store belongs to (its own name, or its spray's, foam's, sea's or whitecaps')."""
    return name.removesuffix(SPRAY).removesuffix(FOAM).removesuffix(SEA).removesuffix(CAPS).removesuffix(RIVER)


class _Points:
    """Positions of one kind of particle (water or spray), copied in each frame, for ParticleSurface (which reads
    a core's device, replay and "x" buffer): room for ``cap``."""

    def __init__(self, core, cap: int):
        from ..simkit.prims import buffer

        self.dev, self.rp, self.cap, self.n = core.dev, core.rp, int(cap), int(cap)
        x = buffer(core.dev, 12 * max(self.cap, 2))
        self.bufs = {"x": x, "x0": x}  # (rest places: water has none, its surface textures stay where it is)
        self._p = np.zeros((0, 3), np.float32)

    def put(self, p: np.ndarray) -> None:
        self._p = np.ascontiguousarray(p, np.float32)
        self.n = len(self._p)
        if self.n:
            self.bufs["x"].copy_from_numpy(self._p.view(np.uint8).ravel())

    def read(self, name: str) -> np.ndarray:
        return self._p.copy()


class _Handover:
    """What the coupler handed over and what goes back (``LiquidSolver.before_checkpoint`` saves what is held between steps)."""

    def __init__(self):
        self.boxes: dict = {}
        self.fields = None
        self.meshes: dict = {}
        self.sheet = None  # (source, points): cloth in the water (a porous sheet, set_surface)
        self.sheet_j = None  # the impulse the cloth's drag gave the water since the water last stepped
        self.last_sheet = None  # the water at the cloth after the last step, held between steps
        self.dt = 0.0
        self.pushed = None
        self.last_forces: dict = {}  # the forces of the last step, held between steps
        self.went: dict = {}  # source -> how fast its boxes went in the last step (their added mass)
        self.surface_key = None
        self.surface_maker = None  # orrunfx.mpm.surface.ParticleSurface over the water's particles (not spray)
        self.spray_maker = None  # and one over the spray droplets
        self.foam_maker = None  # and one over the foam and bubbles
        self.surface_stores: dict = {}
        self.simbricks = None  # field parts as simkit bricks (rebuilt when the fields' version changes)
        self.field_version = None
        self.caps = SimpleNamespace(by={})  # (not checkpointed) the whitecaps' own tables
        self.shores = SimpleNamespace(by={})  # (not checkpointed) per big field part in open water: (what it was made from, the water it asks for)


RIVER_LINES = 1200  # grid lines a river is drawn with each way at most
CD = 1.05  # drag of a cube face on (Hoerner 1965), for things the full water does not hold
SHORE = 6.0  # tiles: a field part wider than this gets full water along its shore only, not all over


def _turn(q, v) -> np.ndarray:
    """``v`` (m, 3) turned by the quaternions ``q`` (m, 4; x, y, z, w)."""
    q, v = np.asarray(q, np.float64), np.asarray(v, np.float64)
    u = q[:, :3]
    return v + 2.0 * np.cross(u, np.cross(u, v) + q[:, 3:4] * v)


def _half_sizes(q, h) -> np.ndarray:
    """Half the size of the upright boxes round boxes of half extents ``h`` turned by ``q``."""
    h = np.asarray(h, np.float64)
    x, y, z = (np.abs(_turn(q, np.eye(3)[a] * h[:, a : a + 1])) for a in range(3))
    return x + y + z


def _box_sdf(half, planes=()):
    """Distance to a box, or to the convex solid of ``planes`` (n . x <= d) in it."""
    h, w = np.asarray(half, np.float64), np.asarray(planes, np.float64).reshape(-1, 4)

    def sdf(p):
        q = np.abs(p) - h
        d = np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(1), 0.0)
        return np.maximum(d, (p @ w[:, :3].T - w[:, 3]).max(1)) if len(w) else d

    return sdf


def _model_node(scene: Scene, b, what: str = "water"):
    """The graph, and the output a water (or a sand body) takes its shape from."""
    from ..core import nodegraph as G

    graph = scene.graph or {"nodes": {}}
    if not b.model or b.model not in graph["nodes"]:
        raise ValueError(f"{what} {b.name!r}: no node {b.model!r} to take its shape from (set Model to a field model's node)")
    g = G.Graph(graph)
    out = next((s.name for s in g.type_of(b.model).outputs if s.type == "field"), None)
    if out is None:
        raise ValueError(f"{what} {b.name!r}: node {b.model!r} is not a field model")
    return g, out


def model_field(scene: Scene, b, what: str = "water"):
    """The field model a water takes its shape from (None: it has a plain shape)."""
    if b.shape != "model":
        return None
    from ..fields.model import FieldModel

    g, out = _model_node(scene, b, what)
    f = g.evaluate(b.model, {}, 0.0, float(scene.settings.fps))[out]
    if not isinstance(f, FieldModel):
        raise ValueError(f"{what} {b.name!r}: node {b.model!r} is not a field model")
    lo, hi = f.bounds()
    if not np.isfinite([lo, hi]).all():
        raise ValueError(f"{what} {b.name!r}: the field of {b.model!r} is endless; cut it with a box first")
    return f


def seed_shape(b: LiquidBody, dx: float, field=None) -> np.ndarray:
    """``seed_body`` for a shape that is turned, grown, hollow, a cylinder or a model."""
    from ..coupling.forces import _rotate
    from ..flip.shapes import of_body

    try:
        c = of_body(b, field, dx).seeds(0.5 * dx, MAX_CELLS_PER_BODY)
    except ValueError as e:
        raise ValueError(f"water {b.name!r}: {e}") from None
    x = (c + np.random.default_rng(int(b.seed)).uniform(0.0, 1.0, c.shape)) * 0.5 * dx
    return 0.5 * (np.asarray(b.lo, np.float64) + np.asarray(b.hi, np.float64)) + x @ _rotate(b.rotation).T


def plain(b: LiquidBody) -> bool:
    """A box or ball as it stands: ``seed_body`` fills it."""
    return b.shape in ("box", "sphere") and not any(b.rotation) and b.grow == 0 and not b.skin


def seed_body(b: LiquidBody, spacing: float) -> np.ndarray:
    """Particle places of a body: one at a random place in each cell of a lattice ``spacing`` apart through its
    box (or the ball inside it)."""
    lo, hi = np.asarray(b.lo, np.float64), np.asarray(b.hi, np.float64)
    n = np.maximum(np.floor((hi - lo) / spacing + 1e-9).astype(np.int64), 1)
    if int(np.prod(n)) > MAX_CELLS_PER_BODY:
        raise ValueError(f"water {b.name!r}: {int(np.prod(n)):,} particles; use a bigger cell")
    g = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1).reshape(-1, 3)
    x = lo + (hi - lo - n * spacing) / 2 + (g.astype(np.float64) + 0.5) * spacing
    x += np.random.default_rng(int(b.seed)).uniform(-0.5, 0.5, x.shape) * spacing
    if b.shape == "sphere":
        c, r = (lo + hi) / 2, np.maximum((hi - lo) / 2, 1e-9)
        x = x[(((x - c) / r) ** 2).sum(1) <= 1.0]
    elif b.shape != "box":
        raise ValueError(f"water {b.name!r}: shape {b.shape!r} (box or sphere)")
    return x


def ocean_of(b: LiquidBody, dx: float, as_saved: bool = False):
    """The sea ``b`` is a piece of (flip/ocean.py), or None. Waves too short for cells of ``dx`` are left out."""
    if not b.ocean_wind > 0:
        return None
    from ..flip.ocean import Ocean

    return Ocean(wind=float(b.ocean_wind), fetch=1000.0 * float(b.ocean_fetch), direction=float(b.ocean_direction),
                 depth=float(b.ocean_depth), shortest=max(8.0 * dx, float(b.ocean_shortest)), seed=int(b.seed),
                 height=float(b.ocean_height), chop=float(b.ocean_chop), align=float(b.ocean_alignment),
                 against=float(b.ocean_against), peak=float(b.ocean_peak), as_saved=as_saved)


class LiquidSolver:
    """The scene's water bodies (one grid: the finest cell they ask for)."""

    ckpt_borrowed = ("_wind", "_t")  # ``before_checkpoint`` saves _t; the scene's force objects, shared by its solvers (core/checkpoint.py)

    offscreen_policies = ("catch_up",)  # besides freeze (core/activity.py)

    def __init__(self, name: str = "liquid"):
        self.name = name
        self.substeps = 1
        self.max_dt = None
        self.core = None

    @property
    def c(self):
        core = self.core
        assert core is not None, "build() the liquid solver first"
        return core

    # -- building ---------------------------------------------------------------------------------------------------
    def build(self, scene: Scene, device: str) -> None:
        from ..flip.core import FlipCore

        self.device = device
        self.cloth_two_way = bool(getattr(scene.settings, "cloth_unified", False))  # format 20+: cloth in water
        self.scene = scene
        self._wind: Any = None  # the scene's force objects (coupling.forces.ForceField)
        self.mixture = None  # (coupling.sediment.Sediment, the MPM solver) when material shares the water's cells
        self.bodies: list[LiquidBody] = [b for b in scene.liquid_bodies if b.solver == self.name]
        order = ("inflow", "drops", "outflow")
        self.bodies.sort(key=lambda b: order.index(b.flow) + 1 if b.flow in order else 0)  # (the first names the water)
        dx = min((float(b.cell) for b in self.bodies), default=0.02)
        if not dx > 0:
            raise ValueError("water: cell must be more than 0")
        self.dx = dx
        xs, vs = [], []
        self.ranges: dict[str, tuple[int, int | None]] = {}  # (None: to the end)
        n0 = 0
        saved = not getattr(scene.settings, "open_water", False)
        sea = ocean_of(self.bodies[0], dx, saved) if self.bodies else None  # (one body then: check_scene)
        wet = 0
        river = any(b.flow in RIVER_FLOWS for b in self.bodies)
        self.flows = [b for b in self.bodies if b.flow in order]
        # patches of full water place themselves
        self.open = river or sea is not None and bool(getattr(scene.settings, "open_water", False))
        self.river = None  # (flip.river.River) when the water runs over the ground
        for b in self.bodies if not self.open else ():
            if b in self.flows:
                continue
            if sea is not None:
                from ..flip.ocean import seed_tank

                x, v, wet = seed_tank(sea, b.lo, b.hi, dx, int(b.seed))
                v = v + np.asarray(b.velocity, np.float32)
            else:
                x = seed_body(b, dx / 2.0) if plain(b) else seed_shape(b, dx, model_field(scene, b))
                v = np.broadcast_to(np.asarray(b.velocity, np.float64), x.shape)
            xs.append(x)
            vs.append(v)
            self.ranges[b.name] = (n0, n0 + len(x))
            n0 += len(x)
        x = np.concatenate(xs).astype(np.float32) if xs else np.zeros((0, 3), np.float32)
        v = np.concatenate(vs).astype(np.float32) if vs else np.zeros((0, 3), np.float32)
        for b in self.flows:  # (what comes in is counted to the first of them)
            self.ranges[b.name] = (n0, None) if b is self.flows[0] else (0, 0)
        first = self.bodies[0] if self.bodies else LiquidBody("x")
        ground = 0.0 if (scene.tank is None and sea is None and any(b.ground for b in self.bodies)) else None
        kill = min((float(b.kill_height) for b in self.bodies), default=-100.0)
        self.core = FlipCore(dx, x, v, density=float(first.density), gravity=scene.settings.gravity, ground=ground,
                             kill_z=kill, flip=float(first.flip),
                             viscosity=max(float(first.viscosity), MOLTEN) if first.hot else float(first.viscosity),
                             tension=float(first.tension), contact_angle=float(first.contact_angle),
                             cfl=float(first.step_cells), most_rate=float(first.most_steps) * float(scene.settings.fps),
                             origin=(0.0, 0.0, 0.0 if river else float(first.hi[2])) if self.open else None,
                             multigrid=bool(getattr(scene.settings, "open_water", False)))
        self.core.least_rate = float(first.least_steps) * float(scene.settings.fps)
        self.core.sheet_by_mass = bool(getattr(scene.settings, "sims_together", False))  # (older files keep their results)
        self.core.fill_pores = bool(getattr(scene.settings, "tight_beds", False))
        if river:
            from ..flip.flood import Flood
            from ..flip.patches import Patches
            from ..flip.river import River

            self.solid_ground = ground is not None
            k = max(round((float(first.map_cell) or 4.0 * dx) / dx), 1)  # cells of full water to a map cell
            self.river = River(Flood(self.core.dev, self.core.rp, k * dx, self._ground, rough=float(first.roughness)))
            Patches(self.core, self.river, reach=float(first.ocean_reach), tile_cells=k * max(-(-8 // k), 1))
            self.ranges = {first.name: (0, None)}
        elif self.open and sea is not None:
            from ..flip.patches import Patches, Sea

            Patches(self.core, Sea(sea, float(first.hi[2])), reach=float(first.ocean_reach))
            self.ranges = {first.name: (0, None)} | {b.name: (0, 0) for b in self.flows}
        elif sea is not None:
            from ..flip.ocean import OceanTank

            OceanTank(self.core, sea, first.lo, first.hi, wet)
        self._rides = SimpleNamespace(solvers={}, names={b.attach_to for b in self.flows if b.attach_to})
        if self.flows:
            from ..flip.taps import Taps

            Taps(self.core, [self._flow(b, scene) for b in self.flows])
        self.heat = None  # (flip.heat.Heat) when the liquid cools and hardens
        if first.hot:
            from ..destruction.materials import structural
            from ..flip.heat import Heat

            self.heat = Heat(self.core, structural(first.material), float(first.temperature), float(first.ambient),
                             float(first.convection), float(first.emissivity), float(first.contact))
        self.foam = None
        if first.foam > 0 and (len(x) or self.open or self.flows):
            from ..flip.foam import Foam

            self.foam = Foam(self.core, amount=float(first.foam), life=float(first.foam_life), cap=int(first.foam_most),
                             speed=float(first.foam_speed), rise=float(first.foam_rise))
        self.static_boxes = np.zeros((0, 24), np.float32)
        if scene.tank is not None:  # walls reach down through the floor: no seam for water to be pushed into
            from ..flip.gates import tank_boxes

            self.static_boxes = tank_boxes(scene.tank.lo, scene.tank.hi)
        self._t = _Handover()
        self._box_src: list = []  # whose box each one is (None: the tank's)
        self.reset()

    def _flow(self, b: LiquidBody, scene: Scene):
        """An inflow or outflow for flip/taps.py, its keyframes played and riding what it rides on."""
        from ..core.animation import split_channel
        from ..coupling.forces import _matrix, _rotate, at_frame
        from ..flip.shapes import of_body
        from ..flip.taps import Drops, Flow, quat

        if b.flow == "drops":
            rows = np.array(b.drops, np.float64).reshape(-1, 5)
            rows[:, 4] /= float(b.density)
            return Drops(rows, self.dx, b.velocity, int(b.seed))
        field, fps = model_field(scene, b), float(scene.settings.fps)
        metered = b.litres > 0 or any(keys and split_channel(c)[0] == "litres" for c, keys in b.anim.items())

        def at(t: float) -> dict:
            p = at_frame(b, round(t * fps, 6))  # (summed times fall a hair short of a key)
            lo, hi = np.asarray(p["lo"], np.float64), np.asarray(p["hi"], np.float64)
            mid, R = 0.5 * (lo + hi), _rotate(p["rotation"])
            ride = self._ridden(b.attach_to, t) if b.attach_to else None
            if ride is not None:
                B = _matrix(ride[1])
                mid, R = np.asarray(ride[0], np.float64) + B @ mid, B @ R
            return {"middle": mid, "turn": quat(R), "half": 0.5 * np.abs(hi - lo), "on": bool(p["on"]),
                    "rate": 1e-3 * float(p["litres"]) if metered else None, "velocity": p["velocity"], "speed": p["speed"],
                    "push": p["push_out"], "inherit": p["inherit"], "spread": max(float(p["spread"]), 0.0)}

        return Flow(b.flow == "outflow", at, lambda half: of_body(b, field, self.dx, half), int(b.seed))

    def meet(self, solvers: dict) -> None:
        """The solvers whose boxes a tap or drain may ride on (after all are built)."""
        self._rides.solvers = {k: s for k, s in solvers.items() if k in ("rigid", "anim")}

    def _ridden(self, name: str, t: float):
        """Position and turn of the box ``name``: an animated one's at time ``t``, a rigid one's now."""
        from .animated import sample

        for kind, s in self._rides.solvers.items():
            if kind == "anim":
                moved = next((b for b in s.boxes if b.name == name), None)
                if moved is not None:
                    return sample(moved, t)
            elif name in (names := list(s.names)):
                q = np.asarray(s.body_transforms())[names.index(name)]
                return q[:3], q[3:7]
        return None

    def reset(self) -> None:
        self.c.reset()
        if self.c.taps is not None:
            self.c.taps.reset()
        if self.c.ocean is not None:
            self.c.ocean.reset()
        if self.river is not None:
            self.river.flood.reset()
            self.ground_key = b""
        if self.foam is not None:
            self.foam.reset()
        if self.mixture is not None:
            self.mixture[0].reset()
            self.c.set_sediment(None)
        self.time = 0.0
        self.frame_calls = 0
        self.asleep = False  # at rest with nothing moving it: calls are skipped, state kept
        self.calm = 0.0  # seconds the water has been calm
        self.slept_calls = 0
        self.frozen = False  # dormant off screen (core/activity.py)
        self.missed = 0.0  # seconds frozen under policy catch_up, still to simulate
        self._late = 0.0  # seconds it stood frozen for good: drops still to fall come that much later
        self.catch_up_steps = 0
        self.ckpt = np.zeros(0, np.uint8)
        self._policy = "freeze"
        self._last_boxes = None
        self._acc = 0.0  # handover time not yet stepped
        self._given = 0.0  # of which the force objects have acted for already
        self._t.last_forces, self._t.went, self._t.dt, self._t.pushed, self._t.surface_key = {}, {}, 0.0, None, None  # nothing old
        self._since_check = 0.0
        self.steps = 0
        self._t.dt = 0.0
        self._t.surface_key = None

    # -- checkpoints (core/checkpoint.py) ----------------------------------------------------------------------------
    def before_checkpoint(self) -> None:
        """What the coupler's exchange holds between steps, as one array: which parts it has differs from a fresh build's."""
        t = self._t
        out: dict[str, Any] = {"dt": np.float64(t.dt)}
        out |= {f"box/{s}/{i}": a for s, rec in t.boxes.items() for i, a in enumerate(rec)}
        for s, f in t.last_forces.items():
            out |= {f"force/{s}": f.force.numpy(), f"torque/{s}": f.torque.numpy()}
            if f.added_mass is not None:
                out[f"added/{s}"] = f.added_mass.numpy()
        out |= {f"went/{s}": v for s, v in t.went.items()}
        out |= {k: v for k, v in (("pushed", t.pushed), ("sheet_j", t.sheet_j)) if v is not None}
        if t.last_sheet is not None:
            out |= {f"last_sheet/{i}": v for i, v in enumerate(t.last_sheet)}
        file = io.BytesIO()
        cast(Any, np.savez)(file, **{k: np.asarray(v) for k, v in out.items()})
        self.ckpt = np.frombuffer(file.getvalue(), np.uint8).copy()

    def after_restore(self) -> None:
        import warp as wp

        from ..coupling.interfaces import ForceBatch

        with np.load(io.BytesIO(self.ckpt.tobytes()), allow_pickle=False) as z:
            got = {k: z[k] for k in z.files}
        t = self._t
        t.dt, t.surface_key, t.last_forces = float(got["dt"]), None, {}
        t.boxes = {s: tuple(got[f"box/{s}/{i}"] for i in range(2)) for s in {k.split("/")[1] for k in got if k.startswith("box/")}}
        for s in (k[6:] for k in got if k.startswith("force/")):
            f, tq = (cast(Any, wp.array)(got[f"{kind}/{s}"], dtype=wp.vec3, device=self.device) for kind in ("force", "torque"))
            added = got.get(f"added/{s}")
            t.last_forces[s] = ForceBatch(f, tq, wp.array(added, dtype=float, device=self.device) if added is not None else None)
        t.went = {k[5:]: v for k, v in got.items() if k.startswith("went/")}
        t.pushed, t.sheet_j = True if "pushed" in got else None, got.get("sheet_j")
        if "last_sheet/0" in got:
            t.last_sheet = (float(got["last_sheet/0"]), float(got["last_sheet/1"]), got["last_sheet/2"], got["last_sheet/3"])

    # -- coupling in ------------------------------------------------------------------------------------------------
    def set_colliders(self, source: str, colliders) -> None:
        from ..coupling.interfaces import BoxColliders, FieldColliders, MeshColliders

        if isinstance(colliders, BoxColliders):
            self._t.boxes[source] = _box_records(colliders)
        elif isinstance(colliders, FieldColliders):
            self._t.fields = colliders
        elif isinstance(colliders, MeshColliders):
            m = colliders.mesh
            pts = m.points.numpy()
            vel = m.velocities.numpy() if m.velocities is not None else np.zeros_like(pts)
            self._t.meshes[source] = (pts, m.indices.numpy().reshape(-1, 3), vel,
                                      np.full(m.indices.shape[0] // 3, colliders.thickness, np.float32))
        else:
            raise TypeError(f"liquid: colliders of type {type(colliders).__name__} from {source!r}")
        self._t.pushed = None

    def _push(self) -> None:
        t = self._t
        recs, src = [self.static_boxes], [None] * len(self.static_boxes)
        planes, nplanes = [], 0
        for s, (b, pl) in t.boxes.items():
            b = b.copy()
            has = b[:, 18] > 0
            b[has, 17] += nplanes
            planes.append(pl)
            nplanes += len(pl)
            recs.append(b)
            src += [s] * len(b)
        boxes = np.concatenate(recs) if recs else np.zeros((0, 24), np.float32)
        self.c.set_boxes(boxes, np.concatenate(planes) if planes else None)
        self._box_src = src
        meshes = list(t.meshes.values())
        if meshes:
            P, T, V, H = [], [], [], []
            off = 0
            for pts, tris, vel, thick in meshes:
                P.append(pts)
                T.append(tris + off)
                V.append(vel)
                H.append(np.broadcast_to(np.asarray(thick, np.float32), (len(tris),)))
                off += len(pts)
            self.c.set_mesh(np.concatenate(P), np.concatenate(T), np.concatenate(V), np.concatenate(H))
        else:
            self.c.set_mesh(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3)), 0.0)
        f = t.fields
        if f is not None and f.count and f.bricks is not None:
            if getattr(t, "field_version", None) != f.version or getattr(t, "simbricks", None) is None:
                from ..simkit.bricks import SimBricks

                t.simbricks = SimBricks(self.c.dev, f.bricks())
                t.field_version = f.version
            q, qd = f.transform.numpy(), f.velocity.numpy()
            lo, hi = f.lower.numpy(), f.upper.numpy()
            parts = np.zeros((f.count, 24), np.float32)
            parts[:, 0:7], parts[:, 7:13] = q, qd
            parts[:, 13] = np.arange(f.count)
            parts[:, 14], parts[:, 15] = f.thickness, f.friction
            parts[:, 22] = f.temperature.numpy()
            parts[:, 16:19], parts[:, 19:22] = lo - self.c.dx, hi + self.c.dx
            self.c.set_parts(t.simbricks, parts)
        elif self.c.n_parts:  # the field colliders are gone: so are their walls
            self.c.set_parts(None, np.zeros((0, 24), np.float32))
        t.pushed = True

    def set_forces(self, field) -> None:
        """Feel the scene's force objects (docs/FORCES.md): spray flies with the wind, a stirring force turns the water,
        pushes, springs and the like act on all of it, magnets on the bodies they take for iron."""
        from ..coupling.forces import FEELS
        from ..coupling.forces_gpu import PointForces
        from ..simkit.prims import buffer

        rows = [(a, 1 << 30 if b is None else b, float(field.row(n))) for n, (a, b) in self.ranges.items()]
        self._wind = field
        self._blow = SimpleNamespace(points=PointForces(self.c.dev, field, FEELS["water"], rp=self.c.rp), rows=len(rows),
                                     named=np.array([int(r[2]) for r in rows] or [0]),
                                     iron=buffer(self.c.dev, 0, np.array(rows or [(0, 0, 0)], np.float32)))

    def _pushed(self, dt: float) -> bool:
        """Give the water ``dt`` seconds of the force objects; whether any of it felt them."""
        from ..coupling.forces import FEELS

        field, who, b = self._wind, FEELS["water"], self._blow
        air, pull = (2 if field.in_mixture(self.name) else 1) if field.has_air(who) else 0, field.has_pull(who, b.named)
        if not self.c.n or not (air or pull):
            return False
        felt, speed = b.points.water(self.c, dt, b.iron, b.rows, air)
        self.c.max_speed = max(self.c.max_speed, speed)
        return felt

    # -- stepping ---------------------------------------------------------------------------------------------------
    def _colliders_move(self) -> bool:
        """Anything that could stir the water: a collider with a velocity, or one that moved since the last call."""
        t = self._t
        recs = [b for b, _ in t.boxes.values()]
        if any(len(b) and np.abs(b[:, 10:16]).max() > 0.0 for b in recs):
            return True
        if any(len(m[2]) and np.abs(m[2]).max() > 0.0 for m in t.meshes.values()):
            return True
        j = getattr(t, "sheet_j", None)
        if j is not None and np.abs(j).max(initial=0.0) > 0.0:
            return True
        f = t.fields
        if f is not None and f.count and np.abs(f.velocity.numpy()).max() > 0.0:
            return True
        now = np.concatenate([b[:, 0:10] for b in recs]) if recs else np.zeros((0, 10), np.float32)
        moved = self._last_boxes is None or self._last_boxes.shape != now.shape or not np.array_equal(
            self._last_boxes, now)
        self._last_boxes = now
        return moved

    def mixture_exchange(self, source: str) -> dict:
        """The last step's exchange with the MPM material in the water."""
        return {} if self.mixture is None else {"impulse": self.mixture[0].exchanged}

    def _material_moves(self) -> bool:
        """MPM material in or near the water that is not at rest either."""
        if self.mixture is None:
            return False
        exchange, mpm = self.mixture
        if mpm.c.max_speed < SLEEP_SPEED * math.sqrt(9.81 * self.c.dx):
            return False
        return exchange.active or exchange.near(mpm.c, self.c, 2.0 * mpm.c.dx + mpm.c.max_speed * SLEEP_CHECK)

    takes_mixture = "water"  # what a gas it shares cells with (Coupler, mode "mixture") reads it as

    def set_mixture(self, source: str, mpm) -> None:
        """Couple with an MPM solver's material through the grid (Coupler, mode "mixture")."""
        from ..coupling.sediment import Sediment

        g = math.sqrt(sum(float(a) ** 2 for a in self.scene.settings.gravity))
        exchange = Sediment(mpm.materials, 0.5 * mpm.c.dx, g)
        self.mixture = (exchange, mpm)
        mpm.set_fluid_listener(exchange)

    def _needs(self) -> list:
        """The water every thing in or near the open water asks for (flip/patches.py)."""
        t, patches = self._t, self.c.ocean
        out = []
        for b, _ in t.boxes.values():
            if self.river is not None:  # (what stands still is its ground)
                b = b[(b[:, 19] > 0) | (np.abs(b[:, 10:16]).max(1, initial=0.0) > 0)]
            if len(b):
                r = _half_sizes(b[:, 3:7], b[:, 7:10])
                out += [patches.need(c - h, c + h, v) for c, h, v in zip(b[:, :3], r, b[:, 10:13], strict=True)]
        for pts, _, vel, _ in t.meshes.values():
            if len(pts):
                out.append(patches.need(pts.min(0), pts.max(0), vel.mean(0)))
        if t.sheet is not None and len(t.sheet[1]):
            out.append(patches.need(t.sheet[1].min(0), t.sheet[1].max(0), np.zeros(3)))
        if self.mixture is not None:  # sand, snow, mud or jelly poured in
            box = self.mixture[1].c.block_bounds()
            if box is not None:
                out.append(patches.need(box[0], box[1], (0.0, 0.0, -self.mixture[1].c.max_speed)))
        f = t.fields
        if f is not None and f.count:
            q, qd = f.transform.numpy(), f.velocity.numpy()
            lo, hi = f.lower.numpy(), f.upper.numpy()
            r = _half_sizes(q[:, 3:7], 0.5 * (hi - lo))
            c = q[:, :3] + _turn(q[:, 3:7], 0.5 * (hi + lo))
            for k in range(f.count):
                if self.river is not None and not np.abs(qd[k]).max() > 0:
                    continue  # (it is the ground)
                big = float(2 * r[k, :2].max()) > SHORE * patches.size
                got = self._shore(f, k, q[k], c[k] - r[k], c[k] + r[k]) if big else [patches.need(c[k] - r[k], c[k] + r[k], qd[k, :3])]
                out += got
        if self.river is not None:
            from ..flip.patches import Need

            T = patches.size
            out += [Need(tuple(i * T), tuple((i + 1) * T), patches.source.highest())
                    for i in self.river.rough_water(T, self.c.dx)]
        if self.river is None:
            out += self._under_taps()
        return [n for n in out if n is not None]

    def _under_taps(self) -> list:
        """The sea's full water where a tap stands in it or its stream comes down, and round a drain."""
        patches, out = self.c.ocean, []
        for f in self.c.taps.flows if self.c.taps is not None else ():
            q = f.at(self.time)
            if not q["on"]:
                continue
            c, r = np.asarray(q["middle"]), np.full(3, float(np.linalg.norm(q["half"])))
            out.append(patches.need(c - r, c + r, np.zeros(3)))
            if not f.out:
                from ..flip.taps import turn

                v = np.asarray(q["velocity"], np.float64) + turn(np.asarray(q["turn"]), np.array([0.0, 0.0, float(q["speed"])]))
                g, up = -float(self.c.gravity[2]), max(float(c[2]) - patches.source.level, 0.0)
                t = (v[2] + math.sqrt(max(v[2] ** 2 + 2.0 * g * up, 0.0))) / g if g > 0 else 0.0
                d = np.array([c[0] + v[0] * t, c[1] + v[1] * t, patches.source.level])
                out.append(patches.need(d - r - 2.0 * self.c.dx, d + r + 2.0 * self.c.dx, np.zeros(3)))
        return out

    # -- a river's ground -------------------------------------------------------------------------------------------
    def _still(self) -> tuple[list, np.ndarray, list]:
        """The field parts, and the boxes that stand still with each one's planes: what a river runs over."""
        t, f = self._t, self._t.fields
        parts = [k for k in range(f.count) if not np.abs(f.velocity.numpy()[k]).max() > 0] if (
            f is not None and f.count and f.bricks is not None) else []
        boxes, planes = [self.static_boxes], [np.zeros((0, 4))] * len(self.static_boxes)
        for b, w in t.boxes.values():
            for r in b[(b[:, 19] == 0) & ~(np.abs(b[:, 10:16]).max(1) > 0)] if len(b) else ():
                boxes.append(r[None])
                planes.append(np.asarray(w, np.float64).reshape(-1, 4)[int(r[17]) : int(r[17] + r[18])])
        return parts, np.concatenate(boxes), planes

    def _ground(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """The ground's height at places (nan: none)."""
        from ..flip.river import ground_height

        assert self.river is not None  # (only a river asks)
        parts, boxes, planes = self._still()
        f = self._t.fields
        solids, lows, highs = [], [], []
        if parts and f is not None:
            q, lo, hi, stores = f.transform.numpy(), f.lower.numpy(), f.upper.numpy(), f.bricks()
            for k in parts:
                r = _half_sizes(q[k : k + 1, 3:7], 0.5 * (hi - lo)[k : k + 1])[0]
                c = q[k, :3] + _turn(q[k : k + 1, 3:7], 0.5 * (hi + lo)[k : k + 1])[0]
                solids.append((q[k, :3], q[k, 3:7], c - r, c + r, stores[k].sample_sdf))
        for b, w in zip(boxes, planes, strict=True):
            r = _half_sizes(b[None, 3:7], b[None, 7:10])[0]
            solids.append((b[:3], b[3:7], b[:3] - r, b[:3] + r, _box_sdf(b[7:10], w)))
        out = np.zeros(len(x)) if self.solid_ground else np.full(len(x), np.nan)
        if not solids:
            return out
        lows, highs = [s[2] for s in solids], [s[3] for s in solids]
        cell = self.river.cell

        def sdf(p):
            d = p[:, 2].copy() if self.solid_ground else np.full(len(p), 1e3)
            for at, turn, a, b, own in solids:
                off = np.linalg.norm(np.maximum(np.maximum(a - p, p - b), 0.0), axis=1)
                near = off < cell
                d = np.minimum(d, np.where(near, np.inf, off))
                if near.any():
                    back = np.array([-turn[0], -turn[1], -turn[2], turn[3]])
                    q = _turn(np.tile(back, (int(near.sum()), 1)), p[near] - at)
                    d[near] = np.minimum(d[near], np.asarray(own(q), np.float64))
            return d

        a, b = np.min(lows, 0), np.max(highs, 0)
        on = (x >= a[0]) & (x <= b[0]) & (y >= a[1]) & (y <= b[1])
        low = -0.5 * cell if self.solid_ground else float(a[2]) - 0.5 * cell
        out[on] = ground_height(sdf, x[on], y[on], low, float(b[2]) + cell, cell)
        return out

    def _run_river(self, h: float) -> None:
        """The river ``h`` seconds on, over the ground as it is now."""
        assert self.river is not None
        flood = self.river.flood
        parts, boxes, planes = self._still()
        f = self._t.fields
        key = boxes[:, :10].tobytes() + b"".join(w.tobytes() for w in planes)
        if parts and f is not None:
            key += np.array([f.version]).tobytes() + f.transform.numpy()[parts].tobytes()
        if not flood.nx:
            flood.inlets, flood.showers = self._inlets()
            flood.open()
            for b in self.bodies:
                mid = 0.5 * (np.asarray(b.lo, np.float64) + np.asarray(b.hi, np.float64))
                if b.flow == "lake":
                    flood.set_level(mid[0], mid[1], float(b.hi[2]), 0.5 * (np.asarray(b.hi) - np.asarray(b.lo))[:2])
        elif key != self.ground_key:
            flood.reground()
        self.ground_key = key
        flood.run(h)
        self.river.read()

    def _inlets(self) -> tuple[list, list]:
        from ..flip.flood import Inlet, Shower

        out, rain = [], []
        for b in self.bodies:
            lo, hi = np.asarray(b.lo, np.float64), np.asarray(b.hi, np.float64)
            c, r = 0.5 * (lo + hi), 0.5 * float(np.max((hi - lo)[:2]))
            if b.flow in ("spring", "drain"):
                out.append(Inlet(float(c[0]), float(c[1]), r, float(b.flow_rate) * (1.0 if b.flow == "spring" else -1.0)))
            elif b.flow == "rain":
                rain.append(Shower(tuple(lo[:2]), tuple(hi[:2]), float(b.flow_rate) / 3.6e6))
        return out, rain

    def _adrift(self, b: np.ndarray, planes: np.ndarray):
        """(row, force, torque) on each box that is in the sea but not in its full water (it sank out of it, or there
        was no room for more): the weight of the water it takes the place of, and drag by its speed through it."""
        patches = self.c.ocean
        c, r, w = b[:, :3].astype(np.float64), _half_sizes(b[:, 3:7], b[:, 7:10]), b[:, 13:16]
        v = b[:, 10:13] - patches.source.current(c[:, :2])
        rho, g = self.c.density, -float(self.c.gravity[2])
        under = np.clip((patches.source.height(c[:, :2], patches.time) - c[:, 2] + r[:, 2]) / np.maximum(2.0 * r[:, 2], 1e-9), 0.0, 1.0)
        for k in np.nonzero((under > 0.0) & (b[:, 19] > 0) & ~patches.holds(c, r))[0]:
            size = 2.0 * b[k, 7:10].astype(np.float64)
            vol = float(np.prod(size)) * self._filled(planes[int(b[k, 17]) : int(b[k, 17] + b[k, 18])], b[k, 7:10]) * under[k]
            speed, spin = float(np.linalg.norm(v[k])), float(np.linalg.norm(w[k]))
            area = vol ** (2.0 / 3.0)
            most = 1.0 / (2.0 * MAX_HOLD)  # (a light thing's drag must not turn it round within a step)
            drag = min(0.5 * CD * area * speed, vol * most)
            # (v: through the water, which may flow)
            turn = min(0.05 * CD * area * vol ** (2.0 / 3.0) * vol ** (1.0 / 3.0) * spin, 0.1 * vol ** (5.0 / 3.0) * most)
            yield k, rho * (np.array([0.0, 0.0, g * vol]) - drag * v[k]), -rho * turn * w[k]

    @staticmethod
    def _filled(planes: np.ndarray, half) -> float:
        """The share of the box of half extents ``half`` that is inside ``planes`` (n . x <= d)."""
        if not len(planes):
            return 1.0
        t = (np.arange(12) + 0.5) / 6.0 - 1.0
        p = np.stack(np.meshgrid(t, t, t, indexing="ij"), -1).reshape(-1, 3) * np.asarray(half, np.float64)
        return float((p @ planes[:, :3].T <= planes[:, 3] + 1e-9).all(1).mean())

    def _shore(self, f, k: int, at, lo, hi) -> list:
        """A big field part (an island, a cliff) asks for water only where its side meets the surface."""
        from ..flip.patches import Need

        t, patches = self._t, self.c.ocean
        key = (f.version, at.tobytes())
        kept = t.shores.by.get(k)
        if kept is None or kept[0] != key:
            s, T = patches.source, patches.size
            a, b = np.floor(lo[:2] / T).astype(int) - 1, np.ceil(hi[:2] / T).astype(int) + 1  # (its side may be a tile's)
            g = np.stack(np.meshgrid(np.arange(a[0], b[0]), np.arange(a[1], b[1]), indexing="ij"), -1).reshape(-1, 2).astype(np.float64)
            store = f.bricks()[k]

            def dist(xy):
                p = np.column_stack([xy, np.full(len(xy), s.level)])
                back = np.tile([-at[3], -at[4], -at[5], at[6]], (len(p), 1))
                return np.asarray(store.sample_sdf(_turn(back, p - at[:3])), np.float64)

            # at the part, and not wholly inside it: 4 x 4 places in the tile say so (deep inside, the stored distance
            # is the same all over)
            d = dist((g + 0.5) * T)
            g = g[np.abs(d) < 0.75 * T]
            q = (np.stack(np.meshgrid(range(4), range(4), indexing="ij"), -1).reshape(-1, 2) + 0.5) / 4.0
            g = g[(dist(((g[:, None] + q) * T).reshape(-1, 2)).reshape(-1, len(q)) > 0.0).any(1)]
            floor = max(s.level - s.base(self.c.dx), s.lowest())
            kept = (key, [Need(tuple(i * T), tuple((i + 1) * T), floor, tuple(i * T), tuple((i + 1) * T - 1e-6)) for i in g])
            t.shores.by[k] = kept
        return kept[1]

    def _due(self) -> float:
        """Time the water may go before its next step: what keeps it under a cell of motion per step (its own
        speed, a falling start, a moving collider), at most MAX_HOLD so lagged forces stay fresh."""
        c = self.c
        speed = c.max_speed + c.box_speed + 9.81 * MAX_HOLD
        if self.mixture is not None and self.mixture[0].active:
            speed = max(speed, self.mixture[1].c.max_speed + 9.81 * MAX_HOLD)
        if c.taps is not None:
            speed = max(speed, c.taps.speed + 9.81 * MAX_HOLD)
        return min(MAX_HOLD, c.cfl * c.dx / max(speed, 1e-6))

    def step(self, dt: float) -> None:
        """Called on every coupling handover; steps the water only when its own limit is due (the others may hand
        over far more often than water needs: XPBD rigid bodies at 24 per frame). In between, reaction forces
        hold their last value."""
        moving = self._colliders_move() or self._material_moves()
        if self.asleep and not moving and not self.frozen and self._wind is not None:
            moving = self._pushed(dt)
            self._given = dt if moving else 0.0  # already felt when the step it wakes for comes
        if self.c.taps is not None:
            self.c.taps.late = self._late + self.missed
            if self.asleep and not moving and (not self.frozen or self._policy == "catch_up"):
                moving = self.c.taps.stirs(self.time + dt)
        if self.asleep and moving:
            self.asleep, self.calm = False, 0.0
        self.time += dt
        self.frame_calls += 1
        self._t.dt = 0.0  # no new reaction forces unless the water steps now
        if self.asleep or self.frozen:
            self._t.went = {}  # (a body's speed from before is no speed of a step ago)
            self.slept_calls += 1
            if self.frozen and self._policy == "catch_up" and not self.asleep:
                self.missed += dt
            elif self.frozen and self._policy != "catch_up":
                self._late += dt
            if self.frozen and self.mixture is not None:
                self.mixture[0].release(self.mixture[1].c, self.c)
            if self.foam is not None and self.foam.n and not self.frozen:
                self.foam.step(dt)  # still water, but its foam goes on fading
            return
        self._acc += dt
        if self._acc < self._due() * (1.0 - 1e-6):
            return
        h, self._acc = self._acc, 0.0
        if self.c.taps is not None:
            self.c.taps.pause(self.time - h)  # (it may have slept)
        if self._wind is not None:
            moving = self._pushed(h - min(self._given, h)) or moving
            self._given = 0.0
        if self._t.pushed is None:
            self._push()
        sheet = getattr(self._t, "sheet", None)
        if sheet is not None or self.c.n_sheet:
            pts = sheet[1] if sheet is not None else np.zeros((0, 3), np.float32)
            j = getattr(self._t, "sheet_j", None)
            j = j if j is not None and len(j) == len(pts) else np.zeros((len(pts), 3))
            self.c.set_sheet(pts, j)  # every step, so an impulse is spent once
            self._t.sheet_j = None
        if self.open:
            if self.river is not None:
                self._run_river(h)
            self.c.ocean.aim(self._needs(), h)
        if self.mixture is not None:
            exchange, mpm = self.mixture
            exchange.step(mpm.c, self.c, h)
        else:
            self.c.run(h)
        if self.foam is not None:
            self.foam.step(h)
        self._t.dt = h
        self._t.pushed = None
        self.steps += 1
        moving = moving or self.c.taps is not None and self.c.taps.busy
        # calm: RMS particle speed under a tenth of a ripple's speed on this grid (the fastest particle never
        # is: FLIP keeps a few cm/s of jitter at the surface), checked every SLEEP_CHECK, for SLEEP_AFTER
        if moving:
            self.calm, self._since_check = 0.0, 0.0
            return
        self._since_check += h
        if self._since_check >= SLEEP_CHECK:
            v = self.c.read("v")
            if self.c.taps is not None:
                v = v[self.c.read("flag") < 2]
            rms = float(np.sqrt((v.astype(np.float64) ** 2).sum(1).mean())) if len(v) else 0.0
            calm = rms < SLEEP_SPEED * math.sqrt(9.81 * self.c.dx)
            self.calm = self.calm + self._since_check if calm else 0.0
            self._since_check = 0.0
            # (the sea never rests, and a hot liquid goes on cooling)
            self.asleep = self.calm >= SLEEP_AFTER and self.c.ocean is None and self.heat is None

    # -- activity regions (core/activity.py) ------------------------------------------------------------------------
    def regions(self):
        """The water's box (its active blocks) and fastest particle. One region: one pressure solve."""
        from ..core.activity import Regions

        if self.asleep:
            return Regions.empty()
        b = self.c.block_bounds()
        if b is None:
            return Regions.empty()
        return Regions(b[0][None], b[1][None], np.array([float(self.c.max_speed)]))

    def set_relevance(self, levels, policy: str = "freeze") -> None:
        """Dormant off screen: frozen (state kept, continues where it stopped, or catches up first: policy catch_up)."""
        # (never the sea or a river: its full water is only a part of what is in view)
        self.frozen = not self.open and levels is not None and len(levels) > 0 and int(levels[0]) == 0
        # (water that shares its room with sand goes on from where it stopped: the sand has not waited)
        self._policy = policy if self.mixture is None else "freeze"
        if self._policy != "catch_up":
            self._late += self.missed
            self.missed = 0.0

    def catch_up(self, budget: float) -> float:
        """In view again after catch_up: simulate up to ``budget`` seconds of the time it missed, with the colliders where
        they are now (between frames). Returns the time still missed."""
        if self.missed <= 0.0 or self.frozen:
            return self.missed
        until = max(0.0, self.missed - budget)
        while self.missed > until + 1e-9:
            h = min(self._due(), self.missed - until)
            if self.c.taps is not None:
                self.c.taps.late = self._late
                self.c.taps.pause(self.time - self.missed)
            if self._wind is not None:
                self._pushed(h)
            self._push()
            self.c.run(h)
            if self.foam is not None:
                self.foam.step(h)
            self.missed -= h
            self.steps += 1
            self.catch_up_steps += 1
        self.missed = until
        self._t.dt, self._t.pushed, self._t.surface_key = 0.0, None, None  # (what floats feels the water's next step, not these)
        return self.missed

    # -- coupling out -----------------------------------------------------------------------------------------------
    def set_surface(self, source: str, surface) -> None:
        """Cloth in the water (coupling rule cloth -> liquid, lagged; ``surface()``: points, velocities, triangles,
        thickness): a porous sheet. The cloth follows the water's flow through a stiff drag in its own solve
        (``surface_flow``) and hands the drag's impulse back (``set_surface_impulses``), which the water takes as
        a force on its faces: momentum goes both ways and nothing is launched (a light sheet held as a wall at its
        own speed by the water's pressure would be: the added-mass trap). Water does seep through it, as through
        real fabric."""
        pts = np.asarray(surface[0], np.float32).reshape(-1, 3)
        self._t.sheet = (source, pts)

    def set_surface_impulses(self, source: str, impulses) -> None:
        """The impulse [N s] the cloth's drag gave the water at each of its points since the last handover."""
        if impulses is None:
            return
        imp = np.asarray(impulses, np.float64).reshape(-1, 3)
        t = self._t
        j = getattr(t, "sheet_j", None)
        t.sheet_j = imp.copy() if j is None or j.shape != imp.shape else j + imp

    def liquid_field(self):
        """The water for hair to get wet in (rule liquid -> hair, mode "field")."""
        from ..coupling.liquid import CoreLiquid

        c = self.c
        return CoreLiquid(c, float(c.dx), float(c.density * c.dx**3 / 8), float(c.density)) if c.n else None

    def surface_flow(self, source: str):
        """Two way with cloth: (water density, cell, share of the last step each cloth point sat in water, the
        water's velocity there); held between the water's steps. None: not this source, or not stepped yet."""
        t = self._t
        sheet = getattr(t, "sheet", None)
        if sheet is None or sheet[0] != source:
            return None
        if t.dt <= 0:
            return t.last_sheet
        wet, u = self.c.sheet_water()
        if len(wet) != len(sheet[1]):
            return None
        t.last_sheet = (self.c.density, self.c.dx, wet.astype(np.float32), u.astype(np.float32))
        return t.last_sheet

    def reaction_forces(self, source: str):
        """Forces and torques the water gave the bodies of ``source`` over the last call (its pressure on them:
        buoyancy, drag, splashes), as a Warp force batch."""
        import warp as wp

        from ..coupling.interfaces import ForceBatch

        rec = self._t.boxes.get(source)
        if rec is None:
            return None
        if self._t.dt <= 0:  # not stepped on this handover (or asleep): the last forces hold
            return self._t.last_forces.get(source)
        imp = self.c.box_impulses()
        src = np.array([s == source for s in self._box_src], bool)
        if not len(imp) or not src.any():
            return None
        body = rec[0][:, 20].astype(np.int64)
        n = int(body.max()) + 1 if len(body) else 0
        f = np.zeros((n, 3), np.float32)
        tq = np.zeros((n, 3), np.float32)
        np.add.at(f, body, imp[src, :3] / self._t.dt)
        np.add.at(tq, body, imp[src, 3:] / self._t.dt)
        added = self._added_mass(source, rec[0], body, imp[src, :3], f)
        if self.open:
            for k, force, torque in self._adrift(*rec):
                f[body[k]] += force
                tq[body[k]] += torque
        out = ForceBatch(wp.array(f, dtype=wp.vec3, device=self.device), wp.array(tq, dtype=wp.vec3, device=self.device),
                         wp.array(added, dtype=float, device=self.device))  # fmt: skip
        self._t.last_forces[source] = out
        return out

    def _added_mass(self, source: str, b: np.ndarray, body: np.ndarray, imp: np.ndarray, f: np.ndarray) -> np.ndarray:
        """[kg] water that has to move along with each body the water touches. The water meets a body as a wall that goes
        its own way, so the push it gives is the one for the speed the body had: a body lighter than the water it drives
        would be thrown out (foam dropped in a pool, at 60 m/s). With this inertia it isn't. The push already holds what
        the water took at the body's present acceleration, so ``f`` gets that back: nearly all of it from a few hundred
        kg/m^3 up, next to none for foam, whose bobbing it would drive (it comes a step late)."""
        v = b[:, 10:13].astype(np.float64)
        was = self._t.went.get(source)
        self._t.went[source] = v
        side = 2.0 * b[:, 7:10].astype(np.float64)
        faces = np.stack([side[:, 1] * side[:, 2], side[:, 2] * side[:, 0], side[:, 0] * side[:, 1]], 1)
        m = ADDED * self.c.density * (faces**1.5).mean(1) * (imp != 0.0).any(1)
        out = np.zeros(len(f), np.float32)
        np.add.at(out, body, m)
        if was is not None and len(was) == len(v):
            own = b[:, 21].astype(np.float64) ** 2
            np.add.at(f, body, (m * own / np.maximum(own + (0.2 * m) ** 2, 1e-12))[:, None] * (v - was) / self._t.dt)
        # What floats is lifted by the water line it had two steps ago (its place is a step old when the water moves, and
        # the push is held for one more), and a lift that comes late makes it bob higher and higher: so the lift is moved
        # on by how far it rose or sank since.
        whole = self.c.density * max(-float(self.c.gravity[2]), 0.0) * side.prod(1)  # the lift when all of it is under
        if whole.any():
            under = np.divide(imp[:, 2] / self._t.dt, whole, out=np.zeros(len(whole)), where=whole != 0.0)
            tall = 2.0 * _half_sizes(b[:, 3:7], b[:, 7:10])[:, 2]
            breaks = np.where(under > 0.0, np.clip(5.0 * (1.0 - under), 0.0, 1.0), 0.0)  # only what breaks the surface
            np.add.at(f, (body, 2), -2.0 * self._t.dt * breaks * whole / tall * v[:, 2])
        return out

    # -- the water's surface -----------------------------------------------------------------------------------------
    def surface_stores(self) -> dict:
        """The water's surface now as brick stores built on the GPU (orrunfx.mpm.surface's particle surface), made
        once per call: {first body's name: the water (its particles in the water, a wide smoothed kernel), that name
        + SPRAY: the spray as small droplets, + FOAM: its foam and bubbles as smaller specks}. Their grids grow (rebuilt with room to spare) when the water leaves
        them: there is no domain box."""
        t = self._t
        if t.surface_key == self.frame_calls:
            return t.surface_stores
        out: dict = {}
        if self.c.n and self.bodies:
            x, f = self.c.read("x"), self.c.read("flag")
            name = self.bodies[0].name
            if self.c.ocean is not None:  # (what the sea's floor holds under a patch is no surface)
                own = self._drawn(x) & (f != 2)
                x, f = x[own], f[own]
            for key, kind, attr in ((name, 0, "surface_maker"), (name + SPRAY, 1, "spray_maker")):
                pts = x[f == kind]
                if len(pts):
                    out[key] = self._surface(attr, pts, key, spray=kind == 1)
            if self.foam is not None and self.foam.n:
                pts = self.foam.positions(self.bodies[0].foam_spray, self.bodies[0].foam_bubbles)
                if len(pts):
                    out[name + FOAM] = self._surface("foam_maker", pts, name + FOAM, spray=True, cap=self.foam.cap)
        t.surface_stores, t.surface_key = out, self.frame_calls
        return out

    def surface_flows(self) -> dict:
        """How fast each of ``surface_stores``' surfaces goes (core/flow_cells.py), by the same names: motion blur."""
        from ..core.flow_cells import SAMPLES, cells_of

        if not self.c.n or not self.bodies:
            return {}
        k = max(1, -(-self.c.n // SAMPLES))  # before the copies below, so millions of particles cost little
        x, v, f = (self.c.read(q)[::k] for q in ("x", "v", "flag"))
        name, cell = self.bodies[0].name, 2.0 * float(self.c.dx)
        out = {name: cells_of(x[f == 0], v[f == 0], cell), name + SPRAY: cells_of(x[f == 1], v[f == 1], cell)}
        if self.foam is not None and self.foam.n:
            a = self.foam.read()
            out[name + FOAM] = cells_of(a[:, :3], a[:, 3:6], cell)
        return {k: c for k, c in out.items() if c is not None}

    def sea_meshes(self) -> dict:
        """The open sea drawn round an ocean tank: {the water's name + SEA: (points, triangles)}, a sheet with the tank
        left out. Its triangles stay the same from frame to frame."""
        tank = self.c.ocean
        if tank is None or self.river is None and not self.bodies[0].ocean_extent > 0:
            return {}
        name = self.bodies[0].name
        store = self.surface_stores().get(name)

        def top(xy, z):
            """Where the drawn water's surface crosses above ``xy``, within 3 cells of ``z`` (nan: nowhere)."""
            if store is None or not len(xy):  # no water left in the patch
                return np.full(len(xy), np.nan)
            up = np.linspace(3.0, -3.0, 25) * self.c.dx  # from above: the first water met
            p = np.concatenate([np.column_stack([xy, z + q]) for q in up])
            d = np.asarray(store.sample_sdf(p), np.float64).reshape(len(up), -1)
            k = np.argmax(d < 0.0, 0)
            i = np.arange(len(xy))
            a, b = d[np.maximum(k - 1, 0), i], d[k, i]
            at = up[np.maximum(k - 1, 0)] + (up[k] - up[np.maximum(k - 1, 0)]) * a / np.where(a - b > 0, a - b, 1.0)
            return np.where((k > 0) & (b < 0.0), z + at, np.nan)

        b = self.bodies[0]
        if self.river is not None:
            r = self.river
            if not r.flood.nx or not (r.now[..., 3] > 0).any():
                return {}
            lo = np.asarray(r.corner) + 0.5 * r.cell
            s = tank.sheet(0.0, lo, lo + (np.asarray(r.shape) - 1) * r.cell, RIVER_LINES, top, 1.0 * r.cell, r.drawn())
            used, tris = np.unique(s.triangles, return_inverse=True)
            return {name + RIVER: (s.points[used], tris.reshape(-1, 3).astype(np.int32))}
        if self.open:
            s = tank.sheet(float(b.ocean_extent), b.lo, b.hi, top=top)
        else:
            s = tank.sheet(float(b.ocean_extent), top=top)
        out = {name + SEA: (s.points, s.triangles)}
        if self.open and b.whitecaps > 0:
            t = self._t
            if t.caps.by.get("of") is not tank.source:
                from ..flip.whitecaps import Whitecaps

                t.caps.by = {"of": tank.source, "caps": Whitecaps(tank.source.ocean, float(b.whitecaps))}
            pts, tris = t.caps.by["caps"].mesh(s, tank.time, 0.5 * (np.asarray(b.lo) + np.asarray(b.hi)))
            if len(tris):
                out[name + CAPS] = (pts, tris)
        return out

    def _drawn(self, x: np.ndarray) -> np.ndarray:
        """Which particles the simulated water's surface is drawn from: those of the patch and the layer round it (so
        that the surface goes on level past the patch's sides)."""
        o = self.c.ocean
        if not self.open:
            pad = 2.0 * self.c.dx
            return ((x[:, :2] >= o.lo[:2] - pad) & (x[:, :2] <= o.hi[:2] + pad)).all(1)
        return np.ones(len(x), bool)

    def _surface(self, attr: str, pts: np.ndarray, name: str, spray: bool, cap: int = 0):
        from ..mpm.surface import ParticleSurface
        from ..unified.bricks import BRICK

        t = self._t
        lo = np.asarray(pts.min(0), np.float64)
        hi = np.asarray(pts.max(0), np.float64)
        mk = getattr(t, attr)
        if mk is None or (lo < mk.bounds[0]).any() or (hi > mk.bounds[1]).any() or len(pts) > mk.core.cap:
            span = float(np.max(hi - lo))
            room = min(max(0.5 * span, 0.25), 2.0)
            # the store's finest cell, coarser when spray has spread far: its levels stay within what the film reads
            b = self.bodies[0]
            cell = max(0.25 * self.c.dx / (1.0 if spray else float(b.surface_detail)), (span + 2.0 * room) / (BRICK * 2.0 ** MAX_SURFACE_LEVELS))
            points = _Points(self.c, max(len(pts), cap or self.c.n))
            if spray:
                mk = ParticleSurface(points, lo - room, hi + room, 0.5 * self.c.dx, cell=cell, aniso=False,
                                     radius=SPRAY_RADIUS, loose=True)
            else:
                mk = ParticleSurface(points, lo - room, hi + room, 0.5 * self.c.dx, cell=cell, kernel=SURFACE_KERNEL,
                                     smooth=float(b.surface_smooth), radius=float(b.surface_radius))
            setattr(t, attr, mk)
        mk.core.put(pts)
        mk.n = len(pts)
        return mk.store(name, x=pts)

    # -- results ----------------------------------------------------------------------------------------------------
    def positions(self, name: str | None = None) -> np.ndarray:
        x = self.c.read("x")
        if name is None:
            return x
        a, b = self.ranges[name]
        return x[a:b]  # (b None: open water's, all of them)

    def velocities(self, name: str | None = None) -> np.ndarray:
        v = self.c.read("v")
        if name is None:
            return v
        a, b = self.ranges[name]
        return v[a:b]

    def flags(self, name: str | None = None) -> np.ndarray:
        """0 water, 1 spray (a droplet in the air), 2 gone (below the kill height)."""
        f = self.c.read("flag")
        if name is None:
            return f
        a, b = self.ranges[name]
        return f[a:b]

    def particle_radius(self) -> float:
        return 0.25 * self.c.dx

    def particle_mass(self) -> float:
        """kg"""
        return float(self.c.density) * self.c.dx**3 / 8.0

    def hardening(self) -> SimpleNamespace:
        """A hot liquid's particles that are there: their places ``x``, ``temperature`` [K], when each ``set`` [s] (inf: it is
        liquid) and the ``mass`` of one [kg]."""
        if self.heat is None:
            raise ValueError("this water carries no heat")
        here = self.flags() < 2
        return SimpleNamespace(x=self.positions()[here], temperature=self.heat.temperatures()[here], set=self.heat.set_times()[here],
                               mass=self.particle_mass())

    def stats(self) -> dict:
        c = self.c
        n = int((c.read("flag") < 2).sum()) if (self.open or c.taps is not None) and c.n else int(c.n)  # (these keep spare ones)
        return {"particles": n, "bodies": len(self.bodies), "cell": c.dx, "blocks": c.active_blocks(),
                "pool": int(c.cap), "substeps": int(c.last_substeps), "max_speed": float(c.max_speed),
                "pool_grows": int(c.grows), "pressure_iterations": int(c.last_iters),
                "viscosity_iterations": int(c.last_vis_iters),
                "unconverged": int(c.unconverged), "spray": int(c.spray), "foam": dict(self.foam.kinds) if self.foam is not None else {}, "gone": int(c.dead),
                **({"came_in": int(c.taps.given), "went_out": int(c.taps.taken), "no_room": int(c.taps.missing)} if c.taps is not None else {}),
                "liquid_cells": int(getattr(c, "liquid_cells", 0)), "asleep": bool(self.asleep),
                "left_out": int(self.c.ocean.short) if self.open else 0,  # (things with no room for full water round them)
                "river_full": bool(self.river is not None and self.river.flood.full),  # (its map has no room to spread further)
                "slept_calls": int(self.slept_calls), "steps": int(self.steps), "frozen": bool(self.frozen), "missed": float(self.missed), "catch_up_steps": int(self.catch_up_steps), **self._heat_stats(),
                "mass": n * self.particle_mass()}

    def _heat_stats(self) -> dict:
        if self.heat is None:
            return {}
        h = self.hardening()
        done = np.isfinite(h.set)
        return {"mean_temperature": float(h.temperature.mean()) if len(h.x) else 0.0, "hardened": int(done.sum()),
                "hardened_mass": float(done.sum() * h.mass)}

    def state_arrays(self) -> list:
        return []

    def nonfinite(self) -> int:
        x = self.c.read("x")
        return int((~np.isfinite(x)).any(1).sum())

    def close(self) -> None:
        if self.core is not None:
            self.c.close()
            self.core = None


def default_rules(solvers: dict, rules: list) -> list[dict]:
    """Coupling the scene gets unless it names its own for the liquid solver (see the module docstring)."""
    have = {(r.source, r.target) for r in rules}
    out = []
    if ("liquid", "gas") not in have and getattr(solvers.get("gas"), "mixes", False):
        out.append({"source": "liquid", "target": "gas", "mode": "mixture"})
    if ("mpm", "liquid") not in have and getattr(solvers.get("mpm"), "in_fluids", False):
        out.append({"source": "mpm", "target": "liquid", "mode": "mixture"})
    if not any(r.target == "liquid" for r in rules):
        for src, mode in (("rigid", "lagged"), ("anim", "one_way"), ("field", "one_way"), ("character", "one_way")):
            if src in solvers and (src, "liquid") not in have:
                out.append({"source": src, "target": "liquid", "mode": mode})
        # cloth in water, both ways (the water's pressure on the cloth comes back as surface forces), in files of
        # format 20 and newer only: older scenes had cloth pass through water and keep doing so
        cloth = solvers.get("cloth")
        if (cloth is not None and ("cloth", "liquid") not in have and hasattr(cloth, "surface")
                and getattr(solvers.get("liquid"), "cloth_two_way", False)):
            out.append({"source": "cloth", "target": "liquid", "mode": "lagged"})
    return out


def _check_one_water(b: LiquidBody, first: LiquidBody) -> None:
    if any(getattr(b, k) != getattr(first, k) for k in ONE_WATER):
        raise ValueError(f"water {b.name!r}: density, splash, thickness, surface tension, contact angle, foam, steps, "
                         f"surface and heat must match {first.name!r} (one liquid solver "
                         "simulates one water; give other water its own Liquid Solver)")


def _check_hot(b: LiquidBody) -> None:
    from ..destruction.materials import structural

    try:
        m = structural(b.material)
    except KeyError:
        raise ValueError(f"water {b.name!r}: no material {b.material!r}") from None
    if m.melting_point <= 0 or m.specific_heat <= 0 or m.latent_heat <= 0 or m.conductivity <= 0:
        raise ValueError(f"water {b.name!r}: {b.material} has no melting point or heat values: it cannot pour and harden")
    if b.temperature < m.melting_point:
        raise ValueError(f"water {b.name!r} starts at {b.temperature:.0f} K, below {b.material}'s melting point ({m.melting_point:.0f} K)")
    if not b.ambient > 0 or min(b.convection, b.contact) < 0 or not 0 <= b.emissivity <= 1:
        raise ValueError(f"water {b.name!r}: the air is over 0 K, cooling cannot be negative, and emissivity is 0 to 1")
    if b.flow in RIVER_FLOWS or b.ocean_wind > 0:
        raise ValueError(f"water {b.name!r}: a sea or river cannot be hot")


def _check_kinds(b: LiquidBody) -> None:
    """Every value is of its field's kind (a file changed by hand can hold anything), and the numbers are finite."""
    finite = lambda v: isinstance(v, Real) and not isinstance(v, bool) and math.isfinite(v)  # noqa: E731
    row = lambda v, n: isinstance(v, (list, tuple, np.ndarray)) and len(v) == n and all(finite(k) for k in v)  # noqa: E731
    if not isinstance(b.drops, (list, tuple, np.ndarray)) or not all(row(r, 5) for r in b.drops):
        raise ValueError(f"water {b.name!r}: drops must be rows of five finite numbers (time, x, y, z, kg)")
    for f in fields(LiquidBody):
        v, kind = getattr(b, f.name), f.type if isinstance(f.type, str) else f.type.__name__
        if kind == "Vec3" and not row(v, 3):
            raise ValueError(f"water {b.name!r}: {f.name} must be three finite numbers")
        if kind in ("float", "int") and not finite(v):
            raise ValueError(f"water {b.name!r}: {f.name} must be a finite number")
        if kind == "bool" and not (isinstance(v, (bool, np.bool_)) or v == 0 or v == 1):
            raise ValueError(f"water {b.name!r}: {f.name} must be on or off")
        if kind == "str" and not isinstance(v, str) or kind == "dict" and not isinstance(v, dict):
            raise ValueError(f"water {b.name!r}: {f.name} must be {'text' if kind == 'str' else 'a table'}")


def check_scene(scene: Scene) -> None:
    """Refuse water the solver could not build, before anything is allocated (validate_scene calls it)."""
    from ..core.validate import MAX_PARTICLES

    total: dict[str, int] = {}
    for b in scene.liquid_bodies:
        _check_kinds(b)
        if b.shape not in LIQUID_SHAPES:
            raise ValueError(f"water {b.name!r}: shape {b.shape!r} (one of {', '.join(LIQUID_SHAPES)})")
        if not b.cell > 0:
            raise ValueError(f"water {b.name!r}: cell must be more than 0")
        if not b.density > 0:
            raise ValueError(f"water {b.name!r}: density must be more than 0")
        if not 0.0 <= b.flip <= 1.0:
            raise ValueError(f"water {b.name!r}: splash (flip) must be 0 to 1")
        if b.viscosity < 0 or b.tension < 0:
            raise ValueError(f"water {b.name!r}: thickness and surface tension cannot be negative")
        if b.foam < 0 or not b.foam_life > 0:
            raise ValueError(f"water {b.name!r}: foam cannot be negative and has to last more than 0 seconds")
        if not b.foam_speed > 0 or b.foam_rise < 0 or b.foam_most < 1:
            raise ValueError(f"water {b.name!r}: foam has to start at a speed over 0, its bubbles cannot sink, and there has "
                             "to be room for some")
        if not b.step_cells > 0 or b.most_steps < 0:
            raise ValueError(f"water {b.name!r}: a step has to cross more than 0 cells, and the most steps cannot be negative")
        if not (b.surface_radius > 0 and b.surface_detail > 0 and 0.0 <= b.surface_smooth <= 1.0):
            raise ValueError(f"water {b.name!r}: the surface's thickness and detail must be more than 0, its smoothing 0 to 1")
        if min(b.ocean_height, b.ocean_chop, b.ocean_shortest, b.ocean_alignment, b.ocean_peak) < 0 or not 0 <= b.ocean_against <= 1:
            raise ValueError(f"water {b.name!r}: the waves' settings cannot be negative, and the share against the wind is 0 to 1")
        if not 0.0 < b.contact_angle < 180.0:
            raise ValueError(f"water {b.name!r}: contact angle must be between 0 and 180 degrees")
        if b.flow not in FLOWS:
            raise ValueError(f"water {b.name!r}: flow {b.flow!r} (one of {', '.join(FLOWS)})")
        if b.flow_rate < 0 or b.roughness < 0 or b.map_cell < 0:
            raise ValueError(f"water {b.name!r}: the flow, the ground's roughness and the map's cell cannot be negative")
        if b.litres < 0 or b.grow < 0 or b.least_steps < 0 or not 0 <= b.spread < 90:
            raise ValueError(f"water {b.name!r}: litres, growth and the fewest steps cannot be negative, and the spread is 0 to 90 "
                             "degrees")
        if b.most_steps and b.least_steps > b.most_steps:
            raise ValueError(f"water {b.name!r}: the fewest steps a frame are more than the most")
        if b.shape == "model":
            _model_node(scene, b)  # (not cooked here: a file whose model is lost still has to open)
        same = [o for o in scene.liquid_bodies if o.solver == b.solver]
        if any(o.flow in RIVER_FLOWS for o in same):
            if any(o.flow not in RIVER_FLOWS for o in same) or b.ocean_wind > 0 or scene.tank is not None:
                raise ValueError(f"water {b.name!r}: a river's springs, drains, rain and lakes are the only water of their "
                                 "solver, in a scene without a tank or sea")
            if any(getattr(b, k) != getattr(same[0], k) for k in (*ONE_WATER, "roughness", "map_cell")):
                raise ValueError(f"water {b.name!r}: thickness, foam, the ground's roughness and the map's cell must match "
                                 f"{same[0].name!r} (it is one river)")
            continue
        first = next((o for o in same if o.flow == "body"), next((o for o in same if o.flow in ("inflow", "drops")), same[0]))
        if b.hot:
            _check_hot(b)
        if b.flow == "drops":
            rows = np.array(b.drops, np.float64).reshape(-1, 5)
            if first.ocean_wind > 0:
                raise ValueError(f"water {b.name!r}: drops cannot fall into an open sea; use an inflow")
            if not np.isfinite(rows).all() or (len(rows) and float(np.min(rows[:, 4])) < 0):
                raise ValueError(f"water {b.name!r}: a drop is seconds, a place and a mass of 0 or more")
            cell = min(float(o.cell) for o in same)
            total[b.solver] = total.get(b.solver, 0) + int(rows[:, 4].sum() / b.density / (cell / 2) ** 3)
            if total[b.solver] > MAX_PARTICLES:
                raise ValueError(f"water {b.name!r}'s drops are ~{total[b.solver]:,} particles; the limit is {MAX_PARTICLES:,} (use a "
                                 "bigger cell)")
            _check_one_water(b, first)
            continue
        if b.flow in TAP_FLOWS:
            if b.attach_to and b.attach_to not in {o.name for o in (*scene.rigid_boxes, *scene.animated_boxes)}:
                raise ValueError(f"water {b.name!r} rides on {b.attach_to!r}, which is not a rigid or animated box")
            if first.ocean_wind > 0 and not scene.settings.open_water:
                raise ValueError(f"water {b.name!r}: in files saved before format 32 the sea has no taps or drains")
            if b.flow == "inflow":
                _check_one_water(b, first)
            continue
        if b.ocean_wind > 0:
            if (not plain(b) or b.shape != "box" or scene.tank is not None
                    or sum(o.flow == "body" for o in same) > 1):
                raise ValueError(f"water {b.name!r}: a piece of the ocean is a box, the only water of its solver, in a "
                                 "scene without a tank")
            if not b.ocean_fetch > 0 or min(b.ocean_depth, b.ocean_extent, b.ocean_reach, b.whitecaps) < 0:
                raise ValueError(f"water {b.name!r}: the wind's run must be more than 0, the sea's depth, the part "
                                 "drawn, the full water round things and the whitecaps not negative")
            if scene.settings.open_water:
                continue  # (its box is not what is simulated)
        # every body is seeded at its solver's finest cell (build), not its own
        cell = min(float(o.cell) for o in scene.liquid_bodies if o.solver == b.solver)
        _check_one_water(b, first)
        n = int(np.prod(np.maximum(np.floor((np.asarray(b.hi, float) - np.asarray(b.lo, float)) / (cell / 2)), 1)))
        total[b.solver] = total.get(b.solver, 0) + n
        if total[b.solver] > MAX_PARTICLES:
            raise ValueError(f"water {b.name!r} brings its solver to ~{total[b.solver]:,} particles; the limit is "
                             f"{MAX_PARTICLES:,} (use a bigger cell or less water)")
