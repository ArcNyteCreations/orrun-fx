# SPDX-License-Identifier: GPL-3.0-or-later
"""Fibre solver (phase H2): guide fibres that bend like the material they are made of, hold their groom,
never stretch, and rest on the body without jitter.

One GPU thread runs one fibre, walking its points in order, so a fibre's constraints are solved
root to tip in one pass (Gauss-Seidel along the fibre converges fast for chains) and 20k fibres fill a GPU.
Per substep:

1. predict: gravity, air drag toward the wind, roots move with the skin (the first two points are
   clamped to the follicle's frame, so a fibre leaves the skin at its groomed angle);
2. iterate: style hold (each point pulled toward its groomed place carried by the root's motion, the
   "ghost rest shape" of Augmented Mass-Spring, ICCV 2025), bending, stretch, body contact;
3. a last root-to-tip pass makes every segment exactly its length (follow-the-leader with the
   velocity correction off: it only ever removes energy), then velocities, damping
   and friction on the body.

Bending is a compliant XPBD constraint on the second difference of three points against the groomed
shape's (expressed in a frame carried down the fibre), with compliance l^3 / (E I): the stiffness of
a real rod of the fibre's radius and Young's modulus, so a straight fibre sags like Euler-Bernoulli
says (the gate checks it). The method runs on two engines: solver_slang.py (Vulkan, shaders/hair.slang) and
solver_warp.py (where there is no Vulkan device, and the reference the tests compare with). Bodies are signed distance grids that move rigidly; the anatomical rig's
deforming body query replaces them when it lands (docs/HAIR.md, H2 and coordination).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..coupling.forces import FEELS
from .contact import ContactParams
from .kinds import KINDS
from .strands import Strands

log = logging.getLogger(__name__)

GRAVITY = (0.0, 0.0, -9.81)
AIR_DENSITY = 1.2  # kg/m^3
WHO = FEELS["hair"]  # what force objects know hair by
AIR_VISCOSITY = 1.5e-5  # m^2/s, kinematic, at room temperature
PLATE_CD = 1.2  # drag coefficient of a flat plate face-on (feather vanes, scales)


@dataclass
class SdfGrid:
    """A body's signed distance on a grid in the body's own frame (it moves rigidly with body_pos/body_rot)."""

    values: np.ndarray  # (nx, ny, nz) float32
    origin: np.ndarray  # (3,)
    voxel: float

    @classmethod
    def from_surface(cls, surface, lo, hi, voxel: float) -> SdfGrid:
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        # int64: numpy 1.x on Windows makes `int` 32 bits, where 20001**3 wrapped round under the limit and the
        # grid then asked for 58 TiB (Windows Python 3.12 job, 2026-12-20)
        dims = np.maximum(np.ceil((hi - lo) / voxel).astype(np.int64) + 1, 2)
        if int(dims[0]) * int(dims[1]) * int(dims[2]) > 64_000_000:
            raise ValueError(f"a {dims[0]}x{dims[1]}x{dims[2]} grid is too big; use a coarser voxel")
        axes = [lo[k] + voxel * np.arange(dims[k]) for k in range(3)]
        P = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        d = np.concatenate([surface.query(P[s:s + 500_000])[0] for s in range(0, len(P), 500_000)])
        return cls(d.reshape(tuple(dims)).astype(np.float32), lo, float(voxel))

    def sample(self, p: np.ndarray) -> np.ndarray:
        """Trilinear distance at local points (numpy, for tests and gates)."""
        from scipy.ndimage import map_coordinates

        q = ((np.asarray(p, float) - self.origin) / self.voxel).T
        return map_coordinates(self.values.astype(np.float64), q, order=1, mode="nearest")


def _quat_from_frame(t: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Quaternions (x, y, z, w; Warp's order) of frames with columns (t, n, t x n)."""
    from scipy.spatial.transform import Rotation

    b = np.cross(t, n)
    M = np.stack([t, n, b], -1)
    return Rotation.from_matrix(M).as_quat()


@dataclass
class FibreParams:
    gravity: tuple = GRAVITY
    wind: tuple = (0.0, 0.0, 0.0)
    drag: float = 2.0  # 1/s, air drag toward the wind
    damping: float = 1.0  # 1/s
    hold: float = 1.0  # 0..1 how strongly a fibre keeps its groom (0 = pure physics)
    hold_hz: float = 6.0  # the style hold's spring rate at the root (falls toward the tip)
    substeps: int = 8  # per frame
    iterations: int = 4  # banded solves per substep (bending and hold are exact per solve; stretch and contact converge)
    stretch: float = 30.0  # stretch stiffness relative to inertia (the last pass makes lengths exact; stiffer
    # costs float32 accuracy in the banded solve)
    contact: float = 200.0
    friction: float = 0.3
    gap: float = 0.3e-3  # m kept between a fibre and the skin (plus its radius)
    dftl: float = 0.0  # Mueller's follow-the-leader velocity correction; it biases resting fibres (jitter), so off
    youngs_scale: float = 1.0  # multiply every kind's Young's modulus (art direction)
    hair_contact: ContactParams | None = None  # hair touching hair (grid volume and friction); None = off
    air: float = 0.0  # real air drag from each fibre's thickness and density (1 = real air, 0 = off; ``drag``
    # is the older art-directed pull, used by the Fibre Solver node)
    # still fibres sleep (skip their solve) until their root, the body, gravity or wind moves
    # (docs/SPARSE_SOLVERS.md). Off here so older Fibre Solver nodes (version 1) stay exactly as they were.
    sleep: bool = False
    sleep_speed: float = 1.0e-3  # m/s: every point slower than this counts as still
    wind_wake: float = 0.05  # m/s: a sleeper wakes when the gas wind at any of its points changes by more
    quiet_time: float = 0.5  # s still before a fibre sleeps


def engine_class(engine: str | None = None):
    """The solver class of an engine: "slang" (the sims' Vulkan device), "warp", or None for the first that runs here."""
    if engine is None:
        engine = "slang" if _has_sim_device() else "warp"
    if engine == "slang":
        from .solver_slang import SlangFibreSolver

        return SlangFibreSolver
    if engine != "warp":
        raise ValueError(f"hair engine must be 'slang' or 'warp', not {engine!r}")
    from .solver_warp import WarpFibreSolver

    return WarpFibreSolver


def _has_sim_device() -> bool:
    from ..simkit.device import sim_device

    try:
        sim_device()
    except Exception as exc:  # noqa: BLE001 - no usable GPU driver, whatever it says
        log.warning("no Vulkan device for the hair (%s); Warp takes it", exc)
        return False
    return True


class FibreSolver:
    """Simulates fibres (a ``Strands`` with the same point count per fibre). Roots follow ``set_roots``;
    the body follows ``set_body``. This class holds what every engine shares; making one gives the solver of the
    engine asked for (``engine_class``)."""

    ckpt_borrowed = ("air_field", "liquid", "air_forces")  # the gas and the water of other solvers (core/checkpoint.py)

    def __new__(cls, *args, engine: str | None = None, **kw):
        return super().__new__(engine_class(engine) if cls is FibreSolver else cls)

    # what an engine provides: arrays with numpy(), assign() and shape (width 0 = int32, 1 float, 3 vec3, 4 quat)
    def _arr(self, data, width: int):
        raise NotImplementedError

    @staticmethod
    def _device() -> str:
        """The Warp device beside the solver (its own on the Warp engine; where fields from Warp solvers live)."""
        import warp as wp

        return "cuda" if wp.get_cuda_device_count() else "cpu"

    def _zeros(self, count: int, width: int):
        return self._arr(np.zeros((count, width) if width > 1 else count), width)

    def _grid3(self, values):
        raise NotImplementedError

    def _make_grid(self, params, radius, seg):
        raise NotImplementedError

    def __init__(self, strands: Strands, params: FibreParams | None = None, body: SdfGrid | None = None,
                 device: str | None = None, engine: str | None = None):
        self.p = params or FibreParams()
        n = strands.uniform()
        if n is None or n < 3:
            raise ValueError("the fibre solver needs every fibre to have the same number of points (at least 3)")
        self.n, self.S = n, len(strands)
        self.device = device or self._device()
        P = strands.grid().astype(np.float64)
        seg = np.linalg.norm(P[:, 1:] - P[:, :-1], axis=2)  # (S, n-1)
        rad = strands.width.reshape(self.S, n).astype(np.float64)
        dens = np.array([KINDS[k].density if k in KINDS else 1300.0 for k in strands.kind])
        E = np.array([KINDS[k].youngs if k in KINDS else 3.5e9 for k in strands.kind]) * self.p.youngs_scale
        vor = np.zeros((self.S, n))  # length each point stands for
        vor[:, :-1] += seg / 2
        vor[:, 1:] += seg / 2
        area = np.pi * rad**2
        mass = dens[:, None] * area * vor
        mass[:, :2] = 0.0  # clamped root: the follicle and the first point keep the follicle's angle (0 = clamped)
        EI = E[:, None] * np.pi * rad**4 / 4
        lmean = np.zeros((self.S, n))
        lmean[:, 1:-1] = (seg[:, :-1] + seg[:, 1:]) / 2
        bend = np.where(lmean > 0, EI / np.maximum(lmean, 1e-30) ** 3, 0.0)  # 1 / compliance
        u = np.linspace(0.0, 1.0, n)[None, :]
        hold = self.p.hold * mass * (2 * np.pi * self.p.hold_hz) ** 2 * ((1 - u) ** 2 + 0.05)
        # root frames: tangent of the first segment and the skin normal square to it
        t0 = P[:, 1] - P[:, 0]
        t0 /= np.linalg.norm(t0, axis=1, keepdims=True)
        n0 = strands.normal.reshape(self.S, n, 3)[:, 0].astype(np.float64)
        n0 = n0 - np.einsum("sd,sd->s", n0, t0)[:, None] * t0
        bad = np.linalg.norm(n0, axis=1) < 1e-6
        n0[bad] = np.cross(t0[bad], [0.0, 0.0, 1.0]) + 1e-3
        n0 /= np.linalg.norm(n0, axis=1, keepdims=True)
        q0 = _quat_from_frame(t0, n0)
        rest_b = self._rest_bend(P, n0)
        self.x = self._arr(P.reshape(-1, 3), 3)
        self.v = self._zeros(self.S * n, 3)
        self._x_old = self._zeros(self.S * n, 3)
        self._corr = self._zeros(self.S * n, 3)
        self._y = self._zeros(self.S * n, 3)
        self._rhs = self._zeros(self.S * n, 3)
        self.x_rest = self._arr(P.reshape(-1, 3), 3)
        rl = np.zeros((self.S, n))
        rl[:, :-1] = seg
        self.rest_len = self._arr(rl.ravel(), 1)
        self.rest_b = self._arr(rest_b.reshape(-1, 3), 3)
        self.mass = self._arr(mass.ravel(), 1)
        self.radius = self._arr(rad.ravel(), 1)
        self.bend_k = self._arr(bend.ravel(), 1)
        self.hold_k = self._arr(hold.ravel(), 1)
        self.root_rest_n = self._arr(n0, 3)
        self.root_rest_pos = self._arr(P[:, 0], 3)
        self.root_rest_rot = self._arr(q0, 4)
        self.root_pos = self._arr(P[:, 0], 3)
        self.root_rot = self._arr(q0, 4)
        self._root_q0 = q0
        self._P0 = P
        self._n0 = n0
        self._rest_P = P
        self._rest_N = strands.normal.reshape(self.S, n, 3).astype(np.float64)
        self.body = body
        self._sdf = self._grid3(body.values if body is not None else np.zeros((2, 2, 2), np.float32))
        self.body_pos = np.zeros(3)
        self.body_rot = np.array([0.0, 0.0, 0.0, 1.0])
        self._body_old = (self.body_pos.copy(), self.body_rot.copy())
        self.time = 0.0
        # real air drag: acceleration per unit relative speed and Cd is 2 rho_air / (pi rho_fibre d)
        self._dens = dens
        k0 = 2.0 * AIR_DENSITY / (np.pi * dens[:, None] * np.maximum(2.0 * rad, 1e-7))
        self._air_k0 = self._arr(np.broadcast_to(k0, (self.S, n)).ravel(), 1)
        self._wind_pt = self._zeros(self.S * n, 3)
        self._slept_wind = self._zeros(self.S * n, 3)
        # flat fibres (feather vanes, scales): plate drag per unit face-on speed squared, 1/2 rho Cd W len / mass
        from .usd import ribbon_scale

        W = np.array([KINDS[k].width if k in KINDS and KINDS[k].section != "round" else 0.0
                      for k in strands.kind]) * ribbon_scale(strands)
        vane = np.where(mass > 0, 0.5 * AIR_DENSITY * PLATE_CD * W[:, None] * vor / np.maximum(mass, 1e-30), 0.0)
        self._flat = W > 0
        self._vane = self._arr(vane.ravel(), 1)
        self._rest_vn = self._arr(self._vane_frame(P, self._rest_N, n0).reshape(-1, 3), 3)
        self.air_forces: Any = None  # the scene's force objects (coupling.forces.ForceField), set by set_air_forces
        self.force_row = 0  # and its row of weights there
        self.air_field = None  # a gas solver's moving air (gas.coupling.GasField), set by set_air_field
        self.cloth = None  # a cloth mesh the fibres stay clear of (hair/cloth_contact.ClothContact)
        self.heat = None  # fibre temperature and char in hot gas (hair/heat.Heat), made on the first hot field
        self.liquid = None  # water the fibres get wet in (coupling.liquid.LiquidField), set by set_liquid_field
        self.wet = None  # per point wetness (hair/wet.Wet), made when water first comes
        self.dry_time = 1200.0  # s for wet hair to dry in air
        hc = self.p.hair_contact
        self.grid = self._make_grid(hc, rad, seg) if hc is not None and hc.on else None
        if self.grid is not None:
            self.grid.measure(self.x)
        self.asleep = self._zeros(self.S, 0)
        self.quiet = self._zeros(self.S, 1)
        self._slept_pos = self._zeros(self.S, 3)
        self._slept_rot = self._zeros(self.S, 4)
        self._world = None  # (gravity, wind) last stepped with

    @staticmethod
    def _rest_bend(P: np.ndarray, n0: np.ndarray) -> np.ndarray:
        """Each joint's groomed second difference in the frame the kernel carries down the fibre."""
        S, n, _ = P.shape
        out = np.zeros((S, n, 3))
        nprev = n0.copy()
        for i in range(1, n - 1):
            c = P[:, i + 1] - P[:, i - 1]
            c /= np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12)
            nn = nprev - np.einsum("sd,sd->s", nprev, c)[:, None] * c
            ln = np.linalg.norm(nn, axis=1, keepdims=True)
            nn = np.where(ln > 1e-8, nn / np.maximum(ln, 1e-12), np.cross(c, [1.0, 0.0, 0.0]))
            nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-12)
            b = np.cross(c, nn)
            dd = P[:, i - 1] - 2 * P[:, i] + P[:, i + 1]
            out[:, i] = np.stack([np.einsum("sd,sd->s", dd, c), np.einsum("sd,sd->s", dd, nn),
                                  np.einsum("sd,sd->s", dd, b)], 1)
            nprev = nn
        return out

    @staticmethod
    def _vane_frame(P: np.ndarray, N: np.ndarray, n0: np.ndarray) -> np.ndarray:
        """Each point's ribbon normal in the frame the kernel carries down the fibre (tangent, carried normal,
        binormal), so the vane's normal can be rebuilt from the fibre's current shape."""
        S, n, _ = P.shape
        out = np.zeros((S, n, 3))
        nprev = n0.copy()
        for i in range(n):
            c = P[:, min(i + 1, n - 1)] - P[:, max(i - 1, 0)]
            c /= np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12)
            nn = nprev - np.einsum("sd,sd->s", nprev, c)[:, None] * c
            ln = np.linalg.norm(nn, axis=1, keepdims=True)
            nn = np.where(ln > 1e-8, nn / np.maximum(ln, 1e-12), np.cross(c, [1.0, 0.0, 0.0]))
            nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-12)
            b = np.cross(c, nn)
            out[:, i] = np.stack([np.einsum("sd,sd->s", N[:, i], c), np.einsum("sd,sd->s", N[:, i], nn),
                                  np.einsum("sd,sd->s", N[:, i], b)], 1)
            nprev = nn
        return out

    # -- driving --------------------------------------------------------------------------------------
    def set_rest(self, points: np.ndarray, normals: np.ndarray | None = None) -> None:
        """A new rest ("ghost") shape in groom space, (S, n, 3): bending and hold pull toward it and the two root
        points follow it, so the fibre gets there by physics (raising, curling: hair/actuate.py). Segment
        lengths must stay as groomed. ``normals`` are the rest shape's ribbon normals, for ``strands``."""
        P = np.asarray(points, np.float64).reshape(self.S, self.n, 3)
        self.x_rest.assign(P.reshape(-1, 3).astype(np.float32))
        self.rest_b.assign(self._rest_bend(P, self._n0).reshape(-1, 3).astype(np.float32))
        self._rest_P = P
        if normals is not None:
            self._rest_N = np.asarray(normals, np.float64).reshape(self.S, self.n, 3)
        if self._flat.any():
            self._rest_vn.assign(self._vane_frame(P, self._rest_N, self._n0).reshape(-1, 3).astype(np.float32))

    def set_roots(self, positions: np.ndarray, rotations: np.ndarray | None = None) -> None:
        """Where each follicle is now, and how its frame has turned since the groom (quaternions x, y, z, w
        applied on top of the groomed frame; None keeps the groomed turn)."""
        self.root_pos.assign(np.asarray(positions, np.float32))
        if rotations is not None:
            from scipy.spatial.transform import Rotation

            q = (Rotation.from_quat(np.asarray(rotations)) * Rotation.from_quat(self._root_q0)).as_quat()
            self.root_rot.assign(q.astype(np.float32))

    def move_rigidly(self, pos, rot_xyzw) -> None:
        """Move the whole groom's roots and the body together (a head turning): rest-space points are
        mapped by x -> rot * x + pos."""
        from scipy.spatial.transform import Rotation

        r = Rotation.from_quat(rot_xyzw)
        self.set_roots(r.apply(self._P0[:, 0]) + np.asarray(pos), np.tile(rot_xyzw, (self.S, 1)))
        self.set_body(pos, rot_xyzw)

    def set_body(self, pos, rot_xyzw) -> None:
        self.body_pos = np.asarray(pos, float)
        self.body_rot = np.asarray(rot_xyzw, float)

    def set_air_field(self, field) -> None:
        """Feel a gas solver's moving air (smoke, a blast, wind in a gas domain): a ``gas.coupling.GasField``
        on this solver's device, or None for still air (plus ``params.wind``)."""
        self.air_field = field

    def set_air_forces(self, field, name: str = "") -> None:
        """Feel the scene's force objects (docs/FORCES.md), or None; ``name``: what their weights call this hair."""
        self.air_forces = field
        self.force_row = 0 if field is None else field.row(name)

    def _pushed(self) -> bool:
        """Whether a force acts on the fibres' mass itself (a push, a spring): such hair stays awake."""
        return self.air_forces is not None and self.air_forces.has_pull(WHO, self.force_row)

    def _force_wind(self, x: np.ndarray) -> np.ndarray:
        """Wind of the force objects at points ``x``, where a gas solver's air does not carry it already."""
        f = self.air_forces
        if f is None:
            return np.zeros_like(x)
        u, w = f.wind(x, WHO, rows=self.force_row)
        dry = 1.0 if self.wet is None else 1.0 - self.wet.phi.numpy()[: len(x)]
        return (u * (w**0.75 * dry)[:, None]).astype(np.float32)  # with its grip, as forces.slang's fibre_wind

    def set_liquid_field(self, liquid) -> None:
        """Get wet in a particle liquid (``coupling.liquid.LiquidField``), or None out of it (wet hair dries)."""
        self.liquid = liquid
        if liquid is not None and self.wet is None:
            self.wet = self._make_wet()
        if self.wet is not None:
            self.wet.dry_time = float(self.dry_time)

    def step(self, dt: float) -> None:
        """Advance ``dt`` seconds in ``substeps`` substeps."""
        raise NotImplementedError

    def sleeping(self) -> int:
        """How many fibres sleep now."""
        return int(self.asleep.numpy().sum())

    def points(self) -> np.ndarray:
        """Current positions (S, n, 3)."""
        return self.x.numpy().reshape(self.S, self.n, 3).astype(np.float64)

    def velocities(self) -> np.ndarray:
        return self.v.numpy().reshape(self.S, self.n, 3).astype(np.float64)

    def strands(self, like: Strands, transport: bool = False) -> Strands:
        """The fibres now, as a copy of ``like`` with new points. ``transport`` also turns each point's ribbon
        normal with the fibre (the follicle's turn, then the smallest turn from the rest tangent to the current
        one), so a feather vane stays flat on its rachis; otherwise the normals are ``like``'s."""
        normal = self.normals().reshape(-1, 3).astype(np.float32) if transport else like.normal
        return Strands(self.x.numpy().astype(np.float32), like.counts, like.width, normal, like.kind,
                       like.root_tri, like.root_uvw, like.ids, dict(like.prim_extra), dict(like.point_extra))

    def normals(self) -> np.ndarray:
        """Rest normals carried along with the current shape (S, n, 3), unit and square to the tangent."""
        from scipy.spatial.transform import Rotation

        def tangents(X):
            T = np.zeros_like(X)
            T[:, :-1] = X[:, 1:] - X[:, :-1]
            T[:, -1] = T[:, -2]
            return T / np.maximum(np.linalg.norm(T, axis=2, keepdims=True), 1e-12)

        R = Rotation.from_quat(self.root_rot.numpy().astype(np.float64)) * \
            Rotation.from_quat(self.root_rest_rot.numpy().astype(np.float64)).inv()
        M = R.as_matrix()  # (S, 3, 3)
        Tr = np.einsum("sij,snj->sni", M, tangents(self._rest_P))
        Nr = np.einsum("sij,snj->sni", M, self._rest_N)
        Tc = tangents(self.points())
        v = np.cross(Tr, Tc)
        c = np.sum(Tr * Tc, 2, keepdims=True)
        # smallest rotation taking Tr to Tc, applied to Nr (Rodrigues with an unnormalised axis)
        N = Nr + np.cross(v, Nr) + np.cross(v, np.cross(v, Nr)) / np.maximum(1.0 + c, 1e-6)
        N -= np.sum(N * Tc, 2, keepdims=True) * Tc
        return N / np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-12)

    def energy(self) -> float:
        """Kinetic + gravity + bending energy (J), for the no-energy-gain check."""
        m = self.mass.numpy().reshape(self.S, self.n).astype(np.float64)
        X, V = self.points(), self.velocities()
        g = np.asarray(self.p.gravity)
        ke = 0.5 * (m * (V**2).sum(-1)).sum()
        pe = -(m * (X @ g)).sum()
        kb = self.bend_k.numpy().reshape(self.S, self.n).astype(np.float64)
        d2 = X[:, :-2] - 2 * X[:, 1:-1] + X[:, 2:]
        rb = self.rest_b.numpy().reshape(self.S, self.n, 3)[:, 1:-1]
        straight = np.abs(rb).max() < 1e-12  # exact for a straight rest shape
        be = 0.0
        if straight:
            be = 0.5 * (kb[:, 1:-1] * (d2**2).sum(-1)).sum()
        return float(ke + pe + be)
