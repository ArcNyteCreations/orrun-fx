# SPDX-License-Identifier: GPL-3.0-or-later
"""The weather solver on the sims' Vulkan device: moist air whose density falls with height, clouds, rain and snow
(``simkit/shaders/weather.slang``, docs/WEATHER.md). It is a gas solver with another set of channels and its own
step: tiles, fields, checkpoints, reductions and the multigrid pressure solve are ``gas.vk``'s.

Every field is the difference from a still sky (``sounding.Sounding``), so tiles sleep wherever the air is
undisturbed. Channels: ``theta`` (potential temperature [K]), ``qv`` (vapour), ``qc`` (cloud water and ice) and
``qp`` (what falls: rain or snow by temperature), mixing ratios in kg per kg of air.
"""

from __future__ import annotations

import logging
import math
import struct
from dataclasses import dataclass, field, replace

import numpy as np

from ..gas.settings import Channel, GasSettings
from ..gas.tiles import LO_Z, HI_Z, TILE
from ..gas.vk import MAX_SUBSTEPS, VkGasSolver
from .sounding import T_RAIN, T_SNOW, Sounding, build

log = logging.getLogger(__name__)

WX = ("wx_advect", "wx_maccormack", "wx_carry", "wx_diffuse", "wx_micro", "wx_buoyancy", "wx_forcing", "wx_bubble",
      "wx_land", "wx_divergence", "wx_subtract_gradient", "wx_apply", "wx_residual", "wx_tile_courant")
BASEF = 16
RHO, TH, PI, P, QV, QC, U, V, RHOF, SRHO, DAMP, LIFT = range(12)
WATER = ("qv", "qc", "qp")
STILL = {"active_tiles": 0, "pressure_iterations": 0, "pressure_residual": 0.0, "flux_substeps": 1}  # step() asleep


@dataclass
class Bubble:
    """A warm lump of air to start a cloud: centre and radii [m], ``warm`` kelvin at its middle, filled with vapour
    up to ``humidity`` of saturation (0: its water is left alone)."""

    centre: tuple = (0.0, 0.0, 1500.0)
    radius: tuple = (2000.0, 2000.0, 1500.0)
    warm: float = 2.0
    humidity: float = 0.0


@dataclass
class WeatherSettings:
    lo: tuple = (-5000.0, -5000.0, 0.0)
    hi: tuple = (5000.0, 5000.0, 12000.0)
    dx: float = 100.0
    closed: int = LO_Z | HI_Z  # the ground and a lid; the sides are open air
    sounding: Sounding = field(default_factory=lambda: build("fair"))
    bubbles: tuple = ()
    heat: float = 0.0  # W/m^2 the ground gives the air
    evaporation: float = 0.0  # W/m^2 carried off as vapour
    patch: float = 1500.0  # size of the warmer patches of ground [m]
    patchiness: float = 0.7
    lift: float = 0.0  # large-scale ascent [m/s] of the layer lift_lo..lift_hi (a front pushing the air up)
    lift_layer: tuple = (500.0, 5000.0)
    edge: float = 1500.0  # the forcing fades out this far inside the domain's sides
    sponge: float = 0.2  # share of the height under the lid where waves are damped
    rain_speed: float = 10.0  # fixed fall speeds [m/s] (Thunderscapes, arXiv 2412.00703)
    snow_speed: float = 2.0
    autoconversion: float = 1.0e-3  # 1/s (Kessler 1969)
    cloud_limit: float = 1.0e-3  # kg/kg of cloud water before drops form
    collection: float = 2.2
    evaporate: float = 1.0
    subgrid_cv: float = 0.1
    pad: int = 2
    reach: float = 1500.0  # past the box's open sides, dry air stirs only this near to a cloud or its rain [m]
    max_tiles: int = 60_000
    pressure_tolerance: float = 1.0e-4
    pressure_iterations: int = 200
    courant: float = 0.9
    seed: int = 0


def whole_height(height: float, dx: float) -> float:
    """The height rounded up to whole pairs of tiles: a lid that cuts through the multigrid's coarse cells stops the
    pressure solve from converging (200 iterations instead of 16 at 100 levels against 96 or 104)."""
    levels = 2 * TILE
    return max(1, math.ceil(height / dx / levels - 1e-6)) * levels * dx


class VkWeather(VkGasSolver):
    """Moist air on the sparse grid. ``land`` (h, w): height of the ground above the floor [m] at every column of the
    domain, ``None`` for flat ground."""

    def __init__(self, s: WeatherSettings, land: np.ndarray | None = None, dev=None):
        if s.closed & 63 == 63:
            raise ValueError("weather needs at least one open side: air that warms has to go somewhere")
        s = self.w = replace(s, hi=(s.hi[0], s.hi[1], s.lo[2] + whole_height(s.hi[2] - s.lo[2], s.dx)))
        gs = GasSettings(lo=s.lo, hi=s.hi, dx=s.dx, closed=s.closed, vorticity=0.0, pad=s.pad, max_tiles=s.max_tiles,
                         pressure_tolerance=s.pressure_tolerance, pressure_iterations=s.pressure_iterations,
                         scalar_advection="conservative", courant=s.courant, seed=s.seed, subgrid="deardorff",
                         subgrid_cv=s.subgrid_cv)
        super().__init__(gs, [Channel("theta", threshold=0.05, nonneg=False), Channel("qv", threshold=5.0e-5, nonneg=False),
                              Channel("qc", threshold=1.0e-6, nonneg=False), Channel("qp", threshold=1.0e-7)], dev=dev)
        from ..simkit.prims import Kernels

        self.r.k = {**self.r.k, **Kernels.get(self.r.rp, "weather.slang", WX)}
        g = self.grid
        self.nx, self.ny, self.nz = g.shape
        self.base = self._base_table(s.sounding)
        self._base = self.r.buffer(0, self.base.astype(np.float32))
        self.pressure.operator = ("wx_apply", "wx_residual", (self._base,))
        self.landed = np.zeros((self.ny, self.nx, 2), np.float32)  # rain and snow on the ground [kg/m^2]
        self.last = dict(STILL)  # every key from the start: a checkpoint's paths never change
        self.last_flux_substeps = 1
        self.set_land(land)

    # -- the still sky --------------------------------------------------------------------------------------------
    def _base_table(self, snd: Sounding) -> np.ndarray:
        """Rows k = -1 .. nz of the profile at the levels' centres (BASEF floats each)."""
        s, nz = self.w, self.nz
        z = (np.arange(-1, nz + 1) + 0.5) * s.dx
        a = snd.at(np.maximum(z, 0.0))
        b = np.zeros((nz + 2, BASEF))
        for col, name in ((RHO, "rho"), (TH, "theta"), (PI, "pi"), (P, "p"), (QV, "qv"), (QC, "qc"), (U, "u"), (V, "v")):
            b[:, col] = a[name]
        b[:, SRHO] = np.sqrt(b[:, RHO])
        b[1:, RHOF] = b[1:, SRHO] * b[:-1, SRHO]
        b[0, RHOF] = b[0, RHO]
        top = nz * s.dx
        start = top * (1.0 - s.sponge)
        if s.sponge > 0.0:
            b[:, DAMP] = 0.02 * np.sin(0.5 * np.pi * np.clip((z - start) / max(top - start, 1.0), 0.0, 1.0)) ** 2
        lo, hi = s.lift_layer
        if s.lift != 0.0 and hi > lo:
            b[:, LIFT] = s.lift * np.sin(np.pi * np.clip((z - lo) / (hi - lo), 0.0, 1.0))
        b[0, 15] = nz
        return b

    def set_land(self, land) -> None:
        self.land = None if land is None else np.asarray(land, np.float32).reshape(self.ny, self.nx).copy()
        # Air over a height field always reaches sleeping air or an open side, unless the land touches the lid: no
        # sealed pockets to look for (the search was a fifth of a storm's step)
        self.pressure.pockets = self.land is not None and float(self.land.max()) >= (self.nz - 1) * self.grid.dx
        self._upload_ground()

    def _upload_ground(self) -> None:
        h = np.zeros((self.ny, self.nx), np.float32) if self.land is None else self.land
        self._height = self.r.buffer(0, h)
        self._fall = self.r.buffer(0, self.landed)
        raw = struct.pack("<2Q6i", self.r.addr(self._height), self.r.addr(self._fall), 0, 0, self.nx, self.ny, self.nz,
                          int(self.land is not None))
        self._ground = self.r.buffer(0, np.frombuffer(raw, np.uint8).copy())

    # -- checkpoints ----------------------------------------------------------------------------------------------
    def before_checkpoint(self) -> None:
        super().before_checkpoint()
        self.read_landed()

    def after_restore(self) -> None:
        super().after_restore()
        self._upload_ground()

    def read_landed(self) -> np.ndarray:
        """Rain and snow landed so far [kg/m^2], (ny, nx, 2)."""
        self.landed = self._fall.to_numpy().view(np.float32)[: self.nx * self.ny * 2].reshape(self.ny, self.nx, 2).copy()
        return self.landed

    def reset(self) -> None:
        super().reset()
        if not hasattr(self, "_base"):
            return
        self.landed = np.zeros((self.ny, self.nx, 2), np.float32)
        self._upload_ground()
        self.start()

    def start(self) -> None:
        """Put the starting bubbles in (time 0)."""
        g = self.grid
        if not self.w.bubbles:
            return
        self.update_tiles()
        pl = self.r.plan()
        for b in self.w.bubbles:
            pl.add("wx_bubble", g.threads, g.addr, p=self._p(g["theta"], g["qv"]),
                   s=(*b.centre, *b.radius, b.warm, b.humidity), i=(0, self.nz))
        pl.run()

    # -- tiles ----------------------------------------------------------------------------------------------------
    def wanted_tiles(self) -> np.ndarray:
        s = self.w
        boxes = []
        if self.steps == 0:
            boxes += [(np.subtract(b.centre, b.radius), np.add(b.centre, b.radius)) for b in s.bubbles]
        lo, hi = np.asarray(s.lo, float), np.asarray(s.hi, float)
        windy = self.land is not None and float(np.hypot(self.base[:, U], self.base[:, V]).max()) > 0.0
        if s.heat or s.evaporation or windy:  # (hills lift the wind that meets them)
            top = s.dx * TILE
            if self.land is not None:
                top += float(self.land.max())
            boxes.append((lo, np.array([hi[0], hi[1], lo[2] + top]) - 1e-3 * s.dx))
        if s.lift:
            boxes.append((np.array([lo[0], lo[1], lo[2] + s.lift_layer[0]]),
                          np.array([hi[0], hi[1], min(lo[2] + s.lift_layer[1], hi[2])]) - 1e-3 * s.dx))
        self.forces = [_Boxes(boxes)] if boxes else []
        return self._near(super().wanted_tiles())

    def _near(self, tiles: np.ndarray) -> np.ndarray:
        """``tiles`` without those that lie outside the box and far from any cloud: the waves a storm sends out cross
        the whole sky for hours, and would keep all of it awake."""
        g, s = self.grid, self.w
        if not len(tiles):
            return tiles
        from scipy.spatial import KDTree

        keep = ((tiles[:, :2] >= 0) & (tiles[:, :2] < np.array(g.tiles_shape)[:2])).all(1)
        if keep.all():
            return tiles
        wet = np.zeros((0, 3), np.int32)
        if g.n_active:
            v = np.maximum(self._tile_values(0, [g["qc"]]) / self.channels["qc"].threshold,
                           self._tile_values(0, [g["qp"]]) / self.channels["qp"].threshold)
            wet = g.active_tiles()[v > 1.0]
        if len(wet):
            r = s.pad + s.reach / (TILE * s.dx)
            far, _ = KDTree(wet).query(tiles[~keep], distance_upper_bound=r + 1e-6)
            keep[~keep] = np.isfinite(far)
        return tiles[keep]

    def update_tiles(self) -> dict:
        try:
            return super().update_tiles()
        except RuntimeError as e:
            if "createBuffer" not in str(e) and "out of memory" not in str(e).lower():
                raise
            raise RuntimeError(f"weather: the graphics card is out of memory at {self.grid.n_active:,} tiles of air; raise "
                               "the voxel size, shrink the sky or lower Max Tiles") from e

    # -- step -----------------------------------------------------------------------------------------------------
    def _p(self, *p) -> list:
        """Pointer slots of a weather kernel: its own, the land in p6 (unless it is used) and the sky in p15."""
        out = list(p) + [self.r.dummy] * (16 - len(p))
        if len(p) <= 6:
            out[6] = self._ground
        out[15] = self._base
        return out

    def speeds(self) -> tuple[float, float]:
        """(fastest total Courant speed, fastest air speed) [m/s], wind and fall included."""
        g = self.grid
        if not g.n_active:
            w = np.hypot(self.base[:, U], self.base[:, V]).max()
            return float(w), float(w)
        n = g.n_active
        if self._tb.buf is None or self._tb.n < n:
            self._tb.buf, self._tb.n = self.r.buffer(4 * max(n, 64)), max(n, 64)
        pl = self.r.plan()
        p = self._p(g["u"], g["v"], g["w"], g["qp"], self._tb.buf)
        pl.add("wx_tile_courant", n * 64, g.addr, p=p, s=(self.w.rain_speed, self.w.snow_speed), i=(0, self.nz))
        pl.run()
        c = float(self._tb.buf.to_numpy().view(np.float32)[:n].max())
        return c, self.max_speed() + float(np.hypot(self.base[:, U], self.base[:, V]).max())

    def step(self, dt: float) -> dict:
        self.update_tiles()
        g, s, n, nz = self.grid, self.w, self.grid.threads, self.nz
        if n == 0:
            self.time += dt
            self.steps += 1
            self.last = dict(STILL)
            return self.last
        c, _ = self.speeds()
        c *= dt / g.dx
        sub = min(MAX_SUBSTEPS, max(1, math.ceil(c / s.courant))) if math.isfinite(c) else MAX_SUBSTEPS
        pl = self.r.plan()
        vel = (g["u"], g["v"], g["w"])
        for axis, name in enumerate(("u", "v", "w")):
            fwd, back = g["tmp_a"], g["tmp_b"]
            pl.add("wx_advect", n, g.addr, p=self._p(*vel, g[name], fwd), s=(dt,), i=(axis, nz))
            pl.add("wx_advect", n, g.addr, p=self._p(*vel, fwd, back), s=(-dt,), i=(axis, nz))
            pl.add("wx_maccormack", n, g.addr, p=self._p(*vel, g[name], fwd, back, g[name + "2"]), s=(dt,), i=(axis, nz))
        h = dt / sub
        tmp = g["tmp_c"]
        for _ in range(sub):
            # rain first: its share of snow reads the temperature the others then change
            for name, col in (("qp", -1), ("theta", TH), ("qv", QV), ("qc", QC)):
                pl.add("wx_carry", n, g.addr, p=self._p(*vel, g[name], tmp, g["theta"]),
                       s=(h, s.rain_speed, s.snow_speed, T_SNOW, T_RAIN), i=(col, nz, 1))
                pl.add("gas_copy", n, g.addr, p=(tmp, g[name]))
        self.last_flux_substeps = sub
        for name in ("u", "v", "w"):
            g.fields[name], g.fields[name + "2"] = g.fields[name + "2"], g.fields[name]
        self._force_air(pl, dt)
        pl.add("wx_micro", n, g.addr, p=self._p(g["theta"], g["qv"], g["qc"], g["qp"]),
               s=(dt, s.autoconversion, s.cloud_limit, s.collection, s.evaporate), i=(0, nz))
        pl.add("wx_buoyancy", n, g.addr, p=self._p(g["theta"], g["qv"], g["qc"], g["qp"], g["w"]), s=(dt,), i=(0, nz))
        self._mix(pl, dt)
        for name in ("solid", "su", "sv", "sw"):
            pl.add("gas_fill", n, g.addr, p=(g[name],), s=(0.0,))
        pl.add("wx_land", n, g.addr, p=self._p(g["solid"], g["su"], g["sv"]), i=(0, nz))
        pl.add("gas_kinds", n, g.addr, p=(g["solid"], g["kind"]))
        solid = (g["kind"], g["su"], g["sv"], g["sw"], g["u"], g["v"], g["w"])
        pl.add("gas_enforce_solid", n, g.addr, p=solid)
        pl.add("wx_divergence", n, g.addr, p=self._p(g["kind"], g["u"], g["v"], g["w"], g["rhs"]), i=(0, nz))
        pl.run()
        info = self.pressure.solve(g["kind"], g["rhs"], g["pressure"])
        pl.add("wx_subtract_gradient", n, g.addr, p=self._p(g["kind"], g["pressure"], g["u"], g["v"], g["w"]), i=(0, nz))
        pl.add("gas_enforce_solid", n, g.addr, p=solid)
        pl.run()
        self.time += dt
        self.steps += 1
        self.last = {"active_tiles": g.n_active, "pressure_iterations": info["iterations"],
                     "pressure_residual": info["residual"], "flux_substeps": sub}
        return self.last

    def _force_air(self, pl, dt: float) -> None:
        g, s = self.grid, self.w
        pl.add("wx_forcing", g.threads, g.addr, p=self._p(g["theta"], g["qv"], g["w"]),
               s=(dt, s.heat, s.evaporation, s.patch, s.patchiness, self.time, s.lo[0], s.lo[1], s.hi[0], s.hi[1], s.edge),
               i=(0, self.nz, s.seed, int(s.lift != 0.0)))

    def _mix(self, pl, dt: float) -> None:
        """Deardorff's subgrid eddies (gas.slang) on the air's motion and on heat, vapour and cloud."""
        g, n = self.grid, self.grid.threads
        if self.w.subgrid_cv <= 0.0:
            return
        inv_pr = 1.0 / self.s.prandtl_t
        k = dt / (g.dx * g.dx)
        pl.add("gas_centre_velocity", n, g.addr, p=(g["u"], g["v"], g["w"], g["cx"], g["cy"], g["cz"]))
        pl.add("gas_sgs_viscosity", n, g.addr, p=(g["cx"], g["cy"], g["cz"], g["nu_t"]),
               s=(self.w.subgrid_cv, 0.95 / (6.0 * k * inv_pr)))
        for axis, name in enumerate(("u", "v", "w")):
            pl.add("gas_diffuse_var", n, g.addr, p=(g[name], g["nu_t"], g["tmp_a"]), s=(k, 1.0), i=(axis,))
            pl.add("gas_copy", n, g.addr, p=(g["tmp_a"], g[name]))
        for name in ("theta", "qv", "qc"):
            pl.add("wx_diffuse", n, g.addr, p=self._p(g[name], g["nu_t"], g["tmp_a"]), s=(k, inv_pr), i=(0, self.nz))
            pl.add("gas_copy", n, g.addr, p=(g["tmp_a"], g[name]))

    # -- read-out -------------------------------------------------------------------------------------------------
    def level_values(self, col: int) -> np.ndarray:
        """A column of the sky's table at every active voxel."""
        k = np.clip(self.grid.voxel_coords()[:, 2] + 1, 0, self.nz + 1)
        return self.base[k, col]

    def put(self, name: str, values: np.ndarray) -> None:
        """Set a channel at every active voxel (``grid.values``' order)."""
        g = self.grid
        full = np.zeros((g.capacity, 512), np.float32)
        full[g._active] = np.asarray(values, np.float32).reshape(-1, 512)
        g.set_field(name, full.ravel())

    def centres(self) -> np.ndarray:
        """Centre [m] of every active voxel, and in the last column whether it lies inside the domain."""
        g = self.grid
        c = g.voxel_coords()
        inside = ((c >= 0) & (c < np.array(g.shape))).all(axis=1)
        return np.concatenate([g.origin + (c + 0.5) * g.dx, inside[:, None]], axis=1)

    def water(self) -> dict:
        """Water in the air as differences from the still sky, and on the ground [kg]: what a closed box keeps."""
        rho = self.level_values(RHO)
        dv = self.grid.dx**3
        out = {q: float((self.grid.values(q).astype(np.float64) * rho).sum() * dv) for q in WATER}
        out["ground"] = float(self.read_landed().astype(np.float64).sum() * self.grid.dx**2)
        return out

    def temperature(self) -> np.ndarray:
        """Air temperature [K] at every active voxel."""
        return (self.level_values(TH) + self.grid.values("theta")) * self.level_values(PI)


class _Boxes:
    """Regions that stay awake because something acts there (VkGasSolver.wanted_tiles reads ``boxes``)."""

    def __init__(self, boxes):
        self._b = boxes

    def boxes(self, pad: float):
        return self._b
