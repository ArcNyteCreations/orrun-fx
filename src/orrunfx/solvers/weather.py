# SPDX-License-Identifier: GPL-3.0-or-later
"""Weather in the simulation: the scene's ``Weather`` object as moist air with clouds (``orrunfx.weather.vk``), what
falls from them, and the ground getting wet or snowed on (``orrunfx.weather.ground``).

The whole frame's weather is stepped on the frame's last handover, in as many steps as the wind needs. Drops near the
camera are not state: ``orrunfx.weather.falling`` gives them for any time, so the snapshot only says what falls."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..scene.scene import Scene, Weather

SNOW, PUDDLES = ".snow", ".puddles"


def owner(name: str) -> str:
    """The object a simulated surface belongs to: a weather's snow and puddles go with the weather."""
    return name.removesuffix(SNOW).removesuffix(PUDDLES)


VEIL = 0.15  # of the asked rain's haze lies under the whole of a cloud cover: showers are a few kilometres wide, and as
# much from here to the horizon would hide the sky
REDRAW = 0.04  # the drawn snow and puddles are made again when a column has changed by this many cells


class WeatherSolver:
    offscreen_policies: tuple = ()

    def __init__(self, name: str = "weather"):
        self.name = name
        self.substeps = 1
        self.max_dt = None
        self.air = None  # vk.VkWeather, or None without simulated clouds
        self.g = None  # ground.Ground
        self.note = ""

    # -- build -----------------------------------------------------------------------------------------------------
    def build(self, scene: Scene, device: str) -> None:
        from ..weather import scene as WS

        self.device = device
        self.scene = scene
        items = [w for w in scene.weathers if w.solver == self.name]
        if len(items) != 1:
            raise ValueError(f"weather solver {self.name!r} needs exactly one weather, found {len(items)}")
        w: Weather = items[0]
        self.w = w
        self.fps = float(scene.settings.fps)
        surfaces = WS.surfaces_of(scene, w) if (w.ground or w.land) else []
        self.sounding = WS.sounding_of(w)
        low = self.sounding.at(np.array([10.0]))
        a = math.radians(w.wind_direction)
        self.wind = (w.wind * math.cos(a), w.wind * math.sin(a))
        self.celsius = float(low["T"][0]) - 273.15
        self.lo_xy, self.cell, n = WS.ground_grid(w)
        self.height = WS.ground_height(surfaces, w) if w.ground else None
        self._drawn = SimpleNamespace(made={}, fine=WS.fine_ground_height(surfaces, w) if w.ground else None)  # (not
        # checkpointed)
        if w.clouds:
            from .gas import _sims_vulkan

            if _sims_vulkan():
                from ..weather.vk import VkWeather

                self.air = VkWeather(WS.settings_of(w), WS.land_height(surfaces, w))
            else:
                self.note = f"weather {w.name!r}: simulated clouds need a Vulkan device; only the ground and the rain run"
        self.reset()

    def reset(self) -> None:
        from ..weather.ground import Ground, GroundSettings

        self.time = 0.0  # seconds of weather since frame 0
        self._acc = 0.0
        self.steps_last_frame = 0
        self.short = 0  # frames that could not keep up (max_steps)
        self.rate = np.zeros(2)  # rain and snow falling now over the ground patch [mm/h]
        self._landed = np.zeros((1, 1, 2), np.float32)
        self._cover: dict = {}  # what weather.cover remembers between frames
        self._drawn.made = {}  # which layer -> (its depths when it was made, its store)
        if self.w.ground and self.height is not None:
            self.g = Ground(self.height, GroundSettings(cell=self.cell, hollows=self.w.hollows, seed=self.w.seed))
            self.g.start(self.w.start_wet, self.w.start_snow)
        if self.air is not None:
            self.air.reset()
            self._run_air(60.0 * self.w.head_start, None)
            self._landed = self.air.read_landed()
        self._set_rate(None)

    # -- clock -----------------------------------------------------------------------------------------------------
    def step(self, dt: float) -> None:
        self._acc += dt
        frame = 1.0 / self.fps
        if self._acc < frame * (1.0 - 1e-6):
            return
        self._acc = 0.0
        t = frame * self.w.time_scale
        if t <= 0.0:
            return
        fell = None
        if self.air is not None:
            t = self._run_air(t, self.w.max_steps)
            now = self.air.read_landed()
            fell = self._over_ground(now - self._landed) / max(t, 1e-9)  # mm/s
            self._landed = now
        self._set_rate(fell)
        self._wet_ground(t, fell)
        self.time += t

    def _run_air(self, seconds: float, most: int | None) -> float:
        """Weather over ``seconds`` in steps of at most ``cfl`` voxels; no more than ``most`` steps (returns the time
        that got simulated)."""
        air = self.air
        assert air is not None
        left, n = seconds, 0
        longest = 0.5 * self.w.cell / 5.0  # growing clouds: never blind to a 5 m/s updraught that starts mid-step
        while left > 1e-6 * seconds and (most is None or n < most):
            speed = max(air.speeds()[1], 1e-3)
            dt = min(left, self.w.cfl * self.w.cell / speed, longest)
            if left - dt < 0.05 * dt:
                dt = left
            air.step(dt)
            left -= dt
            n += 1
            if n % 64 == 0 and air.nonfinite():
                raise RuntimeError(f"weather {self.w.name!r}: the air blew up; lower CFL")
        if left > 1e-6 * seconds:
            self.short += 1
        self.steps_last_frame = n
        return seconds - max(left, 0.0)

    def _over_ground(self, landed: np.ndarray) -> np.ndarray:
        """A map over the sky's columns [.., 2] read at the ground patch's columns."""
        from ..weather.ground import _read

        lo_xy, cell, n = self.lo_xy, self.cell, len(self.height) if self.height is not None else 1
        x = (lo_xy[0] + (np.arange(n) + 0.5) * cell - self.w.lo[0]) / self.w.cell - 0.5
        y = (lo_xy[1] + (np.arange(n) + 0.5) * cell - self.w.lo[1]) / self.w.cell - 0.5
        X, Y = np.meshgrid(x, y)
        return np.stack([_read(landed[..., k], X, Y) for k in range(2)], -1)

    def _set_rate(self, fell) -> None:
        w = self.w
        if w.fall in ("rain", "snow"):
            self.rate = np.array([w.fall_rate, 0.0] if w.fall == "rain" else [0.0, w.fall_rate])
        elif w.fall == "clouds" and fell is not None:
            self.rate = fell.reshape(-1, 2).mean(0) * 3600.0
        else:
            self.rate = np.zeros(2)

    def _wet_ground(self, t: float, fell) -> None:
        if self.g is None:
            return
        rain, snow = self.rate / 3600.0
        if self.w.fall == "clouds" and fell is not None:
            rain, snow = np.maximum(fell[..., 0], 0.0), np.maximum(fell[..., 1], 0.0)
        self.g.step(t, rain, snow, self.celsius, self.wind, 9.0 if self.w.fall == "rain" else 10.0, 1.2)

    def graph_safe(self) -> bool:
        return False

    # -- what is drawn ---------------------------------------------------------------------------------------------
    def volume(self, full: bool = False, shot_time: float | None = None) -> dict | None:
        """The clouds as a volume (weather/look.py), the ready-made ones that cover the sky included (weather/cover.py);
        ``full``: one level of detail more, for final renders."""
        from ..weather import cover, falling
        from ..weather.look import SIMILARITY

        w, splits = self.w, 2 if full else 1
        storm = self._simulated(full)
        if w.cover == cover.NONE:
            return storm
        up = cover.COVERS[w.cover].base * w.cover_height
        if self.air is None:
            h = cover.PLAIN_CELL[1 if full else 0]
            x, y, z = w.ground_center
            lattice, time = (h, (x, y, z)), self.time if shot_time is None else shot_time
            wind = (1.8 * self.wind[0], 1.8 * self.wind[1])  # (stronger up there than on the ground)
        else:
            h = float(storm["voxel_size"]) if storm is not None else w.cell * 0.5**splits
            lattice, time = (h, tuple(self.air.grid.origin)), self.time
            wind = tuple(self.air.base[min(int(up / w.cell), self.air.nz - 1) + 1, 6:8])
        if np.hypot(*wind) < 1.0:
            wind = (4.0, 1.5)  # a sky never stands quite still
        falls = 0.0 if w.fall == "clouds" else VEIL * SIMILARITY * falling.haze({"rain": self.rate[0], "snow": self.rate[1]})
        return cover.over(w, storm, lattice, time, wind, falls, full, self._cover)

    def _simulated(self, full: bool) -> dict | None:
        from ..weather.look import volume

        w = self.w
        return None if self.air is None else volume(self.air, w.droplet_size * 1e-6, w.detail, 2 if full else 1, w.darkness)

    def _lightning(self) -> dict | None:
        """Where lightning strikes (weather/lightning.py), or None."""
        from ..weather import cover

        w = self.w
        if w.lightning <= 0.0:
            return None
        base = 1500.0
        if w.cover != cover.NONE:
            base = cover.COVERS[w.cover].base * w.cover_height
        elif self.air is not None:
            lcl = float(self.sounding.parcel(dz=50.0)["lcl"])
            base = lcl if np.isfinite(lcl) else base
        mid = w.ground_center[:2] if self.air is None else tuple(0.5 * (a + b) for a, b in zip(w.lo[:2], w.hi[:2], strict=True))
        return {"rate": float(w.lightning), "power": float(w.lightning_power), "base": float(min(base, 4000.0)),
                "centre": tuple(map(float, mid)), "spread": 7000.0,
                "ground": float(w.ground_center[2] if self.air is None else w.lo[2])}

    def layers(self) -> tuple:
        """(snow, puddles) as brick stores, None for each that is not there. Made again only when they changed."""
        from ..weather.ground import puddle_store, snow_store

        if self.g is None:
            return None, None
        out = []
        for depth, make, suffix, share in ((self.g.depth(), snow_store, SNOW, 1.0),
                                           (self.g.puddles(), puddle_store, PUDDLES, 0.2)):
            old, store = self._drawn.made.get(suffix, (None, None))
            there = bool(depth.max() > 0)
            if old is None or np.abs(depth - old).max() > share * REDRAW * self.cell or there != bool(old.max() > 0):
                more = {"fine": self._drawn.fine} if suffix == SNOW and self._drawn.fine is not None else {}
                store = make(self.g, self.lo_xy, self.w.name + suffix, **more) if there else None
                self._drawn.made[suffix] = (depth.copy(), store)
            out.append(store)
        return tuple(out)

    def view(self, shot_time: float) -> dict:
        """What the drawing needs besides volumes and stores: what falls (rates in mm/h, wind, time) and the map of wet
        ground."""
        out = {"name": self.w.name, "rain": float(self.rate[0]), "snow": float(self.rate[1]), "wind": self.wind,
               "time": float(shot_time), "seed": int(self.w.seed), "streaks": float(self.w.streaks),
               "lightning": self._lightning()}
        if self.g is not None:
            h = self.g.height
            rim = np.concatenate([h[0], h[-1], h[:, 0], h[:, -1]])  # level all round: a floor, that goes on outside
            out.update(lo_xy=tuple(self.lo_xy), cell=float(self.cell), height=self.g.height.astype(np.float32),
                       wet=np.where(self.g.depth() > 0.0, 0.0, self.g.sheen()).astype(np.float32), flat=float(np.ptp(rim)) < 1e-4,
                       snow_out=0.0)
            if out["flat"]:  # as deep as the open floor inside
                out["snow_out"] = float(np.median(self.g.depth()[np.abs(h - h[0, 0]) < 1e-4]))
        return out

    # -- read-out --------------------------------------------------------------------------------------------------
    def stats(self) -> dict:
        out = {"steps_last_frame": self.steps_last_frame, "frames_cut_short": self.short,
               "rain_mm_h": float(self.rate[0]), "snow_mm_h": float(self.rate[1]), "weather_time": self.time}
        if self.note:
            out["note"] = self.note
        if self.air is not None:
            g = self.air.grid
            out.update(active_tiles=g.n_active, active_voxels=g.voxels,
                       pressure_iterations=self.air.last["pressure_iterations"],
                       updraught=float(g.values("w").max()) if g.n_active else 0.0,
                       cloud_water_kg=self.air.water()["qc"])
        if self.g is not None:
            out.update(snow_depth=float(self.g.depth().mean()), puddle_depth=float(self.g.puddles().max()),
                       wet=float(self.g.wetness().mean()))
        return out

    def nonfinite(self) -> int:
        return self.air.nonfinite() if self.air is not None else 0

    def close(self) -> None:
        if self.air is not None:
            self.air.close()

    def write_vdb(self, path: str | Path) -> Path:
        """The simulated clouds as drawn, as one OpenVDB file: ``density`` is their extinction [1/m] (docs/WEATHER.md)."""
        from ..weather.look import write_vdb

        vol = self._simulated(True)
        if vol is None:
            raise ValueError("there are no clouds to write")
        return write_vdb(path, vol)
