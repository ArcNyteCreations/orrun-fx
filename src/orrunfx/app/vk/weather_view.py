# SPDX-License-Identifier: GPL-3.0-or-later
"""Weather in the viewport (docs/WEATHER.md "What you see"): the clouds as a volume, the drops and flakes round the
camera as short streaks, the haze of all the others, and wet ground. Snow cover and puddles are bricks, drawn with the
other simulated surfaces (viewport.py ``mpm_lives``).

Real raindrops blur into streaks of a few percent opacity; here they are drawn at ``RAIN_ALPHA`` so that rain reads while
working. Final renders draw the drops themselves."""

from __future__ import annotations

import numpy as np

from ...weather import falling as FL
from ...weather.ground import wet_outside

VIEW_DROPS = 20_000  # drawn at once: past it the reach shrinks
STREAK = 1.0 / 125.0  # [s] a drop is smeared over
RAIN_ALPHA, SNOW_ALPHA = 0.3, 0.95
FLAT_RAIN, FLAT_SNOW = (0.72, 0.80, 0.90), (0.96, 0.97, 1.0)  # Solid and the other flat views (display colours)


def snow_albedo(w: dict) -> tuple:
    """Mean albedo (linear) and roughness of the snow lying in ``w``, as the snow store is drawn."""
    c1, c2, rough, extra = w["snow_look"]
    share = 0.5 * extra["mottle"][1]
    return (*(float(v) for v in np.asarray(c1) * (1.0 - share) + np.asarray(c2) * share), rough)


class WeatherView:
    def __init__(self, view_widget):
        self.v = view_widget
        self._pass = None  # its own volume pass: smoke can be in the same scene
        self._drops: tuple = (None, [])
        self._wet: tuple = (None, None)
        self._sun: tuple = (None, 1.0)

    def device_lost(self) -> None:
        self._pass, self._wet = None, (None, None)

    # -- what there is ---------------------------------------------------------------------------------------------
    def now(self) -> dict | None:
        """The snapshot's weather, or None when there is none or it is hidden."""
        w = getattr(self.v.snapshot, "weather", None) if self.v.snapshot is not None else None
        return None if w is None or w["name"] in self.v.hidden else w

    def clouds(self) -> dict | None:
        if self.now() is None or not self.v.show_particles:
            return None
        return getattr(self.v.snapshot, "cloud_volume", None)

    def far(self, eye) -> float:
        """How far the farthest cloud is from ``eye`` [m] (0: none)."""
        vol = self.clouds()
        if vol is None:
            return 0.0
        h, t = vol["voxel_size"], vol["tiles"]
        if vol.get("copies") is not None:
            t = np.concatenate([t, vol["copies"][0]])
        o = np.asarray(vol["translation"], float)
        lo, hi = o + t.min(0) * 8 * h, o + (t.max(0) + 1) * 8 * h
        return float(np.linalg.norm(np.maximum(np.abs(lo - eye), np.abs(hi - eye))))

    def stops(self) -> float:
        """How far the camera opens up under a cover [stops]."""
        w = self.now()
        return 0.0 if w is None or self.clouds() is None else float(w.get("stops", 0.0))

    def flashes(self) -> list:
        """[(Flash, brightness)] alight now."""
        from ...weather.lightning import now

        w = self.now()
        return [] if w is None or not self.v.show_particles else now(w)

    def drops(self, eye, forward, half_angle: float) -> list:
        """[Drops] of rain and snow in the view cone (kept while neither the frame nor the camera changes)."""
        w = self.now()
        if w is None or not self.v.show_particles or w["rain"] + w["snow"] <= 0.0:
            return []
        key = (w, tuple(np.round(eye, 5)), tuple(np.round(forward, 5)), round(half_angle, 4))
        old = self._drops[0]
        if old is not None and old[0] is w and old[1:] == key[1:]:
            return self._drops[1]
        out = FL.in_sight(w, eye, forward, half_angle, VIEW_DROPS)
        self._drops = (key, out)
        return out

    # -- drawing ---------------------------------------------------------------------------------------------------
    def draw_clouds(self, enc, dst, depth, rect, inv_vp, eye, key_dir, key_col, sky, linear: bool, floor=None) -> None:
        vol = self.clouds()
        if vol is None:
            return
        if self._pass is None:
            from .film import software_device
            from .gas_volume import GasVolumePass

            self._pass = GasVolumePass(self.v.device, software=software_device(self.v.device))
        more: dict = {} if floor is None else {"floor": floor}
        lit, w = self.flashes(), self.now()
        if lit and w is not None:
            from ...weather import lightning as LG

            q = w["lightning"]
            more["flash"] = [(tuple(p), LG.POWER * q["power"] * s * (LG.WATTS_IN_CLOUD if f.ground else 1.0) / len(at))
                             for f, s in lit[:3] for at in [LG.glow_points(f, q["base"], q["ground"], 5)] for p in at]
        self._pass.draw(enc, vol, dst, depth, rect, inv_vp, eye, key_dir, key_col, sky, linear=linear, **more)

    def draw_bolts(self, eye, lit: bool) -> None:
        """The lightning channels under the clouds, into the pass that is open."""
        from ...weather import lightning as LG
        from .raster import OVERLAY

        R, w = self.v.raster, self.now()
        q = (w or {}).get("lightning")
        for f, s in self.flashes():
            if not f.ground or q is None:
                continue
            wide = max(LG.CHANNEL, LG.GLARE * float(np.linalg.norm(f.path - eye, axis=1).min()))
            for path, share in [(f.path, 1.0), *f.branches]:
                path = path[path[:, 2] < q["ground"] + q["base"] + 100.0]  # (the rest is hidden in the cloud it lights up)
                if len(path) < 2:
                    continue
                ends = np.stack([path[:-1], path[1:]], 1).reshape(-1, 3).astype(np.float32)
                n = len(path) - 1
                R._draw("falling", OVERLAY, 6 * n,
                        {"pos": R.buffer(ends, cols=3), "val": R.buffer(np.full(n, wide * (1.0 if share == 1.0 else 0.6), np.float32)),
                         "alpha": float(min(1.0, 1.5 * s * max(share, 0.4))),
                         "tint": tuple(8.0 * c for c in LG.COLOUR) if lit else (0.95, 0.97, 1.0), "extra": (0.0, 0.0 if lit else 1.0, 0, 0)})

    def draw_falling(self, eye, forward, half_angle: float, lit: bool) -> None:
        """The drops into the pass that is open, blended over what is behind them."""
        from .raster import OVERLAY

        R = self.v.raster
        for d in self.drops(eye, forward, half_angle):
            if not len(d.pos):
                continue
            half = 0.5 * STREAK * d.vel
            ends = np.stack([d.pos - half, d.pos + half], 1).reshape(-1, 3)
            snow = d.kind == "snow"
            R._draw("falling", OVERLAY, 6 * len(d.pos),
                    {"pos": R.buffer(ends, cols=3), "val": R.buffer(0.5 * d.size), "alpha": SNOW_ALPHA if snow else RAIN_ALPHA,
                     "tint": FLAT_SNOW if snow else FLAT_RAIN, "extra": (float(snow), 0.0 if lit else 1.0, 0, 0)})

    def haze(self) -> float:
        """Extinction [1/m] of the falling water that is not drawn drop by drop. Simulated clouds carry their own."""
        w = self.now()
        return 0.0 if w is None or self.clouds() is not None else FL.haze(w)

    def sun_share(self, point, L) -> float:
        """How much of the key light gets through the clouds to ``point``."""
        from ...weather.look import transmittance

        vol = self.clouds()
        if vol is None:
            return 1.0
        key = (tuple(np.round(point, 1)), tuple(np.round(L, 4)))
        old = self._sun[0]
        if old is None or old[0] is not vol or old[1:] != key:
            # a thick cover passes no straight light but still glows from below
            self._sun = ((vol, *key), max(transmittance(vol, point, L), 2.0 ** -float(vol.get("stops", 1000.0))))
        return self._sun[1]

    def wet_block(self, spy, dev) -> dict:
        """The Film block's wet-ground fields (shaders/film.slang ``wet_at``)."""
        w = self.now()
        if w is None or "wet" not in w or not (float(w["wet"].max()) > 0.0 or w["snow_out"] > 0.0):
            return {}
        if self._wet[0] is not w:
            data = np.ascontiguousarray(np.stack([w["height"], w["wet"]], -1), np.float32)
            n = data.shape[0]
            tex = dev.create_texture(format=spy.Format.rg32_float, width=data.shape[1], height=n,
                                     usage=spy.TextureUsage.shader_resource, data=data)
            self._wet = (w, {"wet_map": tex, "wet_lo": spy.float4(*w["lo_xy"], 1.0 / w["cell"], w["cell"]),
                             "wet_n": spy.int4(data.shape[1], n, 1, 0), "wet_out": float(wet_outside(w)),
                             "ripple": spy.float2(w["time"], w["rain"]),
                             "snow_out": float(w["snow_out"] > 0.0), "snow_col": spy.float4(*snow_albedo(w))})
        return self._wet[1]
