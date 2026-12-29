# SPDX-License-Identifier: GPL-3.0-or-later
"""Lighting commands (docs/plans/lighting.md): presets, lamps, world and exposure of the shot (``scene.lighting``).

Each change is one undo step and never touches the simulation. Lamps follow Blender's light settings
(``orrunfx.look.Light``); presets are placed around the subject the moment they are applied (look/lighting.py), then
stay where they are like real lamps on a stage.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, fields, replace
from typing import TYPE_CHECKING, Any

LIGHTING_COMMANDS = ("list_light_presets", "apply_light_preset", "get_lighting", "set_lighting", "add_light",
                     "set_light", "remove_light", "add_blocker", "set_blocker", "remove_blocker", "add_portals", "add_moon", "set_moon", "remove_moon", "set_sky_time")
LIGHTING_READS = ("list_light_presets", "get_lighting")
MAX_LIGHTS = 256
LIGHT_LIMITS = {"power": (0.0, 1.0e7), "size": (0.0, 1.0e3), "size_y": (0.0, 1.0e3), "spot_angle": (1.0, 180.0),
                "spot_blend": (0.0, 1.0), "spread": (1.0, 180.0), "temperature": (800.0, 20000.0),
                "exposure": (-32.0, 32.0), "volume": (0.0, 100.0), "diffuse": (0.0, 100.0), "glossy": (0.0, 100.0),
                "transmission": (0.0, 100.0), "roll": (-3600.0, 3600.0), "pattern_distance": (0.0, 1.0e3),
                "pattern_rotation": (-3600.0, 3600.0), "pattern_softness": (0.0, 1.0), "pattern_strength": (0.0, 1.0),
                "flap_length": (0.0, 1.0e3), "flap_left": (-80.0, 90.0), "flap_right": (-80.0, 90.0),
                "flap_top": (-80.0, 90.0), "flap_bottom": (-80.0, 90.0)}
MAX_BLOCKERS = 64
MAX_PORTALS = 64  # all light portals of a shot
BLOCKER_LIMITS = {"density": (0.0, 1.0), "edge": (0.0, 1.0)}
WORLD_LIMITS = {"strength": (0.0, 1.0e6), "rotation": (-3600.0, 3600.0), "sun_elevation": (-90.0, 90.0),
                "sun_rotation": (-3600.0, 3600.0), "sun_size": (0.0, 90.0), "sun_intensity": (0.0, 1.0e3),
                "altitude": (0.0, 60000.0), "air": (0.0, 10.0), "aerosol": (0.0, 10.0), "ozone": (0.0, 10.0)}

BACKDROP_LIMITS = {"width": (0.01, 1.0e4), "height": (0.01, 1.0e4), "distance": (0.0, 1.0e4), "radius": (0.0, 1.0e4),
                   "front": (0.0, 1.0e4), "yaw": (-3600.0, 3600.0)}
FOG_LIMITS = {"visibility": (0.01, 1.0e6), "anisotropy": (-0.95, 0.95), "height": (0.0, 1.0e5),
              "base": (-1.0e5, 1.0e5), "noise": (0.0, 1.0), "noise_scale": (0.001, 1.0e5)}

NIGHT_LIMITS = {"seed": (0, 2**31 - 1), "density": (0.0, 4.0), "brightness": (0.0, 1.0e4), "faintest": (-2.0, 8.0),
                "size": (0.0, 0.1), "saturation": (0.0, 4.0), "twinkle": (0.0, 1.0), "latitude": (-90.0, 90.0),
                "turn": (-3600.0, 3600.0), "turn_speed": (-360.0, 360.0), "haze": (0.0, 5.0), "milky_way": (0.0, 100.0),
                "milky_way_dust": (0.0, 5.0), "milky_way_tilt": (-180.0, 180.0), "milky_way_turn": (-3600.0, 3600.0)}
MAX_MOONS = 8
MOON_LIMITS = {"azimuth": (-3600.0, 3600.0), "elevation": (-90.0, 90.0), "size": (0.01, 120.0), "phase": (0.0, 1.0),
               "tilt": (-3600.0, 3600.0), "brightness": (0.0, 1.0e4), "seed": (0, 2**31 - 1), "contrast": (0.0, 4.0),
               "relief": (0.0, 5.0), "surface_turn": (-3600.0, 3600.0), "roll": (-3600.0, 3600.0), "glow": (0.0, 100.0),
               "glow_size": (0.05, 90.0), "dark_side": (0.0, 1.0), "light": (0.0, 1.0e4)}


def scene_look(scene):
    """The shot's Look: its lighting, or the viewport studio when it has none."""
    from ..look import look_from_dict, studio_look

    d = getattr(scene, "lighting", None)
    return look_from_dict(d) if d else studio_look()


def check_lighting(d: dict) -> None:
    """Raise ValueError when stored lighting is not a valid Look or holds out-of-limit values (validate_scene)."""
    from ..look import look_from_dict

    if not isinstance(d, dict):
        raise ValueError("lighting is a Look as a dict (get_lighting shows one)")
    _all_finite(d, "lighting")
    try:
        look = look_from_dict(d)
    except (TypeError, ValueError) as e:
        raise ValueError(f"lighting: {e}") from None
    if len(look.lights) > MAX_LIGHTS:
        raise ValueError(f"lighting holds at most {MAX_LIGHTS} lights")
    names = [x.name for x in look.lights]
    if len(set(names)) != len(names):
        raise ValueError("light names must be unique")
    for li in look.lights:
        _check_light(li)
    if sum(li.portal for li in look.lights) > MAX_PORTALS:
        raise ValueError(f"lighting holds at most {MAX_PORTALS} portals")
    _check_blockers(look.blockers)
    for k, (lo, hi) in WORLD_LIMITS.items():
        _num(getattr(look.world, k), f"world {k}", lo, hi)
    for k in ("color", "zenith", "horizon", "ground"):
        _three(getattr(look.world, k), f"world {k}", 0.0, 1.0e6)
    b = look.backdrop
    if b is not None:
        for k, (lo, hi) in BACKDROP_LIMITS.items():
            _num(getattr(b, k), f"sweep {k}", lo, hi)
        _three(b.centre, "sweep center", -1.0e6, 1.0e6)
    _num(look.exposure, "exposure", -32.0, 32.0)
    a = look.atmosphere
    if a is not None:
        for k, (lo, hi) in FOG_LIMITS.items():
            _num(getattr(a, k), f"fog {k}", lo, hi)
        _three(a.color, "fog color", 0.0, 1.0)
        if a.lo or a.hi:
            _three(a.lo, "fog box lo", -1.0e6, 1.0e6)
            _three(a.hi, "fog box hi", -1.0e6, 1.0e6)
            if not all(x < y for x, y in zip(a.lo, a.hi, strict=True)):
                raise ValueError("fog box: lo must be under hi on every axis")
    if look.night is not None:
        _check_night(look.night)


def _check_night(n) -> None:
    for what, x, limits, switches in [("night", n, NIGHT_LIMITS, ("stars", "below_horizon", "fade_in_daylight", "enabled")),
                                      *((f"moon {m.name!r}", m, MOON_LIMITS, ("enabled",)) for m in n.moons)]:
        for k, (lo, hi) in limits.items():
            _num(getattr(x, k), f"{what} {k}", lo, hi)
        if not isinstance(x.seed, int):
            raise ValueError(f"{what} seed is a whole number, not {x.seed!r}")
        for k in switches:
            if not isinstance(getattr(x, k), bool):
                raise ValueError(f"{what} {k} is true or false")
    _three(n.milky_way_color, "night milky_way_color", 0.0, 100.0)
    if len(n.moons) > MAX_MOONS:
        raise ValueError(f"a night has at most {MAX_MOONS} moons")
    names = [m.name for m in n.moons]
    if not all(isinstance(x, str) and x for x in names) or len(set(names)) != len(names):
        raise ValueError("each moon needs a name of its own")
    for m in n.moons:
        for k in ("color", "color2", "light_color"):
            _three(getattr(m, k), f"moon {m.name!r} {k}", 0.0, 100.0)


def _changed(cur, values: dict, what: str):
    """``cur`` (a frozen dataclass) with ``values``; lists become tuples, a whole number stands for a number."""
    from .commands import CommandError

    known = {f.name for f in fields(cur)}
    bad = set(values) - known
    if bad:
        raise CommandError(f"unknown {what} settings {sorted(bad)}; valid: {sorted(known)}")
    kw = {}
    for k, v in values.items():
        if isinstance(v, (list, tuple)):
            v = tuple(x if isinstance(x, str) else float(x) for x in v)
        elif isinstance(getattr(cur, k), float) and isinstance(v, int) and not isinstance(v, bool):
            v = float(v)
        kw[k] = v
    return replace(cur, **kw)


def _all_finite(v, where: str) -> None:
    """Every number is one a scene file can hold; the limits below name only some of them."""
    if isinstance(v, float) and not math.isfinite(v):
        raise ValueError(f"{where} is {v}, not a finite number")
    for k, x in v.items() if isinstance(v, dict) else enumerate(v) if isinstance(v, (list, tuple)) else ():
        _all_finite(x, f"{where} {k}")


def _num(v, what: str, lo: float, hi: float) -> None:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= float(v) <= hi:
        raise ValueError(f"{what} is a number from {lo:g} to {hi:g}, not {v!r}")


def _three(v, what: str, lo: float, hi: float) -> None:
    if not isinstance(v, (tuple, list)) or len(v) != 3:
        raise ValueError(f"{what} is three numbers, not {v!r}")
    for x in v:
        _num(x, what, lo, hi)


def _check_light(li) -> None:
    if not li.name or not isinstance(li.name, str):
        raise ValueError("a light needs a name")
    for k, (lo, hi) in LIGHT_LIMITS.items():
        _num(getattr(li, k), f"light {li.name!r} {k}", lo, hi)
    for k in ("position", "direction", "color"):
        v = getattr(li, k)
        if len(v) != 3 or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in v):
            raise ValueError(f"light {li.name!r} {k} is three numbers")
    if min(li.color) < 0:
        raise ValueError(f"light {li.name!r} color can't be negative")
    if sum(x * x for x in li.direction) < 1e-12:
        raise ValueError(f"light {li.name!r} direction can't be zero")
    if not li.later():
        return
    _three(li.gel, f"light {li.name!r} gel", 0.0, 1.0)
    for k, lo in (("pattern_size", 0.0), ("pattern_offset", -1.0e3)):
        v = getattr(li, k)
        if not isinstance(v, tuple) or len(v) != 2:
            raise ValueError(f"light {li.name!r} {k} is two numbers")
        for x in v:
            _num(x, f"light {li.name!r} {k}", lo, 1.0e3)
    for k in ("pattern", "ies"):
        if not isinstance(getattr(li, k), str) or len(getattr(li, k)) > 4096:
            raise ValueError(f"light {li.name!r} {k} is a name or the path of a file")
    for k in ("visible_camera", "pattern_invert", "pattern_repeat", "portal"):
        if not isinstance(getattr(li, k), bool):
            raise ValueError(f"light {li.name!r} {k} is true or false")
    if li.portal and li.kind != "area":
        raise ValueError(f"light {li.name!r}: only an area light can be a portal")


def _check_blockers(blockers) -> None:
    if len(blockers) > MAX_BLOCKERS:
        raise ValueError(f"lighting holds at most {MAX_BLOCKERS} blockers")
    names = [b.name for b in blockers]
    if not all(isinstance(x, str) and x for x in names) or len(set(names)) != len(names):
        raise ValueError("each blocker needs a name of its own")
    for b in blockers:
        for k, (lo, hi) in BLOCKER_LIMITS.items():
            _num(getattr(b, k), f"blocker {b.name!r} {k}", lo, hi)
        for k, lo, hi in (("position", -1.0e6, 1.0e6), ("rotation", -3600.0, 3600.0), ("size", 1.0e-4, 1.0e5), ("color", 0.0, 1.0)):
            _three(getattr(b, k), f"blocker {b.name!r} {k}", lo, hi)
        if not isinstance(b.enabled, bool):
            raise ValueError(f"blocker {b.name!r} enabled is true or false")


class LightingCommands:
    """Mixed into Engine."""

    if TYPE_CHECKING:
        scene: Any
        _edit: Any
        _as_one: Any
        _drop_children: Any
        _constraint_keys: Any

        def _checkpoint(self, label: str) -> None: ...
        def _map_proxies(self) -> Any: ...
        def _openings_of(self, node: str, building: str = "") -> list[tuple]: ...

    def _set_look(self, look, label: str, view: str | None = None) -> dict:
        from .commands import CommandError

        import json

        d = json.loads(json.dumps(look.to_dict()))  # plain JSON, exactly as a saved file reads back
        d.pop("materials", None)  # materials stay the scene's own (the library); lighting is light only
        try:
            check_lighting(d)
        except ValueError as e:
            raise CommandError(str(e)) from None
        new_view = view is not None and view != self.scene.render.view
        if d == self.scene.lighting and not new_view:
            return self.get_lighting()
        self._checkpoint(label)  # one undo step for the lighting and the view it suggests
        self.scene.lighting = d
        if new_view:
            self.scene.render = replace(self.scene.render, view=view)
        return self.get_lighting()

    def _subject(self, subject: str = ""):
        """(lo, hi, eye) of the subject (one object by name, else everything) and the shot camera's eye."""
        from ..scene import scene_map as SM
        from .commands import CommandError

        proxies = list(self._map_proxies())
        if subject:
            proxies = [p for p in proxies if p.name == subject]
            if not proxies:
                raise CommandError(f"no object named {subject!r} to light (scene_map lists them)")
        b = SM.bounds(proxies) if proxies else None
        shot = SM.shot_camera_of(self.scene)
        eye = None if shot is None else [float(x) for x in shot["eye"]]
        return (None, None, eye) if b is None else ([float(x) for x in b[0]], [float(x) for x in b[1]], eye)

    def list_light_presets(self, group: str = "") -> dict:
        """Lighting presets by group (Studio, Outdoor, Dramatic, Stylized): name, label, group, what it does, its lamps,
        its world kind and the view it suggests. "studio" is the old viewport light (scenes without lighting)."""
        from ..look import lighting as LT
        from .commands import CommandError

        if group and group not in LT.GROUPS:
            raise CommandError(f"group is one of {', '.join(LT.GROUPS)}")
        rows = [{"name": p.name, "label": p.label, "group": p.group, "about": p.about,
                 "lamps": [lp.name for lp in p.lamps], "world": p.world.kind, "view": p.view,
                 "backdrop": p.backdrop is not None} for p in LT.presets(group or None)]
        return {"groups": list(LT.GROUPS), "presets": rows, "current": (self.scene.lighting or {}).get("preset", "")}

    def apply_light_preset(self, name: str, subject: str = "", lo: list[float] | None = None,
                           hi: list[float] | None = None, eye: list[float] | None = None,
                           set_view: bool = True) -> dict:
        """Light the shot with preset ``name`` (list_light_presets), placed around ``subject`` (an object; default
        everything in the scene; or the box lo..hi) with its front to the camera (the shot camera, or ``eye``). Sets
        the render view to the one the preset suggests (Standard for skin) unless set_view is false. One undo step."""
        from ..look import lighting as LT
        from .commands import CommandError

        if name != LT.STUDIO and name not in LT.PRESETS:
            raise CommandError(f"no lighting preset {name!r}; list_light_presets shows them")
        s_lo, s_hi, s_eye = self._subject(subject) if lo is None or hi is None else (lo, hi, None)
        eye = eye if eye is not None else s_eye
        for k, v in (("lo", s_lo), ("hi", s_hi), ("eye", eye)):
            if v is not None and (len(v) != 3 or not all(math.isfinite(float(x)) for x in v)):
                raise CommandError(f"{k} is three numbers")
        if s_lo is not None and any(a > b for a, b in zip(s_lo, s_hi, strict=True)):
            raise CommandError("lo must be under hi on every axis")
        look = LT.build(name, s_lo, s_hi, eye)
        return self._set_look(look, f"lighting preset {name}", look.view if set_view else None)

    def get_lighting(self) -> dict:
        """The shot's lighting: preset, exposure (stops), view, lights (Blender's light settings: kind sun/point/
        spot/area, power W or sun W/m^2, color, temperature + use_temperature, exposure, normalize, position,
        direction (where it shines), size, size_y, shape, spread, spot_angle, spot_blend, lightgroup, enabled), the
        world (const/gradient/hdri/sky with its settings), the floor and the sweep (backdrop). "stored": false means
        the scene has none and shows the viewport studio."""
        look = scene_look(self.scene)
        d = look.to_dict()
        d.pop("materials", None)
        d["stored"] = self.scene.lighting is not None
        return d

    def set_lighting(self, exposure: float | None = None, world: dict | None = None, backdrop: dict | None = None,
                     no_backdrop: bool = False, floor_color: list[float] | None = None, no_floor: bool = False,
                     atmosphere: dict | None = None, no_atmosphere: bool = False, night: dict | None = None,
                     no_night: bool = False) -> dict:
        """Change the shot's exposure (stops), world (a dict of World settings to change, e.g. {"kind": "sky",
        "sun_elevation": 10} or {"kind": "hdri", "hdri": "overcast", "rotation": 90}), sweep (backdrop settings to
        change: width, height, distance, radius, front, yaw, centre, color as a linear albedo; {} puts one around
        the scene; no_backdrop removes it), floor colour (linear albedo) or fog (atmosphere settings to change:
        visibility m, color, anisotropy, height m, base, noise, noise_scale m, seed, lo, hi, enabled; {} adds fog
        around the scene; no_atmosphere removes it), or the night sky drawn over any world (night settings to change:
        stars, catalog "invented" or "earth", seed, density, brightness, faintest magnitude, size deg, saturation,
        twinkle, latitude, turn, turn_speed deg/s, haze, below_horizon, fade_in_daylight, milky_way, milky_way_color,
        milky_way_dust, milky_way_tilt, milky_way_turn, enabled; {} adds stars; no_night removes it with its moons;
        moons have their own commands: add_moon, set_moon, remove_moon). One undo step."""
        from ..look import Atmosphere, Backdrop, Night, World
        from ..look import lighting as LT
        from .commands import CommandError

        look = scene_look(self.scene)
        try:
            if exposure is not None:
                look = replace(look, exposure=float(exposure))
            if world:
                known = {f.name for f in fields(World)}
                bad = set(world) - known
                if bad:
                    raise CommandError(f"unknown world settings {sorted(bad)}; valid: {sorted(known)}")
                w: dict[str, Any] = {**asdict(look.world), **world}
                for k in ("color", "zenith", "horizon", "ground"):
                    w[k] = tuple(float(x) for x in w[k])
                look = replace(look, world=World(**w))
            if no_backdrop:
                look = replace(look, backdrop=None)
            elif backdrop is not None:
                b = dict(backdrop)
                col = b.pop("color", None)
                known = {f.name for f in fields(Backdrop)} - {"material"}
                bad = set(b) - known
                if bad:
                    raise CommandError(f"unknown backdrop settings {sorted(bad)}; valid: {sorted(known | {'color'})}")
                cur = look.backdrop
                if cur is None:  # a new sweep sized to the scene, as the studio presets place theirs
                    f = LT.frame(*self._subject(""))
                    cur = Backdrop(width=4.0 * f.h, height=2.0 * f.h, distance=0.9 * f.h, radius=0.45 * f.h,
                                   front=3.0 * f.h, yaw=f.yaw(), centre=f.origin)
                if "centre" in b:
                    b["centre"] = tuple(float(x) for x in b["centre"])
                nb = replace(cur, **b)
                if col is not None:
                    nb = replace(nb, material=LT._albedo("backdrop", tuple(float(x) for x in col), 0.9))
                look = replace(look, backdrop=nb)
            if no_floor:
                look = replace(look, floor=None)
            elif floor_color is not None:
                look = replace(look, floor=LT._albedo("floor", tuple(float(x) for x in floor_color), 0.8))
            if no_atmosphere:
                look = replace(look, atmosphere=None)
            elif atmosphere is not None:
                a = dict(atmosphere)
                known = {f.name for f in fields(Atmosphere)}
                bad = set(a) - known
                if bad:
                    raise CommandError(f"unknown fog settings {sorted(bad)}; valid: {sorted(known)}")
                cur = look.atmosphere
                if cur is None:  # new fog: the stage around the scene, 6 H each side and 4 H up
                    f = LT.frame(*self._subject(""))
                    cur = LT.fog_of(LT.Fog(), f)
                for k in ("color", "lo", "hi"):
                    if k in a:
                        a[k] = tuple(float(x) for x in a[k])
                look = replace(look, atmosphere=replace(cur, **a))
            if no_night:
                look = replace(look, night=None)
            elif night is not None:
                if "moons" in night:
                    raise CommandError("moons are changed with add_moon, set_moon and remove_moon")
                look = replace(look, night=_changed(look.night or Night(), night, "night"))
        except (TypeError, ValueError) as e:
            raise CommandError(str(e)) from None
        return self._set_look(replace(look, preset=look.preset), "lighting")

    # -- moons -----------------------------------------------------------------------------------------------------------
    def add_moon(self, name: str = "", **settings) -> dict:
        """Put a moon in the sky (a night sky with stars is added if there is none): azimuth (deg clockwise from +Y;
        default: ahead of the shot camera) and elevation, size (deg across; ours is 0.52), phase (0 new, 0.25 right half,
        0.5 full, 0.75 left half), tilt, color, color2, brightness, surface (moon, cratered, smooth, banded, ice, lava),
        seed, contrast, relief, surface_turn, roll, glow, glow_size, dark_side, light (W/m^2 on the scene; default 1.5) and
        light_color. Returns the lighting. One undo step."""
        from ..look import Moon, Night
        from .commands import CommandError

        look = scene_look(self.scene)
        n = look.night or Night()
        names = {m.name for m in n.moons}
        if not name:
            i = 1
            while (name := "Moon" if i == 1 else f"Moon {i}") in names:
                i += 1
        if name in names:
            raise CommandError(f"there is already a moon named {name!r}")
        if len(n.moons) >= MAX_MOONS:
            raise CommandError(f"a night has at most {MAX_MOONS} moons")
        start = Moon(name=name, azimuth=self._ahead(12.0 * len(n.moons)), light=1.5)
        try:
            m = _changed(start, settings, "moon")
        except (TypeError, ValueError) as e:
            raise CommandError(str(e)) from None
        return self._set_look(replace(look, night=replace(n, moons=(*n.moons, m))), f"add moon {name}")

    def _ahead(self, more: float = 0.0) -> float:
        """The compass direction (deg clockwise from +Y) the shot camera looks in, ``more`` degrees further."""
        from ..look import lighting as LT

        back = LT.frame(*self._subject("")).back
        return round((math.degrees(math.atan2(back[0], back[1])) + more + 180.0) % 360.0 - 180.0, 2)

    def _moon(self, name: str):
        from .commands import CommandError

        look = scene_look(self.scene)
        moons = list(look.night.moons) if look.night else []
        i = next((i for i, m in enumerate(moons) if m.name == name), None)
        if i is None:
            raise CommandError(f"no moon named {name!r}; " + (f"there are {[m.name for m in moons]}" if moons else "add_moon puts one up"))
        return look, moons, i

    def set_moon(self, name: str, **values) -> dict:
        """Change a moon's settings (add_moon lists them; also enabled); ``rename`` gives it a new name. One undo step."""
        from .commands import CommandError

        look, moons, i = self._moon(name)
        new = values.pop("rename", None)
        if new and any(m.name == str(new) for j, m in enumerate(moons) if j != i):
            raise CommandError(f"there is already a moon named {str(new)!r}")
        try:
            moons[i] = _changed(moons[i], {**values, **({"name": str(new)} if new else {})}, "moon")
        except (TypeError, ValueError) as e:
            raise CommandError(str(e)) from None
        return self._set_look(replace(look, night=replace(look.night, moons=tuple(moons))), f"moon {name}")

    def remove_moon(self, name: str) -> dict:
        """Take a moon out of the sky, with its light. One undo step."""
        look, moons, i = self._moon(name)
        del moons[i]
        return self._set_look(replace(look, night=replace(look.night, moons=tuple(moons))), f"remove moon {name}")

    def set_sky_time(self, latitude: float, longitude: float, date: str, time: str, utc_offset: float = 0.0,
                     expose: bool = True) -> dict:
        """The real sky of a place on Earth (north and east positive) at a moment (``date`` "2026-06-21", ``time`` "21:30"
        by a clock ``utc_offset`` hours ahead of UTC, daylight saving included): Blender's physical sky with the sun in its
        place, the real stars, and the Moon where it stood with its phase. The first time it replaces the look's lamps and sweep. Everything stays adjustable. ``expose`` sets the
        exposure from the light there is. One undo step. Returns the lighting plus "sky_time" (where sun and Moon are)."""
        from ..look import Moon, Night
        from ..look import ephemeris as EP
        from ..look import lighting as LT
        from .commands import CommandError

        try:
            _num(latitude, "latitude", -90.0, 90.0)
            _num(longitude, "longitude", -180.0, 180.0)
            _num(utc_offset, "utc_offset", -14.0, 14.0)
            at = EP.sky_at(float(latitude), float(longitude), EP.moment(date, time, float(utc_offset)))
        except ValueError as e:
            raise CommandError(str(e)) from None
        look = scene_look(self.scene)
        sun, mo = at["sun"], at["moon"]
        world = replace(look.world, kind="sky", sun_elevation=round(sun["elevation"], 3), sun_rotation=round(sun["azimuth"], 3),
                        sun_size=round(sun["size"], 3))
        n = look.night or Night()
        if look.world.kind != "sky":  # from a studio or another place: its lamps, sweep and sky settings go
            look = replace(look, lights=[], backdrop=None)
            n = replace(n, below_horizon=False, fade_in_daylight=True, haze=n.haze or Night().haze)
        old = next((m for m in n.moons if m.surface == "moon"), None) or Moon()
        dark = LT.star_fade(replace(look, world=world, night=replace(n, fade_in_daylight=True)))
        day = 0.6 * LT.sky_light(LT.sky_settings(world))[0] if dark < 1.0 else 0.0  # by day the Moon is about as bright as the sky
        # a full moon lights a night by 3 W/m^2 (a normal key at exposure 0), less as it wanes (Allen: magnitudes by phase)
        i = 180.0 * abs(1.0 - 2.0 * mo["phase"])  # 0 full, 180 new
        moon = replace(old, surface="moon", enabled=True, brightness=round(max(2.0, day), 3),
                       light=round(dark * 3.0 * 10.0 ** (-0.4 * (0.026 * i + 4.0e-9 * i**4)), 4),
                       **{k: round(mo[k], 4) for k in ("azimuth", "elevation", "size", "phase", "tilt", "roll")})
        others = tuple(m for m in n.moons if m.name != moon.name)
        night = replace(n, enabled=True, catalog="earth", latitude=float(latitude), turn=round(at["turn"], 4), moons=(moon, *others))
        look = replace(look, world=world, night=night, lights=[x for x in look.lights if x.kind != "sun"])
        if expose:
            # a night stays darker than a day, and one without a moon darker still
            e = LT.auto_exposure(look, LT.frame(*self._subject("")))
            look = replace(look, exposure=round(min(e, 1.0) - 0.7 * dark, 2))
        return {**self._set_look(look, "sky of a place and time"), "sky_time": at}

    def add_light(self, kind: str = "area", name: str = "", position: list[float] | None = None,
                  target: list[float] | None = None, power: float = 0.0, **settings) -> dict:
        """Add a lamp (kind sun, point, spot or area) at ``position``, aimed at ``target`` (default: 2 m up and in
        front of the scene's middle, aimed at it), with ``power`` (W, sun W/m^2; 0 = about 3 W/m^2 on the target)
        and any other light settings (get_lighting lists them). Returns the lighting. One undo step."""
        from ..look import LIGHT_KINDS, Light, _rgb, studio_look
        from .commands import CommandError
        from .object_commands import _vec

        if kind not in LIGHT_KINDS:
            raise CommandError(f"kind is one of {', '.join(LIGHT_KINDS)}")
        look = scene_look(self.scene)
        names = {x.name for x in look.lights}
        if not name:
            name, i = kind.capitalize(), 1
            while name in names:
                i += 1
                name = f"{kind.capitalize()} {i}"
        if name in names:
            raise CommandError(f"there is already a light named {name!r}")
        lo, hi, _ = self._subject()
        c = [0.0, 0.0, 1.0] if lo is None else [(a + b) / 2 for a, b in zip(lo, hi, strict=True)]
        tgt = _vec(target, "target").tolist() if target is not None else c
        pos = _vec(position, "position").tolist() if position is not None else [tgt[0] - 1.2, tgt[1] - 1.6, tgt[2] + 1.2]
        d = [a - b for a, b in zip(tgt, pos, strict=True)]
        n = math.sqrt(sum(x * x for x in d))
        if n < 1e-9:
            raise CommandError("position and target are the same point")
        kw: dict[str, Any] = {"size": 0.5 if kind == "area" else 0.53 if kind == "sun" else 0.05}
        kw.update(settings)
        bad = set(kw) - {f.name for f in fields(Light)}
        if bad:
            raise CommandError(f"unknown light settings {sorted(bad)}")
        try:
            extra: dict[str, Any] = {k: tuple(v) if isinstance(v, list) else v for k, v in kw.items()}
            li = Light(name, kind, position=_rgb(pos), direction=_rgb(x / n for x in d), power=1.0, **extra)
            if power <= 0:  # about 3 W/m^2 on the target (TARGET_E): Cycles' formulas inverted
                e = li.irradiance_at(tuple(tgt))
                power = 3.0 / e if e > 0 else 100.0
            li = replace(li, power=float(power))
        except (TypeError, ValueError) as e:
            raise CommandError(str(e)) from None
        # the viewport's own studio lamps go once the scene has a light, also when the scene has only fog or a world of its own
        mine = look.lights if self.scene.lighting and look.lights != studio_look().lights else []
        return self._set_look(replace(look, lights=[*mine, li]), f"add light {name}")

    def set_light(self, name: str, target: list[float] | None = None, **values) -> dict:
        """Change a lamp's settings (get_lighting lists them; e.g. power, position, color, temperature,
        use_temperature, size, size_y, shape, spread, spot_angle, enabled); ``target`` aims it at a point; ``rename``
        gives it a new name. What it can have on it: gel (RGB let through), pattern (window, blinds, leaves, branches, bars,
        grid, dots, breakup, clouds, water, gradient, or a picture file; "" none) with pattern_distance m, pattern_size and
        pattern_offset [x, y], pattern_rotation deg, pattern_softness, pattern_strength, pattern_invert, pattern_repeat; flaps:
        flap_length m with flap_left, flap_right, flap_top, flap_bottom (90 open .. -80 folded in); ies (a photometric file);
        roll deg; diffuse, glossy, transmission, volume (how much it lights by kind of surface); cast_shadow; visible_camera;
        portal (an area light in an opening that only guides the sky's light in). One undo step."""
        from ..look import Light
        from .commands import CommandError

        look = scene_look(self.scene)
        idx = next((i for i, x in enumerate(look.lights) if x.name == name), None)
        if idx is None:
            raise CommandError(f"no light named {name!r}; get_lighting lists them")
        new_name = values.pop("rename", None)
        bad = set(values) - {f.name for f in fields(Light)} - {"name"}
        if bad:
            raise CommandError(f"unknown light settings {sorted(bad)}; valid: {sorted(f.name for f in fields(Light))}")
        try:
            li = replace(look.lights[idx], **{k: tuple(float(x) for x in v) if isinstance(v, (list, tuple)) else v
                                               for k, v in values.items()})
            if target is not None:
                d = [float(a) - b for a, b in zip(target, li.position, strict=True)]
                n = math.sqrt(sum(x * x for x in d))
                if n < 1e-9:
                    raise CommandError("the target is where the light is")
                li = replace(li, direction=tuple(x / n for x in d))
            if new_name:
                if new_name != name and any(x.name == new_name for x in look.lights):
                    raise CommandError(f"there is already a light named {new_name!r}")
                li = replace(li, name=str(new_name))
        except (TypeError, ValueError) as e:
            raise CommandError(str(e)) from None
        lights = list(look.lights)
        lights[idx] = li
        if li.name != name:
            look = replace(look, blockers=[replace(b, lights=tuple(li.name if x == name else x for x in b.lights)) for b in look.blockers])
            with self._as_one(f"rename light {name}"):
                self._rename_props("light:" + name, "light:" + li.name)
                return self._set_look(replace(look, lights=lights), f"rename light {name}")
        return self._set_look(replace(look, lights=lights), f"change light {name}")

    def remove_light(self, name: str) -> dict:
        """Remove a lamp. One undo step."""
        from .commands import CommandError

        look = scene_look(self.scene)
        if not any(x.name == name for x in look.lights):
            raise CommandError(f"no light named {name!r}; get_lighting lists them")
        from . import attach as AT

        with self._as_one(f"remove light {name}"):
            if AT.children(self.scene.graph, AT.LIGHT + name):
                self._drop_children(AT.LIGHT + name)
                look = scene_look(self.scene)  # lamps that hung on it are where it carried them
            self._rename_props(AT.LIGHT + name, None)
            return self._set_look(replace(look, lights=[x for x in look.lights if x.name != name]), f"remove light {name}")

    # -- blockers and portals ---------------------------------------------------------------------------------------------
    def _blocker(self, name: str):
        from .commands import CommandError

        look = scene_look(self.scene)
        i = next((i for i, b in enumerate(look.blockers) if b.name == name), None)
        if i is None:
            raise CommandError(f"no blocker named {name!r}; " + (f"there are {[b.name for b in look.blockers]}" if look.blockers else "add_blocker puts one in"))
        return look, i

    def add_blocker(self, kind: str = "rectangle", name: str = "", light: str = "", **settings) -> dict:
        """Put in something that holds light back and is never seen itself, like a flag on a film set: kind rectangle, disk, box or
        sphere. With ``light`` it works on that lamp alone and stands halfway between it and what it lights, facing it; else on
        every lamp. Settings: position, rotation (deg about X, Y, Z; a flat one lies level at 0), size [x, y, z] m, density (1
        stops all light), edge (0..1, fades out), color (tints what comes through), lights (names), enabled. Returns the
        lighting. One undo step."""
        from ..look import BLOCKER_KINDS, Blocker
        from .commands import CommandError

        if kind not in BLOCKER_KINDS:
            raise CommandError(f"kind is one of {', '.join(BLOCKER_KINDS)}")
        look = scene_look(self.scene)
        names = {b.name for b in look.blockers}
        if not name:
            i = 1
            while (name := f"blocker{i}") in names:
                i += 1
        if name in names:
            raise CommandError(f"there is already a blocker named {name!r}")
        lo, hi, _ = self._subject()
        mid = [0.0, 0.0, 1.0] if lo is None else [(a + b) / 2 for a, b in zip(lo, hi, strict=True)]
        start = Blocker(name, kind, position=(mid[0], mid[1], (hi[2] if hi else 2.0) + 0.5))
        if light:
            li = next((x for x in look.lights if x.name == light), None)
            if li is None:
                raise CommandError(f"no light named {light!r}; get_lighting lists them")
            n = math.sqrt(sum(x * x for x in li.direction))
            d = [x / n for x in li.direction]
            far = 4.0 if li.kind == "sun" else math.dist(li.position, mid)
            at = [m - 0.5 * far * x for m, x in zip(mid, d, strict=True)] if li.kind == "sun" else [p + 0.5 * far * x for p, x in zip(li.position, d, strict=True)]
            tilt = math.degrees(math.acos(min(max(-d[2], -1.0), 1.0)))
            start = replace(start, lights=(light,), position=(at[0], at[1], at[2]), rotation=(tilt, 0.0, math.degrees(math.atan2(d[1], d[0])) - 90.0 if tilt > 1e-3 else 0.0))
        return self._with_blocker(look, start, settings, f"add blocker {name}")

    def _with_blocker(self, look, b, settings: dict, label: str, at: int | None = None) -> dict:
        from .commands import CommandError

        try:
            if isinstance(settings.get("lights"), str):
                settings = {**settings, "lights": [settings["lights"]] if settings["lights"] else []}
            b = _changed(b, settings, "blocker")
            known = {x.name for x in look.lights}
            if settings.get("lights") and (gone := [x for x in b.lights if x not in known]):
                raise CommandError(f"no light named {gone[0]!r}; get_lighting lists them")
        except (TypeError, ValueError) as e:
            raise CommandError(str(e)) from None
        all_ = list(look.blockers)
        if at is None:
            all_.append(b)
        else:
            all_[at] = b
        return self._set_look(replace(look, blockers=all_), label)

    def set_blocker(self, name: str, **values) -> dict:
        """Change a blocker's settings (add_blocker lists them); ``rename`` gives it a new name. One undo step."""
        look, i = self._blocker(name)
        new = values.pop("rename", None)
        return self._with_blocker(look, look.blockers[i], {**values, **({"name": str(new)} if new else {})}, f"blocker {name}", i)

    def remove_blocker(self, name: str) -> dict:
        """Take a blocker away. One undo step."""
        look, i = self._blocker(name)
        return self._set_look(replace(look, blockers=[b for j, b in enumerate(look.blockers) if j != i]), f"remove blocker {name}")

    def add_portals(self, node: str, building: str = "", most: int = 24) -> dict:
        """Put a light portal in every window and open gateway of a building made here, the largest first (at most ``most``), so that
        daylight finds its way in and a room renders with less noise. ``node``: a Building node, or any node of a village with the
        ``building``'s name (village_read lists them). Portals this command made there before are replaced. One undo step."""
        from ..look import Light
        from .commands import CommandError

        if isinstance(most, bool) or not isinstance(most, int) or not 1 <= most <= MAX_PORTALS:
            raise CommandError(f"most is a whole number from 1 to {MAX_PORTALS}")
        holes = self._openings_of(node, building)
        if not holes:
            raise CommandError("this building has no windows or open gateways")
        look = scene_look(self.scene)
        head = f"portal {building or node} "
        kept = [x for x in look.lights if not (x.portal and x.name.startswith(head) and x.name[len(head):].isdigit())]
        holes = sorted(holes, key=lambda h: -h[2] * h[3])[:most]
        new = [Light(f"{head}{i + 1}", "area", position=at, direction=way, shape="rectangle", size=wide, size_y=high, portal=True)
               for i, (at, way, wide, high) in enumerate(holes)]
        return self._set_look(replace(look, lights=[*kept, *new]), f"portals of {building or node}")

    def _rename_props(self, was: str, now: str | None) -> None:
        """What a lamp hangs on and its groups go by its name: they get the new one, or go (None)."""
        from . import constraints as CN

        props = (self.scene.graph or {}).get("props") or {}
        if was not in props and not any(was in json.dumps(p) for p in props.values()):
            return

        def change(g) -> None:
            out = {}
            for k, p in props.items():
                if k == was and now is None:
                    continue
                p = dict(p)
                if now is not None:
                    if p.get("parent") == was:
                        p["parent"] = now
                    if p.get("parent_later"):
                        p["parent_later"] = [{**r, "parent": now} if r.get("parent") == was else r for r in p["parent_later"]]
                    if p.get("constraints"):
                        p["constraints"] = [{**c, "target": now} if c.get("target") == was else c for c in p["constraints"]]
                elif p.get("constraints"):
                    p["constraints"] = CN.aimless(p["constraints"], {was})
                out[now if k == was and now is not None else k] = p
            g.data["props"] = out
            if not out:
                g.data.pop("props")

        self._edit("lamp", change)
        self._constraint_keys(was, now)
