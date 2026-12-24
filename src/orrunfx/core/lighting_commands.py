# SPDX-License-Identifier: GPL-3.0-or-later
"""Lighting commands (docs/plans/lighting.md): presets, lamps, world and exposure of the shot (``scene.lighting``).

Each change is one undo step and never touches the simulation. Lamps follow Blender's light settings
(``orrunfx.look.Light``); presets are placed around the subject the moment they are applied (look/lighting.py), then
stay where they are like real lamps on a stage.
"""

from __future__ import annotations

import math
from dataclasses import asdict, fields, replace
from typing import TYPE_CHECKING, Any

LIGHTING_COMMANDS = ("list_light_presets", "apply_light_preset", "get_lighting", "set_lighting", "add_light",
                     "set_light", "remove_light")
LIGHTING_READS = ("list_light_presets", "get_lighting")
MAX_LIGHTS = 256
LIGHT_LIMITS = {"power": (0.0, 1.0e7), "size": (0.0, 1.0e3), "size_y": (0.0, 1.0e3), "spot_angle": (1.0, 180.0),
                "spot_blend": (0.0, 1.0), "spread": (1.0, 180.0), "temperature": (800.0, 20000.0),
                "exposure": (-32.0, 32.0), "volume": (0.0, 100.0)}
WORLD_LIMITS = {"strength": (0.0, 1.0e6), "rotation": (-3600.0, 3600.0), "sun_elevation": (-90.0, 90.0),
                "sun_rotation": (-3600.0, 3600.0), "sun_size": (0.0, 90.0), "sun_intensity": (0.0, 1.0e3),
                "altitude": (0.0, 60000.0), "air": (0.0, 10.0), "aerosol": (0.0, 10.0), "ozone": (0.0, 10.0)}

BACKDROP_LIMITS = {"width": (0.01, 1.0e4), "height": (0.01, 1.0e4), "distance": (0.0, 1.0e4), "radius": (0.0, 1.0e4),
                   "front": (0.0, 1.0e4), "yaw": (-3600.0, 3600.0)}
FOG_LIMITS = {"visibility": (0.01, 1.0e6), "anisotropy": (-0.95, 0.95), "height": (0.0, 1.0e5),
              "base": (-1.0e5, 1.0e5), "noise": (0.0, 1.0), "noise_scale": (0.001, 1.0e5)}


def scene_look(scene):
    """The shot's Look: its lighting, or the viewport studio when it has none (older files)."""
    from ..look import look_from_dict, studio_look

    d = getattr(scene, "lighting", None)
    return look_from_dict(d) if d else studio_look()


def check_lighting(d: dict) -> None:
    """Raise ValueError when stored lighting is not a valid Look or holds out-of-limit values (validate_scene)."""
    from ..look import look_from_dict

    if not isinstance(d, dict):
        raise ValueError("lighting is a Look as a dict (get_lighting shows one)")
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
    for k, (lo, hi) in WORLD_LIMITS.items():
        _num(getattr(look.world, k), f"world {k}", lo, hi)
    for k in ("color", "zenith", "horizon", "ground"):
        _three(getattr(look.world, k), f"world {k}", 0.0, 1.0e6)
    b = look.backdrop
    if b is not None:
        for k, (lo, hi) in BACKDROP_LIMITS.items():
            _num(getattr(b, k), f"sweep {k}", lo, hi)
        _three(b.centre, "sweep centre", -1.0e6, 1.0e6)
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


class LightingCommands:
    """Mixed into Engine."""

    if TYPE_CHECKING:
        scene: Any

        def _checkpoint(self, label: str) -> None: ...
        def _map_proxies(self) -> Any: ...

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
        """Lighting presets by group (Studio, Real world, Epic, Magical): name, label, group, what it does, its lamps,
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
                     atmosphere: dict | None = None, no_atmosphere: bool = False) -> dict:
        """Change the shot's exposure (stops), world (a dict of World settings to change, e.g. {"kind": "sky",
        "sun_elevation": 10} or {"kind": "hdri", "hdri": "overcast", "rotation": 90}), sweep (backdrop settings to
        change: width, height, distance, radius, front, yaw, centre, color as a linear albedo; {} puts one around
        the scene; no_backdrop removes it), floor colour (linear albedo) or fog (atmosphere settings to change:
        visibility m, color, anisotropy, height m, base, noise, noise_scale m, seed, lo, hi, enabled; {} adds fog
        around the scene; no_atmosphere removes it). One undo step."""
        from ..look import Atmosphere, Backdrop, World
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
        except (TypeError, ValueError) as e:
            raise CommandError(str(e)) from None
        return self._set_look(replace(look, preset=look.preset), "lighting")

    def add_light(self, kind: str = "area", name: str = "", position: list[float] | None = None,
                  target: list[float] | None = None, power: float = 0.0, **settings) -> dict:
        """Add a lamp (kind sun, point, spot or area) at ``position``, aimed at ``target`` (default: 2 m up and in
        front of the scene's middle, aimed at it), with ``power`` (W, sun W/m^2; 0 = about 3 W/m^2 on the target)
        and any other light settings (get_lighting lists them). Returns the lighting. One undo step."""
        from ..look import LIGHT_KINDS, Light, _rgb
        from .commands import CommandError

        if kind not in LIGHT_KINDS:
            raise CommandError(f"kind is one of {', '.join(LIGHT_KINDS)}")
        look = scene_look(self.scene)
        names = {x.name for x in look.lights}
        if not name:
            i = 1
            while f"{kind}{i}" in names:
                i += 1
            name = f"{kind}{i}"
        if name in names:
            raise CommandError(f"there is already a light named {name!r}")
        lo, hi, _ = self._subject()
        c = [0.0, 0.0, 1.0] if lo is None else [(a + b) / 2 for a, b in zip(lo, hi, strict=True)]
        tgt = list(map(float, target)) if target is not None else c
        pos = list(map(float, position)) if position is not None else [tgt[0] - 1.2, tgt[1] - 1.6, tgt[2] + 1.2]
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
        return self._set_look(replace(look, lights=[*look.lights, li]), f"add light {name}")

    def set_light(self, name: str, target: list[float] | None = None, **values) -> dict:
        """Change a lamp's settings (get_lighting lists them; e.g. power, position, color, temperature,
        use_temperature, size, size_y, shape, spread, spot_angle, enabled); ``target`` aims it at a point; ``rename``
        gives it a new name. One undo step."""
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
            with self._as_one(f"light {name}"):
                self._rename_props("light:" + name, "light:" + li.name)
                return self._set_look(replace(look, lights=lights), f"light {name}")
        return self._set_look(replace(look, lights=lights), f"light {name}")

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

    def _rename_props(self, was: str, now: str | None) -> None:
        """What a lamp hangs on and its groups go by its name: they get the new one, or go (None)."""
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
                out[now if k == was and now is not None else k] = p
            g.data["props"] = out
            if not out:
                g.data.pop("props")

        self._edit("lamp", change)
