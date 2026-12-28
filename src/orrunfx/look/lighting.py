# SPDX-License-Identifier: GPL-3.0-or-later
"""Lighting presets: studio, real-world, epic and magical light rigs, placed around a subject (docs/plans/lighting.md).

A preset is written in the subject's own frame: lengths in units of its height ``H`` (so a head and a whole body get
the same picture), angles measured from the camera (azimuth 0 = from the camera, positive = camera-left; elevation
above the aim point), and every lamp's strength as the irradiance it puts on the aim point (W/m^2, Blender's unit;
the old studio sun was 3.2). ``build(name, lo, hi, eye)`` turns that into world lamps, with each lamp's power worked
out from Cycles' formulas (``look.Light``: area P = E pi d^2, point/spot P = E 4 pi^2 d^2, sun E), so presets light
any subject the same way. The result is a plain ``Look`` in world metres: moving the camera afterwards does not
move the lights, as on a real stage.

Studio set-ups follow standard portrait practice (three-point, Rembrandt, butterfly, loop, split, clamshell, high and
low key, rim and kicker, book light, product sweep; research notes orrun-fx/lighting/research/film-practice.md). Key
to fill ratios are in stops (a 4:1 ratio = fill 2 stops under the key). Real-world presets use the physical sky
(look/sky.py, Blender's) or Poly Haven HDRIs (CC0), with exposure set from the light that falls on the subject.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from typing import Any
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from . import Atmosphere, Backdrop, Light, Look, Material, Moon, Night, World, _rgb, blackbody_rgb

GROUPS = ("Studio", "Real world", "Epic", "Magical")
TARGET_E = 3.0  # irradiance (W/m^2) that sits at exposure 0: a key of about 2000 lux (1 W/m^2 ~ 683 lux)

# Poly Haven HDRIs (CC0, 2k), installed by the hdri-overcast and hdri-set components into ORRUNFX_HDRI_DIR
HDRIS = {
    "overcast": "kloofendal_overcast_puresky_2k.hdr",
    "partly_cloudy": "kloofendal_48d_partly_cloudy_puresky_2k.hdr",
    "dusk": "qwantani_dusk_2_puresky_2k.hdr",
    "small_studio": "studio_small_09_2k.hdr",
    "loft_studio": "photo_studio_loft_hall_2k.hdr",
}


def hdri_path(name: str) -> Path | None:
    """The file of an HDRI by preset name (HDRIS) or path; None when it is not installed."""
    if not name:
        return None
    p = Path(name)
    if p.suffix and p.is_file():
        return p
    d = os.environ.get("ORRUNFX_HDRI_DIR")
    f = HDRIS.get(name, name)
    if d and (Path(d) / f).is_file():
        return Path(d) / f
    return None


# -- the subject's frame -------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Frame:
    """Where the subject is: feet ``origin``, height ``h``, ``right`` (camera's right on the ground), ``back`` (away from
    the camera on the ground), up = +Z."""

    origin: tuple[float, float, float]
    h: float
    right: tuple[float, float, float]
    back: tuple[float, float, float]

    def at(self, x: float, y: float, z: float) -> tuple[float, float, float]:
        """World point of local (x right, y back, z up), in subject heights."""
        o, r, b = self.origin, self.right, self.back
        return _rgb(o[i] + self.h * (x * r[i] + y * b[i]) + (self.h * z if i == 2 else 0.0) for i in range(3))

    def yaw(self) -> float:
        """Degrees about Z that turn +Y onto ``back``."""
        return math.degrees(math.atan2(-self.back[0], self.back[1]))


def frame(lo=None, hi=None, eye=None) -> Frame:
    """The subject frame of a box ``lo``..``hi`` seen from ``eye`` (None: the -Y side; no box: a 1.75 m person at the
    origin)."""
    if lo is None or hi is None:
        lo, hi = (-0.25, -0.15, 0.0), (0.25, 0.15, 1.75)
    lo, hi = tuple(map(float, lo)), tuple(map(float, hi))
    c = ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2])
    ext = max(hi[i] - lo[i] for i in range(3))
    h = max(hi[2] - lo[2], 0.35 * ext, 0.05)
    fx, fy = (0.0, -1.0) if eye is None else (float(eye[0]) - c[0], float(eye[1]) - c[1])
    n = math.hypot(fx, fy)
    if n < 1e-6:
        fx, fy, n = 0.0, -1.0, 1.0
    fx, fy = fx / n, fy / n  # towards the camera
    back = (-fx, -fy, 0.0)
    right = (back[1], -back[0], 0.0)  # cross(back, up): the camera's right
    return Frame(c, h, right, back)


@dataclass(frozen=True)
class Lamp:
    """A preset lamp in the subject frame (see the module notes). ``size``/``size_y`` in subject heights (area edges,
    point radius); ``e`` the irradiance at the aim point; ``aim`` the aim point's height (fraction of H)."""

    name: str
    kind: str = "area"
    az: float = 0.0
    el: float = 0.0
    dist: float = 1.2
    e: float = TARGET_E
    size: float = 0.5
    size_y: float = 0.0
    shape: str = "rectangle"
    spread: float = 180.0
    kelvin: float = 0.0  # 0 = white light (colour only)
    color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    aim: float = 0.8
    spot_angle: float = 40.0
    spot_blend: float = 0.3
    at: tuple[float, float, float] | None = None  # an explicit place (x right, y back, z up; H units), else az/el/dist
    lightgroup: str = ""
    volume: float = 1.0  # how much it lights the fog (0: it lights the subject and leaves the air clear)


def place(f: Frame, p: Lamp) -> Light:
    """A preset lamp as a world ``Light`` whose power gives irradiance ``p.e`` at its aim point."""
    target = f.at(0.0, 0.0, p.aim)
    if p.at is not None:
        pos = f.at(*p.at)
    else:
        a, e = math.radians(p.az), math.radians(p.el)
        pos = f.at(-math.sin(a) * math.cos(e) * p.dist, -math.cos(a) * math.cos(e) * p.dist,
                   p.aim + math.sin(e) * p.dist)
    v = [t - q for t, q in zip(target, pos, strict=True)]
    d = math.sqrt(sum(x * x for x in v)) or 1.0
    direction = _rgb(x / d for x in v)
    kw: dict[str, Any] = dict(color=p.color, use_temperature=p.kelvin > 0, temperature=p.kelvin or 6500.0, lightgroup=p.lightgroup,
                              volume=p.volume)
    if p.kind == "sun":
        return Light(p.name, "sun", power=p.e, direction=direction, position=pos, size=max(p.size, 0.05), **kw)
    lum = _lum(p)
    if p.kind == "area":
        sx = p.size * f.h
        sy = (p.size_y or p.size) * f.h
        power = p.e * math.pi * d * d / lum
        if p.spread < 180.0:  # Spread concentrates the same power into a narrower beam: on-axis gain
            power /= _spread_gain(p.spread)
        return Light(p.name, "area", power=power, position=pos, direction=direction, size=sx, size_y=sy,
                     shape=p.shape, spread=p.spread, **kw)
    power = p.e * 4.0 * math.pi * math.pi * d * d / lum
    return Light(p.name, p.kind, power=power, position=pos, direction=direction, size=max(p.size * f.h, 0.005),
                 spot_angle=p.spot_angle, spot_blend=p.spot_blend, **kw)


def _lum(p: Lamp) -> float:
    """Luminance of the lamp's colour (so ``e`` means brightness, not red + green + blue)."""
    c = list(p.color)
    if p.kelvin > 0:
        c = [a * b for a, b in zip(c, blackbody_rgb(p.kelvin), strict=True)]
    return max(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2], 1e-6)


def _spread_gain(spread_deg: float) -> float:
    """On-axis radiance factor of Cycles' Spread (tan(half) x normalisation): how much brighter the centre gets."""
    half = math.radians(spread_deg) / 2.0
    t = math.tan(half)
    return t * (1.0 / (t - half) if half > 0.05 else 3.0 / half**3)


# -- presets ----------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Fog:
    """A preset's fog in subject heights H: ``visibility`` and ``height`` (0 = even) in H, the box ``reach`` H to each
    side and ``top`` H up; colour (albedo), anisotropy, noise 0..1 at ``noise_scale`` H."""

    visibility: float = 20.0
    height: float = 0.0
    color: tuple[float, float, float] = (0.9, 0.9, 0.9)
    anisotropy: float = 0.5
    noise: float = 0.0
    noise_scale: float = 0.5
    reach: float = 6.0
    top: float = 4.0


@dataclass(frozen=True)
class Preset:
    name: str
    label: str
    group: str
    about: str
    lamps: tuple[Lamp, ...] = ()
    world: World = World(kind="const", color=(0.004, 0.004, 0.0045))
    backdrop: tuple[float, float, float] | None = (0.18, 0.18, 0.18)  # sweep colour; None = plain floor/ground
    floor: tuple[float, float, float] | None = None  # a ground under the subject when there is no sweep
    view: str = "Standard"
    exposure: float | None = 0.0  # None: set from the light on the subject (skies and HDRIs)
    fog: Fog | None = None  # air you can see light in (beams, shafts, haze)
    night: Night | None = None  # its moons' azimuths and the sky's turn are written for a camera that looks along +Y
    mood: float = 0.0  # stops added to the automatic exposure (exposure None): dusk and night stay darker than noon


def _studio(name, label, about, lamps, backdrop=(0.18, 0.18, 0.18), world=0.004, view="Standard", **kw) -> Preset:
    return Preset(name, label, "Studio", about, tuple(lamps), World(kind="const", color=(world, world, world * 1.1)),
                  backdrop, view=view, **kw)


KEY: dict[str, Any] = dict(az=40.0, el=30.0, dist=1.3, size=0.55, size_y=0.75)
PRESETS: dict[str, Preset] = {}


def _add(p: Preset) -> None:
    PRESETS[p.name] = p


# Studio
_add(_studio("portrait", "Three-point portrait",
             "Big softbox key 40 degrees camera-left, a fill card two stops under on the right, a gridded strip rim "
             "behind. Mid-gray sweep.",
             [Lamp("key", **KEY, e=3.0),
              Lamp("fill", az=-55.0, el=5.0, dist=1.6, size=0.8, size_y=1.0, e=0.75),
              Lamp("rim", az=-145.0, el=25.0, dist=1.3, size=0.15, size_y=0.9, spread=60.0, e=2.0)]))
_add(_studio("rembrandt", "Rembrandt",
             "One high key 50 degrees to the side that leaves a triangle of light on the far cheek; a faint fill.",
             [Lamp("key", az=50.0, el=40.0, dist=1.2, size=0.45, size_y=0.45, e=3.5),
              Lamp("fill", az=-40.0, el=0.0, dist=1.8, size=0.8, size_y=0.8, e=0.3)], backdrop=(0.08, 0.08, 0.08)))
_add(_studio("butterfly", "Butterfly",
             "A beauty dish straight above the lens: a small shadow under the nose; a reflector fill from below.",
             [Lamp("key", az=0.0, el=45.0, dist=1.0, size=0.3, shape="disk", e=3.5),
              Lamp("fill", az=0.0, el=-20.0, dist=0.9, size=0.6, size_y=0.25, e=0.8)]))
_add(_studio("loop", "Loop",
             "A softbox 30 degrees off and a little above eye line, so the nose shadow loops down the cheek.",
             [Lamp("key", az=30.0, el=25.0, dist=1.2, size=0.4, size_y=0.5, e=3.2),
              Lamp("fill", az=-35.0, el=0.0, dist=1.6, size=0.8, size_y=0.9, e=0.6)]))
_add(_studio("split", "Split",
             "One light at 90 degrees: half the face lit, half in shadow. Black backdrop.",
             [Lamp("key", az=90.0, el=10.0, dist=1.1, size=0.45, size_y=0.7, e=3.0)], backdrop=(0.025, 0.025, 0.025)))
_add(_studio("clamshell", "Clamshell beauty",
             "Beauty dish above the lens and a strip softbox below it: open, even, glossy skin. Light sweep.",
             [Lamp("key", az=0.0, el=40.0, dist=1.0, size=0.4, shape="disk", e=3.0),
              Lamp("under", az=0.0, el=-22.0, dist=0.9, size=0.7, size_y=0.22, e=1.5)], backdrop=(0.6, 0.6, 0.6)))
_add(_studio("high_key", "High key",
             "Two big soft sources one stop apart and two lamps on a white sweep: bright, almost shadowless.",
             [Lamp("key", az=25.0, el=15.0, dist=1.6, size=1.0, size_y=1.2, e=3.0),
              Lamp("fill", az=-35.0, el=10.0, dist=1.6, size=1.0, size_y=1.2, e=1.5),
              Lamp("bg_left", at=(-0.9, 0.45, 0.4), e=4.0, size=0.4, size_y=0.6, aim=0.6),
              Lamp("bg_right", at=(0.9, 0.45, 0.4), e=4.0, size=0.4, size_y=0.6, aim=0.6)], backdrop=(0.85, 0.85, 0.85),
             world=0.02))
_add(_studio("low_key", "Low key",
             "One gridded strip from the side and nothing else on a black sweep: deep shadows, a sculpted edge.",
             [Lamp("key", az=70.0, el=20.0, dist=1.1, size=0.25, size_y=0.9, spread=50.0, e=3.0)],
             backdrop=(0.02, 0.02, 0.02), world=0.0))
_add(_studio("rim_kicker", "Rim and kicker",
             "A soft key plus two gridded strips behind on both sides that draw a bright edge round the subject.",
             [Lamp("key", az=30.0, el=25.0, dist=1.3, size=0.5, size_y=0.7, e=2.5),
              Lamp("rim_left", az=135.0, el=20.0, dist=1.2, size=0.15, size_y=0.9, spread=60.0, e=2.5),
              Lamp("rim_right", az=-135.0, el=20.0, dist=1.2, size=0.15, size_y=0.9, spread=60.0, e=2.5)],
             backdrop=(0.06, 0.06, 0.06)))
_add(_studio("book_light", "Book light",
             "A lamp bounced into a big card and through a diffusion frame: the softest key, a slow fall-off.",
             [Lamp("key", az=45.0, el=15.0, dist=1.6, size=1.2, size_y=1.2, e=3.0),
              Lamp("fill", az=-45.0, el=0.0, dist=2.0, size=1.0, size_y=1.0, e=0.4)], backdrop=(0.12, 0.12, 0.12)))
_add(_studio("product", "Product sweep",
             "An overhead softbox and two gridded strips at the sides on a white sweep, for objects and props.",
             [Lamp("top", az=0.0, el=75.0, dist=1.2, size=1.2, size_y=1.2, e=3.0, aim=0.5),
              Lamp("strip_left", az=75.0, el=15.0, dist=1.2, size=0.2, size_y=1.0, spread=90.0, e=1.5, aim=0.5),
              Lamp("strip_right", az=-75.0, el=15.0, dist=1.2, size=0.2, size_y=1.0, spread=90.0, e=1.5, aim=0.5)],
             backdrop=(0.85, 0.85, 0.85)))
_add(_studio("skypanel", "SkyPanel Key",
             "An ARRI SkyPanel S60 at daylight 5600 K, about 1900 lux on the face (680 lux at 5 m, maker's figure, "
             "at 3 m), with a 3200 K practical rim.",
             [Lamp("key", az=35.0, el=20.0, dist=1.7, size=0.37, size_y=0.17, kelvin=5600.0, e=2.77),
              Lamp("fill", az=-50.0, el=0.0, dist=2.0, size=0.8, size_y=1.0, kelvin=5600.0, e=0.5),
              Lamp("rim", az=-150.0, el=30.0, dist=1.4, size=0.1, size_y=0.1, kelvin=3200.0, spread=40.0, e=2.0)]))
_add(_studio("green_screen", "Green screen",
             "Flat, even light on the subject from both sides and two lamps on a green sweep, for keying.",
             [Lamp("left", az=45.0, el=15.0, dist=1.6, size=0.9, size_y=1.2, e=2.0),
              Lamp("right", az=-45.0, el=15.0, dist=1.6, size=0.9, size_y=1.2, e=2.0),
              Lamp("bg_left", at=(-0.9, 0.45, 0.4), e=3.0, size=0.4, size_y=0.8, aim=0.6),
              Lamp("bg_right", at=(0.9, 0.45, 0.4), e=3.0, size=0.4, size_y=0.8, aim=0.6)],
             backdrop=(0.05, 0.45, 0.08), world=0.02))


def _sky(**kw) -> World:
    return World(kind="sky", **kw)


GROUND = (0.18, 0.17, 0.15)
# Real world
_add(Preset("clear_noon", "Clear noon", "Real world", "High summer sun and a deep blue physical sky.",
            world=_sky(sun_elevation=60.0, sun_rotation=-130.0), backdrop=None, floor=GROUND, exposure=None))
_add(Preset("golden_hour", "Golden hour", "Real world", "The sun 6 degrees up behind the camera's left shoulder, "
            "warm and low, a hazy sky.", world=_sky(sun_elevation=6.0, sun_rotation=-140.0, aerosol=2.0),
            backdrop=None, floor=GROUND, exposure=None))
_add(Preset("overcast", "Overcast", "Real world", "A soft cloudy sky (Poly Haven, CC0): no hard shadows.",
            world=World(kind="hdri", hdri="overcast"), backdrop=None, floor=GROUND, exposure=None))
_add(Preset("under_storm", "Under a storm", "Real world", "A low sun for a scene with its own clouds (Weather, Sky cover): "
            "dark bases, light breaking in from the side.", world=_sky(sun_elevation=28.0, sun_rotation=-150.0),
            backdrop=None, floor=GROUND, exposure=None))
_add(Preset("partly_cloudy", "Partly cloudy", "Real world", "Sun between clouds (Poly Haven HDRI, CC0).",
            world=World(kind="hdri", hdri="partly_cloudy"), backdrop=None, floor=GROUND, exposure=None))
_add(Preset("blue_hour", "Blue hour", "Real world", "The sun 4 degrees under the horizon: cold, even sky light.",
            world=_sky(sun_elevation=-4.0, sun_rotation=-120.0), backdrop=None, floor=GROUND, exposure=None,
            view="AgX", mood=-1.5))  # AgX: Standard turns the deep blue sky neon cyan
_add(Preset("window", "Window daylight", "Real world",
            "A tall window to the subject's side (cool daylight 6500 K) in a dim room; light falls off across the face.",
            (Lamp("window", az=80.0, el=10.0, dist=1.0, size=0.6, size_y=0.9, kelvin=6500.0, e=3.0),),
            World(kind="const", color=(0.025, 0.022, 0.02)), backdrop=(0.1, 0.09, 0.08)))
_add(Preset("moonlit", "Moonlit night", "Real world",
            "The moon in the shot, behind and to one side, among the stars: a cold rim, a faint blue fill.",
            (Lamp("fill", az=35.0, el=35.0, dist=2.0, size=1.2, size_y=1.2, color=(0.45, 0.6, 1.0), e=0.5),),
            World(kind="const", color=(0.004, 0.006, 0.012)), backdrop=None, floor=GROUND, exposure=-0.5,
            night=Night(faintest=6.5, milky_way=0.35, moons=(
                Moon(azimuth=14.0, elevation=15.0, size=1.6, phase=0.46, tilt=20.0, light=3.0, light_color=(0.62, 0.75, 1.0)),))))
_add(Preset("starry_night", "Starry night", "Real world",
            "No moon: a sky full of stars and the milky way standing behind the subject, dim blue light.",
            (Lamp("fill", az=50.0, el=50.0, dist=2.0, size=1.5, size_y=1.5, color=(0.5, 0.65, 1.0), e=0.8),),
            World(kind="const", color=(0.004, 0.006, 0.013)), backdrop=None, floor=GROUND, exposure=0.5,
            night=Night(faintest=7.5, brightness=1.6, milky_way=1.8, milky_way_tilt=85.0, milky_way_turn=95.0, turn=0.0)))
_add(Preset("giant_moon", "Giant moon", "Epic",
            "A huge full moon low behind the subject: a silhouette with a bright rim.",
            (Lamp("fill", az=30.0, el=25.0, dist=2.0, size=1.2, size_y=1.2, color=(0.5, 0.6, 1.0), e=0.35),),
            World(kind="const", color=(0.004, 0.006, 0.014)), backdrop=None, floor=GROUND, exposure=-0.3,
            night=Night(faintest=6.0, milky_way=0.2, haze=0.3, moons=(
                Moon(azimuth=3.0, elevation=11.0, size=17.0, phase=0.49, brightness=1.4, color=(1.0, 0.93, 0.8), glow=0.5,
                     glow_size=8.0, light=4.0, light_color=(0.8, 0.86, 1.0)),))))
_add(Preset("two_moons", "Two moons", "Magical",
            "A pale cratered moon and a small rust-red one over another world, each with its own light.",
            (Lamp("fill", az=10.0, el=30.0, dist=2.0, size=1.2, size_y=1.2, color=(0.5, 0.6, 1.0), e=0.35),),
            World(kind="const", color=(0.004, 0.006, 0.013)), backdrop=None, floor=GROUND, exposure=-0.4,
            night=Night(seed=3, faintest=6.8, milky_way=0.8, moons=(
                Moon("Pale", azimuth=-13.0, elevation=18.0, size=6.0, phase=0.36, tilt=25.0, surface="cratered", seed=1,
                     light=2.6, light_color=(0.66, 0.78, 1.0)),
                Moon("Rust", azimuth=11.0, elevation=11.0, size=2.4, phase=0.42, tilt=25.0, surface="smooth", seed=4,
                     color=(1.0, 0.5, 0.3), color2=(0.45, 0.16, 0.1), light=1.2, light_color=(1.0, 0.5, 0.3))))))
_add(Preset("deep_space", "Deep space", "Epic",
            "Black space all round with stars below too, a banded giant close by and one hard white sun.",
            (Lamp("sun", kind="sun", az=70.0, el=25.0, size=0.5, e=3.5),),
            World(kind="const", color=(0.0004, 0.0004, 0.0006)), backdrop=None, floor=None, exposure=0.0,
            night=Night(seed=8, faintest=8.0, haze=0.0, below_horizon=True, fade_in_daylight=False, milky_way=0.9, moons=(
                Moon("Giant", azimuth=16.0, elevation=6.0, size=26.0, phase=0.3, tilt=200.0, surface="banded", seed=2,
                     roll=20.0, color=(1.0, 0.9, 0.75), color2=(0.7, 0.4, 0.25), brightness=1.0, glow=0.05, dark_side=0.002),))))
_add(Preset("candle", "Candle", "Real world",
            "A single 1850 K flame just below and in front of the face, the room black around it.",
            (Lamp("flame", kind="point", az=15.0, el=-15.0, dist=0.35, size=0.006, kelvin=1850.0, e=1.0),),
            World(kind="const", color=(0.0, 0.0, 0.0)), backdrop=(0.05, 0.04, 0.03), view="AgX"))
# (candle: a dim key and AgX, so what is near the flame rolls off to warm white instead of clipping yellow)
# Epic
_add(Preset("backlit_hero", "Backlit hero", "Epic",
            "A low warm sun straight behind the subject: a blazing rim and a silhouette; cool fill from the sky.",
            (Lamp("fill", az=20.0, el=5.0, dist=2.0, size=1.0, size_y=1.0, color=(0.55, 0.7, 1.0), e=0.35),),
            _sky(sun_elevation=8.0, sun_rotation=0.0, aerosol=2.5), backdrop=None, floor=GROUND, exposure=None))
_add(Preset("sunset_battlefield", "Sunset battlefield", "Epic",
            "The sun on the horizon through thick haze, low and orange from the side.",
            world=_sky(sun_elevation=2.0, sun_rotation=-90.0, aerosol=4.0), backdrop=None, floor=GROUND, exposure=None,
            fog=Fog(visibility=40.0, height=1.5, color=(0.92, 0.85, 0.75), anisotropy=0.6)))
_add(Preset("scifi_hangar", "Sci-fi hangar", "Epic",
            "A long cyan strip light rims the subject from behind, a low orange one lights the other side; dark blue space.",
            (Lamp("cyan_strip", az=128.0, el=28.0, dist=1.4, size=0.08, size_y=1.6, color=(0.25, 0.8, 1.0),
                  spread=100.0, e=10.0, volume=0.5),
             Lamp("orange_strip", az=-62.0, el=6.0, dist=1.4, size=0.08, size_y=1.6, color=(1.0, 0.45, 0.12),
                  spread=90.0, e=3.0, volume=0.3),
             Lamp("top", az=180.0, el=70.0, dist=1.5, size=0.5, size_y=0.5, color=(0.5, 0.65, 1.0), e=1.2, volume=0.5)),
            World(kind="const", color=(0.0015, 0.0025, 0.006)), backdrop=(0.01, 0.012, 0.017),
            fog=Fog(visibility=60.0, anisotropy=0.5)))
_add(Preset("stormy", "Stormy", "Epic", "Under a heavy dark sky, a cold hard rim from behind cuts the subject out.",
            (Lamp("rim", az=-138.0, el=34.0, dist=1.5, size=0.2, size_y=0.6, color=(0.7, 0.82, 1.0), spread=70.0,
                  e=16.0, volume=0.5),),
            World(kind="hdri", hdri="overcast", strength=0.22), backdrop=None, floor=(0.07, 0.07, 0.075), exposure=None,
            mood=-1.3, fog=Fog(visibility=90.0, color=(0.6, 0.65, 0.72), anisotropy=0.4)))
# Magical
_FIREFLIES = tuple(
    Lamp(f"firefly{i}", kind="point", at=(x, y, z), size=0.004, color=c, e=e, aim=z)
    for i, (x, y, z, c, e) in enumerate([
        (-0.45, -0.2, 0.9, (1.0, 0.85, 0.35), 1.2), (0.5, -0.1, 1.1, (0.7, 1.0, 0.4), 1.0),
        (-0.3, 0.35, 1.25, (1.0, 0.7, 0.3), 0.8), (0.35, 0.3, 0.6, (0.6, 1.0, 0.5), 0.8),
        (-0.6, 0.1, 0.45, (1.0, 0.9, 0.5), 0.7), (0.15, -0.45, 1.35, (0.8, 1.0, 0.45), 0.9),
        (0.65, 0.05, 0.85, (1.0, 0.8, 0.4), 0.6), (-0.15, -0.5, 0.65, (0.7, 1.0, 0.6), 0.7)]))
_add(Preset("fairy_forest", "Fairy forest", "Magical",
            "Dusk sky, a cold moon rim and glowing fireflies drifting round the subject.",
            (Lamp("moon_rim", az=-140.0, el=35.0, dist=1.5, size=0.3, size_y=0.3, color=(0.55, 0.7, 1.0), e=1.2),
             *_FIREFLIES),
            _sky(sun_elevation=-3.0, sun_rotation=150.0), backdrop=None, floor=(0.06, 0.08, 0.05), exposure=None,
            fog=Fog(visibility=12.0, height=0.4, color=(0.85, 0.95, 0.9), anisotropy=0.3, noise=0.7,
                    noise_scale=0.6)))
_add(Preset("enchanted_glow", "Enchanted glow", "Magical",
            "A teal glow from below, a violet rim behind, darkness around.",
            (Lamp("glow", kind="spot", az=10.0, el=-35.0, dist=0.9, size=0.05, color=(0.2, 1.0, 0.85), e=1.2,
                  spot_angle=60.0),
             Lamp("rim", az=-150.0, el=30.0, dist=1.3, size=0.15, size_y=0.8, color=(0.6, 0.3, 1.0), spread=60.0,
                  e=2.0)),
            World(kind="const", color=(0.001, 0.002, 0.004)), backdrop=(0.02, 0.02, 0.03), view="AgX"))
_add(Preset("crystal_cave", "Crystal cave", "Magical",
            "Cold blue and violet spots from crystals above and beside the subject.",
            (Lamp("blue", kind="spot", az=45.0, el=50.0, dist=1.2, size=0.03, color=(0.3, 0.55, 1.0), e=3.0,
                  spot_angle=35.0),
             Lamp("violet", kind="spot", az=-60.0, el=20.0, dist=1.1, size=0.03, color=(0.7, 0.35, 1.0), e=1.5,
                  spot_angle=45.0),
             Lamp("bounce", az=0.0, el=-30.0, dist=1.2, size=0.8, size_y=0.8, color=(0.4, 0.6, 1.0), e=0.25)),
            World(kind="const", color=(0.001, 0.0015, 0.004)), backdrop=(0.04, 0.045, 0.06),
            fog=Fog(visibility=10.0, color=(0.85, 0.9, 1.0), anisotropy=0.6)))
_add(Preset("spell_light", "Spell light", "Magical",
            "A warm orb of light in front of the subject's chest lights the face from below; a cold rim behind.",
            (Lamp("orb", kind="point", at=(-0.12, -0.28, 0.62), size=0.025, kelvin=2400.0, e=3.0, aim=0.85),
             Lamp("rim", az=-145.0, el=30.0, dist=1.3, size=0.15, size_y=0.8, color=(0.5, 0.65, 1.0), spread=60.0,
                  e=1.5)),
            World(kind="const", color=(0.001, 0.001, 0.002)), backdrop=(0.03, 0.03, 0.035)))

# Atmosphere: light you can see in the air
_add(Preset("misty_morning", "Misty morning", "Real world",
            "A low sun through ground mist that thins with height: soft, pale and deep.",
            world=_sky(sun_elevation=5.0, sun_rotation=-120.0, aerosol=3.0), backdrop=None, floor=GROUND,
            exposure=None, fog=Fog(visibility=15.0, height=0.5, color=(0.95, 0.95, 0.97), anisotropy=0.7)))
# Beams: thin air with lamps that light it more than they would (Lamp.volume, as Blender's lamps have) shows the beam and
# keeps what is between the camera and the subject clear. Thick fog shows it too, and veils everything.
_add(Preset("god_rays", "God rays", "Epic",
            "A hard shaft of sunlight falls through hazy air from high behind the subject (a narrow spot in fog), "
            "a cool sky fill in front.",
            (Lamp("shaft", kind="spot", az=-128.0, el=50.0, dist=4.0, size=0.02, kelvin=4300.0, e=8.0,
                  spot_angle=12.0, spot_blend=0.2, volume=1.3),
             Lamp("fill", az=35.0, el=12.0, dist=2.0, size=1.0, size_y=1.0, color=(0.5, 0.62, 0.95), e=0.22, volume=0.0)),
            World(kind="const", color=(0.002, 0.003, 0.006)), backdrop=None, floor=(0.05, 0.047, 0.044), exposure=-0.3,
            fog=Fog(visibility=48.0, color=(0.92, 0.9, 0.85), anisotropy=0.55)))
_add(Preset("stage_beams", "Stage beams", "Epic",
            "Three narrow colored beams cut through thin smoke from above, like a concert stage; a soft front light "
            "keeps the subject readable.",
            (Lamp("beam_left", kind="spot", az=110.0, el=55.0, dist=3.0, size=0.02, color=(0.12, 0.3, 1.0), e=6.0,
                  spot_angle=10.0, spot_blend=0.2, volume=1.4),
             Lamp("beam_top", kind="spot", az=180.0, el=68.0, dist=3.0, size=0.02, color=(1.0, 0.95, 0.9), e=5.0,
                  spot_angle=9.0, spot_blend=0.2, volume=0.8),
             Lamp("beam_right", kind="spot", az=-110.0, el=55.0, dist=3.0, size=0.02, color=(1.0, 0.1, 0.4), e=6.0,
                  spot_angle=10.0, spot_blend=0.2, volume=1.4),
             Lamp("front", az=20.0, el=25.0, dist=2.0, size=0.6, size_y=0.6, color=(1.0, 0.9, 0.8), e=0.35, volume=0.0)),
            World(kind="const", color=(0.0, 0.0, 0.0)), backdrop=(0.01, 0.01, 0.012),
            fog=Fog(visibility=42.0, anisotropy=0.55, noise=0.4, noise_scale=0.8)))

# The original viewport studio stays a preset (the default for scenes without lighting)
STUDIO = "studio"


def presets(group: str | None = None) -> list[Preset]:
    return [p for p in PRESETS.values() if group in (None, p.group)]


def build(name: str, lo=None, hi=None, eye=None, sky_sun: Callable | None = None) -> Look:
    """The preset ``name`` as a world ``Look`` for a subject in the box ``lo``..``hi`` seen from ``eye``."""
    from . import studio_look  # noqa: PLC0415

    if name == STUDIO:
        return replace(studio_look(), preset=STUDIO)
    if name not in PRESETS:
        raise KeyError(f"no lighting preset {name!r}; presets: {', '.join([STUDIO, *PRESETS])}")
    p = PRESETS[name]
    f = frame(lo, hi, eye)
    lights = [place(f, lp) for lp in p.lamps]
    world = p.world
    if world.kind in ("sky", "hdri"):  # turn the sky with the rig, so "behind the camera's shoulder" stays so
        world = replace(world, sun_rotation=world.sun_rotation - f.yaw()) if world.kind == "sky" else \
            replace(world, rotation=world.rotation - f.yaw())  # (a Mapping rotation turns the lookup, so: minus)
    backdrop = None
    if p.backdrop is not None:
        h = f.h
        backdrop = Backdrop(width=4.0 * h, height=2.0 * h, distance=0.9 * h, radius=0.45 * h, front=3.0 * h,
                            yaw=f.yaw(), centre=f.origin, material=_albedo("backdrop", p.backdrop, 0.9))
    floor = _albedo("floor", p.floor, 0.8) if p.floor is not None else None
    atmosphere = fog_of(p.fog, f) if p.fog is not None else None
    look = Look(view=p.view, exposure=p.exposure or 0.0, lights=lights, world=world, floor=floor, preset=name,
                backdrop=backdrop, atmosphere=atmosphere, night=turned_night(p.night, -f.yaw()) if p.night else None)
    if p.exposure is None:
        look = replace(look, exposure=round(auto_exposure(look, f, sky_sun) + p.mood, 2))
    return look


def turned_night(n: Night, degrees: float) -> Night:
    """``n`` with the moons ``degrees`` further clockwise round the horizon. (The stars stay: they turn about the pole.)"""
    return replace(n, moons=tuple(replace(m, azimuth=(m.azimuth + degrees + 180.0) % 360.0 - 180.0) for m in n.moons))


def star_fade(look: Look) -> float:
    """How much of the stars a physical sky leaves: none by day, all once its sun is 14 degrees down."""
    n, w = look.night, look.world
    if n is None or not n.fade_in_daylight or w.kind != "sky":
        return 1.0
    t = min(max((-4.0 - w.sun_elevation) / 10.0, 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def render_night(look: Look) -> dict | None:
    """The look's night as the renderers draw it (``orrunrender.night``): off is None, and daylight puts the stars out."""
    n = look.night
    if n is None or not n.enabled:
        return None
    fade = star_fade(look)
    return asdict(replace(n, brightness=n.brightness * fade, milky_way=n.milky_way * fade))


def keeps_studio(d: dict | None) -> bool:
    """Whether a scene's lighting (a Look as a dict) still has the default studio's light and world: none set, or only fog, a
    backdrop, a floor or an exposure added to it."""
    if not d:
        return True
    from . import look_from_dict, studio_look

    mine, studio = look_from_dict(d), studio_look()
    return mine.lights == studio.lights and mine.world == studio.world and mine.night is None


def fog_of(fg: Fog, f: Frame) -> Atmosphere:
    """A preset's fog for the subject frame ``f``: a box ``reach`` H around the subject's feet, ``top`` H high."""
    h, o = f.h, f.origin
    r = fg.reach * h
    return Atmosphere(visibility=fg.visibility * h, color=fg.color, anisotropy=fg.anisotropy, height=fg.height * h,
                      base=o[2], noise=fg.noise, noise_scale=fg.noise_scale * h,
                      lo=(o[0] - r, o[1] - r, o[2] - 0.02 * h), hi=(o[0] + r, o[1] + r, o[2] + fg.top * h))


def stage_box(look: Look, lo=None, hi=None, eye=None) -> tuple[tuple, tuple]:
    """The fog box: the atmosphere's own, else 6 H around the subject (``lo``..``hi``), 4 H up."""
    a = look.atmosphere
    if a is not None and a.lo:
        return tuple(a.lo), tuple(a.hi)
    at = fog_of(Fog(), frame(lo, hi, eye))
    return at.lo, at.hi


def auto_exposure(look: Look, f: Frame, sky_sun: Callable | None = None) -> float:
    """Exposure (stops) that puts the light falling on the subject's front at TARGET_E: the lamps' irradiance at
    the aim point plus the world's (sun at its angle to the camera-facing side, plus the sky as pi x its mean
    radiance over the upper half)."""
    target = f.at(0.0, 0.0, 0.8)
    toward_cam = tuple(-x for x in f.back)
    e = sum(li.irradiance_at(target) * max(_cos_to(li, target, toward_cam), 0.15) for li in look.lights
            if li.kind != "sun")
    e += sum(li.irradiance_at(target) * max(-_dot(li.direction, toward_cam), 0.15)
             for li in [*look.lights, *look.moon_lights()] if li.kind == "sun")
    w = look.world
    if w.kind == "sky":
        from . import sky as S  # noqa: PLC0415

        s = sky_settings(w)
        sun = S.sun_light(s)
        if sun:
            el = math.radians(w.sun_elevation)
            e += sun["strength"] * max(math.sin(el) * 0.5 + max(-_dot(sun["direction"], toward_cam), 0.0) * 0.5, 0.05)
        e += math.pi * _sky_mean(s)
    elif w.kind == "hdri":
        e += math.pi * hdri_mean(w.hdri) * w.strength
    elif w.kind == "const":
        e += math.pi * sum(w.color) / 3 * w.strength
    else:
        e += math.pi * sum(w.horizon) / 3 * w.strength
    return round(math.log2(TARGET_E / max(e, 1e-6)), 2)


def _dot(a, b) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def _cos_to(li: Light, target, n) -> float:
    v = [a - b for a, b in zip(li.position, target, strict=True)]
    d = math.sqrt(sum(x * x for x in v)) or 1.0
    return _dot([x / d for x in v], n)


_SKY_MEANS: dict = {}


def sky_settings(w: World):
    from .sky import SkySettings  # noqa: PLC0415

    return SkySettings(sun_elevation=w.sun_elevation, sun_rotation=w.sun_rotation, sun_size=w.sun_size,
                       sun_intensity=w.sun_intensity, sun_disc=w.sun_disc, altitude=w.altitude, air=w.air,
                       aerosol=w.aerosol, ozone=w.ozone, strength=w.strength)


def _sky_mean(s) -> float:
    """Mean luminance of the sky's upper half (no sun disc), from a small bake."""
    if s not in _SKY_MEANS:
        from .sky import sky_map  # noqa: PLC0415

        m = sky_map(s, 64)
        top = m[: m.shape[0] // 2]
        w = [math.cos((0.5 - (i + 0.5) / m.shape[0]) * math.pi) for i in range(top.shape[0])]
        lum = 0.2126 * top[..., 0] + 0.7152 * top[..., 1] + 0.0722 * top[..., 2]
        _SKY_MEANS[s] = float(sum(wi * float(lum[i].mean()) for i, wi in enumerate(w)) / sum(w))
    return _SKY_MEANS[s]


def sky_colour(s) -> tuple[float, float, float]:
    """Mean colour of the sky's upper half (no sun disc): blue, where ``_sky_mean`` only says how bright."""
    from .sky import sky_map  # noqa: PLC0415

    if s not in _SKY_COLOURS:
        top = sky_map(s, 64)[:16]
        w = [math.cos((0.5 - (i + 0.5) / 32) * math.pi) for i in range(16)]
        r, g, b = (sum(wi * float(top[i, :, c].mean()) for i, wi in enumerate(w)) / sum(w) for c in range(3))
        _SKY_COLOURS[s] = (r, g, b)
    return _SKY_COLOURS[s]


_SKY_COLOURS: dict = {}
_HDRI_MEANS: dict[str, float] = {}


def hdri_mean(name: str) -> float:
    """Mean luminance of an HDRI's upper half (1.0 when it is not installed: exposure then stays near 0)."""
    p = hdri_path(name)
    if p is None:
        return 1.0
    key = str(p)
    if key not in _HDRI_MEANS:
        import numpy as np  # noqa: PLC0415

        img = read_hdr(p)
        h = img.shape[0]
        top = img[: h // 2]
        w = np.cos((0.5 - (np.arange(top.shape[0]) + 0.5) / h) * np.pi)
        lum = top[..., 0] * 0.2126 + top[..., 1] * 0.7152 + top[..., 2] * 0.0722
        _HDRI_MEANS[key] = float((lum.mean(1) * w).sum() / w.sum())
    return _HDRI_MEANS[key]


def read_hdr(path):
    """A Radiance .hdr as float32 (H, W, 3). The app reads it itself (Orrastra Render stays isolated, TRACKS.md); the same
    numbers as ``orrunrender.envmap.read_hdr`` (tests/look/test_lighting.py)."""
    return _read_rgbe(path)


def _read_rgbe(path):
    """Radiance RGBE reader (flat and new-style run-length scanlines, "-Y h +X w" only): auto exposure needs an
    HDRI's mean."""
    import numpy as np  # noqa: PLC0415

    data = Path(path).read_bytes()
    if not data.startswith((b"#?RADIANCE", b"#?RGBE")):
        raise ValueError(f"{path}: not a Radiance .hdr file")
    end = data.index(b"\n\n") + 2
    eol = data.index(b"\n", end)
    parts = data[end:eol].split()
    if len(parts) != 4 or parts[0] != b"-Y" or parts[2] != b"+X":
        raise ValueError(f"{path}: unsupported .hdr orientation {data[end:eol]!r}")
    h, w = int(parts[1]), int(parts[3])
    buf, pos = data, eol + 1
    out = np.empty((h, w, 4), np.uint8)
    for y in range(h):
        if 8 <= w < 32768 and buf[pos] == 2 and buf[pos + 1] == 2 and (buf[pos + 2] << 8 | buf[pos + 3]) == w:
            pos += 4
            for c in range(4):
                x = 0
                while x < w:
                    n = buf[pos]
                    pos += 1
                    if n > 128:
                        n -= 128
                        out[y, x : x + n, c] = buf[pos]
                        pos += 1
                    else:
                        out[y, x : x + n, c] = np.frombuffer(buf, np.uint8, n, pos)
                        pos += n
                    x += n
        else:
            out[y] = np.frombuffer(buf, np.uint8, w * 4, pos).reshape(w, 4)
            pos += w * 4
    e = out[..., 3].astype(np.int32)
    scale = np.where(e > 0, np.ldexp(1.0, e - 136), 0.0).astype(np.float32)  # (m + 0.5) / 256 * 2^(e - 128)
    return (out[..., :3].astype(np.float32) + 0.5) * scale[..., None] * (e[..., None] > 0)


# -- what a renderer gets --------------------------------------------------------------------------------------------
_SKY_MAPS: dict = {}
SKY_MAP_WIDTH = 1024


def _albedo(name: str, rgb, rough: float) -> Material:
    """A matte material whose colour is a linear albedo (0.18 = an 18% grey card, a studio's grey paper)."""
    return Material(name, base_color=_rgb(rgb), roughness=rough)


def render_dict(look: Look) -> tuple[dict, list[str]]:
    """``look`` as the plain dict ``orrunrender.look.apply_look`` reads, with what only the app can work out done:
    a physical sky baked to an equirect image (look/sky.py) plus its sun as a sun lamp (replacing a sun lamp of the
    look's own: one sun), an HDRI name made a file path, and the floor dropped under a sweep. Returns (dict, notes)."""
    notes: list[str] = []
    d = look.to_dict()
    w = dict(d["world"])
    if w.get("kind") == "sky":
        from . import sky as S  # noqa: PLC0415

        s = sky_settings(look.world)
        img = _SKY_MAPS.get(s)
        if img is None:  # render threads bake too: work on a local, the cache only keeps the last one (6 MB each)
            img = S.sky_map(replace(s, strength=1.0), SKY_MAP_WIDTH)
            _SKY_MAPS.clear()
            _SKY_MAPS[s] = img
        d["world"] = {"kind": "hdri", "image": img, "strength": s.strength, "rotation": 0.0,
                      "source": f"physical sky, sun {s.sun_elevation:g} deg up"}
        sun = S.sun_light(s)
        if sun is not None:
            lights = [x for x in d["lights"] if x.get("kind") != "sun"]
            if len(lights) < len(d["lights"]):
                notes.append("the sky's sun replaces the sun lamp (one sun)")
            lights.append({"name": "sky_sun", "kind": "sun", "power": sun["strength"], "color": sun["color"],
                           "direction": sun["direction"], "size": sun["angle"]})
            d["lights"] = lights
    elif w.get("kind") == "hdri":
        p = hdri_path(str(w.get("hdri", "")))
        if p is None:
            notes.append(f"HDRI {w.get('hdri')!r} is not installed (Components: {'hdri-overcast' if w.get('hdri') == 'overcast' else 'hdri-set'}); "
                         "a gray sky instead")
            d["world"] = {"kind": "gradient", "zenith": (0.13, 0.14, 0.16), "horizon": (0.34, 0.345, 0.355),
                          "ground": (0.07, 0.07, 0.072), "strength": 1.0}
        else:
            d["world"] = {**w, "hdri": str(p)}
    d["night"] = render_night(look)
    if d.get("backdrop"):
        d["floor"] = None
    d["lights"] = [x for x in d["lights"] if x.get("enabled", True)]
    a = d.get("atmosphere")
    if a and not a.get("enabled", True):
        d["atmosphere"] = None
    elif a and not a.get("lo"):  # no box of its own: the stage around the scene's middle
        lo, hi = stage_box(look)
        d["atmosphere"] = {**a, "lo": list(lo), "hi": list(hi)}
    return d, notes
