# SPDX-License-Identifier: GPL-3.0-or-later
"""Ready-made smoke and fire setups: a gas domain plus its sources, tuned in real units.

Each preset is sized for its natural scale (a candle is 1 cm across, an explosion several metres) and
takes a position, a uniform ``scale`` and a ``detail`` factor (2 = voxels half the size, eight times the
work). They are starting points: every value stays editable on the objects they make.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from ..scene.scene import GasDomain, GasSource


@dataclass(frozen=True)
class Preset:
    label: str
    help: str
    domain: GasDomain
    sources: tuple[GasSource, ...]


def _d(**kw) -> GasDomain:
    return GasDomain(name="", **kw)


def _s(name: str, **kw) -> GasSource:
    return GasSource(name=name, **kw)


PYRO_PRESETS: dict[str, Preset] = {
    "campfire": Preset(
        "Campfire", "A steady, flickering fire about half a metre across, with a little smoke.",
        _d(lo=(-1.0, -1.0, 0.0), hi=(1.0, 1.0, 3.0), voxel_size=0.025, vorticity=0.4, cooling=1.2, turbulence=6.0,
           turbulence_size=0.12, flame_lifetime=0.14, soot=0.25, expansion=1.0),
        (_s("fire", center=(0.0, 0.0, 0.08), size=(0.25, 0.25, 0.08), shape="box", fuel=1.0, temperature=700.0,
            density=0.0, noise=0.7, noise_size=0.08),),
    ),
    "torch": Preset(
        "Torch", "A hand-held flame: tall, tight and lively.",
        _d(lo=(-0.3, -0.3, 0.0), hi=(0.3, 0.3, 1.2), voxel_size=0.008, vorticity=0.35, cooling=2.0, turbulence=4.0,
           turbulence_size=0.04, flame_lifetime=0.08, soot=0.15, expansion=0.8),
        (_s("flame", center=(0.0, 0.0, 0.06), size=(0.035, 0.035, 0.035), fuel=1.0, temperature=750.0, density=0.0,
            noise=0.5, noise_size=0.025),),
    ),
    "candle": Preset(
        "Candle", "A small, calm candle flame.",
        _d(lo=(-0.04, -0.04, 0.0), hi=(0.04, 0.04, 0.16), voxel_size=0.0015, vorticity=0.05, cooling=4.0,
           flame_lifetime=0.05, soot=0.02, expansion=0.4, burn_rate=12.0),
        (_s("wick", center=(0.0, 0.0, 0.01), size=(0.004, 0.004, 0.004), fuel=1.0, temperature=700.0, density=0.0,
            noise=0.15, noise_size=0.004),),
    ),
    "explosion": Preset(
        "Explosion", "A fireball that blasts out, rolls upward and leaves a dark, billowing cloud.",
        # the box is wide on purpose: a stronger blast (expansion 6, fuel 4 in a 10 m box) filled every tile by
        # frame 4, rendered as a glowing box with flat walls and cost the full dense grid each step
        _d(lo=(-7.0, -7.0, 0.0), hi=(7.0, 7.0, 14.0), voxel_size=0.1, vorticity=0.7, cooling=1.5, turbulence=14.0,
           turbulence_size=0.5, flame_lifetime=0.45, soot=0.9, expansion=1.5, burn_rate=18.0, max_steps=12),
        (_s("blast", center=(0.0, 0.0, 1.0), size=(0.6, 0.6, 0.6), fuel=2.5, temperature=1500.0, density=0.3,
            noise=0.6, noise_size=0.4, end=3),),
    ),
    "smoke_column": Preset(
        "Smoke column", "A thick, dark column of smoke rising from something burning on the ground.",
        _d(lo=(-3.0, -3.0, 0.0), hi=(3.0, 3.0, 12.0), voxel_size=0.08, vorticity=0.6, cooling=0.3,
           dissipation=0.02, turbulence=5.0, turbulence_size=0.35),
        (_s("smoke", center=(0.0, 0.0, 0.3), size=(1.2, 1.2, 0.5), density=2.0, temperature=350.0, noise=0.7,
            noise_size=0.4),),
    ),
    "wreckage_fire": Preset(
        "Wreckage fire", "A wide, smoky fire burning on a wreck or debris field.",
        _d(lo=(-3.0, -3.0, 0.0), hi=(3.0, 3.0, 8.0), voxel_size=0.06, vorticity=0.5, cooling=0.8, turbulence=8.0,
           turbulence_size=0.3, flame_lifetime=0.2, soot=0.8, expansion=1.2),
        (_s("fire", center=(0.0, 0.0, 0.15), size=(1.2, 0.8, 0.15), shape="box", fuel=1.2, temperature=700.0,
            density=0.2, noise=0.8, noise_size=0.3),),
    ),
    "smoke_trail": Preset(
        "Smoke trail", "Smoke and flame streaming from a moving object (set the source's Ride on).",
        _d(lo=(-6.0, -6.0, 0.0), hi=(6.0, 6.0, 8.0), voxel_size=0.06, vorticity=0.4, cooling=1.0, turbulence=6.0,
           turbulence_size=0.25, flame_lifetime=0.12, soot=0.6),
        (_s("trail", center=(0.0, 0.0, 0.0), size=(0.15, 0.15, 0.15), fuel=0.6, density=0.6, temperature=600.0,
            noise=0.6, noise_size=0.1),),
    ),
    "thruster": Preset(
        "Thruster", "A rocket or landing thruster firing downward, with exhaust spreading over the ground.",
        _d(lo=(-2.0, -2.0, 0.0), hi=(2.0, 2.0, 4.0), voxel_size=0.04, vorticity=0.3, cooling=2.5, turbulence=10.0,
           turbulence_size=0.15, flame_lifetime=0.06, soot=0.1, expansion=1.5, burn_rate=30.0, max_steps=16),
        (_s("nozzle", center=(0.0, 0.0, 2.0), size=(0.12, 0.12, 0.12), fuel=1.0, temperature=1800.0, density=0.05,
            velocity=(0.0, 0.0, -30.0), noise=0.3, noise_size=0.08),),
    ),
    "spell_burst": Preset(
        "Spell burst", "A clean, bright magical burst: flame without soot, blooming outward.",
        _d(lo=(-2.0, -2.0, 0.0), hi=(2.0, 2.0, 4.0), voxel_size=0.035, vorticity=1.0, cooling=3.0, turbulence=12.0,
           turbulence_size=0.12, flame_lifetime=0.35, soot=0.0, expansion=3.0, buoyancy=0.4, burn_rate=25.0),
        (_s("burst", center=(0.0, 0.0, 1.5), size=(0.25, 0.25, 0.25), fuel=2.0, temperature=900.0, density=0.0,
            noise=0.4, noise_size=0.1, end=2),),
    ),
    "spell_wisp": Preset(
        "Spell wisp", "A slow, curling ribbon of glowing vapour (no soot, little lift).",
        _d(lo=(-1.5, -1.5, 0.0), hi=(1.5, 1.5, 3.0), voxel_size=0.025, vorticity=1.5, cooling=0.8, turbulence=4.0,
           turbulence_size=0.2, flame_lifetime=0.8, soot=0.0, expansion=0.2, buoyancy=0.15, burn_rate=3.0),
        (_s("wisp", center=(0.0, 0.0, 1.0), size=(0.08, 0.08, 0.08), fuel=0.6, temperature=500.0, density=0.0,
            velocity=(0.6, 0.0, 0.2), noise=0.3, noise_size=0.05),),
    ),
    "dust_puff": Preset(
        "Dust puff", "Impact dust that bursts out low and settles back down.",
        _d(lo=(-2.0, -2.0, 0.0), hi=(2.0, 2.0, 2.0), voxel_size=0.03, vorticity=0.6, buoyancy=0.0, smoke_weight=0.6,
           dissipation=0.15),
        (_s("dust", center=(0.0, 0.0, 0.1), size=(0.3, 0.3, 0.1), shape="box", density=1.0, temperature=0.0,
            velocity=(0.0, 0.0, 2.0), noise=0.7, noise_size=0.08, end=2),),
    ),
    "steam_vent": Preset(
        "Steam vent", "A white jet of steam that rises and fades.",
        _d(lo=(-1.0, -1.0, 0.0), hi=(1.0, 1.0, 4.0), voxel_size=0.03, vorticity=0.4, dissipation=0.5, cooling=0.6),
        (_s("vent", center=(0.0, 0.0, 0.05), size=(0.06, 0.06, 0.06), density=0.7, temperature=90.0,
            velocity=(0.0, 0.0, 6.0), noise=0.4, noise_size=0.04),),
    ),
}


def _real(**kw) -> dict:
    return {"combustion": "oxygen", "air": "fast", "turbulence": 0.0, "expansion": 1.0, "cooling": 0.2, "vorticity": 0.2,
            "soot": 0.05, **kw}  # thinned for looks (owner 2026-12-23): dry wood gives off about 0.35


# Fires that burn with oxygen (Pyro Preset v5): the domain's changes, and each source's. ``fire_power`` is what such a
# fire gives off (kW), which sets its height (Heskestad; gas/fire_gate.py checks it).
REAL_FIRES: dict[str, tuple[dict, dict]] = {
    # (a patchy bed dies away towards its rim, so it burns on about 0.55 of its box)
    # a thin, patchy bed under slightly restless air: an even one in still air draws into a single column
    "campfire": (_real(voxel_size=0.0125, turbulence=1.0, turbulence_size=0.2),
                 {"size": (0.28, 0.28, 0.0125), "center": (0.0, 0.0, 0.0125), "fire_power": 65.0, "temperature": 900.0,
                  "noise": 1.0, "noise_size": 0.1}),
    "torch": (_real(voxel_size=0.005, soot=0.08, turbulence=2.5, turbulence_size=0.06),
              {"shape": "box", "size": (0.065, 0.065, 0.01), "center": (0.0, 0.0, 0.05), "fire_power": 5.0,
               "temperature": 900.0, "noise": 1.0, "noise_size": 0.03}),
    "candle": (_real(voxel_size=0.00125, vorticity=0.0, soot=0.0),
               {"size": (0.004, 0.004, 0.004), "temperature": 900.0, "fire_power": 0.07, "noise": 0.0}),
    # the campfire four and a half times the size (Froude: power goes as size^2.5), and sootier
    "wreckage_fire": (_real(voxel_size=0.05, soot=0.6, turbulence=1.5, turbulence_size=0.9),
                      {"size": (1.5, 1.0, 0.05), "center": (0.0, 0.0, 0.05), "fire_power": 2000.0, "temperature": 900.0,
                       "density": 0.0, "noise": 1.0, "noise_size": 0.45}),
}


# A flame's glow adds up through its depth, and the look is tuned on fires about a metre deep. The brightness at real
# size that brings the thin ones up to the campfire's (measured: docs/PYRO.md "Small flames"); the rest stay at 1.
FLAME_BRIGHTNESS = {"candle": 300.0, "torch": 30.0}


def flame_brightness(preset: str, scale: float = 1.0) -> float:
    """``GasDomain.flame_brightness`` for a preset at a scale: a flame half as deep glows twice as much per metre, so
    it looks the same at any size. Never below 1: a fire scaled up keeps the glow it always had."""
    if not any(s.fuel > 0 for s in PYRO_PRESETS[preset].sources):
        return 1.0  # smoke, dust or steam: no flame
    return max(1.0, FLAME_BRIGHTNESS.get(preset, 1.0) / scale)


def build(preset: str, name: str, position=(0.0, 0.0, 0.0), scale: float = 1.0, detail: float = 1.0,
          real: bool = False) -> tuple[GasDomain, list[GasSource]]:
    """The domain (named ``name``) and sources (``name.<source>``) of a preset, placed and sized. ``real``: the fires in
    REAL_FIRES burn with oxygen."""
    if preset not in PYRO_PRESETS:
        raise ValueError(f"unknown pyro preset {preset!r}; choose from {sorted(PYRO_PRESETS)}")
    if not (scale > 0 and detail > 0):
        raise ValueError("scale and detail must be above 0")
    p = PYRO_PRESETS[preset]
    if real and preset in REAL_FIRES:
        dom_kw, src_kw = REAL_FIRES[preset]
        p = replace(p, domain=replace(p.domain, **dom_kw),
                    sources=tuple(replace(s, fuel=0.0, **src_kw) for s in p.sources))
    off = tuple(float(x) for x in position)

    def pt(v):
        return tuple(c * scale + o for c, o in zip(v, off, strict=True))

    d = p.domain
    k = scale  # lengths scale; speeds scale with the square root (Froude: same look at another size)
    v = scale ** 0.5
    dom = replace(d, name=name, lo=pt(d.lo), hi=pt(d.hi), voxel_size=d.voxel_size * scale / detail,
                  turbulence_size=d.turbulence_size * k, turbulence=d.turbulence * v,
                  wind=tuple(c * v for c in d.wind))
    sources = [replace(s, name=f"{name}.{s.name}", center=pt(s.center), size=tuple(c * scale for c in s.size),
                       velocity=tuple(c * v for c in s.velocity), noise_size=s.noise_size * scale,
                       fire_power=s.fire_power * scale ** 2.5)
               for s in p.sources]
    return dom, sources


def adjust(dom: GasDomain, sources, *, smoke: float = 1.0, strength: float = 1.0, turbulence: float = 1.0,
           speed: float = 1.0, wind=(0.0, 0.0, 0.0), brightness: float = 1.0, flame_tint=(1.0, 1.0, 1.0),
           smoke_color=(1.0, 1.0, 1.0)) -> tuple[GasDomain, tuple[GasSource, ...]]:
    """A built preset with its user's changes (Pyro Preset v5): factors on what the preset has, 1 leaves it alone."""
    if dom.combustion == "oxygen":  # its smoke is the soot that gets away, and does not act back on the flame
        thin = {"soot": dom.soot * smoke if dom.soot else 0.05 * max(smoke - 1.0, 0.0)}  # a clean candle can still be made to smoke
    else:
        thin = {"smoke_opacity": dom.smoke_opacity * smoke}
    dom = replace(dom, turbulence=dom.turbulence * turbulence, time_scale=dom.time_scale * speed,
                  wind=tuple(float(a + b) for a, b in zip(dom.wind, wind, strict=True)),
                  flame_brightness=dom.flame_brightness * brightness, flame_tint=tuple(flame_tint),
                  smoke_color=tuple(smoke_color), **thin)
    return dom, tuple(replace(s, fire_power=s.fire_power * strength, fuel=s.fuel * strength) for s in sources)


def turned_to(way) -> tuple[float, float, float]:
    """The rotation (XYZ Euler, degrees) that turns a shape's Z to ``way``; none for no way at all."""
    x, y, z = (float(c) for c in way)
    if not any((x, y, z)):
        return (0.0, 0.0, 0.0)
    return (0.0, math.degrees(math.atan2(math.hypot(x, y), z)), math.degrees(math.atan2(y, x)))


def aimed(sources, way, blast: float, spread: float, trails: int, scale: float) -> tuple[GasSource, ...]:
    """A preset's sources blowing ``way``: balls turn to it and fan out; a flat bed of a fire stays as it lies and is only
    blown. The first source throws the trails."""
    if not blast and not trails:
        return tuple(sources)
    turn, out = turned_to(way), []
    up = np.asarray(way, float) / np.linalg.norm(way) if any(way) else np.array([0.0, 0.0, 1.0])
    for k, s in enumerate(sources):
        if s.shape == "sphere":
            s = replace(s, rotation=turn, speed=blast, spread=spread)
        else:
            s = replace(s, velocity=tuple(float(v) for v in np.asarray(s.velocity) + blast * up))
        if k == 0 and trails:
            s = replace(s, trails=trails, trail_speed=max(blast, 14.0 * scale**0.5), trail_size=0.3 * max(s.size[:1]),
                        trail_time=1.2 * scale**0.5, **({} if not blast else {"trail_spread": min(spread + 15.0, 180.0)}))
        out.append(s)
    return tuple(out)


def describe() -> list[dict]:
    return [{"name": k, "label": p.label, "help": p.help, "size_m": [b - a for a, b in zip(p.domain.lo, p.domain.hi)],
             "voxel_size": p.domain.voxel_size} for k, p in PYRO_PRESETS.items()]
