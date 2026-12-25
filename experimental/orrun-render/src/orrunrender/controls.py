# SPDX-License-Identifier: GPL-3.0-or-later
"""What a render shows of each thing and how far light goes: per-object visibility, holdouts, shadow catchers, light
linking and drawn lines (``Visibility``, ``LineStyle`` on a material), and the film and light-path settings of the whole
picture (``Controls`` on the scene). Names and meanings follow Blender's Cycles settings.

Nothing set means nothing compiled: the film kernel is then the one it is without this module (film.py ``features``).
"""

from __future__ import annotations

from dataclasses import dataclass

CAMERA, DIFFUSE, GLOSSY, TRANSMISSION, VOLUME, SHADOW, HOLDOUT, CATCHER = (1 << i for i in range(8))
NO_SHADOW, SHOWN = 1 << 8, 1 << 9  # lamps: nothing throws a shadow in its light; the camera sees it
ALL = -1  # a mask with every light group


@dataclass(frozen=True)
class Visibility:
    """Which rays see a thing (Cycles' Ray Visibility), and how the picture counts it."""

    camera: bool = True
    diffuse: bool = True
    glossy: bool = True
    transmission: bool = True
    volume: bool = True
    shadow: bool = True
    holdout: bool = False  # a hole in the picture where it is
    catcher: bool = False  # only the shadow on it shows
    lights: int = ALL  # light groups (bits) that light it
    shadows: int = ALL  # light groups it throws a shadow from
    cast_shadow: bool = True  # a lamp's: off, its light goes through everything (Blender's Cast Shadow of a light)
    shown: bool = False  # a lamp's: the camera sees it shine (Blender's Ray Visibility > Camera, off for lights there too)

    def row(self, group: int = -1) -> tuple[int, int, int, int]:
        seen = (self.camera, self.diffuse, self.glossy, self.transmission, self.volume, self.shadow)
        bits = sum(1 << i for i, on in enumerate(seen) if not on)
        bits |= (HOLDOUT if self.holdout else 0) | (CATCHER if self.catcher else 0)
        bits |= (0 if self.cast_shadow else NO_SHADOW) | (SHOWN if self.shown else 0)
        return bits, _i32(self.lights), _i32(self.shadows), group


def _i32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v >= 1 << 31 else v


@dataclass(frozen=True)
class LineStyle:
    """Lines drawn round and inside a thing, found by looking a line's width to every side of each sample (the ray-traced
    feature lines of Choudhury and Parker 2009): they stay sharp at any size and blur with the camera."""

    colour: tuple[float, float, float] = (0.0, 0.0, 0.0)
    width: float = 2.0  # pixels
    outline: bool = True  # where it ends against other things
    crease: float = 40.0  # degrees between two faces that draw a line; 180 = none
    fold: float = 0.0  # how far one part must stand in front of another of the same thing (scene units); 0 = none
    group: int = -1  # things with one number count as one (-1: each material is its own)


@dataclass(frozen=True)
class Controls:
    # film
    transparent: bool = False  # the sky is left out and the picture says how much of it shows (alpha)
    transparent_glass: bool = False  # glass shows it too
    glass_roughness: float = 0.1  # ... up to this roughness
    # light paths: the most bounces of each kind (None: the total alone counts)
    diffuse: int | None = None
    glossy: int | None = None
    transmission: int | None = None
    volume: int | None = None
    transparency: int | None = None
    min_bounces: int = 0  # paths are not ended early by chance before this many (0: automatic)
    reflective_caustics: bool = True
    refractive_caustics: bool = True
    filter_glossy: float = 0.0
    light_threshold: float = 0.0  # light samples under this are taken by chance
    ao_bounces: int = 0  # after this many bounces a ray only looks ``ao_distance`` far for the sky (0: off)
    ao_distance: float = 10.0
    ao_factor: float = 1.0

    @property
    def limits_paths(self) -> bool:
        base = Controls()
        return any(getattr(self, k) != getattr(base, k) for k in (
            "diffuse", "glossy", "transmission", "volume", "transparency", "reflective_caustics",
            "refractive_caustics", "filter_glossy", "light_threshold", "ao_bounces"))


def table(scene) -> list[tuple[int, int, int, int]]:
    """``R.g_vis``: row 0 the sun, then the materials, then the strands. A row's last number is its group as a light."""
    base = Visibility()
    suns = [la for la in scene.lamps if la.kind == "sun"]
    sun = Visibility(cast_shadow=suns[-1].seen.cast_shadow) if suns and suns[-1].seen else base
    rows = [sun.row(suns[-1].link if suns else -1)]
    rows += [(m.seen or base).row(m.link) for m in scene.materials]
    rows += [(st.seen or base).row() for st in scene.strands]
    return rows


def used(rows) -> bool:
    plain = Visibility().row()
    return any(tuple(r) != plain for r in rows)
