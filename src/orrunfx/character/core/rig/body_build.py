# SPDX-License-Identifier: GPL-3.0-or-later
"""Body build on the anatomy itself (anatomical rig A2b part 2): weight and fitness.

The family and creation sliders reshape the skin. This module changes what is under it, so the
same skeleton gets the flesh that a heavy, thin or muscular body has, and the joint limits
(``rig.flesh_limits``) and flesh sims see it:

- **weight** (-1 thin .. +1 heavy): fat over every muscle, bone and organ. Heavier adds fat,
  most on the trunk, less on the upper limbs and thighs, least on the forearms and shins, and
  the trunk cavities swell a little (visceral fat). Thinner keeps a quarter of the fat at -1.
- **fitness** (-1 .. +1 muscular): every muscle thicker or thinner (radius), and a fitter body
  carries less fat.

The build is recorded in ``Character.measurements`` (``build_weight``, ``build_fitness``), so a
saved character knows it and ``neutral`` gives back the average body exactly: the soft-tissue
stop measures how much flesh a build adds over that.
"""

from __future__ import annotations

import copy

import numpy as np

from ..anatomy import FatLayer
from ..muscles import bone_segments, path_points, resample_path

# metres of fat added at weight +1, by where the flesh sits
EXTRA_FAT = {"trunk": 0.045, "proximal": 0.035, "distal": 0.02, "head": 0.01}  # an obese body (BMI about 40)
VISCERAL = 0.1  # trunk cavities' radius grows this share at weight +1
THIN_KEEP = 0.25  # share of the fat kept at weight -1
MUSCLE_GAIN = 0.4  # muscle radius at fitness +1: a bodybuilder (about twice the volume)
# ...plus metres of radius on every muscle (thin strips double little): a bodybuilder's upper
# arm is about 2 cm thicker than an average one
MUSCLE_BULK = {"trunk": 0.01, "proximal": 0.01, "distal": 0.006, "head": 0.0}
MUSCLE_LOSS = 0.15  # muscle radius lost at fitness -1
FIT_FAT = 0.5  # share of fat a fitness of +1 removes
WEIGHT, FITNESS = "build_weight", "build_fitness"


def _sided(name: str) -> bool:
    """A left or right joint: ``thigh.L`` (body plans) or ``l_upleg`` (MHR)."""
    return name[-2:] in (".L", ".R") or name[:2] in ("l_", "r_")


def _region(sk, j: int) -> str:
    """head (neck up), trunk, proximal (girdle, upper arm, thigh, shin) or distal, from how deep
    in a limb it is."""
    k = j
    while k >= 0:
        if any(w in sk.joints[k].lower() for w in ("neck", "head")):
            return "head"
        k = sk.parents[k]
    depth = 0
    while j >= 0 and _sided(sk.joints[j]):
        if "twist" not in sk.joints[j] and not sk.joints[j].endswith("_proc"):  # helper joints
            depth += 1
        j = sk.parents[j]
    return "trunk" if depth == 0 else ("proximal" if depth <= 2 else "distal")


def _owners(ch) -> dict[str, str]:
    """Every fat owner of the character and its region."""
    sk = ch.skeleton
    segs = bone_segments(ch)
    out: dict[str, str] = {}
    for owner, j, *_ in segs:
        out[owner] = _region(sk, j)
    for o in getattr(ch, "organs", []):
        out[f"organ:{o.name}"] = _region(sk, sk.index(o.joint))
    for m in ch.muscles:
        mid = resample_path(path_points(sk, m, sk.bind), np.array([0.5]))[0]
        best, home = np.inf, sk.index(m.origin_joint)
        for _, j, a, b, ra, rb in segs:
            ab = b - a
            t = float(np.clip((mid - a) @ ab / max(ab @ ab, 1e-12), 0.0, 1.0))
            d = float(np.linalg.norm(mid - (a + t * ab))) - (ra + t * (rb - ra))
            if d < best:
                best, home = d, j
        out[m.name] = _region(sk, home)
    return out


def _fat_op(f0: float, region: str, weight: float, fitness: float) -> float:
    f = f0 * (1.0 - FIT_FAT * max(fitness, 0.0))
    if weight >= 0:
        return f + weight * EXTRA_FAT[region]
    return f * (1.0 + (1.0 - THIN_KEEP) * weight)


def _fat_inverse(f: float, region: str, weight: float, fitness: float) -> float:
    f = f - weight * EXTRA_FAT[region] if weight >= 0 else f / (1.0 + (1.0 - THIN_KEEP) * weight)
    return f / (1.0 - FIT_FAT * max(fitness, 0.0))


def _muscle_scale(fitness: float) -> float:
    return 1.0 + (MUSCLE_GAIN if fitness >= 0 else MUSCLE_LOSS) * fitness


def _apply(ch, weight: float, fitness: float, inverse: bool):
    out = copy.deepcopy(ch)
    regions = _owners(out)
    fl = out.fat_layer or FatLayer()
    by_owner = {}
    for owner, region in regions.items():
        f = fl.thickness(owner)
        by_owner[owner] = (_fat_inverse if inverse else _fat_op)(f, region, weight, fitness)
    out.fat_layer = FatLayer(default=fl.default, by_owner=by_owner, skin_blend=fl.skin_blend, by_row={})
    k = _muscle_scale(fitness)
    for m in out.muscles:
        r = np.asarray(m.radii, np.float64)
        b = MUSCLE_BULK[regions.get(m.name, "trunk")] * max(fitness, 0.0)
        r2 = np.maximum(r - b, 0.0) / k if inverse else r * k + b
        if m.rest_volume:
            m.rest_volume = float(m.rest_volume) * float(np.mean(r2 * r2) / max(np.mean(r * r), 1e-18))
        m.radii = r2
    v = 1.0 + VISCERAL * max(weight, 0.0)
    v = 1.0 / v if inverse else v
    for o in getattr(out, "organs", []):
        if regions.get(f"organ:{o.name}") == "trunk":
            o.radii = np.asarray(o.radii, np.float64) * v
    return out


def apply_build(ch, weight: float = 0.0, fitness: float = 0.0):
    """A copy of ``ch`` with the build's fat, muscle and cavity sizes, from its average body
    (any build it already has is undone first)."""
    if not (-1.0 <= weight <= 1.0 and -1.0 <= fitness <= 1.0):
        raise ValueError("weight and fitness go from -1 to +1")
    out = _apply(neutral(ch), float(weight), float(fitness), inverse=False)
    out.measurements = {**out.measurements, WEIGHT: float(weight), FITNESS: float(fitness)}
    return out


def build_of(ch) -> tuple[float, float]:
    m = getattr(ch, "measurements", {}) or {}
    return float(m.get(WEIGHT, 0.0)), float(m.get(FITNESS, 0.0))


def neutral(ch):
    """``ch`` at an average build: its own build undone (``ch`` itself when it has none)."""
    w, f = build_of(ch)
    if w == 0.0 and f == 0.0:
        return ch
    out = _apply(ch, w, f, inverse=True)
    out.measurements = {k: v for k, v in out.measurements.items() if k not in (WEIGHT, FITNESS)}
    return out
