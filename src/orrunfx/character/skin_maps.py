# SPDX-License-Identifier: GPL-3.0-or-later
"""C1: a character's skin values everywhere on its body, generated from its traits and anatomy.

Skin colour is never painted RGB. Every skin point carries the renderer's six biophysical values (``SKIN``:
melanin, eumelanin, blood, oxygenation, epidermis thickness in mm, scatter; ``splatchar.family.skin_optics``)
and three surface-optics values (``SURFACE``: sebum and sweat film, dryness; the judges' surface-optics change:
the renderer derives its two-lobe specular and roughness from them). They are written in three layers:

1. **Inherited base**: the member's body-average skin from its ``melanin`` and ``eumelanin`` traits, undertone and
   sliders (``splatchar.family.modifiers.member_skin``).
2. **Anatomy by region** (``regions``): palms and soles carry about a third of the melanin and a thick epidermis
   (0.45-0.6 mm), nail beds almost none and a lot of blood, lips and fingertips more blood, eyelids the thinnest
   epidermis (0.04 mm), knuckles a little more melanin; superficial veins (``regions.veins``) raise blood and
   lower its oxygen in a band the width of the vein. Sun-exposed skin tans (melanin up to +35% with ``sun`` 1).
   Low-frequency mottling (melanin and blood, stronger with age) is part of this layer.
3. **Seeded marks**: freckles (density from the heritable ``freckling`` trait, on sun-exposed, lightly pigmented
   skin; pheomelanin-rich) and moles (count from ``moles``), placed by a hash of rest position and the member's
   seed, so siblings differ but run in the family.

The numbers are published ranges where they exist (Jacques's melanosome fractions, epidermal thickness by site,
e.g. Robertson and Rees for palms and soles) and art-directed inside them where not; they are a starting point that
the C6 finger gate and its photo judge, not a fit. Layer 3 is sparse (only where a mark is), so the store keeps it
as its own paint layer over layers 1 and 2; anything a user paints goes on top.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .regions import Nail, nails, regions, smoothstep, vein_field, veins
from .skin_surface import CharacterSource, Probe

SKIN = ("melanin", "eumelanin", "blood", "oxygenation", "epidermis_mm", "scatter")
SURFACE = ("sebum", "sweat", "dryness")
NAMES = SKIN + SURFACE
# tile channels, grouped as the renderer reads them (agreed with renderer FR6)
CHANNELS = {"skin_epi": ("melanin", "eumelanin", "epidermis_mm"), "skin_derm": ("blood", "oxygenation", "scatter"),
            "skin_surface": SURFACE}
SUN = 0.3  # default sun exposure of exposed skin (0 never outdoors .. 1 outdoor worker)


def _hash(ix: np.ndarray, seed: int, salt: int) -> np.ndarray:
    """Deterministic uniform [0, 1) per integer lattice point (n, 3) (splitmix64 of the packed coordinates)."""
    x = (ix[:, 0].astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
         ^ ix[:, 1].astype(np.uint64) * np.uint64(0xC2B2AE3D27D4EB4F)
         ^ ix[:, 2].astype(np.uint64) * np.uint64(0x165667B19E3779F9)
         ^ np.uint64((int(seed) * 0x27D4EB2F165667C5 + salt) & 0xFFFFFFFFFFFFFFFF))
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    x = x ^ (x >> np.uint64(31))
    return (x >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def value_noise(p: np.ndarray, scale: float, seed: int, salt: int = 0) -> np.ndarray:
    """Smooth value noise in -1..1 at rest points ``p`` with features about ``scale`` metres across."""
    with np.errstate(over="ignore"):
        g = np.asarray(p, np.float64) / scale + 1e4
        i0 = np.floor(g).astype(np.int64)
        f = g - i0
        f = f * f * f * (f * (f * 6 - 15) + 10)
        acc = np.zeros(len(g))
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * \
                        (f[:, 2] if dz else 1 - f[:, 2])
                    acc += w * _hash(i0 + (dx, dy, dz), seed, salt)
    return acc * 2 - 1


def spots(p: np.ndarray, cell: float, prob, rmin: float, rmax: float, seed: int, salt: int) -> np.ndarray:
    """Round marks scattered in rest space: one chance per ``cell``-sized lattice cell, kept with probability
    ``prob`` (a number or a function of the mark's centre), radius between ``rmin`` and ``rmax``. Returns the
    strongest mark weight (0..1, a soft disc) at each point; the same seed always places the same marks."""
    p = np.asarray(p, np.float64)
    with np.errstate(over="ignore"):
        g = p / cell + 1e4
        base = np.floor(g).astype(np.int64)
        out = np.zeros(len(p))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    c = base + (dx, dy, dz)
                    j = np.stack([_hash(c, seed, salt + k) for k in range(5)], 1)
                    ctr = (c + j[:, :3] - 1e4) * cell
                    pr = prob(ctr) if callable(prob) else prob
                    keep = j[:, 3] < pr
                    if not keep.any():
                        continue
                    r = rmin + (rmax - rmin) * j[:, 4]
                    d = np.linalg.norm(p - ctr, axis=1)
                    out = np.maximum(out, np.where(keep, 1 - smoothstep(0.6, 1.0, d / r), 0.0))
    return out


@dataclass
class SkinValues:
    """Generated skin at ``m`` points: ``base`` (m, 9) layers 1 and 2; ``marked`` (m, 9) with layer 3 on top;
    ``marks`` (m,) how much a mark covers each point (0 where layer 3 adds nothing). Columns are ``NAMES``."""

    base: np.ndarray
    marked: np.ndarray
    marks: np.ndarray

    def column(self, name: str, marked: bool = True) -> np.ndarray:
        return (self.marked if marked else self.base)[:, NAMES.index(name)]

    def channel(self, ch: str, marked: bool = True) -> np.ndarray:
        """The (m, 3) values of tile channel ``ch`` (``CHANNELS``)."""
        a = self.marked if marked else self.base
        return np.stack([a[:, NAMES.index(n)] for n in CHANNELS[ch]], 1)


def _trait(src: CharacterSource, name: str, default: float) -> float:
    v = src.traits.get(name)
    return default if v is None else float(np.asarray(v).reshape(-1)[0])


def member_base(src: CharacterSource):
    """Layer 1: the member's body-average skin (``skin_optics.Skin``)."""
    from splatchar.family.modifiers import NEUTRAL, member_skin
    from splatchar.family.skin_optics import Skin

    vals = {k: v for k, v in src.traits.items()}
    sk = member_skin(vals, {**NEUTRAL, **src.modifiers}) if "melanin" in vals else None
    return sk or Skin()


def generate(src: CharacterSource, p, n: np.ndarray, sun: float | None = None,
             nail_list: list[Nail] | None = None, vein_list=None) -> SkinValues:
    """Skin values at rest skin points ``p`` (m, 3) or a ``Probe``, with outward normals ``n``."""
    pr = p if isinstance(p, Probe) else src.probe(p)
    p = pr.p
    m = len(p)
    sun = SUN if sun is None else float(sun)
    seed = int(src.seed)
    age = float(src.modifiers.get("age", 30.0))
    old = float(np.clip((age - 40.0) / 40.0, 0.0, 1.0))
    nail_list = nails(src) if nail_list is None else nail_list
    vein_list = veins(src, seed) if vein_list is None else vein_list
    w = regions(src, pr, n, nail_list)
    sk = member_base(src)

    # -- layer 1: inherited base
    mel = np.full(m, sk.melanin)
    eu = np.full(m, sk.eumelanin)
    blood = np.full(m, sk.blood)
    oxy = np.full(m, sk.oxygenation)
    epi = np.full(m, sk.epidermis_mm)
    scat = np.full(m, sk.scatter)

    # -- layer 2: anatomy by region (multipliers on melanin and blood, targets for thickness and the film)
    def lerp(a, b, t):
        return a + (b - a) * t

    mel *= lerp(1.0, 0.33, np.maximum(w["palm"], w["sole"]))
    mel *= lerp(1.0, 0.12, w["nail_bed"])
    mel *= lerp(1.0, 0.85, w["lips"])
    mel *= lerp(1.0, 1.15, w["eyelid"])
    mel *= lerp(1.0, 1.25, w["knuckle"])
    mel *= 1.0 + 0.35 * sun * w["sun"]  # tan
    blood *= lerp(1.0, 5.0, w["lips"]) * lerp(1.0, 1.6, w["cheek"]) * lerp(1.0, 1.6, w["ear"])
    blood *= lerp(1.0, 1.5, w["nose"]) * lerp(1.0, 2.0, w["knuckle"]) * lerp(1.0, 1.6, w["palm"])
    blood *= lerp(1.0, 1.3, w["sole"]) * lerp(1.0, 1.8, w["fingertip"]) * lerp(1.0, 1.4, w["eyelid"])
    blood *= lerp(1.0, 6.0, w["nail_bed"])
    # hands carry dense capillary beds (the skin there is pinker than the forearm's): at the body's average
    # blood the film hand read flat orange, its melanin's colour with too little of the blood's red
    blood *= lerp(1.0, 1.6, w["hand"])
    oxy = lerp(oxy, 0.9, w["nail_bed"])
    blood *= lerp(1.0, 0.15, w.get("lunula", 0.0))  # the lunula: pale, less of the bed's blood shows through
    blood *= lerp(1.0, 0.35, w.get("cuticle", 0.0))  # the cuticle: dead skin, white
    blood *= lerp(1.0, 2.5, w.get("nail_fold", 0.0))  # the nail folds: thin, flushed skin round the plate
    epi = lerp(epi, 0.45, w["palm"])
    epi = lerp(epi, 0.5, w["fingertip"] * w["palm"])
    epi = lerp(epi, 0.6, w["sole"])
    epi = lerp(epi, 0.04, w["eyelid"])
    epi = lerp(epi, 0.035, w["lips"])
    epi = lerp(epi, 0.025, w["nail_bed"])
    epi = lerp(epi, 0.12, w.get("lunula", 0.0))
    epi = lerp(epi, 0.05, w["face"] * (1 - w["eyelid"]) * (1 - w["lips"]))
    epi *= 1.0 - 0.2 * old * (1 - np.maximum(w["palm"], w["sole"]))
    # melanin lies in the basal layer, so a thicker horny layer (palms, soles, fingertips) adds no melanin: the
    # renderer spreads the melanin fraction over the whole epidermis, so thin it where the epidermis thickens
    mel *= np.minimum(1.0, sk.epidermis_mm / np.maximum(epi, 1e-6))
    scat = lerp(scat, 1.15, np.maximum(w["palm"], w["sole"]))
    scat = lerp(scat, 2.0, w.get("lunula", 0.0))
    scat = lerp(scat, 1.8, w.get("cuticle", 0.0))
    # superficial veins: venous blood in a band the vein's width, fading over a millimetre
    dv, rv = vein_field(vein_list, p)
    vein = (1 - smoothstep(0.6, 1.0, dv / np.maximum(rv + 0.0012, 1e-6))) * (1 - w["palm"])
    blood = blood + 0.03 * vein
    oxy = lerp(oxy, 0.55, 0.8 * vein)
    # mottling: low-frequency unevenness, stronger with age
    mot = 0.5 + 0.5 * old
    mel *= 1.0 + mot * (0.10 * value_noise(p, 0.015, seed, 1) + 0.05 * value_noise(p, 0.004, seed, 2))
    blood *= 1.0 + 0.15 * value_noise(p, 0.02, seed, 3) + 0.06 * value_noise(p, 0.005, seed, 4)
    # surface optics
    sebum = 0.15 + 0.65 * w["tzone"] + 0.35 * w["face"] + 0.55 * w["scalp"] + 0.2 * w["upper_trunk"]
    sebum *= 1.0 - np.maximum(w["palm"], w["sole"]) - w["nail_bed"]
    sebum *= 1.0 - w.get("cuticle", 0.0)  # matte
    sweat = 0.08 + 0.47 * w["palm"] + 0.42 * w["sole"] + 0.17 * w["tzone"]
    dry = 0.15 + 0.45 * w["elbow"] + 0.4 * w["knee"] + 0.35 * w["knuckle"] + 0.45 * w["heel"] + 0.3 * old
    dry = np.maximum(dry, 0.9 * w.get("cuticle", 0.0))

    base = np.stack([mel, eu, blood, oxy, epi, scat, np.clip(sebum, 0, 1), np.clip(sweat, 0, 1),
                     np.clip(dry, 0, 1)], 1)

    # -- layer 3: seeded marks
    freck = _trait(src, "freckling", 0.3)
    moles = _trait(src, "moles", 0.3)
    fair = 1 - smoothstep(0.06, 0.2, sk.melanin)
    f_w = np.zeros(m)
    if freck > 0 and fair > 0:
        exposed = w["sun"]
        f_w = spots(p, 0.004, freck * fair * 0.6, 0.0004, 0.0013, seed, 100) * exposed
    m_w = spots(p, 0.03, 0.012 * moles, 0.0008, 0.0025, seed, 200) * (1 - w["nail_bed"]) * (1 - w["lips"])
    marked = base.copy()
    marked[:, 0] *= 1.0 + 1.5 * f_w + 5.0 * m_w
    marked[:, 1] = np.clip(marked[:, 1] - 0.25 * f_w, 0, 1)
    marked[:, 1] = marked[:, 1] + (0.95 - marked[:, 1]) * m_w
    marks = np.maximum(f_w, m_w)
    for out in (base, marked):
        out[:, 0] = np.clip(out[:, 0], 0.005, 0.5)
        out[:, 2] = np.clip(out[:, 2], 0.0005, 0.1)
        out[:, 3] = np.clip(out[:, 3], 0.0, 1.0)
    return SkinValues(base.astype(np.float32), marked.astype(np.float32), marks.astype(np.float32))
