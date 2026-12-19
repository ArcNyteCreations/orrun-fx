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
# Layer 2, anatomy by region: multipliers on melanin and blood ("x" in the note), targets for epidermis thickness
# (mm), scatter and oxygenation, and the vein and mottling amounts. Named so the data-fitted plan's gate board
# (``orrunfx.character.fit``) can list where each comes from; most are judged by eye and await a fit (D1).
REGION_LOOK = {
    "melanin.palm": 0.87,  # fitted (D1 palm colour); the textbook third left palms too pale in the model
    "melanin.sole": 0.33,  # judged (the textbook third); no sole colour data, so the palm fit is not carried over
    "melanin.nail_bed": 0.12,
    "melanin.lips": 0.85,
    "melanin.eyelid": 1.15,
    "melanin.knuckle": 1.25,
    "melanin.tan": 0.35,  # x(1 + this * sun) where the sun reaches
    "blood.lips": 5.0,
    "blood.cheek": 1.6,
    "blood.ear": 1.6,
    "blood.nose": 1.5,
    "blood.knuckle": 2.0,
    "blood.palm": 2.47,  # fitted (D1 palm colour), on top of blood.hand
    "blood.sole": 1.3,
    "blood.fingertip": 1.8,
    "blood.eyelid": 1.4,
    "blood.nail_bed": 6.0,
    "blood.hand": 1.29,  # fitted (D1 back-of-hand colour, Xiao 2017)
    "melanin.hand_back": 1.30,  # fitted: the back of the hand and fingers against the forearm, on top of the tan
    "oxygenation.hand_back": 1.0,  # fitted (at its bound): dermal blood oxygen on the back of the hand and fingers
    "oxygenation.nail_bed": 0.9,
    "blood.lunula": 0.15,
    "blood.cuticle": 0.35,
    "blood.nail_fold": 2.5,
    "epidermis_mm.palm": 0.45,
    "epidermis_mm.fingertip_pad": 0.5,
    "epidermis_mm.sole": 0.6,
    "epidermis_mm.eyelid": 0.04,
    "epidermis_mm.lips": 0.035,
    "epidermis_mm.nail_bed": 0.025,
    "epidermis_mm.lunula": 0.12,
    "epidermis_mm.face": 0.05,
    "epidermis.age_thinning": 0.2,  # fraction lost by 80 (outside palms and soles)
    "scatter.palm": 1.0,  # the palm data has no use for a palm-only dermal scatter (D1 palm colour)
    "scatter.sole": 1.15,  # judged; kept from before the palm fit (no sole data)
    "scatter.lunula": 2.0,
    "scatter.cuticle": 1.8,
    "vein.blood": 0.03,
    "vein.oxygenation": 0.55,
    "vein.oxygenation_weight": 0.8,
    "mottle.base": 0.5,
    "mottle.age": 0.5,
    "mottle.melanin_15mm": 0.10,
    "mottle.melanin_4mm": 0.05,
    "mottle.blood_20mm": 0.15,
    "mottle.blood_5mm": 0.06,
    # the fine octave (1.5 mm, the finest the 0.5 mm skin tiles hold): fitted to the back-of-hand photo's chromaticity
    # (fit/mottle.py, docs/plans/hand-relief-mottle.md)
    "mottle.melanin_1500um": 0.5,
    "mottle.blood_1500um": 0.7,
    # face detail (docs/plans/skin-detail-grown.md): ln melanin and ln blood unevenness in two octaves (the noise's cell
    # size in the key) fitted to the semivariogram of the three scan heads' fitted skin at 1-7 mm (median over the 12 zone fits of forehead, cheek, nose and chin; the scans differ by 2-3x, see the file's min and max)
    # (fit/face_detail.py, data/fitted/face_detail_scans.json). They replace the hands' 1.5 mm octave where w["face"] is 1.
    "face.melanin_1200um": 0.276,
    "face.melanin_3mm": 0.201,
    "face.blood_1200um": 0.211,
    "face.blood_3mm": 0.22,
}

# surface optics amounts (0..1, the skin_surface tile: sebum, sweat, dryness): a base plus a share per region
SURFACE_LOOK = {
    "sebum": 0.15, "sebum.tzone": 0.65, "sebum.face": 0.35, "sebum.scalp": 0.55, "sebum.upper_trunk": 0.2,
    "sweat": 0.08, "sweat.palm": 0.47, "sweat.sole": 0.42, "sweat.tzone": 0.17,
    "dryness": 0.15, "dryness.elbow": 0.45, "dryness.knee": 0.4, "dryness.knuckle": 0.35, "dryness.heel": 0.45,
    "dryness.old": 0.3, "dryness.cuticle": 0.9,
}


def _base_plus(look: dict, name: str, w: dict, regions: tuple) -> np.ndarray:
    """``look[name]`` plus ``look[name.region] * w[region]`` for each region, added left to right."""
    out = look[name]
    for k in regions:
        out = out + look[f"{name}.{k}"] * w[k]
    return out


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
    return values_at(member_base(src), w, p, seed, old, sun, vein_field(vein_list, p),
                     _trait(src, "freckling", 0.3), _trait(src, "moles", 0.3))


def values_at(sk, w: dict, p: np.ndarray, seed: int, old: float, sun: float, vein: tuple | None = None,
              freck: float = 0.3, moles: float = 0.3) -> SkinValues:
    """Layers 1-3 from the member's base skin ``sk``, region weights ``w`` (``regions``) at rest points ``p``,
    ``old`` (0 at 40 .. 1 at 80), ``sun`` and the vein field (``vein_field``: distance, radius; None: no veins).
    ``generate`` without the character: the fit patches call it on flat skin."""
    m = len(p)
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

    r = REGION_LOOK
    mel *= lerp(1.0, r["melanin.palm"], w["palm"]) * lerp(1.0, r["melanin.sole"], w["sole"])  # palms, soles apart
    mel *= lerp(1.0, r["melanin.nail_bed"], w["nail_bed"])
    mel *= lerp(1.0, r["melanin.lips"], w["lips"])
    mel *= lerp(1.0, r["melanin.eyelid"], w["eyelid"])
    mel *= lerp(1.0, r["melanin.knuckle"], w["knuckle"])
    mel *= 1.0 + r["melanin.tan"] * sun * w["sun"]  # tan
    blood *= lerp(1.0, r["blood.lips"], w["lips"]) * lerp(1.0, r["blood.cheek"], w["cheek"]) * lerp(
        1.0, r["blood.ear"], w["ear"])
    blood *= lerp(1.0, r["blood.nose"], w["nose"]) * lerp(1.0, r["blood.knuckle"], w["knuckle"]) * lerp(
        1.0, r["blood.palm"], w["palm"])
    blood *= lerp(1.0, r["blood.sole"], w["sole"]) * lerp(1.0, r["blood.fingertip"], w["fingertip"]) * lerp(
        1.0, r["blood.eyelid"], w["eyelid"])
    blood *= lerp(1.0, r["blood.nail_bed"], w["nail_bed"])
    # hands carry dense capillary beds (the skin there is pinker than the forearm's): at the body's average
    # blood the film hand read flat orange, its melanin's colour with too little of the blood's red
    blood *= lerp(1.0, r["blood.hand"], w["hand"])
    mel *= lerp(1.0, r["melanin.hand_back"], w["hand"] * (1.0 - w["palm"]))
    oxy = lerp(oxy, r["oxygenation.hand_back"], w["hand"] * (1.0 - w["palm"]))
    oxy = lerp(oxy, r["oxygenation.nail_bed"], w["nail_bed"])
    blood *= lerp(1.0, r["blood.lunula"], w.get("lunula", 0.0))  # the lunula: pale, less bed blood shows through
    blood *= lerp(1.0, r["blood.cuticle"], w.get("cuticle", 0.0))  # the cuticle: dead skin, white
    blood *= lerp(1.0, r["blood.nail_fold"], w.get("nail_fold", 0.0))  # the nail folds: thin, flushed skin
    epi = lerp(epi, r["epidermis_mm.palm"], w["palm"])
    epi = lerp(epi, r["epidermis_mm.fingertip_pad"], w["fingertip"] * w["palm"])
    epi = lerp(epi, r["epidermis_mm.sole"], w["sole"])
    epi = lerp(epi, r["epidermis_mm.eyelid"], w["eyelid"])
    epi = lerp(epi, r["epidermis_mm.lips"], w["lips"])
    epi = lerp(epi, r["epidermis_mm.nail_bed"], w["nail_bed"])
    epi = lerp(epi, r["epidermis_mm.lunula"], w.get("lunula", 0.0))
    epi = lerp(epi, r["epidermis_mm.face"], w["face"] * (1 - w["eyelid"]) * (1 - w["lips"]))
    epi *= 1.0 - r["epidermis.age_thinning"] * old * (1 - np.maximum(w["palm"], w["sole"]))
    # melanin lies in the basal layer, so a thicker horny layer (palms, soles, fingertips) adds no melanin: the
    # renderer spreads the melanin fraction over the whole epidermis, so thin it where the epidermis thickens
    mel *= np.minimum(1.0, sk.epidermis_mm / np.maximum(epi, 1e-6))
    scat = lerp(lerp(scat, r["scatter.palm"], w["palm"]), r["scatter.sole"], w["sole"])
    scat = lerp(scat, r["scatter.lunula"], w.get("lunula", 0.0))
    scat = lerp(scat, r["scatter.cuticle"], w.get("cuticle", 0.0))
    # superficial veins: venous blood in a band the vein's width, fading over a millimetre
    dv, rv = vein if vein is not None else (np.full(m, np.inf), np.zeros(m))
    vein = (1 - smoothstep(0.6, 1.0, dv / np.maximum(rv + 0.0012, 1e-6))) * (1 - w["palm"])
    blood = blood + r["vein.blood"] * vein
    oxy = lerp(oxy, r["vein.oxygenation"], r["vein.oxygenation_weight"] * vein)
    # mottling: low-frequency unevenness, stronger with age
    mot = r["mottle.base"] + r["mottle.age"] * old
    mel *= 1.0 + mot * (r["mottle.melanin_15mm"] * value_noise(p, 0.015, seed, 1)
                        + r["mottle.melanin_4mm"] * value_noise(p, 0.004, seed, 2)
                        + (1.0 - w["face"]) * r["mottle.melanin_1500um"] * value_noise(p, 0.0015, seed, 5))
    blood *= 1.0 + r["mottle.blood_20mm"] * value_noise(p, 0.02, seed, 3) + r["mottle.blood_5mm"] * value_noise(
        p, 0.005, seed, 4) + (1.0 - w["face"]) * r["mottle.blood_1500um"] * value_noise(p, 0.0015, seed, 6)
    # the face: the scans' own spread of melanin and blood at 1-7 mm, on top of the coarse octaves above (the hands'
    # 1.5 mm octave was fitted to a back-of-hand photo and is taken out where the face term stands in for it)
    fw = w["face"]
    if np.any(fw > 0):
        mel *= np.exp(fw * (r["face.melanin_1200um"] * value_noise(p, 0.0012, seed, 8)
                            + r["face.melanin_3mm"] * value_noise(p, 0.003, seed, 9)))
        blood *= np.exp(fw * (r["face.blood_1200um"] * value_noise(p, 0.0012, seed, 10)
                              + r["face.blood_3mm"] * value_noise(p, 0.003, seed, 11)))
    # surface optics
    so = SURFACE_LOOK
    sebum = _base_plus(so, "sebum", w, ("tzone", "face", "scalp", "upper_trunk"))
    sebum *= 1.0 - np.maximum(w["palm"], w["sole"]) - w["nail_bed"]
    sebum *= 1.0 - w.get("cuticle", 0.0)  # matte
    sweat = _base_plus(so, "sweat", w, ("palm", "sole", "tzone"))
    dry = _base_plus(so, "dryness", w, ("elbow", "knee", "knuckle", "heel")) + so["dryness.old"] * old
    dry = np.maximum(dry, so["dryness.cuticle"] * w.get("cuticle", 0.0))

    base = np.stack([mel, eu, blood, oxy, epi, scat, np.clip(sebum, 0, 1), np.clip(sweat, 0, 1),
                     np.clip(dry, 0, 1)], 1)

    # -- layer 3: seeded marks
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
