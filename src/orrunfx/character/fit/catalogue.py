# SPDX-License-Identifier: GPL-3.0-or-later
"""The gate board's list: every character look and shape constant, where it lives and where its value comes from.

Status of a value:

* ``fitted``: a fit to measured data made it (a fitted file in ``data/fitted`` or a CPU gate re-checks it);
* ``measured``: read straight off measured data (a scan, a spectrum);
* ``literature``: a published value or range, quoted, not fitted to our model;
* ``judged``: set by eye in a look round. Not data: each awaits a fit (``plan`` names the phase);
* ``unfitted``: a placeholder with no basis at all.

``MODULES`` are scanned: every upper-case module constant there must be catalogued here or named in
``NOT_LOOK`` (format and layout values that are not looks). ``GAPS`` lists look values that still sit inline in
code, so the board shows them instead of hiding them. Plan: docs/plans/data-fitted-humans.md.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any

STATUSES = ("fitted", "measured", "literature", "judged", "unfitted")
MODULES = ("orrunfx.character.stores", "orrunfx.character.recipe_maps", "orrunfx.character.regions",
           "orrunfx.character.skin_maps", "splatchar.family.skin_optics", "orrunfx.character.grown_hand",
           "orrunfx.character.posing")


@dataclass(frozen=True)
class Constant:
    where: str  # "module:NAME", "module:NAME[key]" or "module:Class.field"
    status: str
    source: str  # a key of sources.SOURCES
    plan: str = "-"  # the plan phase that fits it next (D1, D2, ...), "-" when none is planned
    note: str = ""

    @property
    def module(self) -> str:
        return self.where.split(":", 1)[0]

    @property
    def name(self) -> str:
        return self.where.split(":", 1)[1].split("[", 1)[0].split(".", 1)[0]

    def value(self):
        mod, rest = self.where.split(":", 1)
        obj: Any = importlib.import_module(mod)
        key = None
        if rest.endswith("]"):
            rest, key = rest[:-1].split("[", 1)
        for part in rest.split("."):
            obj = getattr(obj, part)
        return obj[key] if key is not None else obj


def _c(where, status, source, plan="-", note=""):
    return Constant(where, status, source, plan, note)


SO = "splatchar.family.skin_optics"
ST = "orrunfx.character.stores"
RM = "orrunfx.character.recipe_maps"
SM = "orrunfx.character.skin_maps"
GH = "orrunfx.character.grown_hand"
PO = "orrunfx.character.posing"
RG = "orrunfx.character.regions"

_REGION = {  # skin_maps.REGION_LOOK: (status, source, plan, note)
    "melanin.palm": ("fitted", "jscc_1981", "-", "palm minus forearm colour (D1); the textbook third was too pale"),
    "blood.palm": ("fitted", "jscc_1981", "-", "palm minus forearm colour (D1), on top of blood.hand"),
    "scatter.palm": ("fitted", "jscc_1981", "-", "neutral 1: the palm fit needs no palm-only dermal scatter"),
    "blood.hand": ("fitted", "xiao_2017", "-", "back of hand minus inner arm, 4 groups (D1)"),
    "melanin.hand_back": ("fitted", "xiao_2017", "-", "back of hand minus inner arm, 4 groups (D1)"),
    "oxygenation.hand_back": ("fitted", "xiao_2017", "-", "at its bound 1: the back of hand's redness wants more"),
    "melanin.tan": ("judged", "judges", "-", "not separable from melanin.hand_back on the hand data (forearm sun 0.8)"),
    "mottle.melanin_1500um": ("fitted", "commons_back_of_hand", "-", "skin's own chromaticity spread of the back-of-hand"
                              " photo, light regressed out (mottle_photo.json); trades with blood.1500um"),
    "mottle.blood_1500um": ("fitted", "commons_back_of_hand", "-", "with melanin_1500um; the smaller pair within 10 % of"
                            " the best error (the two trade off)"),
    "face.melanin_1200um": ("fitted", "scan_heads", "-", "ln-melanin semivariogram of the three scan heads at 1-7 mm"),
    "face.melanin_3mm": ("fitted", "scan_heads", "-", "ln-melanin semivariogram of the three scan heads at 1-7 mm"),
    "face.blood_1200um": ("fitted", "scan_heads", "-", "ln-blood semivariogram of the three scan heads at 1-7 mm"),
    "face.blood_3mm": ("fitted", "scan_heads", "-", "ln-blood semivariogram of the three scan heads at 1-7 mm"),
    "epidermis_mm.palm": ("literature", "adult_anatomy", "-", "held in the JSCC palm fit"),
    "epidermis_mm.fingertip_pad": ("literature", "adult_anatomy"),
    "epidermis_mm.sole": ("literature", "adult_anatomy"),
    "epidermis_mm.eyelid": ("literature", "adult_anatomy"),
    "epidermis_mm.lips": ("literature", "adult_anatomy"),
    "epidermis_mm.face": ("literature", "adult_anatomy"),
    "epidermis.age_thinning": ("literature", "adult_anatomy"),
}
# D1 found no free colour data for these sites (nail bed, lunula, cuticle, knuckle, fingertip pad, veins, mottle):
# Xiao 2017 and JSCC 1981 measure the inner arm, back of hand and palm only, and the Commons photos have no
# colour target. They go to the D3 render fit against the photos' colour ratios.
_NO_SITE_DATA = "no free colorimetry for this site (D1 search); D3 fits it to photo colour ratios in a render"
_HAND_REGIONS = ("palm", "knuckle", "fingertip", "nail_bed", "hand", "lunula", "cuticle", "nail_fold", "vein", "mottle")


_NAIL_GEOMETRY = "no published measurement of the fold and plate seat found (D1); D2 measures it on the USC MRI"


def _region_entries():
    from orrunfx.character.skin_maps import REGION_LOOK

    out = []
    for key in REGION_LOOK:
        if key in _REGION:
            status, source, *rest = _REGION[key]
        else:
            hand = any(r in key for r in _HAND_REGIONS)
            status, source, rest = "judged", "judges", ["D3", _NO_SITE_DATA] if hand else ["-"]
        plan, note = (rest[0] if rest else "-"), (rest[1] if len(rest) > 1 else "")
        out.append(_c(f"{SM}:REGION_LOOK[{key}]", status, source, plan, note))
    return out


# dict constants catalogued key by key: (module, name) -> {key: (status, source, plan, note)}; keys not listed are
# "judged" by "judges" with the default plan given here
_PHOTO_CHECKED = ("held by the relief_photos gate; the photos' crop spread can't pin it (D1 recovery test); back of hand"
                  " inside the photo envelope, close-up and fingertip outside (|z| 1.7, 1.8 of 1.5): render fit in D3")
_DICTS = {
    (RM, "CREASES"): ("D2", "creases fold with the pose; depth from posed scans (D2)", {}),
    (RM, "RIDGE_LOOK"): ("D3", _PHOTO_CHECKED, {}),
    (RM, "RELIEF_LOOK"): ("D3", _PHOTO_CHECKED, {}),
    (SM, "SURFACE_LOOK"): ("D3", "gloss and wetness need a render (or a measured BRDF) to fit", {}),
}


def _dict_entries():
    out = []
    for (mod, name), (plan, note0, known) in _DICTS.items():
        for key in getattr(importlib.import_module(mod), name):
            status, source, p, note = known.get(key, ("judged", "judges", plan, note0))
            out.append(_c(f"{mod}:{name}[{key}]", status, source, p, note))
    return out


def catalogue() -> list[Constant]:
    """Every catalogued constant (imports the character modules)."""
    rows = [
        # skin optics: the shared display model, fitted to the NIST spectra (gate nist_skin re-checks it)
        _c(f"{SO}:EPIDERMIS_MUSP", "fitted", "nist_skin", note="epidermis reduced scattering 110 /cm"),
        _c(f"{SO}:DERMIS_SCATTER", "fitted", "nist_skin", note="x Jacques's dermis scattering"),
        _c(f"{SO}:EPIDERMIS_SCATTER_M", "judged", "jscc_1981", "-",
           "capped so palms stay darker than the forearm; held fixed in the D1 palm fit, which needed no change to it"),
        _c(f"{SO}:HB_G_PER_L", "literature", "jacques_2013"),
        _c(f"{SO}:HB_MOLAR_MASS", "literature", "jacques_2013"),
        *(_c(f"{SO}:Skin.{f}", "fitted", "nist_skin", note="default skin = the NIST fair band (test_skin_optics)")
          for f in ("melanin", "eumelanin", "blood")),
        _c(f"{SO}:Skin.oxygenation", "literature", "jacques_2013", note="held fixed in the NIST fit"),
        _c(f"{SO}:Skin.epidermis_mm", "literature", "adult_anatomy", note="held fixed (60 um) in the NIST fit"),
        _c(f"{SO}:Skin.scatter", "literature", "jacques_2013", note="unit scale; the fitted factor is DERMIS_SCATTER"),
        # nails
        _c(f"{ST}:NAIL_THICK", "literature", "adult_anatomy"),
        *(_c(f"{ST}:{n}", "judged", "judges", "D2", note) for n, note in (
            ("NAIL_LIFT", _NAIL_GEOMETRY), ("NAIL_SEAT", _NAIL_GEOMETRY), ("NAIL_SIDE", "plate rim taper; " + _NAIL_GEOMETRY),
            ("NAIL_FOLD_R", _NAIL_GEOMETRY), ("NAIL_FOLD_IN", _NAIL_GEOMETRY))),
        _c(f"{ST}:NAIL_RIDGE", "literature", "oresajo_2016", "-", "upper half of Ra 2-10 um: judges couldn't see 6 um"),
        # eyes (not the hand; quoted anatomy)
        *(_c(f"{ST}:{n}", "literature", "adult_anatomy") for n in ("EYE_R", "CORNEA_R", "CORNEA_RISE", "LIMBUS",
                                                                  "PUPIL", "FISSURE")),
        _c(f"{RG}:NAIL_HALF_LENGTH", "fitted", "jung_2015", note="nail length, fold to fingertip, per finger (D1)"),
        _c(f"{RG}:NAIL_HALF_WIDTH", "fitted", "jung_2015", note="nail width across the lateral grooves (D1)"),
        _c(f"{RG}:NAIL_END", "judged", "judges", "D2", "where the plate's distal end sits along the last segment"),
        # skin relief recipe
        _c(f"{RM}:RIDGE_DEPTH_MM", "literature", "adult_anatomy"),
        _c(f"{RM}:RIDGE_BREADTH_MM", "literature", "ohler_cummins"),
        _c(f"{RM}:MINUTIAE_PER_MM2", "literature", "adult_anatomy"),
        _c(f"{RM}:MINUTIA_SPACING_MM", "judged", "judges", "D3",
           "the fingertip photo is not sharp enough to count minutiae; MINUTIAE_PER_MM2 (literature) sets the count"),
        _c(f"{RM}:PATTERN_P", "literature", "cummins_midlo"),
        _c(f"{RM}:FOLLICLES", "literature", "otberg_2004", note="the cheek is Flament 2015 (visible pores, flament_2015)"),
        _c(f"{RM}:SWEAT", "literature", "adult_anatomy"),
        _c(f"{RM}:CREASE_SHOULDER", "judged", "judges", "D2", "added after film round 8 read creases as pencil lines;"
           " crease profiles come from the posed scans (D2)"),
        _c(f"{RM}:PALM_CREASES", "judged", "judges", "D2", "drawn; to fit to the MRI and cast palms"),
        _c(f"{SM}:SUN", "judged", "judges"),
        # grown hand shape and posing (D2 fits these to the USC MRI poses)
        _c(f"{GH}:FIELD_FADE", "judged", "judges", "D2", "where the MRI skin field fades in across the wrist"),
        _c(f"{GH}:SEAM", "judged", "judges", "D2", "grown skin easing onto the member's forearm"),
        _c(f"{GH}:FIST_PRESS", "judged", "judges", "D2"),
        _c(f"{GH}:FIST_OVERCURL", "judged", "judges", "D2"),
        _c(f"{GH}:THUMB_LIFT", "judged", "judges", "D2"),
        _c(f"{PO}:FIST", "judged", "judges", "D2", "fist joint angles; USC pose scans hold a real fist"),
        _c(f"{PO}:FIST_THUMB", "judged", "judges", "D2"),
        _c(f"{PO}:FIST_PRESS", "judged", "judges", "D2"),
        _c(f"{PO}:RELAX_LIMIT", "judged", "judges", "D2", "how far skin squeezes before it slides"),
        *_region_entries(),
        *_dict_entries(),
    ]
    return rows


# Upper-case constants in MODULES that are formats, layouts or names, not looks.
NOT_LOOK = {
    "SIDES", "FINGERS", "HAND_JOINTS", "FOOT_JOINTS", "REGIONS", "CHANNELS", "SURFACE", "SKIN", "NAMES", "RANGES",
    "CELLS", "TILE_R", "SKIN_CODEC", "OVERLAP", "BLEND", "NAIL_BAND", "NAIL_GAP", "MATERIALS", "TISSUE",
    "ALL_PARTS", "RECIPE", "AXES", "TILE_AXES", "PATTERNS", "BONES", "MU_MIN", "REGION_LOOK",
    # mesh resolution, reaches, solver tolerances and iteration counts of the grown hand and posing sheet
    "SKIN_LEVELS", "SHEET_LEVELS", "CUT", "OFF_BONE_REACH", "FIT_FIELD_MAX", "FIT_FIELD_SMOOTH", "SHELL_REACH",
    "CONTACT_REACH", "CREASE_REACH", "JOINT_OF", "SHELL_SUBDIVIDE", "SHELL_IN", "SHELL_OUT", "CONTACT_EPS",
    "CONTACT_TOL", "CONTACT_ITERS", "CONTACT_SPREAD", "CONTACT_SMOOTH", "CRUMPLE_COS", "RELAX_ITERS",
    "RELAX_MAX_RINGS",
}

# Look values still inline in code: listed so the board never hides them. Each names the phase that moves it.
GAPS = (
    ("orrunrender.recipe (renderer relief)", "C3 wrinkle gains and the relief-to-colour coupling (renderer side)", "D2"),
    ("orrunfx.character.regions", "region shapes (smoothstep widths, 1.6 face gains)", "D2"),
    ("orrunrender tools/slang film shots", "shot light, lens and nail/skin Principled values (pod and FR7 scripts)",
     "verified by the FR7 finger gate"),
    ("orrun-render tools/slang/head_check.py (skin-detail thread)", "head scan fit thresholds", "after that PR"),
)
