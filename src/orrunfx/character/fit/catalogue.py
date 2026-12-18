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
           "orrunfx.character.skin_maps", "splatchar.family.skin_optics")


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

_REGION = {  # skin_maps.REGION_LOOK: (status, source, plan, note)
    "melanin.palm_sole": ("literature", "adult_anatomy", "D1", "palms and soles carry about a third of the melanin"),
    "epidermis_mm.palm": ("literature", "adult_anatomy", "D1"),
    "epidermis_mm.fingertip_pad": ("literature", "adult_anatomy", "D1"),
    "epidermis_mm.sole": ("literature", "adult_anatomy"),
    "epidermis_mm.eyelid": ("literature", "adult_anatomy"),
    "epidermis_mm.lips": ("literature", "adult_anatomy"),
    "epidermis_mm.face": ("literature", "adult_anatomy"),
    "epidermis.age_thinning": ("literature", "adult_anatomy"),
}
_HAND_REGIONS = ("palm", "knuckle", "fingertip", "nail_bed", "hand", "lunula", "cuticle", "nail_fold", "vein", "mottle")


def _region_entries():
    from orrunfx.character.skin_maps import REGION_LOOK

    out = []
    for key in REGION_LOOK:
        if key in _REGION:
            status, source, *rest = _REGION[key]
        else:
            status, source, rest = "judged", "judges", ["D1" if any(r in key for r in _HAND_REGIONS) else "-"]
        plan, note = (rest[0] if rest else "-"), (rest[1] if len(rest) > 1 else "")
        out.append(_c(f"{SM}:REGION_LOOK[{key}]", status, source, plan, note))
    return out


def catalogue() -> list[Constant]:
    """Every catalogued constant (imports the character modules)."""
    rows = [
        # skin optics: the shared display model, fitted to the NIST spectra (gate nist_skin re-checks it)
        _c(f"{SO}:EPIDERMIS_MUSP", "fitted", "nist_skin", note="epidermis reduced scattering 110 /cm"),
        _c(f"{SO}:DERMIS_SCATTER", "fitted", "nist_skin", note="x Jacques's dermis scattering"),
        _c(f"{SO}:EPIDERMIS_SCATTER_M", "judged", "jscc_1981", "D1",
           "capped so palms stay darker than the forearm (palm L* 56.5 vs 62.9), not a fit"),
        _c(f"{SO}:HB_G_PER_L", "literature", "jacques_2013"),
        _c(f"{SO}:HB_MOLAR_MASS", "literature", "jacques_2013"),
        *(_c(f"{SO}:Skin.{f}", "fitted", "nist_skin", note="default skin = the NIST fair band (test_skin_optics)")
          for f in ("melanin", "eumelanin", "blood")),
        _c(f"{SO}:Skin.oxygenation", "literature", "jacques_2013", note="held fixed in the NIST fit"),
        _c(f"{SO}:Skin.epidermis_mm", "literature", "adult_anatomy", note="held fixed (60 um) in the NIST fit"),
        _c(f"{SO}:Skin.scatter", "literature", "jacques_2013", note="unit scale; the fitted factor is DERMIS_SCATTER"),
        # nails
        _c(f"{ST}:NAIL_THICK", "literature", "adult_anatomy", "D1"),
        _c(f"{ST}:NAIL_LIFT", "judged", "judges", "D1"),
        _c(f"{ST}:NAIL_SEAT", "judged", "judges", "D1"),
        _c(f"{ST}:NAIL_SIDE", "judged", "judges", "D1", "plate rim taper"),
        _c(f"{ST}:NAIL_FOLD_R", "judged", "judges", "D1"),
        _c(f"{ST}:NAIL_FOLD_IN", "judged", "judges", "D1"),
        _c(f"{ST}:NAIL_RIDGE", "literature", "oresajo_2016", "D1", "upper half of Ra 2-10 um: judges couldn't see 6 um"),
        # eyes (not the hand; quoted anatomy)
        *(_c(f"{ST}:{n}", "literature", "adult_anatomy") for n in ("EYE_R", "CORNEA_R", "CORNEA_RISE", "LIMBUS",
                                                                  "PUPIL", "FISSURE")),
        # skin relief recipe
        _c(f"{RM}:RIDGE_DEPTH_MM", "literature", "adult_anatomy", "D1"),
        _c(f"{RM}:RIDGE_BREADTH_MM", "literature", "ohler_cummins"),
        _c(f"{RM}:MINUTIAE_PER_MM2", "literature", "adult_anatomy"),
        _c(f"{RM}:MINUTIA_SPACING_MM", "judged", "judges", "D1"),
        _c(f"{RM}:PATTERN_P", "literature", "cummins_midlo"),
        _c(f"{RM}:FOLLICLES", "literature", "otberg_2004"),
        _c(f"{RM}:SWEAT", "literature", "adult_anatomy"),
        _c(f"{RM}:CREASE_SHOULDER", "judged", "judges", "D1", "added after film round 8 read creases as pencil lines"),
        _c(f"{RM}:PALM_CREASES", "judged", "judges", "D2", "drawn; to fit to the MRI and cast palms"),
        _c(f"{SM}:SUN", "judged", "judges"),
        *_region_entries(),
    ]
    return rows


# Upper-case constants in MODULES that are formats, layouts or names, not looks.
NOT_LOOK = {
    "SIDES", "FINGERS", "HAND_JOINTS", "FOOT_JOINTS", "REGIONS", "CHANNELS", "SURFACE", "SKIN", "NAMES", "RANGES",
    "CELLS", "TILE_R", "SKIN_CODEC", "OVERLAP", "BLEND", "NAIL_BAND", "NAIL_GAP", "MATERIALS", "TISSUE",
    "ALL_PARTS", "RECIPE", "AXES", "TILE_AXES", "PATTERNS", "BONES", "MU_MIN", "REGION_LOOK",
}

# Look values still inline in code: listed so the board never hides them. Each names the phase that moves it.
GAPS = (
    ("orrunfx.character.recipe_maps (relief functions)", "ridge, crease, wrinkle and pore depths inline", "D1"),
    ("orrunfx.character.skin_maps.generate (surface optics)", "sebum, sweat and dryness amounts inline", "D1"),
    ("orrunfx.character.regions", "region shapes (smoothstep widths, 1.6 face gains)", "D2"),
    ("orrunrender tools/slang film shots", "shot light, lens and nail/skin Principled values (pod and FR7 scripts)",
     "verified by the FR7 finger gate"),
    ("orrun-render tools/slang/head_check.py (skin-detail thread)", "head scan fit thresholds", "after that PR"),
)
