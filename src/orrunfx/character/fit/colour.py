# SPDX-License-Identifier: GPL-3.0-or-later
"""D1 regional skin colour: the hand's region multipliers fitted to published colorimetry through the skin model.

No render: the layered skin model (``orrunfx.character.skin_optics``) gives each region's colour from its skin
values, and ``skin_maps.generate`` sets those values by multiplying the member's base skin by ``REGION_LOOK``.
Each measured body site is compared with the inner forearm of the same people (the site the NIST spectra and the
member's base skin stand for), so an instrument's own offset cancels in the difference.

- Back of hand (Xiao et al. 2017, 960 people in 4 groups, d/8 spectrophotometer, specular included, D65): the hand
  is darker and redder than the inner forearm. Fits ``blood.hand`` and ``melanin.tan`` (the tan is ``SUN`` x tan
  on sun-facing skin; the forearm counts 0.8 sun, the back of the hand 1). Leave-one-group-out is the gate.
- Palm (JSCC 32(1) 1981, colorimeter at 45 degrees, L*u*v*; table III, 100 people, fits; table II, 11 people,
  the held-out check): palms are darker, a little redder and much less yellow than the forearm. Fits
  ``blood.palm`` and ``scatter.palm`` with the palm's epidermis (0.45 mm) and melanin share held at their
  literature values.

Each group's forearm colour is matched first by the model's melanin, eumelanin and blood; the region multipliers
are then shared by every group.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .optimize import Param, fit

SURFACE_REFLECTION = 0.035  # a specular-included port sees the skin's surface reflection (gates.nist_skin)

# Xiao et al. 2017, table 2: mean (SD) L*, a*, b* of the inner arm and the back of the hand
XIAO_2017 = {
    "caucasian": {"n": 187, "inner_arm": (63.0, 5.6, 14.0), "back_of_hand": (60.1, 7.4, 14.7),
                  "sd_hand": (5.5, 1.9, 2.4)},
    "chinese": {"n": 202, "inner_arm": (60.9, 7.0, 15.0), "back_of_hand": (57.9, 9.3, 16.1),
                "sd_hand": (3.5, 1.9, 1.6)},
    "kurdish": {"n": 145, "inner_arm": (60.6, 6.5, 16.4), "back_of_hand": (57.3, 8.6, 16.5),
                "sd_hand": (5.5, 1.9, 1.9)},
    "thai": {"n": 426, "inner_arm": (61.9, 7.1, 17.4), "back_of_hand": (57.6, 9.4, 19.0),
             "sd_hand": (4.5, 1.7, 1.8)},
}
# JSCC 32(1) 1981 "Variation of skin color in different areas of the body": L*, u*, v* (Lovibond, corrected)
JSCC_1981 = {
    "table3": {"n": 100, "inner_arm": (56.5, 9.8, 12.6), "palm": (51.8, 11.4, 9.7), "sd_palm": (5.2, 2.4, 2.1)},
    "table2": {"n": 11, "inner_arm": (62.88, 9.72, 16.81), "palm": (56.49, 11.3, 11.78), "sd_palm": (1.9, 1.4, 0.9)},
}
FOREARM_SUN = 0.8  # regions.py: the forearm's sun weight (the back of the hand's is 1)


def luv(lab_: np.ndarray) -> np.ndarray:
    """CIE L*u*v* (D65) of Lab colours (..., 3) (via XYZ)."""
    from orrunfx.character import skin_optics as so

    lab_ = np.asarray(lab_, np.float64)
    L, a, b = lab_[..., 0], lab_[..., 1], lab_[..., 2]
    fy = (L + 16) / 116
    fx, fz = fy + a / 500, fy - b / 200

    def finv(f):
        return np.where(f > 6 / 29, f**3, 3 * (6 / 29) ** 2 * (f - 4 / 29))

    w = so._white()
    X, Y, Z = finv(fx) * w[0], finv(fy) * w[1], finv(fz) * w[2]
    d = X + 15 * Y + 3 * Z
    dw = w[0] + 15 * w[1] + 3 * w[2]
    up, vp = 4 * X / d, 9 * Y / d
    upw, vpw = 4 * w[0] / dw, 9 * w[1] / dw
    return np.stack([L, 13 * L * (up - upw), 13 * L * (vp - vpw)], -1)


def skin_lab(params, surface: float = 0.0) -> np.ndarray:
    """Lab (n, 3) of skin values (n, 6), with ``surface`` reflectance added (a specular-included instrument)."""
    from orrunfx.character import skin_optics as so

    return so.xyz_to_lab(so.xyz(so.reflectance(params) + surface))


def forearm_skin(target, space: str = "lab", surface: float = 0.0) -> np.ndarray:
    """The skin values (6,) whose colour is ``target`` (Lab or Luv): melanin, eumelanin and blood fitted, the rest
    at the model's defaults."""
    from orrunfx.character.skin_optics import Skin

    target = np.asarray(target, np.float64)
    conv = (lambda x: x) if space == "lab" else luv
    params = [Param("melanin", 0.05, 0.005, 0.5, log=True), Param("eumelanin", 0.6, 0.0, 1.0),
              Param("blood", 0.02, 0.0005, 0.1, log=True)]

    def sk(v):
        return Skin(melanin=v["melanin"], eumelanin=v["eumelanin"], blood=v["blood"]).as_array()

    r = fit(params, residuals=lambda v: conv(skin_lab(sk(v)[None], surface)[0]) - target, max_evals=300)
    return sk(r.values)


def back_of_hand(forearm: np.ndarray, look: dict, sun: float) -> np.ndarray:
    """The back of the hand's skin values from the inner forearm's (``skin_maps.generate``'s region layer: hand
    weight 1, palm 0, sun 1 against the forearm's 0.8)."""
    s = np.array(forearm, np.float64)
    tan = look["melanin.tan"]
    s[0] *= (1.0 + tan * sun) / (1.0 + tan * sun * FOREARM_SUN) * look["melanin.hand_back"]
    s[2] *= look["blood.hand"]
    s[3] = look["oxygenation.hand_back"]
    return s


def palm(forearm: np.ndarray, look: dict, sun: float) -> np.ndarray:
    """The palm's skin values from the inner forearm's (palm weight 1, hand weight 1, no sun)."""
    from orrunfx.character.skin_optics import Skin

    s = np.array(forearm, np.float64)
    base_epi = Skin().epidermis_mm
    mel0 = s[0] / (1.0 + look["melanin.tan"] * sun * FOREARM_SUN)
    epi = look["epidermis_mm.palm"]
    s[0] = mel0 * look["melanin.palm"] * min(1.0, base_epi / epi)
    s[2] *= look["blood.palm"] * look["blood.hand"]
    s[4] = epi
    s[5] = look["scatter.palm"]
    return s


@dataclass
class SiteFit:
    values: dict[str, float]
    held_out: dict[str, dict]  # per held-out set: predicted, measured, CIEDE2000 / colour difference, z per channel
    at_bounds: list[str]


HAND_KEYS = ("blood.hand", "melanin.hand_back", "oxygenation.hand_back")
PALM_KEYS = ("blood.palm", "melanin.palm", "scatter.palm")


def _look(look):
    from orrunfx.character.skin_maps import REGION_LOOK

    return dict(REGION_LOOK if look is None else look)


def _xiao_delta(g: str) -> np.ndarray:
    d = XIAO_2017[g]
    return np.asarray(d["back_of_hand"]) - np.asarray(d["inner_arm"])


def fit_back_of_hand(look: dict | None = None, sun: float | None = None) -> SiteFit:
    """``HAND_KEYS`` fitted to the back-of-hand minus inner-arm difference of all four Xiao groups (residuals in
    SDs, each group weighted by sqrt(n)); every group left out in turn is predicted by a fit to the other three
    (``held_out``: CIEDE2000 of the predicted difference added to the group's measured forearm, z per channel)."""
    from orrunfx.character.skin_optics import delta_e

    from orrunfx.character.skin_maps import SUN

    look = _look(look)
    sun = SUN if sun is None else sun
    fore = {g: forearm_skin(XIAO_2017[g]["inner_arm"], surface=SURFACE_REFLECTION) for g in XIAO_2017}

    def pred(g, v):
        f = fore[g]
        return (skin_lab(back_of_hand(f, {**look, **v}, sun)[None], SURFACE_REFLECTION)[0]
                - skin_lab(f[None], SURFACE_REFLECTION)[0])

    def solve(use):
        params = [Param("blood.hand", 1.5, 0.5, 5.0, log=True), Param("melanin.hand_back", 1.0, 0.5, 4.0, log=True),
                  Param("oxygenation.hand_back", 0.75, 0.3, 1.0)]

        def res(v):
            return np.concatenate([(np.asarray(pred(g, v), float) - np.asarray(_xiao_delta(g), float)) / np.asarray(XIAO_2017[g]["sd_hand"])
                                   * np.sqrt(np.asarray(XIAO_2017[g]["n"], float) / 100.0) for g in use])

        return fit(params, residuals=res, max_evals=600)

    r = solve(list(XIAO_2017))
    held = {}
    for g in XIAO_2017:
        rr = solve([k for k in XIAO_2017 if k != g])
        p, w = pred(g, rr.values), _xiao_delta(g)
        arm = np.asarray(XIAO_2017[g]["inner_arm"])
        held[g] = {"predicted_delta": [round(float(x), 2) for x in p], "measured_delta": [round(float(x), 2) for x in w],
                   "delta_e00": round(float(delta_e(arm + p, arm + w)), 3),
                   "z": [round(float(x), 2) for x in (p - w) / np.asarray(XIAO_2017[g]["sd_hand"])],
                   "fit_on_others": {k: round(float(v), 3) for k, v in rr.values.items()}}
    return SiteFit({k: float(v) for k, v in r.values.items()}, held, r.at_bounds)


def fit_palm(look: dict | None = None, sun: float | None = None, fit_set: str = "table3",
             check_set: str = "table2", free_scatter: bool = False) -> SiteFit:
    """``PALM_KEYS`` fitted to the JSCC palm-minus-forearm difference of ``fit_set`` (L*u*v*, colorimeter at
    45 degrees: no surface term), the hand's own keys held (the palm is hand skin too); ``check_set`` is
    predicted (``held_out``, z per channel against its SDs). The difference is applied to the model's default
    skin (the NIST fair band, the member's base): the old colorimeter's absolute numbers are on their own scale
    (no model skin reaches its forearm), only its site differences are used."""
    from orrunfx.character.skin_maps import SUN

    from orrunfx.character.skin_optics import Skin

    look = _look(look)
    sun = SUN if sun is None else sun
    f = Skin().as_array()  # the colorimeter's own scale can't be matched by the model (forearm u* 9.8 vs ~20)

    def pred(k, v):
        return luv(skin_lab(palm(f, {**look, **v}, sun)[None])[0]) - luv(skin_lab(f[None])[0])

    def want(k):
        d = JSCC_1981[k]
        return np.asarray(d["palm"]) - np.asarray(d["inner_arm"])

    params = [Param("blood.palm", 1.6, 0.3, 6.0, log=True), Param("melanin.palm", 0.33, 0.1, 3.0, log=True),
              *([Param("scatter.palm", 1.15, 0.3, 4.0, log=True)] if free_scatter else [])]
    sd = np.asarray(JSCC_1981[fit_set]["sd_palm"])
    r = fit(params, residuals=lambda v: (pred(fit_set, v) - want(fit_set)) / sd, max_evals=600)
    held = {}
    for k in (fit_set, check_set):
        p, w = pred(k, r.values), want(k)
        held[k] = {"predicted_delta": [round(float(x), 2) for x in p], "measured_delta": [round(float(x), 2) for x in w],
                   "z": [round(float(x), 2) for x in (p - w) / np.asarray(JSCC_1981[k]["sd_palm"])]}
    return SiteFit({k: float(v) for k, v in r.values.items()}, held, r.at_bounds)
