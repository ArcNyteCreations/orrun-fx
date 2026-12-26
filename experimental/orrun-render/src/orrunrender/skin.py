"""N1: biophysical skin. Skin is described by what it is made of, not by an RGB colour.

Parameters (per splat or per material), the usual two-layer description of skin:

- ``melanin``: volume fraction of melanosomes in the epidermis (Jacques: light-skinned adults
  0.013-0.063, moderately pigmented 0.11-0.16, darkly pigmented 0.18-0.43).
- ``eumelanin``: share of melanin that is eumelanin (brown-black); the rest is pheomelanin (red-yellow).
- ``blood``: average volume fraction of blood in the dermis (typical 0.002; flushed skin several
  times more; blanched skin less).
- ``oxygenation``: share of the haemoglobin that carries oxygen (arterial ~0.98, venous ~0.75;
  bluish, cyanotic skin is lower).
- ``epidermis_mm``: epidermis thickness in millimetres (Jacques uses 0.06).
- ``scatter``: multiplier on the dermis's reduced scattering (1 = Jacques's adult dermis).

How it is rendered (``Scene.skin_model``). "layered" (the default): the epidermis scatters as well as absorbs
(reduced scattering ``EPIDERMIS_MUSP``, wavelength-flat), so it sends some light straight back before it reaches the
blood and melanin under it; the renderer steps light through it with the slab's Monte Carlo answers
(``data/skin_epidermis.npz``: back out, through, and the same for light coming up from the dermis), and the dermis's
reduced scattering is Jacques's times ``DERMIS_SCATTER``. Both were fitted to the NIST skin reflectance set
(C. C. Cooksey, B. K. Tsai and D. W. Allen, J. Res. NIST 122:026, 2017: 100 forearms, 25 mm port), which the old
absorbing-only epidermis missed by dE 3.4 on average, too yellow (too little violet-blue came back); the layered
model fits them to dE 0.76. "absorbing" (scenes saved before, and the frozen render references): the epidermis
only absorbs, crossed on the way in and out (transmittance exp(-mua_epi * d / |cos|)). Either way the dermis is
the scattering medium of the R3 random walk, with real absorption and reduced scattering per hero wavelength
(isotropic phase function on the reduced scattering coefficient, the similarity rule), so no colour-to-albedo
mapping is involved.

Data and formulas, all published:
- Epidermis and dermis: S. L. Jacques, "Skin optics", Oregon Medical Laser Center News, Jan 1998
  (https://omlc.org/news/jan98/skinoptics.html): baseline absorption 0.244 + 85.3 exp(-(nm-154)/66.2)
  cm^-1, melanosome absorption 6.6e11 nm^-3.33 cm^-1, dermal reduced scattering
  2e12 nm^-4 + 2e5 nm^-1.5 cm^-1, and the mixing rules mua = f mua_x + (1-f) mua_baseline.
- Pheomelanin: 2.9e14 nm^-4.75 mm^-1 (C. Donner and H. W. Jensen, "A spectral BSSRDF for shading human
  skin", EGSR 2006), alongside their eumelanin 6.6e10 nm^-3.33 mm^-1 (the same as Jacques's).
- Haemoglobin: molar extinction of HbO2 and Hb compiled by S. Prahl from W. B. Gratzer and N. Kollias
  (https://omlc.org/spectra/hemoglobin/summary.html), stored at 1 nm in ``data/haemoglobin.npz``;
  whole blood has 150 g/L haemoglobin of molar mass 64,500 g/mol, and mua = 2.303 eps c.
Coefficients come out in 1/m; ``unit_scale`` (metres per scene unit) converts them to scene units.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

LAMBDA = np.arange(360.0, 831.0, 1.0)
SKIN_MODELS = ("layered", "absorbing")
EPIDERMIS_MUSP = 110.0  # epidermis reduced scattering, cm^-1, wavelength-flat (NIST fit; published 50-100+)
DERMIS_SCATTER = 0.9  # the layered model's dermis reduced scattering, times Jacques's (NIST fit; orrunfx.character.skin_optics)
# only this much of the epidermis scatters (the living epidermis and an ordinary stratum corneum, as on the NIST
# forearms): a palm's or sole's thick horny layer is compact keratin that absorbs and passes light. Scattering
# through all of it (0.45 mm) made palms 16 L* lighter than the forearm and near white; measured palms are a few L*
# darker than the inner forearm and redder (skin_optics)
EPIDERMIS_SCATTER_MM = 0.06
HB_G_PER_L = 150.0
HB_MOLAR_MASS = 64500.0


@dataclass(frozen=True)
class SkinParams:
    """Defaults: fair skin, the NIST set's L* 68-71 band (34 people) fitted with the layered model."""

    melanin: float = 0.049
    eumelanin: float = 0.6
    blood: float = 0.029
    oxygenation: float = 0.75
    epidermis_mm: float = 0.06
    scatter: float = 1.0
    # an added pigment over the epidermis (0 none .. 1): what it lets through is the surface's colour (its tiles' or the
    # material's albedo), reached by light that goes in and comes out again
    pigment: float = 0.0
    # skin from a picture: what comes back is scaled to the surface's colour (its tiles' or the material's albedo). The six
    # values still say how the light spreads inside; they alone can't make every pale or pink skin a picture shows
    exact: bool = False

    def as_array(self) -> np.ndarray:
        return np.array([self.melanin, self.eumelanin, self.blood, self.oxygenation, self.epidermis_mm, self.scatter])


# preset skins for the layered model: melanin and blood fitted (eumelanin share held) to the median NIST spectrum of
# each lightness band (very fair L* >= 71, 10 people; fair 68-71, 34; medium 58-65, 18; dark 48-55, 5; very dark
# < 46, 1), dE 0.3, 0.06, 0.8 for the first three; the set has few dark subjects, so the last two are rougher (dE 2.2,
# 4.0). Refitted with DERMIS_SCATTER 0.9 (D1, 2026-12-18; the 1.21 fit reproduces the old values exactly)
PRESETS = {
    "very_fair": SkinParams(melanin=0.041, eumelanin=0.5, blood=0.022),
    "fair": SkinParams(melanin=0.049, eumelanin=0.6, blood=0.029),
    "medium": SkinParams(melanin=0.071, eumelanin=0.75, blood=0.058),
    "dark": SkinParams(melanin=0.161, eumelanin=0.9, blood=0.041),
    "very_dark": SkinParams(melanin=0.284, eumelanin=0.95, blood=0.056),
}
# the presets of the "absorbing" model (melanin fractions from Jacques's ranges), for its frozen references
PRESETS_V1 = {
    "very_fair": SkinParams(melanin=0.015, eumelanin=0.5, blood=0.004),
    "fair": SkinParams(melanin=0.04, eumelanin=0.6, blood=0.005),
    "medium": SkinParams(melanin=0.12, eumelanin=0.75, blood=0.005),
    "dark": SkinParams(melanin=0.25, eumelanin=0.9, blood=0.006),
    "very_dark": SkinParams(melanin=0.40, eumelanin=0.95, blood=0.006),
}


@lru_cache(maxsize=1)
def _hb() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = np.load(Path(__file__).with_name("data") / "haemoglobin.npz")
    return d["wavelength_nm"], d["eps_hbo2"], d["eps_hb"]


def mua_baseline(nm) -> np.ndarray:
    """Bloodless, melaninless skin (cm^-1)."""
    nm = np.asarray(nm, dtype=np.float64)
    return 0.244 + 85.3 * np.exp(-(nm - 154.0) / 66.2)


def mua_eumelanin(nm) -> np.ndarray:
    return 6.6e11 * np.asarray(nm, dtype=np.float64) ** -3.33  # cm^-1


def mua_pheomelanin(nm) -> np.ndarray:
    return 2.9e15 * np.asarray(nm, dtype=np.float64) ** -4.75  # 2.9e14 mm^-1 -> cm^-1


def mua_blood(nm, oxygenation: float) -> np.ndarray:
    """Whole blood (cm^-1) at the given oxygen saturation."""
    lam, eo, ed = _hb()
    nm = np.asarray(nm, dtype=np.float64)
    eps = oxygenation * np.interp(nm, lam, eo) + (1.0 - oxygenation) * np.interp(nm, lam, ed)
    return 2.303 * eps * HB_G_PER_L / HB_MOLAR_MASS


def musp_dermis(nm) -> np.ndarray:
    nm = np.asarray(nm, dtype=np.float64)
    return 2e12 * nm**-4.0 + 2e5 * nm**-1.5  # cm^-1


def coefficients(p: SkinParams, nm=LAMBDA, unit_scale: float = 1.0, model: str = "layered") -> dict[str, np.ndarray]:
    """Epidermis absorption, dermis absorption and dermis reduced scattering, in 1/scene unit (one
    scene unit = ``unit_scale`` metres); "layered" adds the epidermis's reduced scattering (``musp_epi``)."""
    nm = np.asarray(nm, dtype=np.float64)
    mel = p.eumelanin * mua_eumelanin(nm) + (1.0 - p.eumelanin) * mua_pheomelanin(nm)
    base = mua_baseline(nm)
    epi = p.melanin * mel + (1.0 - p.melanin) * base
    derm = p.blood * mua_blood(nm, p.oxygenation) + (1.0 - p.blood) * base
    layered = _model(model) == "layered"
    sp = p.scatter * musp_dermis(nm) * (DERMIS_SCATTER if layered else 1.0)
    k = 100.0 * unit_scale  # cm^-1 -> m^-1 -> per scene unit
    return {"mua_epi": epi * k, "mua_derm": derm * k, "musp_derm": sp * k,
            "musp_epi": np.full(nm.shape, EPIDERMIS_MUSP * k if layered else 0.0),
            "epidermis": p.epidermis_mm * 1e-3 / unit_scale}


def _model(model: str) -> str:
    if model not in SKIN_MODELS:
        raise ValueError(f"skin_model {model!r}: one of {SKIN_MODELS}")
    return model


def tables(unit_scale: float = 1.0, model: str = "layered") -> np.ndarray:
    """(471, 8) float32 per-nanometre table for the kernels, 360-830 nm, in 1/scene unit:
    baseline, eumelanin, pheomelanin, oxy-blood, deoxy-blood, dermal reduced scattering, epidermal reduced
    scattering (0: the "absorbing" model), and (in scene units) how much of the epidermis scatters."""
    layered = _model(model) == "layered"
    k = 100.0 * unit_scale
    cols = [mua_baseline(LAMBDA), mua_eumelanin(LAMBDA), mua_pheomelanin(LAMBDA),
            mua_blood(LAMBDA, 1.0), mua_blood(LAMBDA, 0.0), musp_dermis(LAMBDA) * (DERMIS_SCATTER if layered else 1.0),
            np.full(LAMBDA.shape, EPIDERMIS_MUSP if layered else 0.0)]
    out = np.stack(cols, axis=1) * k
    cap = np.full((len(LAMBDA), 1), EPIDERMIS_SCATTER_MM * 1e-3 / unit_scale)  # scene units
    return np.concatenate([out, cap], 1).astype(np.float32)


@lru_cache(maxsize=1)
def epidermis_table() -> dict[str, np.ndarray]:
    """The scattering epidermis slab's answers over (absorption, reduced scattering) optical thickness, and the
    dermis half-space's (``data/skin_epidermis.npz``, tools/skin_epidermis_table.py)."""
    with np.load(Path(__file__).with_name("data") / "skin_epidermis.npz") as z:
        return {k: np.asarray(z[k]) for k in z.files}


def epidermis_buffer() -> np.ndarray:
    """(2 + n_a * n_s, 4) float32 for the kernels: row 0 = (tau_a[1], log step of tau_a, n_a, n_s), row 1 =
    (tau_s[1], log step of tau_s, 0, 0) (both grids are 0 then geometric), then row 2 + i * n_s + j = (rc, tc, rd, td)
    at absorption optical thickness tau_a[i] and reduced scattering tau_s[j] (sss.slang ``epi_slab``)."""
    t = epidermis_table()
    a, s = t["tau_a"], t["tau_s"]
    rows = np.stack([t["rc"], t["tc"], t["rd"], t["td"]], -1).reshape(-1, 4)
    head = np.array([[a[1], np.log(a[2] / a[1]), len(a), len(s)], [s[1], np.log(s[2] / s[1]), 0.0, 0.0]])
    return np.concatenate([head, rows]).astype(np.float32)


def skin_arrays(skins, unit_scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Per-material biophysical skin parameters for the shaders (zeros = not skin): a = (melanin, eumelanin,
    blood, oxygenation), b = (epidermis thickness in scene units, scatter multiplier, on,
    added pigment, or -1: exact)."""
    a = np.zeros((max(len(skins), 1), 4), dtype=np.float32)
    b = np.zeros((max(len(skins), 1), 4), dtype=np.float32)
    for i, p in enumerate(skins):
        if p is None:
            continue
        a[i] = (p.melanin, p.eumelanin, p.blood, p.oxygenation)
        b[i] = (p.epidermis_mm * 1e-3 / unit_scale, p.scatter, 1.0, -1.0 if p.exact else p.pigment)
    return a, b
