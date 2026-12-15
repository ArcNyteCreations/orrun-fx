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

How it is rendered. The epidermis is thin (tens of micrometres) and is treated as an absorbing layer
that light crosses on the way in and on the way out (transmittance exp(-mua_epi * d / |cos|)). The
dermis is the scattering medium of the R3 random walk, with real absorption and reduced scattering
per hero wavelength (isotropic phase function on the reduced scattering coefficient, the similarity
rule), so no colour-to-albedo mapping is involved.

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
HB_G_PER_L = 150.0
HB_MOLAR_MASS = 64500.0


@dataclass(frozen=True)
class SkinParams:
    melanin: float = 0.03
    eumelanin: float = 0.7
    blood: float = 0.005
    oxygenation: float = 0.75
    epidermis_mm: float = 0.06
    scatter: float = 1.0

    def as_array(self) -> np.ndarray:
        return np.array([self.melanin, self.eumelanin, self.blood, self.oxygenation, self.epidermis_mm, self.scatter])


# preset skins for tests and the bench (melanin fractions from Jacques's ranges)
PRESETS = {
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


def coefficients(p: SkinParams, nm=LAMBDA, unit_scale: float = 1.0) -> dict[str, np.ndarray]:
    """Epidermis absorption, dermis absorption and dermis reduced scattering, in 1/scene unit (one
    scene unit = ``unit_scale`` metres)."""
    nm = np.asarray(nm, dtype=np.float64)
    mel = p.eumelanin * mua_eumelanin(nm) + (1.0 - p.eumelanin) * mua_pheomelanin(nm)
    base = mua_baseline(nm)
    epi = p.melanin * mel + (1.0 - p.melanin) * base
    derm = p.blood * mua_blood(nm, p.oxygenation) + (1.0 - p.blood) * base
    sp = p.scatter * musp_dermis(nm)
    k = 100.0 * unit_scale  # cm^-1 -> m^-1 -> per scene unit
    return {"mua_epi": epi * k, "mua_derm": derm * k, "musp_derm": sp * k,
            "epidermis": p.epidermis_mm * 1e-3 / unit_scale}


def tables(unit_scale: float = 1.0) -> np.ndarray:
    """(471, 6) float32 per-nanometre table for the kernels, 360-830 nm, in 1/scene unit:
    baseline, eumelanin, pheomelanin, oxy-blood, deoxy-blood, dermal reduced scattering."""
    k = 100.0 * unit_scale
    cols = [mua_baseline(LAMBDA), mua_eumelanin(LAMBDA), mua_pheomelanin(LAMBDA),
            mua_blood(LAMBDA, 1.0), mua_blood(LAMBDA, 0.0), musp_dermis(LAMBDA)]
    return (np.stack(cols, axis=1) * k).astype(np.float32)


def skin_arrays(skins, unit_scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Per-material biophysical skin parameters for the shaders (zeros = not skin): a = (melanin, eumelanin,
    blood, oxygenation), b = (epidermis thickness in scene units, scatter multiplier, on)."""
    a = np.zeros((max(len(skins), 1), 4), dtype=np.float32)
    b = np.zeros((max(len(skins), 1), 3), dtype=np.float32)
    for i, p in enumerate(skins):
        if p is None:
            continue
        a[i] = (p.melanin, p.eumelanin, p.blood, p.oxygenation)
        b[i] = (p.epidermis_mm * 1e-3 / unit_scale, p.scatter, 1.0)
    return a, b
