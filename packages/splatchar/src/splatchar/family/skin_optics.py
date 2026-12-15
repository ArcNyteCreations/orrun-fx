# SPDX-License-Identifier: GPL-3.0-or-later
"""Skin colour from what skin is made of: the six biophysical values and the colour they show.

A character's skin is stored as the renderer's six values (Orrun Render ``skin.SkinParams``):
melanin (volume fraction of melanosomes in the epidermis), eumelanin (its brown-black share; the rest
is red-yellow pheomelanin), blood (volume fraction in the dermis), oxygenation, epidermis thickness (mm)
and a scatter multiplier. CIELAB is never stored: it is derived here, for display and for the eyedropper
(a Lab colour in, the closest melanin pair out).

The colour model is closed form, so it is cheap enough for a UI and invertible. It uses the same
published coefficients as the renderer's spectral random walk (S. L. Jacques, "Skin optics", OMLC 1998;
pheomelanin from Donner and Jensen, EGSR 2006; haemoglobin from S. Prahl's compilation of Gratzer and
Kollias), and the same set-up as the renderer's walk and its independent Monte Carlo check
(``experimental/orrun-render/tests/test_skin.py``): light straight in through the absorbing epidermis,
an index-matched scattering dermis, and the way out through the epidermis at the exit angle (cosines
below 0.2 clamped). The dermis's diffuse reflectance is the classical dipole total-reflectance formula
(Jensen et al., SIGGRAPH 2001, Rd from the reduced albedo, A = 1 for matched indices), and the way out
averages exp(-tau / mu) over cosine-weighted exit directions. Against that Monte Carlo it is within 3%
at 450, 540 and 620 nm on fair, medium and dark skin (``tests/test_skin_optics.py``). It is a display
colour: the renderer's walk, not this, is what a render shows, and the C1 gate compares renders.

Data in ``data/skin_optics.npz`` (360-830 nm, 1 nm): CIE 1931 2-degree colour matching functions and
the D65 illuminant as tabulated in Mitsuba 3 (BSD-3; the CIE tables are published standards), and the
molar extinction of HbO2 and Hb (S. Prahl, https://omlc.org/spectra/hemoglobin/, free to use).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cache
from importlib import resources
from io import BytesIO

import numpy as np

NAMES = ("melanin", "eumelanin", "blood", "oxygenation", "epidermis_mm", "scatter")
# what each value may be (melanin: Jacques's 0.013 light .. 0.43 darkly pigmented, with margin)
RANGES = {
    "melanin": (0.005, 0.5),
    "eumelanin": (0.0, 1.0),
    "blood": (0.0005, 0.1),
    "oxygenation": (0.0, 1.0),
    "epidermis_mm": (0.01, 1.5),
    "scatter": (0.25, 4.0),
}
HB_G_PER_L = 150.0
HB_MOLAR_MASS = 64500.0
MU_MIN = 0.2  # the walk clamps exit cosines here
_MU, _MU_W = np.polynomial.legendre.leggauss(16)
_MU, _MU_W = MU_MIN + 0.5 * (1 - MU_MIN) * (_MU + 1.0), 0.5 * (1 - MU_MIN) * _MU_W  # nodes on [MU_MIN, 1]
_MU_W = _MU_W * _MU / (_MU_W * _MU).sum()  # cosine-weighted exit directions


@dataclass(frozen=True)
class Skin:
    """One point of skin; field names and defaults are the renderer's ``SkinParams``."""

    melanin: float = 0.03
    eumelanin: float = 0.7
    blood: float = 0.005
    oxygenation: float = 0.75
    epidermis_mm: float = 0.06
    scatter: float = 1.0

    def as_array(self) -> np.ndarray:
        return np.array([getattr(self, n) for n in NAMES], np.float64)

    @classmethod
    def from_array(cls, a) -> Skin:
        return cls(*(float(x) for x in np.asarray(a, np.float64).reshape(6)))

    def with_(self, **kw) -> Skin:
        return replace(self, **kw)


@cache
def _data() -> dict[str, np.ndarray]:
    raw = resources.files("splatchar").joinpath("data/skin_optics.npz").read_bytes()
    with np.load(BytesIO(raw)) as z:
        return {k: np.asarray(z[k], np.float64) for k in z.files}


def wavelengths() -> np.ndarray:
    return _data()["wavelength_nm"]


@cache
def _absorbers() -> np.ndarray:
    """(6, L) per-wavelength coefficients in 1/m: baseline, eumelanin, pheomelanin, HbO2 blood, Hb blood,
    dermal reduced scattering (Jacques's numbers in cm^-1, times 100)."""
    d = _data()
    nm = d["wavelength_nm"]
    base = 0.244 + 85.3 * np.exp(-(nm - 154.0) / 66.2)
    eu = 6.6e11 * nm**-3.33
    pheo = 2.9e15 * nm**-4.75
    k = 2.303 * HB_G_PER_L / HB_MOLAR_MASS
    oxy, deoxy = k * d["eps_hbo2"], k * d["eps_hb"]
    musp = 2e12 * nm**-4.0 + 2e5 * nm**-1.5
    return np.stack([base, eu, pheo, oxy, deoxy, musp]) * 100.0


def reflectance(params) -> np.ndarray:
    """Diffuse reflectance spectra (n, L) of skin values ``params`` (n, 6) or a ``Skin``."""
    p = np.atleast_2d(params.as_array() if isinstance(params, Skin) else np.asarray(params, np.float64))
    base, eu, pheo, oxy, deoxy, musp = _absorbers()
    mel, eum, blood, sat, epi_mm, scat = (p[:, i : i + 1] for i in range(6))
    mua_epi = mel * (eum * eu + (1.0 - eum) * pheo) + (1.0 - mel) * base
    mua_derm = blood * (sat * oxy + (1.0 - sat) * deoxy) + (1.0 - blood) * base
    sp = scat * musp
    a = sp / (sp + mua_derm)
    s = np.sqrt(3.0 * (1.0 - a))
    rd = 0.5 * a * (1.0 + np.exp(-4.0 / 3.0 * s)) * np.exp(-s)
    tau = mua_epi * epi_mm * 1e-3  # optical depth of the epidermis
    t_out = np.einsum("m,nlm->nl", _MU_W, np.exp(-tau[..., None] / _MU))
    return np.exp(-tau) * t_out * rd


def xyz(spectra: np.ndarray) -> np.ndarray:
    """CIE XYZ (n, 3) under D65 of reflectance spectra (n, L), Y = 1 for a perfect white."""
    d = _data()
    w = d["d65"][:, None] * d["xyz"]
    return np.asarray(spectra, np.float64) @ w / w[:, 1].sum()


def _white() -> np.ndarray:
    return xyz(np.ones((1, len(wavelengths()))))[0]


def xyz_to_lab(x: np.ndarray) -> np.ndarray:
    t = np.asarray(x, np.float64) / _white()
    f = np.where(t > (6 / 29) ** 3, np.cbrt(t), t / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def lab(params) -> np.ndarray:
    """CIELAB (n, 3), D65, of skin values (n, 6) or one ``Skin`` (then (3,))."""
    out = xyz_to_lab(xyz(reflectance(params)))
    return out[0] if isinstance(params, Skin) else out


def delta_e(a, b) -> np.ndarray:
    """CIEDE2000 colour difference between Lab colours (..., 3)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    L1, a1, b1 = a[..., 0], a[..., 1], a[..., 2]
    L2, a2, b2 = b[..., 0], b[..., 1], b[..., 2]
    c1, c2 = np.hypot(a1, b1), np.hypot(a2, b2)
    cm = 0.5 * (c1 + c2)
    g = 0.5 * (1 - np.sqrt(cm**7 / (cm**7 + 25.0**7)))
    a1p, a2p = (1 + g) * a1, (1 + g) * a2
    c1p, c2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1 = np.degrees(np.arctan2(b1, a1p)) % 360
    h2 = np.degrees(np.arctan2(b2, a2p)) % 360
    dl, dc = L2 - L1, c2p - c1p
    dh = h2 - h1
    dh = np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh))
    dh = np.where(c1p * c2p == 0, 0.0, dh)
    dH = 2 * np.sqrt(c1p * c2p) * np.sin(np.radians(dh / 2))
    lm, cmp_ = 0.5 * (L1 + L2), 0.5 * (c1p + c2p)
    hs = h1 + h2
    hm = np.where(np.abs(h1 - h2) > 180, np.where(hs < 360, hs + 360, hs - 360), hs) / 2
    hm = np.where(c1p * c2p == 0, hs, hm)
    t = (
        1
        - 0.17 * np.cos(np.radians(hm - 30))
        + 0.24 * np.cos(np.radians(2 * hm))
        + 0.32 * np.cos(np.radians(3 * hm + 6))
        - 0.20 * np.cos(np.radians(4 * hm - 63))
    )
    sl = 1 + 0.015 * (lm - 50) ** 2 / np.sqrt(20 + (lm - 50) ** 2)
    sc = 1 + 0.045 * cmp_
    sh = 1 + 0.015 * cmp_ * t
    rt = -2 * np.sqrt(cmp_**7 / (cmp_**7 + 25.0**7)) * np.sin(np.radians(60 * np.exp(-(((hm - 275) / 25) ** 2))))
    return np.sqrt((dl / sl) ** 2 + (dc / sc) ** 2 + (dH / sh) ** 2 + rt * (dc / sc) * (dH / sh))


def lab_to_srgb(lab_) -> np.ndarray:
    """Display sRGB 0..1 of Lab (D65)."""
    lab_ = np.asarray(lab_, np.float64)
    fy = (lab_[..., 0] + 16) / 116
    f = np.stack([fy + lab_[..., 1] / 500, fy, fy - lab_[..., 2] / 200], -1)
    t = np.where(f > 6 / 29, f**3, 3 * (6 / 29) ** 2 * (f - 4 / 29)) * _white()
    m = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
    rgb = np.clip(t @ m.T, 0, 1)
    return np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)


# ------------------------------------------------------------------------------------------ eyedropper
_MEL = np.geomspace(RANGES["melanin"][0], RANGES["melanin"][1], 160)
_EU = np.linspace(0.0, 1.0, 51)


@cache
def _grid(blood: float, oxygenation: float, epidermis_mm: float) -> np.ndarray:
    m, e = np.meshgrid(_MEL, _EU, indexing="ij")
    p = np.stack(
        [
            m.ravel(),
            e.ravel(),
            np.full(m.size, blood),
            np.full(m.size, oxygenation),
            np.full(m.size, epidermis_mm),
            np.ones(m.size),
        ],
        1,
    )
    return lab(p).reshape(len(_MEL), len(_EU), 3)


def melanin_from_lab(target, base: Skin | None = None) -> tuple[Skin, float]:
    """The melanin pair whose skin (other values from ``base``) looks closest to Lab ``target``, and the
    CIEDE2000 difference left (large when the colour is not a skin colour at all)."""
    base = base or Skin()
    g = _grid(base.blood, base.oxygenation, base.epidermis_mm)
    i, j = np.unravel_index(np.argmin(delta_e(g, np.asarray(target, np.float64))), g.shape[:2])
    # refine on a fine local grid (log melanin, eumelanin), twice
    lm, eu = np.log(_MEL[i]), _EU[j]
    dm, de = np.log(_MEL[1] / _MEL[0]), _EU[1] - _EU[0]
    for _ in range(3):
        mm, ee = np.meshgrid(lm + np.linspace(-dm, dm, 9), np.clip(eu + np.linspace(-de, de, 9), 0, 1), indexing="ij")
        mm = np.clip(mm, np.log(RANGES["melanin"][0]), np.log(RANGES["melanin"][1]))
        p = np.tile(base.as_array(), (mm.size, 1))
        p[:, 0], p[:, 1] = np.exp(mm.ravel()), ee.ravel()
        d = delta_e(lab(p), np.asarray(target, np.float64))
        k = int(np.argmin(d))
        lm, eu = float(np.log(p[k, 0])), float(p[k, 1])
        dm, de = dm / 4, de / 4
    out = base.with_(melanin=float(np.exp(lm)), eumelanin=float(eu))
    return out, float(delta_e(lab(out), target))
