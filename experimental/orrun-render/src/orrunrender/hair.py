"""Hair: the near-field microfacet hair BSDF that shades strands (``orrunrender.strands``, phase FR8).

Geometry lives in ``orrunrender.strands``: fibres are curves the renderer hits directly, and every hit knows
where across the fibre it landed (the offset ``h`` the near-field BSDF needs) and the curve's tangent there.
Hair splats (capsule Gaussians) are gone: splats are import and export only (owner, 2026-12-14).

Shading is the microfacet hair model of Huang, Hullin and Hanika, "A Microfacet-based Hair Scattering
Model" (EGSR 2022), ported for circular fibres from Cycles' ``bsdf_principled_hair_huang.h`` (Apache-2.0):
the R lobe by Simpson integration over the visible part of the fibre, TT and TRT by combined Monte Carlo and
Simpson integration, everything after TRT as a geometric series, and sampling that picks a lobe by its
energy (sample weight = throughput, pdf 1 for MIS, as Cycles does). Cycles corrects each rough interface for
the energy GGX loses to multiple scattering with its own precomputed GGX glass albedo tables; ours are
computed the same way by ``scripts/hair_energy_table.py`` into ``orrunrender/data/hair_energy.npz``.

Where this departs from Cycles (each measured; see the README and tests/test_hair.py): microfacet samples
must leave on the correct side of their mesonormal (Cycles' white hair gains up to 7%); the TRRT+ tail is
evaluated with the sampler's own path weight; every lobe is weighted by the fibre's projected width, not
the tilted mesonormal's; the integral over the fibre runs over gamma with jittered strata, not fixed Simpson
nodes in h; and both evaluation and sampling use only the part of the fibre whose scales face the light.

Pigment: a strand's ``hair`` row is (melanin, redness, roughness, radial roughness, cuticle tilt in degrees).
Absorption per unit fibre radius follows Cycles' Principled Hair melanin mapping (the hair thread's preview
uses the same numbers). ``roughness`` is the microfacet roughness of the Huang model; the model has no
separate azimuthal roughness, so the fourth column is kept but unused. The spectral renderer turns the RGB
absorption coefficients of each pigment into a power law in wavelength fitted through them (melanin
absorption falls off roughly as a power of wavelength).
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np


HAIR_IOR = 1.55
# Cycles' Principled Hair melanin absorption per unit radius (eumelanin, pheomelanin), linear Rec.709
EUMELANIN = np.array([0.506, 0.841, 1.653])
PHEOMELANIN = np.array([0.343, 0.733, 1.924])
RGB_NM = np.array([625.0, 535.0, 445.0])  # where each RGB coefficient is taken to sit (same as skin's preview)
HAIR_COLUMNS = ("melanin", "redness", "roughness", "radial_roughness", "tilt_deg")
E_RES = 32  # energy table: sqrt(roughness) x cos(incidence), entering and leaving
DATA = Path(__file__).with_name("data")
PI = math.pi


def pigments(hair: np.ndarray) -> np.ndarray:
    """(n, 2) eumelanin and pheomelanin amounts from (melanin, redness) rows, as Cycles maps them."""
    hair = np.asarray(hair, np.float64).reshape(-1, len(HAIR_COLUMNS))
    qty = -np.log(np.maximum(1.0 - hair[:, 0], 1.0e-4))
    return np.column_stack([qty * (1.0 - hair[:, 1]), qty * hair[:, 1]])


def sigma_rgb(hair: np.ndarray) -> np.ndarray:
    """(n, 3) absorption per unit radius."""
    p = pigments(hair)
    return p[:, :1] * EUMELANIN + p[:, 1:] * PHEOMELANIN


def power_law(coef: np.ndarray) -> tuple[float, float]:
    """(a, k) with coef ~ a * (nm / 560) ** -k through the three RGB coefficients (least squares in log-log)."""
    x = np.log(RGB_NM / 560.0)
    y = np.log(coef)
    k, la = np.polyfit(x, y, 1)
    return float(math.exp(la)), float(-k)


EU_LAW = power_law(EUMELANIN)
PHEO_LAW = power_law(PHEOMELANIN)


@lru_cache(maxsize=1)
def energy_table() -> np.ndarray:
    """(2, E_RES, E_RES) float32: 1 / directional albedo of a rough GGX dielectric interface (reflection
    plus transmission), [0] entering (eta = HAIR_IOR), [1] leaving (eta = 1 / HAIR_IOR); index 1 is
    sqrt(roughness) in [0, 1], index 2 is the cosine of incidence in [0, 1]."""
    with np.load(DATA / "hair_energy.npz") as z:
        return np.asarray(z["inv_albedo"], np.float32)


def glass_albedo(eta: float, alpha: float, mu: np.ndarray, n: int = 1 << 16, seed: int = 0) -> np.ndarray:
    """Directional albedo (reflection + transmission) of a rough GGX dielectric interface for cosines ``mu``
    by Monte Carlo over visible normals (Heitz 2018), height-correlated masking-shadowing as in Cycles."""
    rng = np.random.default_rng(seed)
    mu = np.clip(np.asarray(mu, np.float64), 1.0e-4, 1.0)
    out = np.empty(len(mu))
    a = max(alpha, 1.0e-4)
    a2 = a * a
    u = (np.arange(n) + rng.random(n)) / n
    v = rng.permutation((np.arange(n) + rng.random(n)) / n)

    def lam(c):
        c2 = np.clip(c * c, 1.0e-12, 1.0)
        return 0.5 * (np.sqrt(1.0 + a2 * np.maximum(1.0 / c2 - 1.0, 0.0)) - 1.0)

    for j, m in enumerate(mu):
        wi = np.array([math.sqrt(1.0 - m * m), 0.0, m])
        vh = np.array([a * wi[0], a * wi[1], wi[2]])
        vh /= np.linalg.norm(vh)
        t1 = np.array([-vh[1], vh[0], 0.0])
        t1 = t1 / np.linalg.norm(t1) if np.linalg.norm(t1) > 0 else np.array([1.0, 0.0, 0.0])
        t2 = np.cross(vh, t1)
        r = np.sqrt(u)
        phi = 2.0 * PI * v
        p1, p2 = r * np.cos(phi), r * np.sin(phi)
        s = 0.5 * (1.0 + vh[2])
        p2 = (1.0 - s) * np.sqrt(np.maximum(0.0, 1.0 - p1 * p1)) + s * p2
        p3 = np.sqrt(np.maximum(0.0, 1.0 - p1 * p1 - p2 * p2))
        nh = p1[:, None] * t1 + p2[:, None] * t2 + p3[:, None] * vh
        h = np.column_stack([a * nh[:, 0], a * nh[:, 1], np.maximum(nh[:, 2], 1.0e-7)])
        h /= np.linalg.norm(h, axis=1, keepdims=True)
        c = h @ wi
        g = eta * eta - 1.0 + c * c
        tir = g <= 0.0
        gs = np.sqrt(np.maximum(g, 0.0))
        A = (gs - c) / (gs + c)
        B = (c * (gs + c) - 1.0) / (c * (gs - c) + 1.0)
        F = np.where(tir, 1.0, 0.5 * A * A * (1.0 + B * B))
        wr = 2.0 * c[:, None] * h - wi
        li = lam(m)
        gr = np.where(wr[:, 2] > 0.0, (1.0 + li) / (1.0 + li + lam(wr[:, 2])), 0.0)
        ct = -np.sqrt(np.maximum(g, 0.0)) / eta  # cos of the refracted ray to h (negative: below)
        wt = (c / eta + ct)[:, None] * h - wi / eta
        gt = np.where((wt[:, 2] < 0.0) & ~tir, (1.0 + li) / (1.0 + li + lam(wt[:, 2])), 0.0)
        out[j] = np.mean(F * gr + (1.0 - F) * gt)
    return out


