"""Principled BSDF (v2, Blender 4 and later), ported from Cycles so a material looks the same in Orrun
Render and in Cycles.

Source: Cycles ``kernel/svm/closure.h`` (the Principled node), ``kernel/closure/bsdf_microfacet.h``,
``bsdf_sheen.h``, ``bsdf_util.h`` (Blender Foundation; Apache-2.0 / BSD-3-Clause), and Cycles'
precomputed albedo tables (``scene/shader.tables``, Apache-2.0) converted by
``scripts/principled_tables.py`` into ``data/principled_tables.npz``.

The node becomes the same weighted sum of closures Cycles builds, top to bottom:

* sheen (Zeltner et al. 2022 microfibre LTC), then the coat (GGX dielectric with a tint), each dimming
  the layers below by its albedo;
* metal (GGX, F82-tint Fresnel) by ``metallic``;
* glass (GGX reflection + refraction, generalized Schlick Fresnel) by ``transmission_weight``;
* the dielectric specular layer (GGX, IOR and ``specular_ior_level``), dimming what lies under it;
* subsurface (``subsurface_weight``; handed to the renderer's random walk) and Lambert diffuse.

Every GGX lobe has Cycles' multiple-scattering energy compensation (Turquin 2019 scale plus the
Kulla-Conty Fresnel darkening). Light sampling evaluates all closures; BSDF sampling picks one closure by
its sample weight and combines the others' pdfs, as Cycles does. Colours are 4-vectors: three RGB
channels plus their mean (so a mean over four equals Cycles' mean over RGB), or four hero wavelengths in
the spectral kernel (``slang/principled.slang``; this module keeps the tables and the CPU parts).

OpenPBR additions (``openpbr.py`` maps OpenPBR Surface 1.1 onto this node): anisotropic GGX on every
microfacet lobe (OpenPBR's roughness/anisotropy to alpha_t, alpha_b mapping, tangent from ``anisotropy_axis``),
thin-film iridescence on the metal, glass and specular Fresnel (Belcour and Barla 2017; exact Airy sums per
hero wavelength in the spectral kernel), the energy-preserving Oren-Nayar diffuse (EON, OpenPBR's
``base_diffuse_roughness``), OpenPBR's coat darkening and coat roughening of the base (``coat_darkening``; 0 =
Cycles' coat), and glass dispersion (Cauchy from the Abbe number; spectral kernel only, the path keeps the
hero wavelength after a dispersive refraction). All default to off, so a plain Principled node renders as it
did.

Not ported (yet): coat/sheen normals, emission dimmed by coat and sheen, transmission colour/depth and
subsurface colour apart from the base colour (OpenPBR has them separate).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np


DATA = Path(__file__).with_name("data")

RES = 32  # every Cycles table is 32 along each axis
VALID_H = True  # Cycles' CLOSURE_WEIGHT_CUTOFF

# offsets into the one flat table array (same packing as Cycles' lookup_table)
_ORDER = (("ggx_E", 1024), ("ggx_Eavg", 32), ("ggx_glass_E", 32768), ("ggx_glass_Eavg", 1024),
          ("ggx_glass_inv_E", 32768), ("ggx_glass_inv_Eavg", 1024), ("ggx_gen_schlick_ior_s", 32768),
          ("ggx_gen_schlick_s", 32768), ("sheen_ltc", 3072))
_OFF = {}
_o = 0
for _name, _n in _ORDER:
    _OFF[_name] = _o
    _o += _n


@lru_cache(maxsize=1)
def tables() -> np.ndarray:
    """Cycles' BSDF tables packed into one float32 array (offsets OFF_*)."""
    z = np.load(DATA / "principled_tables.npz")
    return np.concatenate([z[name].astype(np.float32) for name, _ in _ORDER])


@dataclass(frozen=True)
class Principled:
    """The Principled BSDF's inputs, Blender's names and defaults (``orrunfx.look.Material`` maps 1:1).
    ``base_color`` lives on the renderer's ``Material.albedo`` (or the splat's colour)."""

    metallic: float = 0.0
    roughness: float = 0.5
    ior: float = 1.5
    specular_ior_level: float = 0.5
    specular_tint: tuple[float, float, float] = (1.0, 1.0, 1.0)
    transmission_weight: float = 0.0
    # absorption inside a transmissive solid, RGB per scene unit (Beer-Lambert; OpenPBR transmission_color at
    # transmission_depth: -ln(colour) / depth). Film mode; 0 = clear
    absorption: tuple[float, float, float] = (0.0, 0.0, 0.0)
    coat_weight: float = 0.0
    coat_roughness: float = 0.03
    coat_ior: float = 1.5
    coat_tint: tuple[float, float, float] = (1.0, 1.0, 1.0)
    sheen_weight: float = 0.0
    sheen_roughness: float = 0.5
    sheen_tint: tuple[float, float, float] = (1.0, 1.0, 1.0)
    # OpenPBR thin_walled: the surface is a thin shell (a nail plate, a film of water, a soap bubble). Light it
    # transmits goes straight through, unbent, and shadow rays pass it too, weighted by transmission x (1 - Fresnel)
    # x base colour, so what lies under it gets direct light. Film mode only.
    thin_walled: bool = False
    # --- OpenPBR additions (defaults = off, the node as Cycles has it) -------------------------------------------
    # base_diffuse_roughness: EON (energy-preserving Oren-Nayar), 0 = Lambert
    diffuse_roughness: float = 0.0
    # specular_roughness_anisotropy and coat_roughness_anisotropy in [0, 1): alpha_t = r^2 sqrt(2 / (1 + (1-a)^2)),
    # alpha_b = (1 - a) alpha_t; the tangent is ``anisotropy_axis`` (world) projected on the surface
    anisotropy: float = 0.0
    coat_anisotropy: float = 0.0
    anisotropy_axis: tuple[float, float, float] = (1.0, 0.0, 0.0)
    # OpenPBR coat_darkening: 1 = the physical darkening of the base by light the coat reflects back down (and the
    # coat roughening the base), 0 = Cycles' coat (base albedo kept)
    coat_darkening: float = 0.0
    # thin film on the base: weight, thickness in micrometres, IOR
    thin_film_weight: float = 0.0
    thin_film_thickness: float = 0.5
    thin_film_ior: float = 1.4
    # glass dispersion (spectral renders): scale 0 = none, 1 = the Abbe number as given
    dispersion_scale: float = 0.0
    dispersion_abbe: float = 20.0
    # OpenPBR semantics where they differ from Cycles: the coat roughens and (by coat_darkening) darkens the base,
    # and specular weight (2 x specular_ior_level) also scales the metal's reflection. Set by openpbr.to_principled.
    openpbr: bool = False

    def scalars(self) -> np.ndarray:
        """Packed for the kernel: (metallic, roughness, ior, spec level, transmission, coat w, coat rough,
        coat ior, sheen w, sheen rough)."""
        return np.array([self.metallic, self.roughness, self.ior, self.specular_ior_level,
                         self.transmission_weight, self.coat_weight, self.coat_roughness, self.coat_ior,
                         self.sheen_weight, self.sheen_roughness], dtype=np.float32)

    def extra(self) -> np.ndarray:
        """The OpenPBR additions packed for the kernel (PMat after ``thin``): diffuse roughness, anisotropy, coat
        anisotropy, coat darkening, thin film weight / thickness (um) / IOR, the Abbe number over the dispersion
        scale (0 = no dispersion), the anisotropy axis and the OpenPBR flag."""
        vd = self.dispersion_abbe / self.dispersion_scale if self.dispersion_scale > 0 else 0.0
        ax = np.asarray(self.anisotropy_axis, np.float64)
        ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
        return np.array([self.diffuse_roughness, self.anisotropy, self.coat_anisotropy, self.coat_darkening,
                         self.thin_film_weight, self.thin_film_thickness, self.thin_film_ior, vd, *ax,
                         float(self.openpbr)],
                        dtype=np.float32)


# ----------------------------------------------------------------------------------------- helpers


# --------------------------------------------------------------------------- energy (Cycles tables)


# ------------------------------------------------------------------------------------------ setup


# ------------------------------------------------------------------------------ eval and sample


def specular_eta(p: Principled) -> float:
    """The specular layer's IOR after Specular IOR Level (Cycles), which the subsurface entry also uses."""
    ior = max(p.ior, 1e-5)
    f0 = ((ior - 1.0) / (ior + 1.0)) ** 2
    if p.specular_ior_level == 0.5:
        return ior
    f0 *= 2.0 * max(p.specular_ior_level, 0.0)
    sq = min(max(f0, 0.0), 0.99) ** 0.5
    eta = (1.0 + sq) / (1.0 - sq)
    return 1.0 / eta if ior < 1.0 else eta
