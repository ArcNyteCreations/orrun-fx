"""OpenPBR Surface 1.1 (Academy Software Foundation) as Orrastra Render's material schema.

OpenPBR is the industry's shared surface model (MaterialX ``open_pbr_surface``, Substance 3D 12.1, Houdini, Arnold,
Blender's exporters). The schema (``OpenPBR``, MaterialX reading and writing) lives in
``orrunfx.look.openpbr`` and is re-exported here; this module maps it onto the renderer's material (``to_material``: a ``scene.Material`` with the
Principled node, which carries OpenPBR's extra lobes: anisotropy, thin film, EON rough diffuse, coat darkening and
roughening, dispersion) and maps a renderer material back (``from_material``).

Sources (the math is reimplemented in ``slang/principled.slang``, nothing copied):

* OpenPBR Surface specification v1.1.2 (2026-10-28), https://academysoftwarefoundation.github.io/OpenPBR
* its reference node definition and example materials (Apache-2.0); the measured examples are the validation set
  (``tests/test_openpbr.py`` loads them all).

What maps loosely (named in ``MAPPING_NOTES``): OpenPBR keeps transmission colour and depth and the subsurface
colour apart from the base colour, while the renderer takes the base colour for all three; the coat and fuzz do
not dim emission; geometry normals other than the shading normal are not read.
"""

from __future__ import annotations

from orrunfx.look.openpbr import (  # noqa: F401  (the schema, re-exported)
    INPUTS,
    NITS_PER_UNIT,
    VERSION,
    Color,
    MtlxMaterial,
    OpenPBR,
    read_mtlx,
    with_inputs,
    write_mtlx,
)

from .principled import Principled
from .scene import Material

MAPPING_NOTES = {
    "transmission_color": "the renderer tints transmission by the base colour; a non-white transmission_color "
                          "replaces the base colour when transmission_weight is 1",
    "transmission_depth": "volumetric absorption inside glass is not read (surface tint only)",
    "transmission_scatter": "not read",
    "subsurface_color": "replaces the base colour when subsurface_weight is 1",
    "subsurface_scatter_anisotropy": "not read (the walk scatters evenly)",
    "geometry_coat_normal": "not read",
    "geometry_coat_tangent": "not read",
    "emission": "not dimmed by coat or fuzz",
}



def _mul(a: Color, b: Color | float) -> Color:
    if isinstance(b, (int, float)):
        return (a[0] * b, a[1] * b, a[2] * b)
    return (a[0] * b[0], a[1] * b[1], a[2] * b[2])


def to_material(o: OpenPBR, subsurface_ior: float = 1.4) -> Material:
    """The renderer's material for an OpenPBR surface (lengths in the renderer's units, which the scene sets; OpenPBR
    assumes centimetres unless told otherwise)."""
    base = _mul(o.base_color, o.base_weight)
    if o.transmission_weight >= 1.0 and o.transmission_color != (1.0, 1.0, 1.0):
        base = o.transmission_color
    if o.subsurface_weight >= 1.0:
        base = o.subsurface_color
    p = Principled(
        metallic=o.base_metalness, roughness=o.specular_roughness, ior=o.specular_ior,
        specular_ior_level=0.5 * o.specular_weight, specular_tint=tuple(o.specular_color),
        transmission_weight=o.transmission_weight, coat_weight=o.coat_weight, coat_roughness=o.coat_roughness,
        coat_ior=o.coat_ior, coat_tint=tuple(o.coat_color), sheen_weight=o.fuzz_weight,
        sheen_roughness=o.fuzz_roughness, sheen_tint=tuple(o.fuzz_color), thin_walled=bool(o.geometry_thin_walled),
        diffuse_roughness=o.base_diffuse_roughness, anisotropy=o.specular_roughness_anisotropy,
        coat_anisotropy=o.coat_roughness_anisotropy, anisotropy_axis=tuple(o.tangent_axis),
        coat_darkening=o.coat_darkening, thin_film_weight=o.thin_film_weight,
        thin_film_thickness=o.thin_film_thickness, thin_film_ior=o.thin_film_ior,
        dispersion_scale=o.transmission_dispersion_scale, dispersion_abbe=o.transmission_dispersion_abbe_number,
        openpbr=True)
    emission = _mul(o.emission_color, o.emission_luminance / NITS_PER_UNIT)
    radius = _mul(o.subsurface_radius_scale, o.subsurface_radius)
    return Material(albedo=tuple(float(x) for x in base), emission=emission, subsurface=o.subsurface_weight,
                    subsurface_radius=radius, subsurface_ior=subsurface_ior, name=o.name, bsdf=p,
                    opacity=float(o.geometry_opacity))


def from_material(m: Material) -> OpenPBR:
    """An OpenPBR surface for a renderer material (a material without the Principled node is a rough diffuse)."""
    b = m.bsdf or Principled(roughness=1.0, specular_ior_level=0.0)
    lum = max(m.emission)
    ecol = tuple(c / lum for c in m.emission) if lum > 0 else (1.0, 1.0, 1.0)
    r = m.subsurface_radius
    rmax = max(r) if max(r) > 0 else 1.0
    return OpenPBR(
        base_color=tuple(m.albedo), base_metalness=b.metallic, base_diffuse_roughness=b.diffuse_roughness,
        specular_weight=2.0 * b.specular_ior_level, specular_color=tuple(b.specular_tint),
        specular_roughness=b.roughness, specular_ior=b.ior, specular_roughness_anisotropy=b.anisotropy,
        transmission_weight=b.transmission_weight, transmission_dispersion_scale=b.dispersion_scale,
        transmission_dispersion_abbe_number=b.dispersion_abbe, subsurface_weight=m.subsurface,
        subsurface_color=tuple(m.albedo), subsurface_radius=rmax, subsurface_radius_scale=tuple(x / rmax for x in r),
        fuzz_weight=b.sheen_weight, fuzz_color=tuple(b.sheen_tint), fuzz_roughness=b.sheen_roughness,
        coat_weight=b.coat_weight, coat_color=tuple(b.coat_tint), coat_roughness=b.coat_roughness,
        coat_roughness_anisotropy=b.coat_anisotropy, coat_ior=b.coat_ior,
        coat_darkening=b.coat_darkening if b.openpbr else 0.0, thin_film_weight=b.thin_film_weight,
        thin_film_thickness=b.thin_film_thickness, thin_film_ior=b.thin_film_ior,
        emission_luminance=lum * NITS_PER_UNIT, emission_color=ecol, geometry_opacity=float(m.opacity),
        geometry_thin_walled=bool(b.thin_walled), tangent_axis=tuple(b.anisotropy_axis), name=m.name)


# ------------------------------------------------------------------------------------------------- MaterialX
