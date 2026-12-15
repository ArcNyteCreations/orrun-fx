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
its sample weight and combines the others' pdfs, as Cycles does. Colours are ``wp.vec4``: three RGB
channels plus their mean (so a mean over four equals Cycles' mean over RGB), or four hero wavelengths in
the spectral kernel.

Not ported (yet): anisotropy, thin film, thin walls, dispersion, coat/sheen normals, alpha, emission
dimmed by coat and sheen, Oren-Nayar diffuse roughness.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import warp as wp

wp.set_module_options({"enable_backward": False})  # a renderer takes no gradients: no adjoint code to compile

DATA = Path(__file__).with_name("data")

PI = wp.constant(3.14159265358979)
INV_PI = wp.constant(0.318309886183791)
RES = 32  # every Cycles table is 32 along each axis
CUTOFF = wp.constant(1.0e-5)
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
OFF_E = wp.constant(_OFF["ggx_E"])
OFF_EAVG = wp.constant(_OFF["ggx_Eavg"])
OFF_GLASS_E = wp.constant(_OFF["ggx_glass_E"])
OFF_GLASS_EAVG = wp.constant(_OFF["ggx_glass_Eavg"])
OFF_GLASS_INV_E = wp.constant(_OFF["ggx_glass_inv_E"])
OFF_GLASS_INV_EAVG = wp.constant(_OFF["ggx_glass_inv_Eavg"])
OFF_S_IOR = wp.constant(_OFF["ggx_gen_schlick_ior_s"])
OFF_S = wp.constant(_OFF["ggx_gen_schlick_s"])
OFF_SHEEN = wp.constant(_OFF["sheen_ltc"])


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
    coat_weight: float = 0.0
    coat_roughness: float = 0.03
    coat_ior: float = 1.5
    coat_tint: tuple[float, float, float] = (1.0, 1.0, 1.0)
    sheen_weight: float = 0.0
    sheen_roughness: float = 0.5
    sheen_tint: tuple[float, float, float] = (1.0, 1.0, 1.0)

    def scalars(self) -> np.ndarray:
        """Packed for the kernel: (metallic, roughness, ior, spec level, transmission, coat w, coat rough,
        coat ior, sheen w, sheen rough)."""
        return np.array([self.metallic, self.roughness, self.ior, self.specular_ior_level,
                         self.transmission_weight, self.coat_weight, self.coat_roughness, self.coat_ior,
                         self.sheen_weight, self.sheen_roughness], dtype=np.float32)


@wp.struct
class PMat:
    """One Principled material for the kernel (colours as four channels, see the module docstring)."""

    metallic: float
    roughness: float
    ior: float
    spec_level: float
    transmission: float
    coat_w: float
    coat_rough: float
    coat_ior: float
    sheen_w: float
    sheen_rough: float


@wp.struct
class Closures:
    """The closures of one shading point (weights include everything Cycles folds into them)."""

    n: wp.vec3
    wi: wp.vec3
    # weights and sample weights per closure: sheen, coat, metal, glass, specular, diffuse, subsurface
    w_sheen: wp.vec4
    w_coat: wp.vec4
    w_metal: wp.vec4
    w_glass: wp.vec4
    w_spec: wp.vec4
    w_diff: wp.vec4
    w_sss: wp.vec4  # the subsurface closure's weight without the base colour (the walk makes the colour)
    s_sheen: float
    s_coat: float
    s_metal: float
    s_glass: float
    s_spec: float
    s_diff: float
    s_sss: float
    # sheen LTC
    sh_t: wp.vec3
    sh_b: wp.vec3
    sh_a: float
    sh_bb: float
    # GGX lobes: alpha, eta, energy scale, Fresnel data
    coat_alpha: float
    coat_eta: float
    coat_es: float
    metal_alpha: float
    metal_f0: wp.vec4
    metal_b: wp.vec4
    metal_es: float
    glass_alpha: float
    glass_eta: float
    glass_f0: wp.vec4
    glass_tt: wp.vec4  # transmission tint
    glass_es: float
    spec_alpha: float
    spec_eta: float
    spec_f0: wp.vec4
    spec_es: float
    # colour passes (Cycles' surface_shader_diffuse / _glossy / _transmission: closure weight x albedo)
    col_d: wp.vec4  # diffuse, sheen, subsurface
    col_g: wp.vec4  # coat, metal, specular, glass reflection
    col_t: wp.vec4  # glass refraction


@wp.struct
class BsdfEval:
    f: wp.vec4  # BSDF x cosine, summed over closures and their weights
    pdf: float  # combined pdf (sample-weighted mean of the closures' pdfs)
    f_d: wp.vec4  # the diffuse closures' part of f (diffuse, sheen), for the render passes
    f_g: wp.vec4  # the glossy part (coat, metal, specular; glass when wo is on the reflection side)


@wp.struct
class BsdfSample:
    wo: wp.vec3
    w: wp.vec4  # throughput multiplier eval / pdf
    pdf: float  # pdf for MIS (1e6 for a perfectly smooth lobe, as Cycles)
    ok: int
    refract: int
    sss: int  # 1: the subsurface closure was picked (the caller runs its random walk)
    pd: wp.vec4  # share of w that is diffuse / glossy (the rest is transmission), Cycles'
    pg: wp.vec4  # bsdf_eval_pass_diffuse_weight / _glossy_weight for the light passes


# ----------------------------------------------------------------------------------------- helpers
@wp.func
def avg4(v: wp.vec4) -> float:
    return (v[0] + v[1] + v[2] + v[3]) * 0.25


@wp.func
def max4(v: wp.vec4) -> float:
    return wp.max(wp.max(v[0], v[1]), wp.max(v[2], v[3]))


@wp.func
def c4(c: wp.vec3) -> wp.vec4:
    """An RGB colour as four channels: RGB and their mean."""
    return wp.vec4(c[0], c[1], c[2], (c[0] + c[1] + c[2]) / 3.0)


@wp.func
def mix4(a: wp.vec4, b: wp.vec4, t: float) -> wp.vec4:
    return a * (1.0 - t) + b * t


@wp.func
def clamp4(v: wp.vec4, lo: wp.vec4, hi: wp.vec4) -> wp.vec4:
    return wp.vec4(wp.clamp(v[0], lo[0], hi[0]), wp.clamp(v[1], lo[1], hi[1]), wp.clamp(v[2], lo[2], hi[2]),
                   wp.clamp(v[3], lo[3], hi[3]))


@wp.func
def sat(x: float) -> float:
    return wp.clamp(x, 0.0, 1.0)


@wp.func
def sat4(v: wp.vec4) -> wp.vec4:
    return clamp4(v, wp.vec4(0.0), wp.vec4(1.0))


@wp.func
def div4(a: wp.vec4, b: wp.vec4) -> wp.vec4:
    return wp.vec4(a[0] / b[0], a[1] / b[1], a[2] / b[2], a[3] / b[3])


@wp.func
def sdiv(a: float, b: float) -> float:
    if b == 0.0:
        return 0.0
    return a / b


@wp.func
def safe_div4(a: wp.vec4, b: wp.vec4) -> wp.vec4:
    """a / b per channel, 0 where b is 0 (Cycles' safe_divide)."""
    return wp.vec4(sdiv(a[0], b[0]), sdiv(a[1], b[1]), sdiv(a[2], b[2]), sdiv(a[3], b[3]))


@wp.func
def lut1(tab: wp.array(dtype=float), x: float, offset: int, size: int) -> float:
    x = sat(x) * float(size - 1)
    i = wp.min(int(x), size - 1)
    ni = wp.min(i + 1, size - 1)
    t = x - float(i)
    return (1.0 - t) * tab[offset + i] + t * tab[offset + ni]


@wp.func
def lut2(tab: wp.array(dtype=float), x: float, y: float, offset: int, xs: int, ys: int) -> float:
    y = sat(y) * float(ys - 1)
    i = wp.min(int(y), ys - 1)
    ni = wp.min(i + 1, ys - 1)
    t = y - float(i)
    return (1.0 - t) * lut1(tab, x, offset + xs * i, xs) + t * lut1(tab, x, offset + xs * ni, xs)


@wp.func
def lut3(tab: wp.array(dtype=float), x: float, y: float, z: float, offset: int) -> float:
    z = sat(z) * float(RES - 1)
    i = wp.min(int(z), RES - 1)
    ni = wp.min(i + 1, RES - 1)
    t = z - float(i)
    return ((1.0 - t) * lut2(tab, x, y, offset + RES * RES * i, RES, RES)
            + t * lut2(tab, x, y, offset + RES * RES * ni, RES, RES))


@wp.func
def ior_z(ior: float) -> float:
    return wp.sqrt(wp.abs((ior - 1.0) / (ior + 1.0)))


@wp.func
def mu_y(mu: float) -> float:
    return wp.sqrt(wp.max(mu, 0.0))


@wp.func
def f0_from_ior(ior: float) -> float:
    r = (ior - 1.0) / (ior + 1.0)
    return r * r


@wp.func
def ior_from_f0(f0: float) -> float:
    s = wp.sqrt(wp.clamp(f0, 0.0, 0.99))
    return (1.0 + s) / (1.0 - s)


@wp.func
def fresnel_dielectric(cos_i: float, eta: float) -> wp.vec2:
    """Unpolarised dielectric Fresnel and the signed refracted cosine (Cycles' fresnel_dielectric)."""
    e2 = eta * eta - (1.0 - cos_i * cos_i)
    if e2 <= 0.0:
        return wp.vec2(1.0, 0.0)
    ci = wp.abs(cos_i)
    ct = -wp.sqrt(e2) / eta
    rs = (ci + eta * ct) / (ci - eta * ct)
    rp = (ct + eta * ci) / (eta * ci - ct)
    return wp.vec2(0.5 * (rs * rs + rp * rp), ct)


@wp.func
def fresnel_dielectric_fss(eta: float) -> float:
    if eta < 1.0:
        return 0.997118 + eta * (0.1014 - eta * (0.965241 + eta * 0.130607))
    return (eta - 1.0) / (4.08567 + 1.00071 * eta)


@wp.func
def f82(cos_i: float, f0: wp.vec4, b: wp.vec4) -> wp.vec4:
    s = sat(1.0 - cos_i)
    s5 = s * s * s * s * s
    fs = mix4(f0, wp.vec4(1.0), s5)
    return sat4(fs - b * (cos_i * s5 * s))


@wp.func
def f82_tint_b(f0: wp.vec4, tint: wp.vec4) -> wp.vec4:
    f = 6.0 / 7.0
    f5 = f * f * f * f * f
    fs = mix4(f0, wp.vec4(1.0), f5)
    return wp.cw_mul(fs * (7.0 / (f5 * f)), wp.vec4(1.0) - tint)


@wp.func
def gen_schlick(f0: wp.vec4, eta: float, cos_i: float) -> wp.vec4:
    """Generalized Schlick with exponent < 0: the real dielectric curve remapped onto F0..1 (Principled)."""
    fr = fresnel_dielectric(cos_i, eta)[0]
    f0r = f0_from_ior(eta)
    s = sat((fr - f0r) / (1.0 - f0r))
    return mix4(f0, wp.vec4(1.0), s)


@wp.func
def ggx_lambda(a2: float, cos_n: float) -> float:
    t = a2 * wp.max(1.0 / (cos_n * cos_n) - 1.0, 0.0)
    return 0.5 * (wp.sqrt(1.0 + t) - 1.0)


@wp.func
def ggx_d(a2: float, cos_nh: float) -> float:
    c2 = wp.min(cos_nh * cos_nh, 1.0)
    d = (1.0 - c2) + a2 * c2
    return a2 / (PI * d * d)


@wp.func
def onb_x(n: wp.vec3) -> wp.vec3:
    """Cycles' make_orthonormals: a tangent (any frame works for the isotropic lobes)."""
    if n[0] != n[1] or n[0] != n[2]:
        return wp.normalize(wp.vec3(n[2] - n[1], n[0] - n[2], n[1] - n[0]))
    return wp.normalize(wp.vec3(n[2] - n[1], n[0] + n[2], -n[1] - n[0]))


@wp.func
def ggx_vndf(wi: wp.vec3, alpha: float, u1: float, u2: float) -> wp.vec3:
    """Heitz 2018 visible-normal sampling in the local frame (z = normal)."""
    v = wp.normalize(wp.vec3(alpha * wi[0], alpha * wi[1], wi[2]))
    lensq = v[0] * v[0] + v[1] * v[1]
    t1 = wp.vec3(1.0, 0.0, 0.0)
    if lensq > 1.0e-7:
        t1 = wp.vec3(-v[1], v[0], 0.0) / wp.sqrt(lensq)
    t2 = wp.cross(v, t1)
    # uniform disk (Shirley-Chiu concentric map, as Cycles' sample_uniform_disk)
    a = 2.0 * u1 - 1.0
    b = 2.0 * u2 - 1.0
    r = float(0.0)
    phi = float(0.0)
    if a == 0.0 and b == 0.0:
        r = 0.0
    elif a * a > b * b:
        r = a
        phi = (PI / 4.0) * (b / a)
    else:
        r = b
        phi = (PI / 2.0) - (PI / 4.0) * (a / b)
    tx = r * wp.cos(phi)
    ty = r * wp.sin(phi)
    s = 0.5 * (1.0 + v[2])
    ty = (1.0 - s) * wp.sqrt(wp.max(1.0 - tx * tx, 0.0)) + s * ty
    tz = wp.sqrt(wp.max(1.0 - tx * tx - ty * ty, 0.0))
    h = t1 * tx + t2 * ty + v * tz
    return wp.normalize(wp.vec3(alpha * h[0], alpha * h[1], wp.max(0.0, h[2])))


# --------------------------------------------------------------------------- energy (Cycles tables)
@wp.func
def energy_e(tab: wp.array(dtype=float), glass: int, alpha: float, eta: float, mu: float) -> wp.vec2:
    """(E, E_avg) of a GGX lobe: reflection only (glass == 0) or glass of relative IOR ``eta``."""
    rough = wp.sqrt(alpha)  # alpha_to_roughness_index for an isotropic lobe
    y = mu_y(mu)
    if glass == 0:
        return wp.vec2(lut2(tab, rough, y, OFF_E, RES, RES), lut1(tab, rough, OFF_EAVG, RES))
    ofs = OFF_GLASS_E
    aofs = OFF_GLASS_EAVG
    e = eta
    if e < 1.0:
        e = 1.0 / e
        ofs = OFF_GLASS_INV_E
        aofs = OFF_GLASS_INV_EAVG
    z = ior_z(e)
    return wp.vec2(lut3(tab, rough, y, z, ofs), lut2(tab, rough, z, aofs, RES, RES))


@wp.func
def preserve(tab: wp.array(dtype=float), glass: int, alpha: float, eta: float, mu: float, fss: wp.vec4,
             white_fss: int) -> wp.vec4:
    """Cycles' microfacet_ggx_preserve_energy: returns (energy_scale, darkening rgb..) packed as
    vec4(energy_scale, 0, 0, 0) when ``white_fss`` else the darkening is returned by preserve_dark."""
    ee = energy_e(tab, glass, alpha, eta, mu)
    return wp.vec4(1.0 + (1.0 - ee[0]) / ee[0], ee[0], ee[1], 0.0)


@wp.func
def darkening(es_e: wp.vec4, fss: wp.vec4) -> wp.vec4:
    """Kulla-Conty multi-bounce Fresnel darkening for an energy record from ``preserve``."""
    es = es_e[0]
    e_avg = es_e[2]
    missing = es - 1.0
    fms = div4(fss * e_avg, wp.vec4(1.0) - fss * (1.0 - e_avg))
    return (wp.vec4(1.0) + fms * missing) / es


# ------------------------------------------------------------------------------------------ setup
@wp.func
def closures_setup(m: PMat, base: wp.vec4, spec_tint: wp.vec4, coat_tint: wp.vec4, sheen_tint: wp.vec4,
                   sss_w: float, n: wp.vec3, wi: wp.vec3, backfacing: int,
                   tab: wp.array(dtype=float)) -> Closures:
    """Cycles' Principled node: the closures and their weights for view direction ``wi`` (n faces wi)."""
    c = Closures()
    c.n = n
    c.wi = wi
    one = wp.vec4(1.0)
    w = one
    cos_ni = wp.max(wp.dot(n, wi), 1.0e-6)
    roughness = sat(m.roughness)
    alpha = roughness * roughness
    clamped = clamp4(base, wp.vec4(0.0), one)
    base = wp.vec4(wp.max(base[0], 0.0), wp.max(base[1], 0.0), wp.max(base[2], 0.0), wp.max(base[3], 0.0))
    # sheen (first layer)
    if m.sheen_w > CUTOFF:
        sr = wp.clamp(m.sheen_rough, 1.0e-3, 1.0)
        b = wp.cross(n, wi)
        if wp.length_sq(b) < 1.0e-8:
            t = onb_x(n)
            b = wp.cross(n, t)
        b = wp.normalize(b)
        c.sh_b = b
        c.sh_t = wp.cross(b, n)
        ta = lut2(tab, cos_ni, sr, OFF_SHEEN, RES, RES)
        tb = lut2(tab, cos_ni, sr, OFF_SHEEN + RES * RES, RES, RES)
        alb_sh = lut2(tab, cos_ni, sr, OFF_SHEEN + 2 * RES * RES, RES, RES)
        if wp.abs(ta) >= 1.0e-5 and alb_sh >= 1.0e-5:
            c.sh_a = ta
            c.sh_bb = tb
            cw = w * m.sheen_w
            c.w_sheen = wp.cw_mul(cw, sheen_tint) * alb_sh
            c.s_sheen = wp.abs(avg4(c.w_sheen))
            c.col_d = c.col_d + c.w_sheen
            w = clamp4(w - cw * alb_sh, wp.vec4(0.0), w)
    # coat (second layer)
    if m.coat_w > CUTOFF:
        ceta = wp.max(m.coat_ior, 1.0)
        tint = coat_tint
        if tint[0] != 1.0 or tint[1] != 1.0 or tint[2] != 1.0 or tint[3] != 1.0:
            depth = ceta / wp.sqrt(ceta * ceta - (1.0 - cos_ni * cos_ni))
            tint = wp.vec4(wp.pow(tint[0], depth), wp.pow(tint[1], depth), wp.pow(tint[2], depth),
                           wp.pow(tint[3], depth))
        cr = sat(m.coat_rough)
        ca = cr * cr
        c.coat_alpha = ca
        c.coat_eta = ceta
        cw = w * m.coat_w
        s = lut3(tab, cr, mu_y(cos_ni), ior_z(ceta), OFF_S_IOR)
        alb_c = f0_from_ior(ceta) * (1.0 - s) + s  # estimate_albedo, reflection
        ee = preserve(tab, 0, ca, ceta, cos_ni, one, 1)
        dk = darkening(ee, wp.vec4(fresnel_dielectric_fss(ceta)))
        c.coat_es = ee[0]
        c.w_coat = wp.cw_mul(cw, dk)
        c.s_coat = wp.abs(avg4(cw)) * alb_c * avg4(dk)
        c.col_g = c.col_g + c.w_coat * alb_c
        layer = wp.cw_mul(one - wp.cw_mul(tint, wp.vec4(1.0 - alb_c)), cw)
        w = clamp4(w - layer, wp.vec4(0.0), w)
    # metal
    metallic = sat(m.metallic)
    if metallic > CUTOFF:
        cw = w * metallic
        c.metal_alpha = alpha
        c.metal_f0 = clamped
        f82t = clamp4(spec_tint, wp.vec4(0.0), one)
        bb = wp.vec4(0.0)
        if f82t[0] != 1.0 or f82t[1] != 1.0 or f82t[2] != 1.0 or f82t[3] != 1.0:
            bb = f82_tint_b(clamped, f82t)
        c.metal_b = bb
        s = lut3(tab, roughness, mu_y(cos_ni), 0.5, OFF_S)
        alb_m = mix4(clamped, one, s)
        ee = preserve(tab, 0, alpha, 1.0, cos_ni, one, 0)
        fss = mix4(clamped, one, 1.0 / 21.0) - bb * (1.0 / 126.0)
        dk = darkening(ee, fss)
        c.metal_es = ee[0]
        c.w_metal = wp.cw_mul(cw, dk)
        c.s_metal = wp.abs(avg4(cw)) * avg4(alb_m) * avg4(dk)
        c.col_g = c.col_g + wp.cw_mul(c.w_metal, alb_m)
        w = w * (1.0 - metallic)
    # glass
    trans = sat(m.transmission)
    ior = wp.max(m.ior, 1.0e-5)
    if trans > CUTOFF:
        cw = w * trans
        geta = ior
        if backfacing == 1:
            geta = 1.0 / ior
        c.glass_alpha = alpha
        c.glass_eta = geta
        f0 = sat4(spec_tint * f0_from_ior(ior))
        c.glass_f0 = f0
        tt = wp.vec4(wp.sqrt(clamped[0]), wp.sqrt(clamped[1]), wp.sqrt(clamped[2]), wp.sqrt(clamped[3]))
        c.glass_tt = tt
        s = lut3(tab, roughness, mu_y(cos_ni), ior_z(geta), OFF_S_IOR)
        mm = mix4(f0, one, s)
        alb_g = mm + wp.cw_mul(tt, one - mm)
        ee = preserve(tab, 1, alpha, geta, cos_ni, one, 0)
        dk = darkening(ee, tt)
        c.glass_es = ee[0]
        c.w_glass = wp.cw_mul(cw, dk)
        c.s_glass = wp.abs(avg4(cw)) * avg4(alb_g) * avg4(dk)
        c.col_g = c.col_g + wp.cw_mul(c.w_glass, mm)
        c.col_t = c.col_t + wp.cw_mul(c.w_glass, wp.cw_mul(tt, one - mm))
        w = w * (1.0 - trans)
    # dielectric specular
    level = wp.max(m.spec_level, 0.0)
    eta = ior
    f0s = f0_from_ior(eta)
    if level != 0.5:
        f0s = f0s * 2.0 * level
        eta = ior_from_f0(f0s)
        if ior < 1.0:
            eta = 1.0 / eta
    if eta != 1.0:
        c.spec_alpha = alpha
        c.spec_eta = eta
        f0 = sat4(spec_tint * f0s)
        c.spec_f0 = f0
        s = lut3(tab, roughness, mu_y(cos_ni), ior_z(eta), OFF_S_IOR)
        alb_s = mix4(f0, one, s)
        ee = preserve(tab, 0, alpha, eta, cos_ni, one, 0)
        f0r = f0_from_ior(eta)
        sf = sat((fresnel_dielectric_fss(eta) - f0r) / (1.0 - f0r))
        dk = darkening(ee, mix4(f0, one, sf))
        c.spec_es = ee[0]
        c.w_spec = wp.cw_mul(w, dk)
        c.s_spec = wp.abs(avg4(w)) * avg4(alb_s) * avg4(dk)
        c.col_g = c.col_g + wp.cw_mul(c.w_spec, alb_s)
        layer = c.w_spec * max4(alb_s)
        w = clamp4(w - layer, wp.vec4(0.0), w)
    # subsurface and diffuse
    sw = sat(sss_w)
    if sw > CUTOFF:
        c.w_sss = w * sw
        c.s_sss = wp.abs(avg4(wp.cw_mul(clamped, c.w_sss)))
    c.w_diff = wp.cw_mul(base, w) * (1.0 - sw)
    c.s_diff = wp.abs(avg4(c.w_diff))
    c.col_d = c.col_d + c.w_diff + wp.cw_mul(clamped, c.w_sss)
    return c


# -------------------------------------------------------------------------------- one GGX lobe
@wp.struct
class Lobe:
    f: wp.vec4
    pdf: float


@wp.func
def lobe_fresnel_r(kind: int, c: Closures, cos_hi: float) -> wp.vec4:
    """Reflectance of lobe ``kind`` (1 coat, 2 metal, 3 glass, 4 specular) at microfacet cosine cos_hi."""
    if kind == 1:
        return wp.vec4(fresnel_dielectric(cos_hi, c.coat_eta)[0])
    if kind == 2:
        return f82(cos_hi, c.metal_f0, c.metal_b)
    if kind == 3:
        return gen_schlick(c.glass_f0, c.glass_eta, cos_hi)
    return gen_schlick(c.spec_f0, c.spec_eta, cos_hi)


@wp.func
def ggx_eval(kind: int, c: Closures, alpha: float, eta: float, es: float, wo: wp.vec3) -> Lobe:
    """Cycles' bsdf_microfacet_eval (isotropic GGX) times its energy scale; f includes the cosine."""
    out = Lobe()
    n = c.n
    wi = c.wi
    cos_ni = wp.dot(n, wi)
    cos_no = wp.dot(n, wo)
    is_t = cos_no < 0.0
    if cos_ni <= 0.0 or alpha * alpha <= 2.0e-10:
        return out
    if is_t and kind != 3:
        return out
    h = wi + wo
    if is_t:
        h = -(wo * eta + wi)
    lh = wp.length(h)
    if lh <= 0.0:
        return out
    inv_len = 1.0 / lh
    h = h * inv_len
    cos_hi = wp.dot(h, wi)
    if wp.static(VALID_H):
        # a refraction pair is only possible through a microfacet facing both sides correctly
        if is_t:
            hs = h
            if wp.dot(hs, n) < 0.0:
                hs = -hs
            if wp.dot(hs, wi) <= 0.0 or wp.dot(hs, wo) >= 0.0:
                return out
    fr = lobe_fresnel_r(kind, c, cos_hi)
    refl = fr
    tran = wp.vec4(0.0)
    if kind == 3:
        refl = fr
        tran = wp.cw_mul(c.glass_tt, wp.vec4(1.0) - fr)
        if fresnel_dielectric(cos_hi, eta)[0] >= 1.0:
            tran = wp.vec4(0.0)
    tot = avg4(refl + tran)
    if tot <= 0.0:
        return out
    cos_nh = wp.dot(n, h)
    a2 = alpha * alpha
    d = ggx_d(a2, cos_nh)
    li = ggx_lambda(a2, cos_ni)
    lo = ggx_lambda(a2, cos_no)
    common = d / cos_ni * 0.25
    if is_t:
        common = d / cos_ni * (eta * inv_len) * (eta * inv_len) * wp.abs(cos_hi * wp.dot(h, wo))
    p_r = avg4(refl) / tot
    lobe = p_r
    col = refl
    if is_t:
        lobe = 1.0 - p_r
        col = tran
    out.pdf = common * lobe / (1.0 + li)
    out.f = col * (common / (1.0 + lo + li) * es)
    return out


@wp.struct
class LobeSample:
    wo: wp.vec3
    f: wp.vec4
    pdf: float
    ok: int
    refract: int
    singular: int


@wp.func
def ggx_sample(kind: int, c: Closures, alpha: float, eta: float, es: float, u: wp.vec3) -> LobeSample:
    """Cycles' bsdf_microfacet_sample (isotropic GGX)."""
    out = LobeSample()
    n = c.n
    wi = c.wi
    cos_ni = wp.dot(n, wi)
    if cos_ni <= 0.0:
        return out
    singular = alpha * alpha <= 2.0e-10
    x = onb_x(n)
    y = wp.cross(n, x)
    h = n
    lh = wp.vec3(0.0, 0.0, 1.0)
    li_v = wp.vec3(wp.dot(x, wi), wp.dot(y, wi), cos_ni)
    if not singular:
        lh = ggx_vndf(li_v, alpha, u[0], u[1])
        h = x * lh[0] + y * lh[1] + n * lh[2]
    cos_hi = wp.dot(h, wi)
    fr = lobe_fresnel_r(kind, c, cos_hi)
    refl = fr
    tran = wp.vec4(0.0)
    cos_ho = float(0.0)
    if kind == 3:
        fd = fresnel_dielectric(cos_hi, eta)
        cos_ho = fd[1]
        tran = wp.cw_mul(c.glass_tt, wp.vec4(1.0) - fr)
        if fd[0] >= 1.0:
            tran = wp.vec4(0.0)
    tot = avg4(refl + tran)
    if tot <= 0.0:
        return out
    p_r = avg4(refl) / tot
    do_t = u[2] >= p_r
    wo = h * (2.0 * cos_hi) - wi
    inv_eta = 1.0 / eta
    if do_t:
        wo = h * (inv_eta * cos_hi + cos_ho) - wi * inv_eta
    cos_no = wp.dot(n, wo)
    if (cos_no < 0.0) != do_t:
        return out
    col = refl
    pdf = p_r
    if do_t:
        col = tran
        pdf = 1.0 - p_r
        if wp.abs(eta - 1.0) < 1.0e-4:
            singular = True
    if singular:
        pdf = pdf * 1.0e6
        col = col * 1.0e6
    else:
        a2 = alpha * alpha
        d = ggx_d(a2, lh[2])
        lo = ggx_lambda(a2, cos_no)
        li = ggx_lambda(a2, cos_ni)
        common = d / cos_ni * 0.25
        if do_t:
            den = cos_ho + cos_hi * inv_eta
            common = d / cos_ni * wp.abs(cos_hi * cos_ho) / (den * den)
        pdf = pdf * common / (1.0 + li)
        col = col * (common / (1.0 + li + lo))
    out.wo = wo
    out.f = col * es
    out.pdf = pdf
    out.ok = 1
    out.refract = int(do_t)
    out.singular = int(singular)
    return out


@wp.func
def sheen_eval(c: Closures, wo: wp.vec3) -> float:
    lx = wp.dot(wo, c.sh_t)
    ly = wp.dot(wo, c.sh_b)
    lz = wp.dot(wo, c.n)
    a = c.sh_a
    b = c.sh_bb
    t = a * lx + b * lz
    len_sq = t * t + (a * ly) * (a * ly) + lz * lz
    return INV_PI * wp.max(lz, 0.0) * (a / len_sq) * (a / len_sq)


# ------------------------------------------------------------------------------ eval and sample
@wp.func
def closures_eval(c: Closures, wo: wp.vec3) -> BsdfEval:
    """Sum of every closure's BSDF x cosine for light coming from ``wo``, and the combined pdf
    (excluding the subsurface closure, which light sampling cannot reach, as Cycles)."""
    out = BsdfEval()
    f = wp.vec4(0.0)
    sp = float(0.0)
    sw = c.s_sheen + c.s_coat + c.s_metal + c.s_glass + c.s_spec + c.s_diff + c.s_sss
    if sw <= 0.0:
        return out
    cos_no = wp.dot(c.n, wo)
    if c.s_diff > 0.0 and cos_no > 0.0:
        p = cos_no * INV_PI
        f += c.w_diff * p
        sp += c.s_diff * p
        out.f_d = out.f_d + c.w_diff * p
    if c.s_sheen > 0.0 and cos_no > 0.0:
        p = sheen_eval(c, wo)
        f += c.w_sheen * p
        sp += c.s_sheen * p
        out.f_d = out.f_d + c.w_sheen * p
    if c.s_coat > 0.0:
        lb = ggx_eval(1, c, c.coat_alpha, c.coat_eta, c.coat_es, wo)
        f += wp.cw_mul(c.w_coat, lb.f)
        sp += c.s_coat * lb.pdf
        out.f_g = out.f_g + wp.cw_mul(c.w_coat, lb.f)
    if c.s_metal > 0.0:
        lb = ggx_eval(2, c, c.metal_alpha, 1.0, c.metal_es, wo)
        f += wp.cw_mul(c.w_metal, lb.f)
        sp += c.s_metal * lb.pdf
        out.f_g = out.f_g + wp.cw_mul(c.w_metal, lb.f)
    if c.s_glass > 0.0:
        lb = ggx_eval(3, c, c.glass_alpha, c.glass_eta, c.glass_es, wo)
        f += wp.cw_mul(c.w_glass, lb.f)
        sp += c.s_glass * lb.pdf
        if cos_no > 0.0:  # Cycles: glass counts as glossy on the reflection side, else transmission
            out.f_g = out.f_g + wp.cw_mul(c.w_glass, lb.f)
    if c.s_spec > 0.0:
        lb = ggx_eval(4, c, c.spec_alpha, c.spec_eta, c.spec_es, wo)
        f += wp.cw_mul(c.w_spec, lb.f)
        sp += c.s_spec * lb.pdf
        out.f_g = out.f_g + wp.cw_mul(c.w_spec, lb.f)
    out.f = f
    out.pdf = sp / sw
    return out


@wp.func
def closures_sample(c: Closures, u: wp.vec4) -> BsdfSample:
    """Picks a closure by sample weight with u[2], samples it with u[0], u[1] (and u[3] for the
    reflect/refract choice), and combines with the other closures for MIS, as Cycles'
    surface_shader_bsdf_sample_closure."""
    out = BsdfSample()
    sw = c.s_sheen + c.s_coat + c.s_metal + c.s_glass + c.s_spec + c.s_diff + c.s_sss
    if sw <= 0.0:
        return out
    r = u[2] * sw
    # pick
    k = int(5)
    acc = c.s_sheen
    if r < acc:
        k = 0
    else:
        acc += c.s_coat
        if r < acc:
            k = 1
        else:
            acc += c.s_metal
            if r < acc:
                k = 2
            else:
                acc += c.s_glass
                if r < acc:
                    k = 3
                else:
                    acc += c.s_spec
                    if r < acc:
                        k = 4
                    else:
                        acc += c.s_diff
                        if r < acc:
                            k = 5
                        else:
                            k = 6
    if k == 6:
        out.sss = 1
        out.ok = 1
        out.w = c.w_sss * (sw / c.s_sss)
        out.pd = wp.vec4(1.0)  # light out of a subsurface walk is diffuse (Cycles' subsurface.h)
        return out
    wo = wp.vec3(0.0)
    if k == 5 or k == 0:
        # cosine hemisphere (diffuse) or the sheen LTC: both from the concentric disk
        a = 2.0 * u[0] - 1.0
        b = 2.0 * u[1] - 1.0
        rr = float(0.0)
        phi = float(0.0)
        if a == 0.0 and b == 0.0:
            rr = 0.0
        elif a * a > b * b:
            rr = a
            phi = (PI / 4.0) * (b / a)
        else:
            rr = b
            phi = (PI / 2.0) - (PI / 4.0) * (a / b)
        dx = rr * wp.cos(phi)
        dy = rr * wp.sin(phi)
        dz = wp.sqrt(wp.max(1.0 - dx * dx - dy * dy, 0.0))
        if k == 5:
            x = onb_x(c.n)
            y = wp.cross(c.n, x)
            wo = x * dx + y * dy + c.n * dz
        else:
            lo = wp.normalize(wp.vec3(dx - dz * c.sh_bb, dy, dz * c.sh_a))
            wo = c.sh_t * lo[0] + c.sh_b * lo[1] + c.n * lo[2]
        if wp.dot(c.n, wo) <= 0.0:
            return out
        e = closures_eval(c, wo)
        if e.pdf <= 0.0:
            return out
        out.wo = wo
        out.w = e.f / e.pdf
        out.pdf = e.pdf
        out.ok = 1
        out.pd = safe_div4(e.f_d, e.f)
        out.pg = safe_div4(e.f_g, e.f)
        return out
    # a GGX lobe
    alpha = c.spec_alpha
    eta = c.spec_eta
    es = c.spec_es
    wk = c.w_spec
    sk = c.s_spec
    if k == 1:
        alpha = c.coat_alpha
        eta = c.coat_eta
        es = c.coat_es
        wk = c.w_coat
        sk = c.s_coat
    elif k == 2:
        alpha = c.metal_alpha
        eta = 1.0
        es = c.metal_es
        wk = c.w_metal
        sk = c.s_metal
    elif k == 3:
        alpha = c.glass_alpha
        eta = c.glass_eta
        es = c.glass_es
        wk = c.w_glass
        sk = c.s_glass
    ls = ggx_sample(k, c, alpha, eta, es, wp.vec3(u[0], u[1], u[3]))
    if ls.ok == 0:
        return out
    out.wo = ls.wo
    out.refract = ls.refract
    out.ok = 1
    if ls.singular == 1:
        # Cycles: a singular sample is not combined with the other closures
        p = ls.pdf * (sk / sw)
        out.pdf = p
        out.w = wp.cw_mul(wk, ls.f) / p
        if ls.refract == 0:  # a singular sample is one closure: glossy, or transmission if it refracted
            out.pg = wp.vec4(1.0)
        return out
    e = closures_eval(c, ls.wo)
    if e.pdf <= 0.0:
        out.ok = 0
        return out
    out.pdf = e.pdf
    out.w = e.f / e.pdf
    out.pd = safe_div4(e.f_d, e.f)
    out.pg = safe_div4(e.f_g, e.f)
    return out


def pmat(p: Principled | None) -> PMat:
    m = PMat()
    p = p or Principled()
    m.metallic, m.roughness, m.ior, m.spec_level = p.metallic, p.roughness, p.ior, p.specular_ior_level
    m.transmission, m.coat_w, m.coat_rough, m.coat_ior = (p.transmission_weight, p.coat_weight, p.coat_roughness,
                                                          p.coat_ior)
    m.sheen_w, m.sheen_rough = p.sheen_weight, p.sheen_roughness
    return m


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
