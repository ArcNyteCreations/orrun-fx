"""Hair: fibres as exact capsules with a near-field microfacet hair BSDF.

Geometry (the hair splat contract, ``orrunfx.hair.splats``): a Gaussian whose ``hair`` row is not NaN is one
segment of a fibre. Its local x axis is the strand tangent (root to tip) and its scales are (half the segment
length, radius, radius). The renderer intersects it as an exact capsule in the same BVH as the other
Gaussians (``g_surfel`` = 3; ``g_inv_s`` then holds the half length and radius, not inverse scales), so every
hit knows where across the fibre it landed: the offset ``h`` the near-field BSDF needs.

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

Pigment: the ``hair`` row is (melanin, redness, roughness, radial roughness, cuticle tilt in degrees).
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
import warp as wp

wp.set_module_options({"enable_backward": False})  # a renderer takes no gradients: no adjoint code to compile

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


# ------------------------------------------------------------------ Warp


@wp.struct
class HairFrame:
    x: wp.vec3  # perpendicular to tangent and incoming direction
    y: wp.vec3  # tangent
    z: wp.vec3
    wi: wp.vec3  # incoming direction (towards the viewer) in the local frame
    h: float  # offset across the fibre, -1..1
    cov: float  # half a pixel in h units (>= 1: far field)
    sigma: wp.vec4  # absorption per unit radius, per channel / wavelength
    rough: float
    tilt: float  # radians, Cycles' sign (already negated)
    eta: float


@wp.struct
class HairSample:
    wo: wp.vec3  # world space
    w: wp.vec4  # throughput weight (eval / pdf)
    ok: int


@wp.func
def capsule_hit(o: wp.vec3, d: wp.vec3, pos: wp.vec3, axis: wp.vec3, half_len: float, radius: float) -> float:
    """Entering hit of a unit-direction ray with a capsule (segment pos +- half_len * axis, radius); negative
    for a miss.
    A ray starting inside does not hit: a fibre is the union of its segments, and a ray leaving one segment
    must not stop on the inside of the next."""
    pa = pos - half_len * axis
    ba = (2.0 * half_len) * axis
    oa = o - pa
    baba = wp.dot(ba, ba)
    bard = wp.dot(ba, d)
    baoa = wp.dot(ba, oa)
    rdoa = wp.dot(d, oa)
    oaoa = wp.dot(oa, oa)
    a = baba - bard * bard
    b = baba * rdoa - baoa * bard
    c = baba * oaoa - baoa * baoa - radius * radius * baba
    y = float(0.0)
    if a > 1.0e-12 * baba:
        hh = b * b - a * c
        if hh < 0.0:
            return -1.0
        t = (-b - wp.sqrt(hh)) / a
        y = baoa + t * bard
        if y > 0.0 and y < baba:
            return t
    else:
        y = baoa
    oc = oa
    if y > 0.0:
        oc = o - (pos + half_len * axis)
    b2 = wp.dot(d, oc)
    c2 = wp.dot(oc, oc) - radius * radius
    h2 = b2 * b2 - c2
    if h2 > 0.0 and c2 > 0.0:
        return -b2 - wp.sqrt(h2)
    return -1.0


@wp.func
def capsule_inside(x: wp.vec3, pos: wp.vec3, axis: wp.vec3, half_len: float, radius: float) -> int:
    s = wp.clamp(wp.dot(x - pos, axis), -half_len, half_len)
    if wp.length_sq(x - (pos + s * axis)) < radius * radius * 1.0001:
        return 1
    return 0


@wp.func
def capsule_normal(x: wp.vec3, pos: wp.vec3, axis: wp.vec3, half_len: float) -> wp.vec3:
    s = wp.clamp(wp.dot(x - pos, axis), -half_len, half_len)
    v = x - (pos + s * axis)
    if wp.length_sq(v) < 1.0e-30:
        return wp.normalize(wp.cross(axis, wp.vec3(0.0, 0.0, 1.0)))
    return wp.normalize(v)


@wp.func
def hair_frame(tangent: wp.vec3, n: wp.vec3, wi_world: wp.vec3, cov: float, sigma: wp.vec4, rough: float,
               tilt_deg: float) -> HairFrame:
    f = HairFrame()
    y = wp.normalize(tangent)
    x = wp.cross(y, wi_world)
    if wp.length_sq(x) < 1.0e-12:  # looking down the fibre: any frame will do
        x = wp.cross(y, wp.vec3(0.0, 0.0, 1.0))
        if wp.length_sq(x) < 1.0e-12:
            x = wp.cross(y, wp.vec3(1.0, 0.0, 0.0))
    x = wp.normalize(x)
    z = wp.normalize(wp.cross(x, y))
    np_ = n - wp.dot(n, y) * y  # cap hits: use the normal across the fibre
    if wp.length_sq(np_) > 1.0e-12:
        np_ = wp.normalize(np_)
    f.x = x
    f.y = y
    f.z = z
    f.wi = wp.vec3(wp.dot(wi_world, x), wp.dot(wi_world, y), wp.dot(wi_world, z))
    f.h = wp.clamp(-wp.dot(x, np_), -0.999, 0.999)
    f.cov = cov
    f.sigma = sigma
    f.rough = wp.clamp(rough, 0.001, 1.0)
    f.tilt = -tilt_deg * (PI / 180.0)
    f.eta = HAIR_IOR
    return f


@wp.func
def h_sin_theta(w: wp.vec3) -> float:
    return w[1]


@wp.func
def h_cos_theta(w: wp.vec3) -> float:
    return wp.sqrt(wp.max(w[0] * w[0] + w[2] * w[2], 0.0))


@wp.func
def h_dir_phi(w: wp.vec3) -> float:
    return wp.atan2(w[0], w[2])


@wp.func
def sphg_dir(theta: float, gamma: float) -> wp.vec3:
    return wp.vec3(wp.sin(gamma) * wp.cos(theta), wp.sin(theta), wp.cos(gamma) * wp.cos(theta))


@wp.func
def ggx_d(a2: float, cos_nh: float) -> float:
    c2 = wp.min(cos_nh * cos_nh, 1.0)
    k = (1.0 - c2) + a2 * c2
    return a2 / (PI * k * k)


@wp.func
def ggx_lambda(a2: float, cos_n: float) -> float:
    c2 = wp.max(cos_n * cos_n, 1.0e-12)
    return 0.5 * (wp.sqrt(1.0 + a2 * wp.max(1.0 / c2 - 1.0, 0.0)) - 1.0)


@wp.func
def ggx_g2(a2: float, ci: float, co: float) -> float:
    return 1.0 / (1.0 + ggx_lambda(a2, ci) + ggx_lambda(a2, co))


@wp.func
def ggx_go(a2: float, ci: float, co: float) -> float:
    li = ggx_lambda(a2, ci)
    return (1.0 + li) / (1.0 + li + ggx_lambda(a2, co))


@wp.func
def fresnel_ct(cos_i: float, eta: float) -> wp.vec2:
    """(unpolarised Fresnel reflectance, cosine of the refracted ray to the normal: negative, 0 on TIR)."""
    s = eta * eta - (1.0 - cos_i * cos_i)
    if s <= 0.0:
        return wp.vec2(1.0, 0.0)
    ci = wp.abs(cos_i)
    ct = -wp.sqrt(s) / eta
    rs = (ci + eta * ct) / (ci - eta * ct)
    rp = (ct + eta * ci) / (eta * ci - ct)
    return wp.vec2(0.5 * (rs * rs + rp * rp), ct)


@wp.func
def refract_angle(inc: wp.vec3, n: wp.vec3, cos_t: float, inv_eta: float) -> wp.vec3:
    return (inv_eta * wp.dot(n, inc) + cos_t) * n - inv_eta * inc


@wp.func
def hair_albedo(f: HairFrame) -> wp.vec4:
    """Cycles' bsdf_hair_huang_albedo, the hair's colour for the GlossCol pass: a smooth fibre's
    reflection plus everything that gets out after absorption, at the hit's offset h."""
    wmi = wp.vec3(f.h, 0.0, wp.sqrt(wp.max(1.0 - f.h * f.h, 0.0)))
    fc = fresnel_ct(wp.dot(wmi, f.wi), f.eta)
    fr = fc[0]
    wt = refract_angle(f.wi, wmi, fc[1], 1.0 / f.eta)
    a = exp4(f.sigma * (2.0 * fc[1] / wp.max(1.0 - wt[1] * wt[1], 1.0e-6)))
    out = wp.vec4(0.0)
    for k in range(4):
        den = 1.0 - fr * a[k]
        if den > 0.0:
            out[k] = (a[k] - 2.0 * fr * a[k] + fr) / den
    return out


@wp.func
def reflect(inc: wp.vec3, n: wp.vec3) -> wp.vec3:
    return inc - 2.0 * n * wp.dot(inc, n)


@wp.func
def onb_pair(n: wp.vec3) -> wp.vec3:
    a = wp.vec3(1.0, 0.0, 0.0)
    if wp.abs(n[0]) > 0.9:
        a = wp.vec3(0.0, 1.0, 0.0)
    return wp.normalize(wp.cross(a, n))


@wp.func
def vndf(wi: wp.vec3, alpha: float, u1: float, u2: float) -> wp.vec3:
    """GGX visible normal (Heitz 2018), local frame with z = mean normal."""
    vh = wp.normalize(wp.vec3(alpha * wi[0], alpha * wi[1], wi[2]))
    lensq = vh[0] * vh[0] + vh[1] * vh[1]
    t1 = wp.vec3(1.0, 0.0, 0.0)
    if lensq > 1.0e-7:
        t1 = wp.vec3(-vh[1], vh[0], 0.0) / wp.sqrt(lensq)
    t2 = wp.cross(vh, t1)
    r = wp.sqrt(u1)
    phi = 2.0 * PI * u2
    p1 = r * wp.cos(phi)
    p2 = r * wp.sin(phi)
    sh = 0.5 * (1.0 + vh[2])
    p2 = (1.0 - sh) * wp.sqrt(wp.max(0.0, 1.0 - p1 * p1)) + sh * p2
    nh = p1 * t1 + p2 * t2 + wp.sqrt(wp.max(0.0, 1.0 - p1 * p1 - p2 * p2)) * vh
    return wp.normalize(wp.vec3(alpha * nh[0], alpha * nh[1], wp.max(0.0, nh[2])))


@wp.func
def sample_wh(rough: float, wi: wp.vec3, wm: wp.vec3, u1: float, u2: float) -> wp.vec3:
    s = onb_pair(wm)
    t = wp.cross(wm, s)
    loc = vndf(wp.vec3(wp.dot(wi, s), wp.dot(wi, t), wp.dot(wi, wm)), rough, u1, u2)
    return loc[0] * s + loc[1] * t + loc[2] * wm


@wp.func
def visible1(v: wp.vec3, m: wp.vec3, h: wp.vec3) -> int:
    if wp.dot(v, h) > 0.0 and wp.dot(v, m) > 0.0:
        return 1
    return 0


@wp.func
def visible2(wi: wp.vec3, wo: wp.vec3, m: wp.vec3, h: wp.vec3) -> int:
    return visible1(wi, m, h) * visible1(wo, m, h)


@wp.func
def energy_scale(tab: wp.array(dtype=float, ndim=3), mu: float, sqrt_rough: float, leaving: int) -> float:
    """1 / albedo of a rough dielectric interface (bilinear in sqrt(roughness) and cosine)."""
    fr = wp.clamp(sqrt_rough, 0.0, 1.0) * float(E_RES - 1)
    fm = wp.clamp(wp.abs(mu), 0.0, 1.0) * float(E_RES - 1)
    r0 = wp.min(int(fr), E_RES - 2)
    m0 = wp.min(int(fm), E_RES - 2)
    ar = fr - float(r0)
    am = fm - float(m0)
    a = tab[leaving, r0, m0] * (1.0 - am) + tab[leaving, r0, m0 + 1] * am
    b = tab[leaving, r0 + 1, m0] * (1.0 - am) + tab[leaving, r0 + 1, m0 + 1] * am
    return a * (1.0 - ar) + b * ar


@wp.func
def bessel_i0(x: float) -> float:
    x2 = x * x * 0.25
    val = float(1.0)
    term = float(1.0)
    for i in range(1, 24):
        term = term * x2 / float(i * i)
        val += term
    return val


@wp.func
def log_bessel_i0(x: float) -> float:
    if x > 12.0:
        return x + 0.5 * (1.0 / (8.0 * x) - wp.log(2.0 * PI * x))
    return wp.log(bessel_i0(x))


@wp.func
def longitudinal_m(sin_i: float, cos_i: float, sin_o: float, cos_o: float, v: float) -> float:
    """Chiang et al. 2016 longitudinal scattering (as Cycles): used for the TRRT+ residual."""
    inv_v = 1.0 / v
    cos_arg = cos_i * cos_o * inv_v
    sin_arg = sin_i * sin_o * inv_v
    if v <= 0.1:
        return wp.exp(log_bessel_i0(cos_arg) - sin_arg - inv_v + 0.6931 + wp.log(0.5 * inv_v))
    return wp.exp(-sin_arg) * bessel_i0(cos_arg) / (wp.sinh(inv_v) * 2.0 * v)


@wp.func
def exp4(v: wp.vec4) -> wp.vec4:
    return wp.vec4(wp.exp(v[0]), wp.exp(v[1]), wp.exp(v[2]), wp.exp(v[3]))


@wp.func
def avg4(v: wp.vec4) -> float:
    return 0.25 * (v[0] + v[1] + v[2] + v[3])


@wp.struct
class HairPaths:
    """One Monte Carlo draw of the paths light takes through the fibre from one offset h: each lobe's
    weight (throughput) and, for R, TT and TRT, its outgoing direction in the local frame."""
    ok: int
    rr: float
    tt: wp.vec4
    trt: wp.vec4
    trrt: wp.vec4
    wr: wp.vec3
    wtt: wp.vec3
    wtrt: wp.vec3


@wp.func
def hair_paths(f: HairFrame, gmi: float, u1: float, u2: float, u3: float, u4: float, u5: float, u6: float,
               tab: wp.array(dtype=float, ndim=3)) -> HairPaths:
    """Cycles' Huang sampler (bsdf_hair_huang_sample) up to the lobe choice, with one change: every
    microfacet event must send light to the correct side of its mesonormal (reflection out, refraction in).
    Cycles' masking term squares the cosine, so a sample on the wrong side counted as a valid one and white
    hair gained up to 7% energy at grazing angles and high roughness."""
    out = HairPaths()
    out.ok = 0
    wi = f.wi
    rough = f.rough
    a2 = rough * rough
    sr = wp.sqrt(rough)
    wmi_ = sphg_dir(0.0, gmi)
    st = wp.sin(f.tilt)
    ct = wp.cos(f.tilt)
    wmi = wp.vec3(wmi_[0] * ct, st, wmi_[2] * ct)
    cos_mi1 = wp.dot(wmi, wi)
    if cos_mi1 < 0.0 or wp.dot(wmi_, wi) < 0.0:
        return out
    wh1 = sample_wh(rough, wi, wmi, u1, u2)
    wr = -reflect(wi, wh1)
    if visible1(wi, wmi_, wh1) == 0:
        return out
    out.ok = 1
    fc1 = fresnel_ct(wp.dot(wi, wh1), f.eta)
    r1 = fc1[0]
    scale1 = energy_scale(tab, cos_mi1, sr, 0)
    cos_mo_r = wp.dot(wmi, wr)
    if cos_mo_r > 0.0:
        out.rr = r1 * scale1 * float(visible1(wr, wmi_, wh1)) * ggx_go(a2, cos_mi1, cos_mo_r)
    out.wr = wr
    inv_eta = 1.0 / f.eta
    wt = refract_angle(wi, wh1, fc1[1], inv_eta)
    cos_mo1 = wp.dot(wmi, -wt)
    if r1 >= 1.0 or cos_mo1 <= 0.0:
        return out
    phi_t = h_dir_phi(wt)
    gmt = 2.0 * phi_t - gmi
    wmt = sphg_dir(-f.tilt, gmt)
    wmt_ = sphg_dir(0.0, gmt)
    wh2 = sample_wh(rough, -wt, wmt, u3, u4)
    wtr = -reflect(wt, wh2)
    cos_mi2 = wp.dot(-wt, wmt)
    if not (cos_mi2 > 0.0 and visible1(-wt, wmi_, wh1) == 1 and visible1(-wt, wmt_, wh2) == 1):
        return out
    a_t = exp4(f.sigma * (wp.min(2.0 * wp.cos(phi_t - gmi), 0.0) / wp.max(h_cos_theta(wt), 1.0e-6)))
    fc2 = fresnel_ct(wp.dot(-wt, wh2), inv_eta)
    r2 = fc2[0]
    t1 = (1.0 - r1) * scale1 * ggx_go(a2, cos_mi1, cos_mo1)
    t2 = 1.0 - r2
    scale2 = energy_scale(tab, cos_mi2, sr, 1)
    wtt = refract_angle(-wt, wh2, fc2[1], f.eta)
    out.wtt = wtt
    if wp.dot(wmt, -wtt) > 0.0 and t2 > 0.0 and visible1(-wtt, wmt_, wh2) == 1:
        out.tt = a_t * (t1 * t2 * scale2 * ggx_go(a2, cos_mi2, wp.dot(wmt, -wtt)))
    cos_mo2 = wp.dot(wmt, -wtr)
    if cos_mo2 <= 0.0:
        return out
    phi_tr = h_dir_phi(wtr)
    gmtr = gmi - 2.0 * (phi_t - phi_tr) + PI
    wmtr = sphg_dir(-f.tilt, gmtr)
    wh3 = sample_wh(rough, wtr, wmtr, u5, u6)
    fc3 = fresnel_ct(wp.dot(wtr, wh3), inv_eta)
    r3 = fc3[0]
    wtrt = refract_angle(wtr, wh3, fc3[1], f.eta)
    out.wtrt = wtrt
    cos_mi3 = wp.dot(wmtr, wtr)
    if cos_mi3 > 0.0:
        a_tr = exp4(f.sigma * (-2.0 * wp.abs(wp.cos(phi_tr - gmt)) / wp.max(h_cos_theta(wtr), 1.0e-6)))
        tr = wp.cw_mul(a_t, a_tr) * (t1 * r2 * scale2 * energy_scale(tab, cos_mi3, sr, 1)
                                     * ggx_go(a2, cos_mi2, cos_mo2))
        t3 = 1.0 - r3
        cos_mo3 = wp.dot(wmtr, -wtrt)
        if t3 > 0.0 and cos_mo3 > 0.0 and visible2(wtr, -wtrt, wp.vec3(wmtr[0], 0.0, wmtr[2]), wh3) == 1:
            out.trt = tr * (t3 * ggx_go(a2, cos_mi3, cos_mo3))
        # TRRT+: the geometric series of the remaining internal bounces
        cos_mo3r = wp.dot(wmtr, -reflect(wtr, wh3))
        if cos_mo3r > 0.0:
            a_avg = wp.vec4(wp.sqrt(a_t[0] * a_tr[0]), wp.sqrt(a_t[1] * a_tr[1]), wp.sqrt(a_t[2] * a_tr[2]),
                            wp.sqrt(a_t[3] * a_tr[3]))
            t_avg = wp.max(0.5 * (t2 + t3), 1.0e-5)
            a_res = wp.cw_div(a_avg * t_avg, wp.vec4(1.0) - a_avg * (1.0 - t_avg))
            out.trrt = wp.cw_mul(tr, a_res) * (r3 * ggx_go(a2, cos_mi3, cos_mo3r))
    return out


@wp.func
def sample_trrt_dir(f: HairFrame, u1: float, u2: float, u3: float) -> wp.vec3:
    """TRRT+ direction: Chiang's longitudinal M (v = 4 roughness), uniform azimuth; density M / (2 pi)."""
    rough = f.rough
    rt = wp.max(u1, 1.0e-5)
    fac = 1.0 + 4.0 * rough * wp.log(rt + (1.0 - rt) * wp.exp(-0.5 / rough))
    sin_o = (-fac * h_sin_theta(f.wi) + wp.sqrt(wp.max(1.0 - fac * fac, 0.0)) * wp.cos(2.0 * PI * u2)
             * h_cos_theta(f.wi))
    cos_o = wp.sqrt(wp.max(1.0 - sin_o * sin_o, 0.0))
    phi_o = 2.0 * PI * u3
    return wp.vec3(wp.sin(phi_o) * cos_o, sin_o, wp.cos(phi_o) * cos_o)


@wp.func
def eval_r(f: HairFrame, wi: wp.vec3, wo: wp.vec3, h0: float, h1: float,
           tab: wp.array(dtype=float, ndim=3), seed: int) -> float:
    wh = wp.normalize(wi + wo)
    a2 = f.rough * f.rough
    sr = wp.sqrt(f.rough)
    rng = wp.rand_init(seed, 1031)
    res = f.rough * 0.7
    g0 = -wp.asin(h1)  # integrate over the azimuth of the surface normal, gamma = -asin(h): dh = cos(gamma)
    hr = -wp.asin(h0) - g0  # d gamma, so Cycles' 1 / cos(gamma) weight (sharp at the fibre's edges) cancels
    n = wp.clamp(int(wp.ceil(hr / res)), 1, 1024)
    res = hr / float(n)
    integral = float(0.0)
    # one jittered node per stratum: an unbiased estimate (Cycles' fixed Simpson nodes are biased by a few
    # percent wherever the lobe is narrower than their spacing)
    for i in range(n):
        gm = g0 + (float(i) + wp.randf(rng)) * res
        wm = sphg_dir(f.tilt, gm)
        cmi = wp.dot(wm, wi)
        cmo = wp.dot(wm, wo)
        if visible2(wi, wo, wp.vec3(wm[0], 0.0, wm[2]), wh) == 1 and cmi > 0.0 and cmo > 0.0:
            # light arriving per unit of the fibre's projected width (cos theta_i cos gamma), not per unit of
            # the tilted mesonormal's (cos_mi): the same measure the sampler uses when it picks h uniformly
            w = h_cos_theta(wi) * wp.cos(gm) / cmi
            integral += w * ggx_d(a2, wp.dot(wm, wh)) * ggx_g2(a2, cmi, cmo) * energy_scale(tab, cmi, sr, 0)
    integral *= res
    return 0.25 * fresnel_ct(wp.dot(wi, wh), f.eta)[0] * integral


@wp.func
def eval_residual(f: HairFrame, wi: wp.vec3, wo: wp.vec3, h0: float, h1: float,
                  tab: wp.array(dtype=float, ndim=3), seed: int) -> wp.vec4:
    rng = wp.rand_init(seed, 2063)
    mu_a = f.sigma
    eta = f.eta
    inv_eta = 1.0 / eta
    rough = f.rough
    a2 = rough * rough
    sr = wp.sqrt(rough)
    res = rough * 0.8
    g0 = -wp.asin(h1)  # over gamma with jittered strata, as eval_r
    hr = -wp.asin(h0) - g0
    n = wp.clamp(int(wp.ceil(hr / res)), 1, 1024)
    res = hr / float(n)
    s_tt = wp.vec4(0.0)
    s_trt = wp.vec4(0.0)
    s_trrt = wp.vec4(0.0)
    for i in range(n):
        gmi = g0 + (float(i) + wp.randf(rng)) * res
        wmi = sphg_dir(f.tilt, gmi)
        wmi_ = sphg_dir(0.0, gmi)
        u1 = wp.randf(rng)
        u2 = wp.randf(rng)
        u3 = wp.randf(rng)
        u4 = wp.randf(rng)
        # TRRT+: the sampler's own path weight at this h (Cycles' eval used a different series here, which
        # disagreed with its sampler by up to 4x for white hair)
        pth = hair_paths(f, gmi, wp.randf(rng), wp.randf(rng), wp.randf(rng), wp.randf(rng), wp.randf(rng),
                         wp.randf(rng), tab)
        s_trrt += pth.trrt * wp.cos(gmi)
        wh1 = sample_wh(rough, wi, wmi, u1, u2)
        cos_hi1 = wp.dot(wi, wh1)
        if not (cos_hi1 > 0.0):
            continue
        cos_mi1 = wp.dot(wi, wmi)
        fc = fresnel_ct(cos_hi1, eta)
        t1 = 1.0 - fc[0]
        scale1 = energy_scale(tab, cos_mi1, sr, 0)
        wt = refract_angle(wi, wh1, fc[1], inv_eta)
        phi_t = h_dir_phi(wt)
        gmt = 2.0 * phi_t - gmi
        wmt = sphg_dir(-f.tilt, gmt)
        wmt_ = sphg_dir(0.0, gmt)
        cos_mo1 = wp.dot(-wt, wmi)
        cos_mi2 = wp.dot(-wt, wmt)
        g1o = ggx_go(a2, cos_mi1, cos_mo1)
        if cos_mo1 <= 0.0 or fc[0] >= 1.0:
            continue
        if visible2(wi, -wt, wmi, wh1) == 0 or visible2(wi, -wt, wmi_, wh1) == 0:
            continue
        w = float(1.0)
        # light per unit of projected fibre width, as in eval_r; Cycles weights TT by cos_mi1 cos_mi2 / cos_mo1
        # and TRT by cos_mi1 cos_mi2 / (cos_mo1 cos_mo2), which equal this only for an untilted, smooth fibre
        proj = h_cos_theta(wi) * wp.cos(gmi)
        a_t = exp4(mu_a * (wp.min(2.0 * wp.cos(gmi - phi_t), 0.0) / wp.max(h_cos_theta(wt), 1.0e-6)))
        scale2 = energy_scale(tab, cos_mi2, sr, 1)
        # TT
        if wp.dot(wo, wt) >= inv_eta - 1.0e-5:
            wh2 = -wt + inv_eta * wo
            rn = 1.0 / wp.length(wh2)
            wh2 = wh2 * rn
            cos_mh2 = wp.dot(wmt, wh2)
            cos_mo2t = wp.dot(-wo, wmt)
            if cos_mh2 >= 0.0 and cos_mo2t > 0.0:
                cos_hi2 = wp.dot(-wt, wh2)
                cos_ho2 = wp.dot(-wo, wh2)
                cos_mo2 = cos_mo2t
                t2 = (1.0 - fresnel_ct(cos_hi2, inv_eta)[0]) * scale2
                d2 = ggx_d(a2, cos_mh2)
                g2 = ggx_g2(a2, cos_mi2, cos_mo2)
                k = w * t1 * scale1 * t2 * d2 * g1o * g2 * proj / cos_mi2 * cos_hi2 * cos_ho2 * rn * rn
                if wp.isfinite(k):
                    s_tt += a_t * k
        # TRT and beyond
        wh2b = sample_wh(rough, -wt, wmt, u3, u4)
        cos_hi2b = wp.dot(-wt, wh2b)
        if not (cos_hi2b > 0.0):
            continue
        r2 = fresnel_ct(cos_hi2b, inv_eta)[0]
        wtr = -reflect(wt, wh2b)
        if wp.dot(-wtr, wo) < inv_eta - 1.0e-5:
            continue
        if visible2(-wt, -wtr, wmt, wh2b) == 0 or visible2(-wt, -wtr, wmt_, wh2b) == 0:
            continue
        phi_tr = h_dir_phi(wtr)
        gmtr = gmi - 2.0 * (phi_t - phi_tr) + PI
        wmtr = sphg_dir(-f.tilt, gmtr)
        wmtr_ = sphg_dir(0.0, gmtr)
        wh3 = wtr + inv_eta * wo
        rn3 = 1.0 / wp.length(wh3)
        wh3 = wh3 * rn3
        cos_mh3 = wp.dot(wmtr, wh3)
        if cos_mh3 < 0.0 or visible2(wtr, -wo, wmtr, wh3) == 0 or visible2(wtr, -wo, wmtr_, wh3) == 0:
            continue
        cos_hi3 = wp.dot(wh3, wtr)
        cos_ho3 = wp.dot(wh3, -wo)
        cos_mi3 = wp.dot(wmtr, wtr)
        t3 = (1.0 - fresnel_ct(cos_hi3, inv_eta)[0]) * energy_scale(tab, cos_mi3, sr, 1)
        d3 = ggx_d(a2, cos_mh3)
        a_tr = exp4(mu_a * (-2.0 * wp.abs(wp.cos(phi_tr - gmt)) / wp.max(h_cos_theta(wtr), 1.0e-6)))
        cos_mo2 = wp.dot(wmt, -wtr)
        g2o = ggx_go(a2, cos_mi2, cos_mo2)
        g3 = ggx_g2(a2, cos_mi3, wp.dot(wmtr, -wo))
        k = (w * t1 * scale1 * r2 * scale2 * t3 * d3 * g1o * g2o * g3 * proj / cos_mi3
             * cos_hi3 * cos_ho3 * rn3 * rn3)
        if wp.isfinite(k) and cos_mo2 > 0.0 and wp.dot(wmtr, -wo) > 0.0:
            s_trt += wp.cw_mul(a_t, a_tr) * k
    m = longitudinal_m(h_sin_theta(wi), h_cos_theta(wi), h_sin_theta(wo), h_cos_theta(wo), 4.0 * rough)
    nn = 1.0 / (2.0 * PI)
    return ((s_tt + s_trt) * (inv_eta * inv_eta) + s_trrt * (m * nn * h_cos_theta(wi))) * res


@wp.func
def visible_h(f: HairFrame) -> wp.vec2:
    """The offsets across the fibre whose tilted mesonormal faces the incoming direction."""
    tan_tilt = wp.tan(f.tilt)
    arg = -tan_tilt * h_sin_theta(f.wi) / wp.max(h_cos_theta(f.wi), 1.0e-8)
    if arg >= 1.0:
        return wp.vec2(0.0, 0.0)
    hs = wp.sin(wp.acos(wp.max(arg, 0.0)))
    return wp.vec2(wp.max(-hs, -0.999), wp.min(hs, 0.999))


@wp.func
def hair_eval(f: HairFrame, wo_world: wp.vec3, tab: wp.array(dtype=float, ndim=3), seed: int) -> wp.vec4:
    """BSDF times cosine for light leaving towards ``wo_world`` (Cycles' eval convention; pdf 1 for MIS)."""
    wi = f.wi
    wo = wp.vec3(wp.dot(wo_world, f.x), wp.dot(wo_world, f.y), wp.dot(wo_world, f.z))
    tan_tilt = wp.tan(f.tilt)
    cto = h_cos_theta(wo)
    if cto > 0.0 and tan_tilt * h_sin_theta(wo) / cto < -1.0:
        return wp.vec4(0.0)
    cti = h_cos_theta(wi)
    hv = visible_h(f)
    h0 = hv[0]
    h1 = hv[1]
    if f.cov < 1.0:  # near field: only the part of the fibre this pixel sees
        hc = wp.clamp(f.h, h0, h1)  # a hit on the strip that faces away scatters like its neighbour
        h0 = wp.max(h0, hc - f.cov)
        h1 = wp.min(h1, hc + f.cov)
    # Divide by the width that scatters (Cycles divides by the whole width, 2 in far field): where the
    # tilted scales face away from the light the model has no surface, and that strip's light would vanish
    dh = h1 - h0
    if dh <= 0.0:
        return wp.vec4(0.0)
    r = eval_r(f, wi, wo, h0, h1, tab, seed + 7919)
    res = eval_residual(f, wi, wo, h0, h1, tab, seed)
    return (wp.vec4(r) + res) / (cti * dh)


@wp.func
def hair_sample(f: HairFrame, u: wp.vec4, tab: wp.array(dtype=float, ndim=3), seed: int) -> HairSample:
    """Pick a lobe by its energy and return its direction and weight (Huang 2022 / Cycles)."""
    out = HairSample()
    out.ok = 0
    # Never wp.rand_init(seed) with seed = wp.randi(caller's rng): randi returns the caller's new state and
    # rand_init(s) is one more step of the same chain, so the two streams would replay the same numbers
    # (that cost white hair +0.7% in a furnace of many fibres). The offset puts the stream off the chain.
    rng = wp.rand_init(seed, 977)
    hv = visible_h(f)
    hdr = wp.clamp(f.h, hv[0], hv[1])
    if f.cov >= 1.0:  # far field: sample where across the fibre (its scattering part, as hair_eval)
        hdr = hv[0] + u[1] * (hv[1] - hv[0])
    pth = hair_paths(f, -wp.asin(hdr), u[2], wp.randf(rng), wp.randf(rng), wp.randf(rng), wp.randf(rng),
                     wp.randf(rng), tab)
    if pth.ok == 0:
        return out
    e_r = pth.rr
    e_tt = avg4(pth.tt)
    e_trt = avg4(pth.trt)
    e_trrt = avg4(pth.trrt)
    if not (e_tt > 1.0e-20):  # underflowed lobes (dark hair) can't be picked: no 0 * inf
        e_tt = 0.0
    if not (e_trt > 1.0e-20):
        e_trt = 0.0
    if not (e_trrt > 1.0e-20):
        e_trrt = 0.0
    total = e_r + e_tt + e_trt + e_trrt
    if not (total > 0.0):
        return out
    s = u[0] * total
    lo = wp.vec3(0.0)
    if s < e_r:
        lo = pth.wr
        out.w = wp.vec4(total)
    elif s < e_r + e_tt:
        lo = pth.wtt
        out.w = pth.tt * (total / e_tt)
    elif s < e_r + e_tt + e_trt:
        lo = pth.wtrt
        out.w = pth.trt * (total / e_trt)
    else:
        lo = sample_trrt_dir(f, wp.randf(rng), wp.randf(rng), wp.randf(rng))
        out.w = pth.trrt * (total / e_trrt)
    out.wo = wp.normalize(lo[0] * f.x + lo[1] * f.y + lo[2] * f.z)
    out.ok = 1
    return out


def load_hair_splats(path: str | Path, object_name: str = "hair"):
    """Gaussians from a hair splat file (``orrunfx.hair_splats/1`` .npz) written by the app's hair tools."""
    from .scene import Gaussians

    with np.load(path, allow_pickle=False) as z:
        if not str(z["format"]).startswith("orrunfx.hair_splats/"):
            raise ValueError(f"{path}: not a hair splat file ({z['format']})")
        return Gaussians(z["positions"], z["scales"], z["rotations"], z["opacities"], z["albedos"],
                         object_names=[object_name], hair=z["hair"])
