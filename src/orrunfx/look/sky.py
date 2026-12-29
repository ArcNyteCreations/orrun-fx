# SPDX-License-Identifier: GPL-3.0-or-later
"""Physical sky: Blender 5's Sky Texture, "Multiple Scattering" (its default), as numbers.

Port of Blender's ``intern/sky/source/sky_multiple_scattering.cpp`` (MIT, (c) 2022 Fernando Garcia Linan and the
Blender authors; from his thesis: a 4-wavelength spectral sky with an analytic multiple-scattering fit) and of the
lookup in Cycles' ``kernel/svm/sky.h`` (``sky_radiance_nishita``), so a sky made here and one made by Blender's node
with the same settings give the same light. Every constant below is Blender's.

``sky_map`` bakes the sky (no sun disc) into an equirectangular image in the film renderer's convention
(orrunrender.envmap: u = atan2(-y, x) / 2pi + 0.5, v = 1 at the top); ``sun_light`` gives the disc as a sun lamp with
the same power (the limb-darkened disc averages 0.8 of its centre radiance). Pure numpy, no renderer imports.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numpy as np

GROUND_ALBEDO = 0.3
PHASE_ISOTROPIC = 1.0 / (4.0 * math.pi)
RAYLEIGH_PHASE_SCALE = (3.0 / 16.0) / math.pi
G = 0.8
EARTH_RADIUS = 6371.0  # km
ATMOSPHERE_THICKNESS = 100.0
ATMOSPHERE_RADIUS = EARTH_RADIUS + ATMOSPHERE_THICKNESS
TRANSMITTANCE_STEPS = 64
IN_SCATTERING_STEPS = 64
LUT_X, LUT_Y = 256, 64
SUN_SPECTRAL_IRRADIANCE = np.array([1.679, 1.828, 1.986, 1.307])  # 630, 560, 490, 430 nm
MOLECULAR_SCATTERING_BASE = np.array([6.605e-3, 1.067e-2, 1.842e-2, 3.156e-2])
OZONE_CROSS_SECTION = np.array([3.472e-25, 3.914e-25, 1.349e-25, 11.03e-27])
OZONE_MEAN_DOBSON = 334.5
AEROSOL_ABSORPTION = np.array([2.8722e-24, 4.6168e-24, 7.9706e-24, 1.3578e-23])
AEROSOL_SCATTERING = np.array([1.5908e-22, 1.7711e-22, 2.0942e-22, 2.4033e-22])
AEROSOL_BASE_DENSITY = 1.3681e20
AEROSOL_BACKGROUND_DENSITY = 2e6
AEROSOL_HEIGHT_SCALE = 0.73
SPECTRAL_XYZ = np.array([[53.386917738564668023, 22.981337506691024754, 0.0],
                         [43.904844466369358263, 71.347795700053393866, 0.102506867965741307],
                         [1.6137278251608962005, 18.422960591455485011, 31.742921188390805758],
                         [20.762668673810577145, 2.3614213523314368527, 110.48009643252140334]])
XYZ_TO_REC709 = np.array([[3.2404542, -1.5371385, -0.4985314],
                          [-0.9692660, 1.8760108, 0.0415560],
                          [0.0556434, -0.2040259, 1.0572252]])
SKY_W, SKY_H = 512, 256  # Cycles' SkyLoader texture size


@dataclass(frozen=True)
class SkySettings:
    """Blender's Sky Texture node settings (angles in degrees here; Blender's defaults)."""

    sun_elevation: float = 15.0
    sun_rotation: float = 0.0
    sun_size: float = 0.545  # angular diameter
    sun_intensity: float = 1.0
    sun_disc: bool = True
    altitude: float = 100.0  # metres
    air: float = 1.0
    aerosol: float = 1.0  # Blender's "Aerosol Density" (dust/haze)
    ozone: float = 1.0
    strength: float = 1.0  # the Background node's strength


def _coefficients(h, air, aerosol, ozone):
    """(aerosol absorption, aerosol scattering, molecular absorption, molecular scattering) at altitudes ``h`` km,
    shape (..., 4)."""
    h = np.asarray(h, np.float64)[..., None]
    a = AEROSOL_BASE_DENSITY * (np.exp(-h / AEROSOL_HEIGHT_SCALE) + AEROSOL_BACKGROUND_DENSITY / AEROSOL_BASE_DENSITY)
    a = a * aerosol
    log_h = np.log(np.maximum(h, 1e-4))
    oz = 3.78547397e20 * np.exp(-((log_h - 3.22261) ** 2) * 5.55555555 - log_h)
    mol_abs = OZONE_CROSS_SECTION * OZONE_MEAN_DOBSON * oz * ozone
    mol_sca = MOLECULAR_SCATTERING_BASE * np.exp(-0.07771971 * np.power(h, 1.16364243)) * air
    return AEROSOL_ABSORPTION * a, AEROSOL_SCATTERING * a, mol_abs, mol_sca


def _extinction(h, s: SkySettings):
    aa, asc, ma, ms = _coefficients(h, s.air, s.aerosol, s.ozone)
    return aa + asc + ma + ms


def _sun_dir(cos_theta):
    c = np.asarray(cos_theta, np.float64)
    return np.stack([-np.sqrt(np.maximum(1.0 - c * c, 0.0)), np.zeros_like(c), c], -1)


def _ray_sphere(pos, d, r):
    """Distance along unit ``d`` from ``pos`` to the sphere of radius ``r`` at the origin (-1 = miss), as Blender."""
    b = -2.0 * np.sum(d * -pos, -1)
    c = np.sum(pos * pos, -1) - r * r
    disc = b * b - 4.0 * c
    sq = np.sqrt(np.maximum(disc, 0.0))
    t0, t1 = (-b - sq) / 2.0, (-b + sq) / 2.0
    out = np.where(t0 >= 0, t0, np.where(t1 >= 0, t1, -1.0))
    return np.where(disc < 0, -1.0, out)


def transmittance(cos_theta, norm_alt, s: SkySettings) -> np.ndarray:
    """Transmittance from the altitude (0..1 of the atmosphere) towards the sun at zenith cosine ``cos_theta``."""
    cos_theta, norm_alt = np.broadcast_arrays(np.asarray(cos_theta, np.float64), np.asarray(norm_alt, np.float64))
    d = _sun_dir(cos_theta)
    r0 = EARTH_RADIUS + (ATMOSPHERE_RADIUS - EARTH_RADIUS) * norm_alt
    o = np.stack([np.zeros_like(r0), np.zeros_like(r0), r0], -1)
    td = _ray_sphere(o, d, ATMOSPHERE_RADIUS)
    step = td / TRANSMITTANCE_STEPS
    acc = np.zeros((*cos_theta.shape, 4))
    for i in range(TRANSMITTANCE_STEPS):
        x = o + d * ((i + 0.5) * step)[..., None]
        alt = np.maximum(np.linalg.norm(x, axis=-1) - EARTH_RADIUS, 0.0)
        acc += _extinction(alt, s) * step[..., None]
    return np.exp(-acc)


class _Model:
    def __init__(self, s: SkySettings):
        self.s = s
        u = np.arange(LUT_X) / (LUT_X - 1)
        v = np.arange(LUT_Y) / (LUT_Y - 1)
        uu, vv = np.meshgrid(u, v)
        self.lut = transmittance(uu * 2.0 - 1.0, vv, s)  # (LUT_Y, LUT_X, 4)

    def lookup(self, cos_theta, norm_alt):
        x = (LUT_X - 1) * np.clip(cos_theta * 0.5 + 0.5, 0.0, 1.0)
        y = (LUT_Y - 1) * np.clip(norm_alt, 0.0, 1.0)
        x1, y1 = x.astype(np.int64), y.astype(np.int64)
        x2, y2 = np.minimum(x1 + 1, LUT_X - 1), np.minimum(y1 + 1, LUT_Y - 1)
        fx, fy = (x - x1)[..., None], (y - y1)[..., None]
        lut = self.lut
        bottom = lut[y1, x1] * (1 - fx) + lut[y1, x2] * fx
        top = lut[y2, x1] * (1 - fx) + lut[y2, x2] * fx
        return bottom * (1 - fy) + top * fy

    def multiscattering(self, cos_theta, norm_h, d):
        omega = 2.0 * math.pi * (1.0 - np.sqrt(np.maximum(1.0 - (EARTH_RADIUS / d) ** 2, 0.0)))
        t_ground = self.lookup(cos_theta, np.zeros_like(cos_theta))
        t_sun0 = self.lookup(np.ones_like(norm_h), np.zeros_like(norm_h))
        t_sunh = self.lookup(np.ones_like(norm_h), norm_h)
        # Blender reads the LUT's last column (cos = 1) for "to sun" at a height
        l_ground = PHASE_ISOTROPIC * omega[..., None] * (GROUND_ALBEDO / math.pi) * t_ground * (t_sun0 / t_sunh) \
            * cos_theta[..., None]
        l_ms = 0.02 * np.array([0.217, 0.347, 0.594, 1.0]) * (1.0 / (1.0 + 5.0 * np.exp(-17.92 * cos_theta)))[..., None]
        return l_ms + l_ground

    def inscattering(self, sun_dir, origin, d, td):
        cos_t = np.sum(-d * sun_dir, -1)
        mol_phase = RAYLEIGH_PHASE_SCALE * (1.0 + cos_t * cos_t)
        den = 1.0 + G * G + 2.0 * G * cos_t
        aer_phase = (1.0 / (4.0 * math.pi)) * (1.0 - G * G) / (den * np.sqrt(den))
        dt = td / IN_SCATTERING_STEPS
        L = np.zeros((*td.shape, 4))
        T = np.ones((*td.shape, 4))
        for i in range(IN_SCATTERING_STEPS):
            x = origin + d * ((i + 0.5) * dt)[..., None]
            dist = np.linalg.norm(x, axis=-1)
            zen = x / dist[..., None]
            alt = np.maximum(dist - EARTH_RADIUS, 0.0)
            na = alt / ATMOSPHERE_THICKNESS
            sc = np.sum(zen * sun_dir, -1)
            aa, asc, ma, ms = _coefficients(alt, self.s.air, self.s.aerosol, self.s.ozone)
            ext = aa + asc + ma + ms
            t_sun = self.lookup(sc, na)
            msc = self.multiscattering(sc, na, dist)
            S = SUN_SPECTRAL_IRRADIANCE * (ms * (mol_phase[..., None] * t_sun + msc)
                                           + asc * (aer_phase[..., None] * t_sun + msc))
            st = np.exp(-dt[..., None] * ext)
            L = L + T * (S - S * st) / np.maximum(ext, 1e-7)
            T = T * st
        return L


def _to_rgb(spectral) -> np.ndarray:
    xyz = spectral @ SPECTRAL_XYZ
    return np.maximum(xyz @ XYZ_TO_REC709.T, 0.0)


def sky_texture(s: SkySettings, width: int = SKY_W, height: int = SKY_H) -> np.ndarray:
    """Blender's precomputed sky texture (``SKY_multiple_scattering_precompute_texture``) as linear Rec.709,
    (height, width, 3), row 0 = elevation -90 degrees (Blender's layout: x = azimuth, y non-linear in elevation)."""
    m = _Model(s)
    alt = min(max(s.altitude, 1.0), 99999.0) / 1000.0
    sun = _sun_dir(np.array(math.cos(math.pi / 2 - math.radians(s.sun_elevation))))
    half = width // 2
    x = (np.arange(half) + 0.5) / width
    y = (np.arange(height) + 0.5) / height
    az = 2.0 * math.pi * x[None, :]
    lv = y[:, None] * 2.0 - 1.0
    el = np.copysign(lv * lv, lv) * (math.pi / 2)
    az, el = np.broadcast_arrays(az, el)
    d = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)
    o = np.broadcast_to(np.array([0.0, 0.0, EARTH_RADIUS + alt]), d.shape)
    atm = _ray_sphere(o, d, ATMOSPHERE_RADIUS)
    gnd = _ray_sphere(o, d, EARTH_RADIUS)
    td = np.where(gnd < 0.0, atm, gnd)
    rgb = _to_rgb(m.inscattering(sun, o, d, td))
    return np.concatenate([rgb, rgb[:, ::-1]], 1)


def sun_pixels(s: SkySettings) -> tuple[np.ndarray, np.ndarray]:
    """(bottom, top) sun-disc radiance (Rec.709) at the disc's lowest and highest points
    (``SKY_multiple_scattering_precompute_sun``)."""
    alt = min(max(s.altitude, 1.0), 99999.0) / 1000.0
    size = max(math.radians(s.sun_size), 0.0005)
    half = size / 2.0
    solid = 2.0 * math.pi * (1.0 - math.cos(half))
    na = alt / ATMOSPHERE_THICKNESS
    out = []
    for e in (math.radians(s.sun_elevation) - half, math.radians(s.sun_elevation) + half):
        t = transmittance(np.array(math.cos(math.pi / 2 - e)), np.array(na), s)
        out.append(_to_rgb(SUN_SPECTRAL_IRRADIANCE * t / solid))
    return out[0], out[1]


def earth_angle(altitude_m: float) -> float:
    """Elevation (radians, negative) below which a ray hits the ground (``SKY_earth_intersection_angle``, negated as
    Cycles stores it)."""
    return -(math.pi / 2 - math.asin(EARTH_RADIUS / (EARTH_RADIUS + max(altitude_m, 1.0) / 1000.0)))


def _cycles_sun_dir(s: SkySettings) -> np.ndarray:
    th = math.radians(s.sun_elevation) - math.pi / 2
    ph = math.radians(s.sun_rotation) - math.pi / 2
    return np.array([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)])


def radiance(s: SkySettings, d, tex: np.ndarray | None = None, disc: bool = False) -> np.ndarray:
    """Cycles' ``sky_radiance_nishita`` for unit directions ``d`` (n, 3), times ``strength``; the sun disc only with
    ``disc`` (it goes in a sun lamp otherwise). ``tex``: a ``sky_texture`` already made."""
    tex = sky_texture(s) if tex is None else tex
    # Blender's world X is the kernel's -X here (measured against Blender 5.0 Cycles renders: tests/look/test_sky.py)
    d = np.asarray(d, np.float64).reshape(-1, 3) * np.array([-1.0, 1.0, 1.0])
    theta = np.arccos(np.clip(d[:, 2], -1.0, 1.0))
    phi = np.arctan2(d[:, 1], d[:, 0])
    elev = math.pi / 2 - theta
    out = np.zeros((len(d), 3))
    if disc and s.sun_disc:
        size = max(math.radians(s.sun_size), 0.0005)
        sd = _cycles_sun_dir(s)
        ang = np.arccos(np.clip(d @ sd, -1.0, 1.0))
        inside = (ang < size / 2) & (elev > earth_angle(s.altitude))
        bot, top = sun_pixels(s)
        y = (elev - math.radians(s.sun_elevation)) / size + 0.5
        limb = 1.0 - 0.6 * (1.0 - np.sqrt(np.maximum(1.0 - (ang / (size / 2)) ** 2, 0.0)))
        out += np.where(inside[:, None], (bot + (top - bot) * y[:, None]) * s.sun_intensity * limb[:, None], 0.0)
    x = np.mod((-phi - math.pi / 2 + math.radians(s.sun_rotation)) / (2 * math.pi), 1.0)
    yy = np.copysign(np.sqrt(np.abs(elev) * (2 / math.pi)), elev) * 0.5 + 0.5
    out += _bilinear(tex, x, yy)
    return out * s.strength


def _bilinear(tex, x, y):
    """Cycles' linear image lookup with extend (clamp) edges; (x, y) in 0..1, texel centres at (i + 0.5) / n."""
    h, w = tex.shape[:2]
    fx = np.clip(x * w - 0.5, 0, w - 1)
    fy = np.clip(y * h - 0.5, 0, h - 1)
    x0, y0 = np.floor(fx).astype(np.int64), np.floor(fy).astype(np.int64)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    ax, ay = (fx - x0)[:, None], (fy - y0)[:, None]
    return (tex[y0, x0] * (1 - ax) + tex[y0, x1] * ax) * (1 - ay) + (tex[y1, x0] * (1 - ax) + tex[y1, x1] * ax) * ay


def sky_map(s: SkySettings, width: int = 1024, texture: int = 0) -> np.ndarray:
    """The sky without its sun disc as an equirect map (width x width/2, Rec.709 linear, row 0 at the top) in the
    film renderer's convention (Cycles'): u = atan2(-y, x) / 2pi + 0.5, v = atan2(z, hypot(x, y)) / pi + 0.5.
    ``texture``: bake only so many texels a side (0: Blender's size)."""
    h = width // 2
    u = (np.arange(width) + 0.5) / width
    v = 1.0 - (np.arange(h) + 0.5) / h
    phi = (u - 0.5) * 2 * math.pi
    el = (v - 0.5) * math.pi
    ph, ee = np.meshgrid(phi, el)
    d = np.stack([np.cos(ee) * np.cos(ph), -np.cos(ee) * np.sin(ph), np.sin(ee)], -1).reshape(-1, 3)
    return radiance(s, d, sky_texture(s, texture or SKY_W, texture or SKY_H), disc=False).reshape(h, width, 3).astype(np.float32)


@functools.lru_cache(maxsize=8)
def sun_light(s: SkySettings) -> dict | None:
    """The sky's sun disc as a sun lamp: {direction (travel), strength (W/m^2 = mean disc radiance x solid angle),
    color (unit luminance-ish, Rec.709), angle (degrees)}; None without a disc or with the sun under the horizon."""
    if not s.sun_disc or s.sun_intensity <= 0.0:
        return None
    size = max(math.radians(s.sun_size), 0.0005)
    if math.radians(s.sun_elevation) + size / 2 <= earth_angle(s.altitude):
        return None
    bot, top = sun_pixels(s)
    mid = 0.5 * (bot + top) * s.sun_intensity * s.strength * 0.8  # limb darkening averages 0.8 over the disc
    solid = 2.0 * math.pi * (1.0 - math.cos(size / 2))
    rad = mid * solid  # irradiance (W/m^2) facing the sun
    k = float(rad.max())
    if k <= 0:
        return None
    sd = _cycles_sun_dir(s) * np.array([-1.0, 1.0, 1.0])  # in world axes (see radiance)
    return {"direction": tuple(float(x) for x in -sd), "strength": k,
            "color": tuple(float(c / k) for c in rad), "angle": math.degrees(size)}
