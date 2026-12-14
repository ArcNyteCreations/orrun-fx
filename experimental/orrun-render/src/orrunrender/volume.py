"""FR6: participating media (smoke, fire) in the path tracer, read straight from sparse 8^3 leaf grids.

The look is Cycles' Principled Volume, so a pyro cache renders as it did through Blender
(``orrunfx.render.blender_pyro``):

- scattering sigma_s = color * density, Henyey-Greenstein phase with ``anisotropy``;
- absorption = max(1 - color, 0) * max(1 - sqrt(absorption_color), 0) * density;
- extinction sigma_t = sigma_s + absorption;
- blackbody emission (per unit length) = tint * 5.670373e-14 / pi * (1 + b (T^4 - 1)) at temperature T,
  as a colour of luminance 1 (RGB renders) or as Planck's spectrum scaled to luminance 1 (spectral renders:
  the physical spectrum, where Cycles uses a fitted RGB). ``b`` is the blackbody input (flame x 6 for pyro).

Density and emission are per metre (Blender units); ``Scene.unit_scale`` converts.

Estimators (unbiased, no ray marching): free-flight sampling against a per-leaf majorant with null
collisions (delta tracking) and spectral weights (Kutz et al. 2017 / PBRT-v4): at each tentative
collision the event is picked by the wavelength-average of sigma_a and sigma_s, and the path weight
carries each wavelength's ratio, so chromatic media need no hero-wavelength split. Emission is added
at every tentative collision (beta * sigma_a Le / sigma_maj). Shadow rays use ratio tracking.
Majorants are per leaf, dilated over the 26 neighbours (trilinear reads reach half a voxel into
them); empty leaves are skipped by a DDA over the leaf grid. A leaf that only emits gets a floor
majorant (two tentative collisions per voxel), since emission is only seen at collisions.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import warp as wp

from . import spectral as sp

SIGMA_SB = 5.670373e-8 * 1.0e-6 / math.pi  # Cycles' blackbody intensity scale (Stefan-Boltzmann / pi, 1e-6)
BB_STEP = 20.0  # kelvin per row of the blackbody table
BB_ROWS = 2501  # 0 .. 50 000 K
BB_MIN_K = 400.0  # cooler voxels do not glow here (sigma T^4 at 400 K is 1/40 of 1000 K, and nearly all infrared)
MAX_COLLISIONS = 200000


@dataclass
class Grid:
    """One sparse grid: leaf coordinates ``tiles`` (n, 3) (voxel = tile * 8 + local), ``blocks`` (n, 8, 8, 8)
    indexed [x, y, z]; voxel (i, j, k) has its centre at ``translation + (i, j, k) * voxel_size`` (OpenVDB,
    as ``orrunfx.gas.vdb`` writes and reads)."""

    tiles: np.ndarray
    blocks: np.ndarray
    voxel_size: float
    translation: tuple = (0.0, 0.0, 0.0)

    @staticmethod
    def of(g) -> "Grid":
        if isinstance(g, Grid):
            return g
        if isinstance(g, dict):
            return Grid(np.asarray(g["tiles"]), np.asarray(g["blocks"]), float(g["voxel_size"]),
                        tuple(map(float, g.get("translation", (0.0, 0.0, 0.0)))))
        return Grid(np.asarray(g.tiles), np.asarray(g.blocks), float(g.voxel_size), tuple(map(float, g.translation)))


@dataclass
class Volume:
    """A Principled Volume over sparse grids (see the module notes). ``temperature`` and ``flame`` are
    optional grids on the same voxel lattice as ``density``. Temperature T = temperature_scale * grid +
    temperature (kelvin); the blackbody input is ``blackbody`` times the flame grid (or 1 without one)."""

    density: Grid
    temperature_grid: Grid | None = None
    flame: Grid | None = None
    density_scale: float = 1.0
    color: tuple = (0.5, 0.5, 0.5)
    absorption_color: tuple = (0.0, 0.0, 0.0)
    anisotropy: float = 0.0
    blackbody: float = 0.0
    blackbody_tint: tuple = (1.0, 1.0, 1.0)
    temperature: float = 1000.0
    temperature_scale: float = 1.0
    name: str = ""
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.density = Grid.of(self.density)
        if self.temperature_grid is not None:
            self.temperature_grid = Grid.of(self.temperature_grid)
        if self.flame is not None:
            self.flame = Grid.of(self.flame)
        for g in (self.temperature_grid, self.flame):
            if g is not None and (abs(g.voxel_size - self.density.voxel_size) > 1e-9 * self.density.voxel_size
                                  or np.abs(np.subtract(g.translation, self.density.translation)).max()
                                  > 1e-6 * self.density.voxel_size):
                raise ValueError("volume grids must share the density grid's voxel lattice")
        if not -1.0 < self.anisotropy < 1.0:
            raise ValueError("anisotropy must be in (-1, 1)")


def pyro_volume(grids: dict, ambient: float, density: float = 6.0, flame: float = 6.0) -> Volume:
    """The pyro look of ``orrunfx.render.blender_pyro`` (soot scatters a warm grey, fire is a blackbody at
    temperature + ambient, brightness from flame) over a gas cache's grids (``read_vdb`` output)."""
    return Volume(grids["density"], grids.get("temperature"), grids.get("flame"), density_scale=density,
                  color=(0.46, 0.43, 0.40), absorption_color=(0.02, 0.02, 0.02), anisotropy=0.3,
                  blackbody=flame if "flame" in grids else 0.0, temperature=float(ambient), name="pyro")


@wp.struct
class VolTree:
    n: int  # 0: no volume
    org: wp.vec3  # the centre of voxel (0, 0, 0)
    inv_vs: float  # 1 / voxel size
    lo: wp.vec3i  # leaf index of cell (0, 0, 0) of the leaf grid
    dim: wp.vec3i
    leaf: wp.array(dtype=int)  # per leaf-grid cell: the leaf row, -1 empty
    maj: wp.array(dtype=float)  # per leaf-grid cell: majorant of the extinction (1 / scene unit), dilated
    dens: wp.array(dtype=float)  # rows x 512, [x][y][z] inside a leaf
    temp: wp.array(dtype=float)
    flame: wp.array(dtype=float)
    has_t: int
    has_f: int
    dscale: float  # density x unit_scale (per scene unit)
    col: wp.vec3  # linear RGB
    kab: wp.vec3  # max(1 - sqrt(absorption colour), 0)
    col_c: wp.vec3  # sigmoid-polynomial spectra of the two
    sac_c: wp.vec3
    tint: wp.vec3
    tint_c: wp.vec3
    g: float
    bb: float
    t_scale: float
    t_off: float
    escale: float  # unit_scale (emission per scene unit)
    bb_tab: wp.array(dtype=wp.vec4)  # per BB_STEP kelvin: RGB of luminance 1, spectral norm


@wp.struct
class VolEvent:
    kind: int  # 0 passed through, 1 scattered at t, 2 absorbed
    t: float
    beta: wp.vec4
    le: wp.vec4  # emission picked up (already times the path weight)


vec8i = wp.types.vector(length=8, dtype=int)
vec8f = wp.types.vector(length=8, dtype=float)


@wp.struct
class Corners:
    i: vec8i
    w: vec8f


@wp.func
def _floor8(i: int) -> int:
    if i >= 0:
        return i // 8
    return -((7 - i) // 8)


@wp.func
def _vox(v: VolTree, i: int, j: int, k: int) -> int:
    ti = _floor8(i)
    tj = _floor8(j)
    tk = _floor8(k)
    ci = ti - v.lo[0]
    cj = tj - v.lo[1]
    ck = tk - v.lo[2]
    if ci < 0 or cj < 0 or ck < 0 or ci >= v.dim[0] or cj >= v.dim[1] or ck >= v.dim[2]:
        return -1
    row = v.leaf[(ck * v.dim[1] + cj) * v.dim[0] + ci]
    if row < 0:
        return -1
    return row * 512 + (i - ti * 8) * 64 + (j - tj * 8) * 8 + (k - tk * 8)


@wp.func
def corners(v: VolTree, g: wp.vec3) -> Corners:
    """Trilinear corners around ``g`` (voxel units, voxel i spans [i, i + 1))."""
    f = g - wp.vec3(0.5)
    fx = wp.floor(f[0])
    fy = wp.floor(f[1])
    fz = wp.floor(f[2])
    i0 = int(fx)
    j0 = int(fy)
    k0 = int(fz)
    ax = f[0] - fx
    ay = f[1] - fy
    az = f[2] - fz
    iv = vec8i()
    wv = vec8f()
    for n in range(8):
        di = n & 1
        dj = (n >> 1) & 1
        dk = (n >> 2) & 1
        wx = 1.0 - ax
        if di == 1:
            wx = ax
        wy = 1.0 - ay
        if dj == 1:
            wy = ay
        wz = 1.0 - az
        if dk == 1:
            wz = az
        iv[n] = _vox(v, i0 + di, j0 + dj, k0 + dk)
        wv[n] = wx * wy * wz
    c = Corners()
    c.i = iv
    c.w = wv
    return c


@wp.func
def _read(arr: wp.array(dtype=float), c: Corners) -> float:
    s = float(0.0)
    for n in range(8):
        if c.i[n] >= 0:
            s += arr[c.i[n]] * c.w[n]
    return s


@wp.func
def planck_v(lam_nm: float, temp: float) -> float:
    lam = lam_nm * 1.0e-9
    return 1.19104e-16 / (lam * lam * lam * lam * lam) / (wp.exp(1.438777e-2 / (lam * temp)) - 1.0)


@wp.func
def _bb_row(v: VolTree, temp: float) -> wp.vec4:
    x = wp.clamp(temp / BB_STEP, 0.0, float(BB_ROWS - 1) - 1.0e-3)
    i = int(x)
    f = x - float(i)
    return v.bb_tab[i] * (1.0 - f) + v.bb_tab[i + 1] * f


@wp.func
def sig_poly(c: wp.vec3, lam: float) -> float:
    if c[2] > 1.0e5:
        return 1.0
    if c[2] < -1.0e5:
        return 0.0
    t = (lam - 360.0) / 470.0
    x = (c[0] * t + c[1]) * t + c[2]
    return 0.5 + x / (2.0 * wp.sqrt(1.0 + x * x))


@wp.func
def _spec4(c: wp.vec3, lam: wp.vec4) -> wp.vec4:
    return wp.vec4(sig_poly(c, lam[0]), sig_poly(c, lam[1]), sig_poly(c, lam[2]), sig_poly(c, lam[3]))


@wp.func
def vol_col4(v: VolTree, lam: wp.vec4, spec: int) -> wp.vec4:
    """The scattering colour at the path's wavelengths (spectral) or as (r, g, b, g) (RGB)."""
    if spec == 1:
        return _spec4(v.col_c, lam)
    return wp.vec4(v.col[0], v.col[1], v.col[2], v.col[1])


@wp.func
def vol_k4(v: VolTree, lam: wp.vec4, spec: int) -> wp.vec4:
    """max(1 - sqrt(absorption colour), 0), as vol_col4."""
    if spec == 1:
        s = _spec4(v.sac_c, lam)
        return wp.vec4(wp.max(1.0 - s[0], 0.0), wp.max(1.0 - s[1], 0.0), wp.max(1.0 - s[2], 0.0),
                       wp.max(1.0 - s[3], 0.0))
    return wp.vec4(v.kab[0], v.kab[1], v.kab[2], v.kab[1])


@wp.func
def _emit(v: VolTree, c: Corners, lam: wp.vec4, spec: int) -> wp.vec4:
    b = v.bb
    if v.has_f == 1:
        b = b * _read(v.flame, c)
    else:  # no flame grid: the grid's active voxels emit (Cycles: the domain), faded over the last half voxel
        occ = float(0.0)
        for q in range(8):
            if c.i[q] >= 0:
                occ += c.w[q]
        b = b * occ
    if b <= 0.0:
        return wp.vec4(0.0)
    temp = v.t_off
    if v.has_t == 1:
        temp = v.t_scale * _read(v.temp, c) + v.t_off
    if temp <= 0.0:
        return wp.vec4(0.0)
    t2 = temp * temp
    inten = SIGMA_SB * (1.0 + b * (t2 * t2 - 1.0)) * v.escale
    if inten <= 0.0:
        return wp.vec4(0.0)
    if temp < BB_MIN_K:  # RGB and spectral alike
        return wp.vec4(0.0)
    row = _bb_row(v, temp)
    if spec == 1:
        tint = _spec4(v.tint_c, lam)
        k = inten * row[3]
        return wp.vec4(tint[0] * planck_v(lam[0], temp), tint[1] * planck_v(lam[1], temp),
                       tint[2] * planck_v(lam[2], temp), tint[3] * planck_v(lam[3], temp)) * k
    rgb = wp.cw_mul(v.tint, wp.vec3(row[0], row[1], row[2])) * inten
    return wp.vec4(rgb[0], rgb[1], rgb[2], rgb[1])


@wp.func
def _avg4(a: wp.vec4) -> float:
    return 0.25 * (a[0] + a[1] + a[2] + a[3])


@wp.func
def _max4(a: wp.vec4) -> float:
    return wp.max(wp.max(a[0], a[1]), wp.max(a[2], a[3]))


@wp.func
def vol_run(v: VolTree, o: wp.vec3, d: wp.vec3, t0: float, t1: float, col4: wp.vec4, k4: wp.vec4,
            lam: wp.vec4, spec: int, shadow: int, seed: int, beta: wp.vec4) -> VolEvent:
    """Delta tracking (shadow = 0) or ratio tracking (shadow = 1) along o + t d over [t0, t1)."""
    ev = VolEvent()
    ev.kind = 0
    ev.t = t1
    ev.beta = beta
    ev.le = wp.vec4(0.0)
    if v.n == 0:
        return ev
    og = (o - v.org) * v.inv_vs + wp.vec3(0.5)
    dg = d * v.inv_vs
    ta = t0
    tb = t1
    for a in range(3):
        bmin = float(v.lo[a] * 8)
        bmax = float((v.lo[a] + v.dim[a]) * 8)
        if wp.abs(dg[a]) < 1.0e-20:
            if og[a] < bmin or og[a] > bmax:
                return ev
        else:
            tn = (bmin - og[a]) / dg[a]
            tf = (bmax - og[a]) / dg[a]
            ta = wp.max(ta, wp.min(tn, tf))
            tb = wp.min(tb, wp.max(tn, tf))
    if ta >= tb:
        return ev
    # leaf-grid DDA
    tm = 0.5 * (ta + wp.min(tb, ta + 1.0e-4 / v.inv_vs))
    p = og + dg * tm
    cell = wp.vec3i(0, 0, 0)
    stp = wp.vec3i(0, 0, 0)
    tnext = wp.vec3(1.0e30)
    tdel = wp.vec3(1.0e30)
    for a in range(3):
        c = int(wp.floor(p[a] / 8.0)) - v.lo[a]
        c = wp.clamp(c, 0, v.dim[a] - 1)
        cell[a] = c
        if dg[a] > 1.0e-20:
            stp[a] = 1
            tnext[a] = (float((v.lo[a] + c + 1) * 8) - og[a]) / dg[a]
            tdel[a] = 8.0 / dg[a]
        elif dg[a] < -1.0e-20:
            stp[a] = -1
            tnext[a] = (float((v.lo[a] + c) * 8) - og[a]) / dg[a]
            tdel[a] = -8.0 / dg[a]
    # rand_init(seed) is pcg(seed): with seed = randi(parent) that is the parent's own next state, so this
    # stream would replay the caller's (the shadow ray re-drew the collision it started at): offset it
    r = wp.rand_init(seed, 0x2545F491)
    t = ta
    count = int(0)
    while t < tb:
        te = wp.min(wp.min(tnext[0], tnext[1]), wp.min(tnext[2], tb))
        m = v.maj[(cell[2] * v.dim[1] + cell[1]) * v.dim[0] + cell[0]]
        if m > 0.0:
            tt = t
            while count < MAX_COLLISIONS:
                count += 1
                tt = tt - wp.log(1.0 - wp.randf(r)) / m
                if tt >= te:
                    break
                c8 = corners(v, og + dg * tt)
                rho = _read(v.dens, c8) * v.dscale
                ss = col4 * rho
                sa = wp.vec4(wp.max(1.0 - col4[0], 0.0) * k4[0], wp.max(1.0 - col4[1], 0.0) * k4[1],
                             wp.max(1.0 - col4[2], 0.0) * k4[2], wp.max(1.0 - col4[3], 0.0) * k4[3]) * rho
                sn = wp.vec4(wp.max(m - ss[0] - sa[0], 0.0), wp.max(m - ss[1] - sa[1], 0.0),
                             wp.max(m - ss[2] - sa[2], 0.0), wp.max(m - ss[3] - sa[3], 0.0))
                if shadow == 1:
                    ev.beta = ev.beta * (1.0 / m)
                    ev.beta = wp.cw_mul(ev.beta, sn)
                    mb = _max4(ev.beta)
                    if mb <= 0.0:
                        ev.kind = 2
                        return ev
                    if mb < 0.05:  # Russian roulette on faint shadow rays
                        if wp.randf(r) >= mb * 10.0:
                            ev.kind = 2
                            ev.beta = wp.vec4(0.0)
                            return ev
                        ev.beta = ev.beta / (mb * 10.0)
                else:
                    if v.bb > 0.0:
                        ev.le = ev.le + wp.cw_mul(ev.beta, wp.cw_mul(_emit(v, c8, lam, spec), wp.vec4(1.0 / m)))
                    pa = _avg4(sa) / m
                    ps = _avg4(ss) / m
                    u = wp.randf(r)
                    if u < pa:
                        ev.kind = 2
                        ev.t = tt
                        ev.beta = wp.vec4(0.0)
                        return ev
                    if u < pa + ps:
                        ev.kind = 1
                        ev.t = tt
                        ev.beta = wp.cw_mul(ev.beta, ss) * (1.0 / (m * ps))
                        return ev
                    pn = 1.0 - pa - ps
                    if pn > 0.0:
                        ev.beta = wp.cw_mul(ev.beta, sn) * (1.0 / (m * pn))
        t = te
        if te >= tb:
            break
        ax = int(0)
        if tnext[1] < tnext[ax]:
            ax = 1
        if tnext[2] < tnext[ax]:
            ax = 2
        cell[ax] = cell[ax] + stp[ax]
        if cell[ax] < 0 or cell[ax] >= v.dim[ax]:
            break
        tnext[ax] = tnext[ax] + tdel[ax]
    return ev


@wp.func
def hg_eval(g: float, cos_t: float) -> float:
    """Henyey-Greenstein phase function; ``cos_t`` between the travel direction and the new one."""
    den = 1.0 + g * g - 2.0 * g * cos_t
    return (1.0 - g * g) / (4.0 * 3.14159265358979 * den * wp.sqrt(den))


@wp.func
def hg_sample(g: float, d: wp.vec3, u1: float, u2: float) -> wp.vec3:
    """A direction from the HG lobe around the travel direction ``d`` (weight 1: pdf = phase)."""
    cos_t = 1.0 - 2.0 * u1
    if wp.abs(g) > 1.0e-3:
        s = (1.0 - g * g) / (1.0 - g + 2.0 * g * u1)
        cos_t = (1.0 + g * g - s * s) / (2.0 * g)
    cos_t = wp.clamp(cos_t, -1.0, 1.0)
    sin_t = wp.sqrt(wp.max(1.0 - cos_t * cos_t, 0.0))
    phi = 6.28318530717959 * u2
    a = wp.vec3(1.0, 0.0, 0.0)
    if wp.abs(d[0]) > 0.9:
        a = wp.vec3(0.0, 1.0, 0.0)
    t = wp.normalize(wp.cross(a, d))
    b = wp.cross(d, t)
    return wp.normalize(t * (sin_t * wp.cos(phi)) + b * (sin_t * wp.sin(phi)) + d * cos_t)


@wp.func
def vol_shadow(v: VolTree, o: wp.vec3, d: wp.vec3, dist: float, col4: wp.vec4, k4: wp.vec4, seed: int) -> wp.vec4:
    """Ratio-tracking transmittance at the path's four channels."""
    ev = vol_run(v, o, d, 0.0, dist, col4, k4, wp.vec4(0.0), 0, 1, seed, wp.vec4(1.0))
    return ev.beta


def _bb_table() -> np.ndarray:
    tab = np.zeros((BB_ROWS, 4), np.float32)
    for i in range(1, BB_ROWS):
        t = i * BB_STEP
        if t < BB_MIN_K:  # below this a blackbody's luminance norm overflows float32; its light is ~1e-4 of a flame's
            continue
        tab[i, :3] = sp.blackbody_srgb(t, 1.0)
        tab[i, 3] = sp.blackbody_norm(t)
    return tab


_BB = None


def _leaf_rows(g: Grid, keys: dict, rows: int) -> np.ndarray:
    out = np.zeros((rows, 512), np.float32)
    for n, t in enumerate(np.asarray(g.tiles, np.int64)):
        out[keys[tuple(t)]] = np.asarray(g.blocks[n], np.float32).reshape(512)
    return out


def empty_tree(device) -> VolTree:
    t = VolTree()
    t.n = 0
    t.dim = wp.vec3i(1, 1, 1)
    t.lo = wp.vec3i(0, 0, 0)
    t.inv_vs = 1.0
    t.leaf = wp.zeros(1, dtype=int, device=device)
    t.maj = wp.zeros(1, dtype=float, device=device)
    z = wp.zeros(1, dtype=float, device=device)
    t.dens, t.temp, t.flame = z, z, z
    t.bb_tab = wp.zeros(2, dtype=wp.vec4, device=device)
    return t


def upload(vol: Volume | None, unit_scale: float, device) -> VolTree:
    """The volume as a VolTree (an empty one when ``vol`` is None)."""
    global _BB
    if vol is None:
        return empty_tree(device)
    grids = [vol.density] + [g for g in (vol.temperature_grid, vol.flame) if g is not None]
    keys: dict = {}
    for g in grids:
        for t in np.asarray(g.tiles, np.int64):
            keys.setdefault(tuple(t), len(keys))
    if not keys:
        return empty_tree(device)
    rows = len(keys)
    dens = _leaf_rows(vol.density, keys, rows)
    temp = _leaf_rows(vol.temperature_grid, keys, rows) if vol.temperature_grid is not None else np.zeros((1, 512), np.float32)
    flame = _leaf_rows(vol.flame, keys, rows) if vol.flame is not None else np.zeros((1, 512), np.float32)
    tl = np.array(list(keys.keys()), np.int64)
    lo = tl.min(0) - 1
    dim = tl.max(0) + 2 - lo
    if int(np.prod(dim)) > 64_000_000:
        raise ValueError(f"volume {vol.name!r}: leaf grid {tuple(dim)} is too large")
    leaf = -np.ones(tuple(dim[::-1]), np.int32)  # [z][y][x]
    idx = tl - lo
    rows_of = np.array(list(keys.values()), np.int32)
    leaf[idx[:, 2], idx[:, 1], idx[:, 0]] = rows_of
    col = np.clip(np.asarray(vol.color, np.float64), 0.0, None)
    ac = np.clip(np.asarray(vol.absorption_color, np.float64), 0.0, None)
    kab = np.maximum(1.0 - np.sqrt(ac), 0.0)
    # extinction bound per unit density: color + max(1 - color, 0) k <= max(color, 1) per channel (spectra in [0, 1])
    cmax = max(1.0, float(col.max()))
    dscale = float(vol.density_scale) * float(unit_scale)
    lmax = np.zeros(tuple(dim[::-1]), np.float32)
    lmax[idx[:, 2], idx[:, 1], idx[:, 0]] = np.abs(dens).max(1)
    emits = np.zeros(tuple(dim[::-1]), bool)
    if vol.blackbody > 0:
        f = flame.max(1) if vol.flame is not None else np.ones(rows, np.float32)
        emits[idx[:, 2], idx[:, 1], idx[:, 0]] = f[rows_of] > 0
    # dilate over the 26 neighbours: trilinear reads near a leaf's face use the next leaf's voxels
    pad = np.pad(lmax, 1)
    epad = np.pad(emits, 1)
    dil = np.zeros_like(lmax)
    edil = np.zeros_like(emits)
    nz, ny, nx = lmax.shape
    for dz in range(3):
        for dy in range(3):
            for dx in range(3):
                dil = np.maximum(dil, pad[dz:dz + nz, dy:dy + ny, dx:dx + nx])
                edil |= epad[dz:dz + nz, dy:dy + ny, dx:dx + nx]
    maj = dil * (dscale * cmax * 1.0001)
    floor = 2.0 / float(vol.density.voxel_size)  # two tentative collisions per voxel where it only emits
    maj = np.where(edil, np.maximum(maj, floor), maj).astype(np.float32)
    if _BB is None:
        _BB = _bb_table()
    t = VolTree()
    t.n = 1
    t.org = wp.vec3(*map(float, vol.density.translation))
    t.inv_vs = 1.0 / float(vol.density.voxel_size)
    t.lo = wp.vec3i(*map(int, lo))
    t.dim = wp.vec3i(*map(int, dim))
    t.leaf = wp.array(leaf.reshape(-1), dtype=int, device=device)
    t.maj = wp.array(maj.reshape(-1), dtype=float, device=device)
    t.dens = wp.array(dens.reshape(-1), dtype=float, device=device)
    t.temp = wp.array(temp.reshape(-1), dtype=float, device=device)
    t.flame = wp.array(flame.reshape(-1), dtype=float, device=device)
    t.has_t = int(vol.temperature_grid is not None)
    t.has_f = int(vol.flame is not None)
    t.dscale = dscale
    t.col = wp.vec3(*map(float, col))
    t.kab = wp.vec3(*map(float, kab))
    t.col_c = wp.vec3(*map(float, sp.uplift(np.minimum(col, 1.0))[0]))
    t.sac_c = wp.vec3(*map(float, sp.uplift(np.minimum(np.sqrt(ac), 1.0))[0]))
    tint = np.clip(np.asarray(vol.blackbody_tint, np.float64), 0.0, None)
    t.tint = wp.vec3(*map(float, tint))
    t.tint_c = wp.vec3(*map(float, sp.uplift(np.minimum(tint, 1.0))[0]))
    t.g = float(vol.anisotropy)
    t.bb = float(vol.blackbody)
    t.t_scale = float(vol.temperature_scale)
    t.t_off = float(vol.temperature)
    t.escale = float(unit_scale)
    t.bb_tab = wp.array(_BB, dtype=wp.vec4, device=device)
    return t
