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
from types import SimpleNamespace

import numpy as np

from . import spectral as sp

SIGMA_SB = 5.670373e-8 * 1.0e-6 / math.pi  # Cycles' blackbody intensity scale (Stefan-Boltzmann / pi, 1e-6)
SOOT_K = 8.75  # 1/m that glowing soot absorbs per part per million (6 pi E(m) / wavelength at 560 nm, E(m) = 0.26)
SOOT_WHITE_K = 1800.0  # an opaque sheet of soot this hot has radiance ``Volume.blackbody`` (soot fires)
BB_STEP = 20.0  # kelvin per row of the blackbody table
BB_ROWS = 2501  # 0 .. 50 000 K
BB_MIN_K = 400.0  # cooler voxels do not glow here (sigma T^4 at 400 K is 1/40 of 1000 K, and nearly all infrared)
MAX_COLLISIONS = 200000


@dataclass
class Grid:
    """One sparse grid: leaf coordinates ``tiles`` (n, 3) (voxel = tile * 8 + local), ``blocks`` (n, 8, 8, 8)
    indexed [x, y, z]; voxel (i, j, k) has its centre at ``translation + (i, j, k) * voxel_size`` (OpenVDB,
    as ``orrunfx.gas.vdb`` writes and reads). ``copies`` = (m leaf coordinates, the block each shows again): blocks
    that repeat all over a sky are held once."""

    tiles: np.ndarray
    blocks: np.ndarray
    voxel_size: float
    translation: tuple = (0.0, 0.0, 0.0)
    copies: tuple | None = None

    @staticmethod
    def of(g) -> "Grid":
        if isinstance(g, Grid):
            return g
        if isinstance(g, dict):
            return Grid(np.asarray(g["tiles"]), np.asarray(g["blocks"]), float(g["voxel_size"]),
                        tuple(map(float, g.get("translation", (0.0, 0.0, 0.0)))))
        return Grid(np.asarray(g.tiles), np.asarray(g.blocks), float(g.voxel_size), tuple(map(float, g.translation)))


GLOW_FROM = ("density", "temperature", "flame", "glow")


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
    # a fire that burned with oxygen: ``flame`` is soot in parts per million. It absorbs SOOT_K per metre and ppm and
    # glows by Planck's law at its temperature (Kirchhoff), ``blackbody`` times an opaque sheet's light at SOOT_WHITE_K
    soot: bool = False
    name: str = ""
    meta: dict = field(default_factory=dict)
    look: str = ""  # the GAS_LOOKS name it was made with
    # a free glow, besides the fire's blackbody: ``glow`` x what it follows ("density", "temperature" (over the air, as
    # a share of its hottest), "flame" or "glow", a grid of its own), in glow_color going over to glow_color2 where that is 1
    glow: float = 0.0  # radiance per metre
    glow_color: tuple = (0.1, 0.4, 1.0)
    glow_color2: tuple = (0.6, 0.85, 1.0)
    glow_from: str = "density"
    glow_grid: Grid | None = None
    # colours of their own at every voxel (blocks (n, 8, 8, 8, 3) on the density's lattice), in place of ``color`` and of
    # ``glow`` and its colours: what light it scatters (0 to 1), and what it gives [radiance per metre]
    color_grid: Grid | None = None
    glow_rgb: Grid | None = None
    # motion blur: how fast the gas goes (blocks (n, 8, 8, 8, 3) on the density's lattice), times ``velocity_scale`` in scene
    # units a frame (Blender's Velocity Scale and unit in one)
    velocity: Grid | None = None
    velocity_scale: float = 1.0

    def __post_init__(self):
        self.density = Grid.of(self.density)
        if self.temperature_grid is not None:
            self.temperature_grid = Grid.of(self.temperature_grid)
        if self.flame is not None:
            self.flame = Grid.of(self.flame)
        if self.glow_grid is not None:
            self.glow_grid = Grid.of(self.glow_grid)
        for k in ("color_grid", "glow_rgb", "velocity"):
            if getattr(self, k) is not None:
                setattr(self, k, Grid.of(getattr(self, k)))
        if self.glow_from not in GLOW_FROM:
            raise ValueError(f"glow_from must be one of {GLOW_FROM}")
        for g in (self.temperature_grid, self.flame, self.glow_grid, self.color_grid, self.glow_rgb, self.velocity):
            if g is not None and (abs(g.voxel_size - self.density.voxel_size) > 1e-9 * self.density.voxel_size
                                  or np.abs(np.subtract(g.translation, self.density.translation)).max()
                                  > 1e-6 * self.density.voxel_size):
                raise ValueError("volume grids must share the density grid's voxel lattice")
        if not -1.0 < self.anisotropy < 1.0:
            raise ValueError("anisotropy must be in (-1, 1)")


# Principled Volume colours of the gas looks: (scattering colour, absorption colour). "soot" is the look of
# orrunfx.render.blender_pyro (single-scatter albedo 0.5, oil or wreckage smoke); "smoke" is pale wood smoke or
# steam, albedo ~0.92, with Houdini Pyro's suggested warm absorption tint (sidefx.com/docs/houdini/pyro/shading).
GAS_LOOKS = {"soot": ((0.46, 0.43, 0.40), (0.02, 0.02, 0.02)),
             "smoke": ((0.86, 0.85, 0.83), (0.425, 0.36, 0.30)),
             "dust": ((0.74, 0.70, 0.64), (0.36, 0.31, 0.26)),
             "cloud": ((1.0, 1.0, 1.0), (0.0, 0.0, 0.0))}  # water droplets: all of the light is scattered
# a look whose density grid is not smoke: (extinction per unit density [1/m], anisotropy)
LOOK_MEDIUM = {"cloud": (1.0, 0.6)}  # weather/look.py: the grid is the extinction itself
WHITE_LOOKS = ("cloud", "haze")  # media that absorb nothing ("haze": falling rain and snow, as fog)
CLOUD_BOUNCES = 1024  # nothing is absorbed: a path scatters until it leaves (some 20 times on average, a few 500)


FIRE_EXPOSURE = 200.0  # radiance of opaque 1800 K soot in the pyro look: the one exposure every fire shares


def pyro_volume(grids: dict, ambient: float, density: float = 6.0, flame: float = 6.0, look: str = "soot",
                brightness: float = 1.0, fire: str = "flame", drawn: dict | None = None) -> Volume:
    """The pyro look (``GAS_LOOKS[look]`` scatters, fire is a blackbody at temperature + ambient, brightness from
    flame times ``brightness``, the Gas Domain's) over a gas cache's grids (``read_vdb`` output). ``fire`` "soot": the
    flame grid is soot in ppm and glows by Planck's law (Gas Domain ``combustion`` "oxygen"). ``drawn``: the domain's
    look settings (``GasDomain.drawn``), all neutral when missing: smoke_color (times the look's), smoke_opacity,
    smoke_scatter (anisotropy), flame_tint, flame_brightness."""
    drawn = drawn or {}
    brightness = float(drawn.get("flame_brightness", brightness))
    soot = fire == "soot"
    color, absorption = GAS_LOOKS[look]
    density, anisotropy = LOOK_MEDIUM.get(look, (density, float(drawn.get("smoke_scatter", 0.3))))
    color = tuple(c * float(t) for c, t in zip(color, drawn.get("smoke_color", (1.0,) * 3), strict=True))
    density *= float(drawn.get("smoke_opacity", 1.0))
    return Volume(grids["density"], grids.get("temperature"), grids.get("flame"), density_scale=density,
                  color=color, absorption_color=absorption, anisotropy=anisotropy,
                  blackbody=(FIRE_EXPOSURE if soot else flame) * brightness if "flame" in grids else 0.0,
                  blackbody_tint=tuple(map(float, drawn.get("flame_tint", (1.0,) * 3))),
                  temperature=float(ambient), soot=soot, name="pyro", look=look)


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


def bb_table() -> np.ndarray:
    """The blackbody table (colour of luminance 1, spectral norm; a row per ``BB_STEP`` kelvin), made once."""
    global _BB
    if _BB is None:
        _BB = _bb_table()
    return _BB


def _leaf_rows(g: Grid, keys: dict, rows: int, spare: tuple | float = 0.0) -> np.ndarray:
    """The grid's values by leaf row, 0 (or ``spare``, for colours) where it has no leaf."""
    out = np.zeros((rows, 512, *np.shape(spare)), np.float32)
    out[...] = spare
    if len(g.tiles):
        out[[keys[tuple(t)] for t in np.asarray(g.tiles, np.int64)]] = np.asarray(g.blocks, np.float32).reshape(-1, *out.shape[1:])
    return out


def _power(vol: Volume, dens, temp, flame, glow, rgb) -> np.ndarray:
    """About how much light each leaf gives (volume.slang vol_emit + vol_glow at its voxels): what light samples go by."""
    p = np.zeros(len(dens))
    if vol.blackbody > 0:
        t = float(vol.temperature) + (float(vol.temperature_scale) * temp.astype(np.float64) if vol.temperature_grid is not None else 0.0)
        t = np.where(np.broadcast_to(t, dens.shape) >= BB_MIN_K, t, 0.0)
        b = float(vol.blackbody) * (flame if vol.flame is not None else np.ones_like(dens))
        if vol.soot and vol.flame is not None:  # by Wien at 560 nm, close enough to Planck to choose by
            hot = np.exp(-25690.0 * (1.0 / np.maximum(t, BB_MIN_K) - 1.0 / SOOT_WHITE_K))
            p += (np.where(t > 0, b * SOOT_K * hot, 0.0)).sum(1) * float(np.mean(vol.blackbody_tint))
        else:
            p += (np.where((t > 0) & (b > 0), 1.0 + b * (t**4 - 1.0), 0.0) * (5.670373e-8 * 1.0e-6 / np.pi)).sum(1) * float(np.mean(vol.blackbody_tint))
    if rgb is not None:
        p += rgb[..., 3:].astype(np.float64).mean(-1).sum(1)
    elif glow is not None:
        a, b = (np.maximum(np.asarray(c, float), 0.0).mean() for c in (vol.glow_color, vol.glow_color2))
        g = glow.astype(np.float64)
        p += ((a + (b - a) * np.clip(g, 0.0, 1.0)) * g).sum(1) * float(vol.glow)
    return p * float(vol.density.voxel_size) ** 3


MAX_REACH = 48  # voxels the gas may go between the frame and the shutter's end; faster gas blurs over this much


def _spread(a: np.ndarray, times: int = 1) -> np.ndarray:
    """The largest value of each cell and its 26 neighbours, ``times`` over."""
    for _ in range(times):
        for ax in range(3):
            lead = np.moveaxis(a, ax, 0)
            out = lead.copy()
            np.maximum(out[1:], lead[:-1], out=out[1:])
            np.maximum(out[:-1], lead[1:], out=out[:-1])
            a = np.moveaxis(out, 0, ax)
    return a


def _farthest(a: np.ndarray, step: np.ndarray) -> np.ndarray:
    """For each cell the largest value of ``a`` within ``step`` cells of it (and always in its neighbours)."""
    out = grown = _spread(a)
    for k in range(2, int(step.max(initial=0)) + 1):
        grown = _spread(grown)
        out = np.where(step >= k, grown, out)
    return out


def moves(vol: Volume) -> bool:
    return vol.velocity is not None and vol.velocity_scale != 0.0 and vol.density.copies is None \
        and len(vol.velocity.tiles) > 0 and bool(np.any(vol.velocity.blocks))


def _coarse(g: Grid, dens: Grid) -> dict[tuple, np.ndarray]:
    """A velocity grid by the density's leaves, each (4, 4, 4, 3): a value every other voxel. It may come so (blocks of 4), on
    the density's own lattice, or on any other."""
    b = np.nan_to_num(np.asarray(g.blocks, np.float32))
    tiles = [tuple(t) for t in np.asarray(g.tiles, np.int64).tolist()]
    if b.shape[1] == 4:
        return dict(zip(tiles, b, strict=True))
    h, H = float(dens.voxel_size), float(g.voxel_size)
    if abs(H / h - 1.0) < 1e-4 and np.allclose(g.translation, dens.translation, atol=1e-3 * h):
        return dict(zip(tiles, b.reshape(len(b), 4, 2, 4, 2, 4, 2, 3).mean((2, 4, 6)), strict=True))
    at = {t: i for i, t in enumerate(tiles)}
    cells = np.stack(np.meshgrid(*[np.arange(4)] * 3, indexing="ij"), -1).reshape(-1, 3) * 2 + 0.5
    out = {}
    for t in np.asarray(dens.tiles, np.int64):
        v = np.round(((t * 8 + cells) * h + np.asarray(dens.translation) - np.asarray(g.translation)) / H).astype(np.int64)
        leaf, place = v // 8, v % 8
        rows = np.array([at.get(tuple(q), -1) for q in leaf.tolist()])
        if (rows >= 0).any():
            out[tuple(t.tolist())] = np.where((rows >= 0)[:, None], b[rows, place[:, 0], place[:, 1], place[:, 2]], 0.0).reshape(4, 4, 4, 3)
    return out


def _motion(vol: Volume, keys: dict, longest: float) -> np.ndarray:
    """The leaves' velocities [voxels a frame], (rows, 4, 4, 4, 3). Adds the empty leaves that gas reaches within
    ``longest`` frames to ``keys``; what blows there goes on as fast as the gas next to it."""
    g = vol.velocity
    k = float(vol.velocity_scale) / float(vol.density.voxel_size)
    given = _coarse(g, vol.density)
    top = MAX_REACH / max(longest, 1e-9)
    for t, b in given.items():
        b = b * k
        given[t] = b * np.minimum(1.0, top / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-30))
    vel = {t: given[t] for t in keys if t in given}
    # rings of leaves outwards, as far as each gas leaf's own speed carries
    near = [(i, j, m) for i in (-1, 0, 1) for j in (-1, 0, 1) for m in (-1, 0, 1) if i or j or m]
    front = {}
    for t in list(keys):
        v = vel.get(t)
        if v is not None:
            reach = float(np.abs(v).max()) * longest
            if reach > 0.01:
                front[t] = (reach, v.reshape(-1, 3).mean(0))
    while front:
        found: dict = {}
        for t, (reach, mean) in front.items():
            for d in near:
                q = (t[0] + d[0], t[1] + d[1], t[2] + d[2])
                if q in keys:
                    continue
                f = found.setdefault(q, [0.0, np.zeros(3), 0])
                f[0], f[1], f[2] = max(f[0], reach - 8.0), f[1] + mean, f[2] + 1
        front = {}
        for q, (reach, total, n) in found.items():
            mean = total / n
            keys[q] = len(keys)
            vel[q] = given[q] if q in given else np.broadcast_to(mean.astype(np.float32), (4, 4, 4, 3))
            if reach > 0.0:
                front[q] = (reach, mean)
    out = np.zeros((len(keys), 4, 4, 4, 3), np.float32)
    for t, v in vel.items():
        out[keys[t]] = v
    return out


def empty_tree():
    return SimpleNamespace(n=0)


def upload(vol: Volume | None, unit_scale: float, longest: float = 0.0) -> SimpleNamespace:
    """The volume as the renderer's arrays and constants (``n`` = 0 when there is none): the leaf grid, majorants,
    density / temperature / flame voxel rows (512 a leaf), colours and their spectra, the blackbody table. ``longest``: how far from the frame the shutter
    reaches [frames]; over 0, a volume with a velocity grid moves meanwhile."""
    if vol is None:
        return empty_tree()
    grids = [vol.density] + [g for g in (vol.temperature_grid, vol.flame, vol.glow_grid, vol.color_grid, vol.glow_rgb) if g is not None]
    keys: dict = {}
    for g in grids:
        for t in np.asarray(g.tiles, np.int64):
            keys.setdefault(tuple(t), len(keys))
    if not keys:
        return empty_tree()
    vel = _motion(vol, keys, longest) if longest > 0.0 and moves(vol) else None
    rows = len(keys)
    dens = _leaf_rows(vol.density, keys, rows)
    temp = _leaf_rows(vol.temperature_grid, keys, rows) if vol.temperature_grid is not None else np.zeros((1, 512), np.float32)
    flame = _leaf_rows(vol.flame, keys, rows) if vol.flame is not None else np.zeros((1, 512), np.float32)
    glow = rgb = None
    if vol.color_grid is not None or vol.glow_rgb is not None:
        own = tuple(np.clip(np.asarray(vol.color, float), 0.0, 1.0))
        rgb = np.zeros((rows, 512, 6), np.float32)
        rgb[..., :3] = np.clip(_leaf_rows(vol.color_grid, keys, rows, own), 0.0, 1.0) if vol.color_grid is not None else own
        if vol.glow_rgb is not None:
            rgb[..., 3:] = np.maximum(_leaf_rows(vol.glow_rgb, keys, rows, (0.0, 0.0, 0.0)), 0.0) * float(unit_scale)
            glow = rgb[..., 3:].max(-1)
    elif vol.glow > 0:
        src = {"density": vol.density, "temperature": vol.temperature_grid, "flame": vol.flame, "glow": vol.glow_grid}[vol.glow_from]
        if src is not None:
            glow = np.maximum(dens if src is vol.density else _leaf_rows(src, keys, rows), 0.0)
            if vol.glow_from == "temperature":
                glow = glow / max(float(glow.max()), 1e-30)
    tl = np.array(list(keys.keys()), np.int64)
    rows_of = np.array(list(keys.values()), np.int32)
    if vol.density.copies is not None:
        at, what = (np.asarray(a, np.int64) for a in vol.density.copies)
        own = np.array([keys[tuple(t)] for t in np.asarray(vol.density.tiles, np.int64)], np.int32)
        tl, rows_of = np.concatenate([tl, at.reshape(-1, 3)]), np.concatenate([rows_of, own[what]])
    lo = tl.min(0) - 1
    dim = tl.max(0) + 2 - lo
    if int(np.prod(dim)) > 64_000_000:
        raise ValueError(f"volume {vol.name!r}: leaf grid {tuple(dim)} is too large")
    leaf = -np.ones(tuple(dim[::-1]), np.int32)  # [z][y][x]
    idx = tl - lo
    leaf[idx[:, 2], idx[:, 1], idx[:, 0]] = rows_of
    col = np.clip(np.asarray(vol.color, np.float64), 0.0, None)
    ac = np.clip(np.asarray(vol.absorption_color, np.float64), 0.0, None)
    kab = np.maximum(1.0 - np.sqrt(ac), 0.0)
    # extinction bound per unit density: color + max(1 - color, 0) k <= max(color, 1) per channel (spectra in [0, 1])
    cmax = max(1.0, float(col.max()))
    dscale = float(vol.density_scale) * float(unit_scale)
    lmax = np.zeros(tuple(dim[::-1]), np.float32)
    lmax[idx[:, 2], idx[:, 1], idx[:, 0]] = np.abs(dens).max(1)[rows_of] * (dscale * cmax)
    if vol.soot and vol.flame is not None:  # soot absorbs too: the bound covers smoke and soot together
        lsoot = np.zeros_like(lmax)
        lsoot[idx[:, 2], idx[:, 1], idx[:, 0]] = np.abs(flame).max(1)[rows_of]
        lmax += lsoot * (SOOT_K * float(unit_scale))
    emits = np.zeros(tuple(dim[::-1]), bool)
    if vol.blackbody > 0:
        f = flame.max(1) if vol.flame is not None else np.ones(rows, np.float32)
        emits[idx[:, 2], idx[:, 1], idx[:, 0]] = f[rows_of] > 0
    if glow is not None:
        emits[idx[:, 2], idx[:, 1], idx[:, 0]] |= (glow.max(1) > 0)[rows_of]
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
    if vel is not None:  # each leaf's bound holds for all the gas that may be in it while the shutter is open
        fast = np.zeros_like(lmax)
        fast[idx[:, 2], idx[:, 1], idx[:, 0]] = (np.abs(vel).reshape(rows, -1).max(1) * longest)[rows_of]
        step = np.zeros(lmax.shape, np.int32)
        for _ in range(2):  # (the velocity it goes by is itself looked up that far away)
            fast = _farthest(fast, step)
            step = np.where(fast > 0, np.ceil((fast + 1.0) / 8.0), 0).astype(np.int32)
        dil, edil = np.maximum(dil, _farthest(lmax, step)), edil | (_farthest(emits.astype(np.float32), step) > 0)
    maj = dil * 1.0001
    floor = 2.0 / float(vol.density.voxel_size)  # two tentative collisions per voxel where it only emits
    maj = np.where(edil, np.maximum(maj, floor), maj).astype(np.float32)
    t = SimpleNamespace(n=1)
    t.org = tuple(map(float, vol.density.translation))
    t.inv_vs = 1.0 / float(vol.density.voxel_size)
    t.lo = tuple(map(int, lo))
    t.dim = tuple(map(int, dim))
    t.leaf = leaf.reshape(-1)
    t.maj = maj.reshape(-1)
    t.dens = dens.reshape(-1)
    t.temp = temp.reshape(-1)
    t.flame = flame.reshape(-1)
    t.glow = None if glow is None else glow.reshape(-1)
    t.vel = vel
    t.rgb = None if rgb is None else np.concatenate([rgb[..., :3], np.zeros_like(rgb[..., :1]), rgb[..., 3:], np.zeros_like(rgb[..., :1])], -1).reshape(-1, 4)
    power = np.zeros(tuple(dim[::-1]))
    power[idx[:, 2], idx[:, 1], idx[:, 0]] = _power(vol, dens, temp, flame, glow, rgb)[rows_of]
    t.power = np.where(maj > 0, power, 0.0).reshape(-1)
    top = max(float(t.power.max()), 1e-300)
    leaves = float((t.power / top).sum()) ** 2 / max(float(((t.power / top) ** 2).sum()), 1e-300)  # about how many share the light
    t.deep = 8.0 * float(vol.density.voxel_size) * max(leaves, 1.0) ** (1.0 / 3.0)
    t.glow_colour, t.glow_colour2 = (tuple(float(max(c, 0.0)) for c in x) for x in (vol.glow_color, vol.glow_color2))
    t.glow_strength = float(vol.glow) * float(unit_scale)
    t.has_t = int(vol.temperature_grid is not None)
    t.soot = int(vol.soot and vol.flame is not None)
    t.has_f = int(vol.flame is not None)
    t.dscale = dscale
    t.col = tuple(map(float, col))
    t.kab = tuple(map(float, kab))
    t.col_c = tuple(map(float, sp.uplift(np.minimum(col, 1.0))[0]))
    t.sac_c = tuple(map(float, sp.uplift(np.minimum(np.sqrt(ac), 1.0))[0]))
    tint = np.clip(np.asarray(vol.blackbody_tint, np.float64), 0.0, None)
    t.tint = tuple(map(float, tint))
    t.tint_c = tuple(map(float, sp.uplift(np.minimum(tint, 1.0))[0]))
    t.g = float(vol.anisotropy)
    t.bb = float(vol.blackbody)
    t.t_scale = float(vol.temperature_scale)
    t.t_off = float(vol.temperature)
    t.escale = float(unit_scale)
    t.bb_tab = bb_table()
    return t
