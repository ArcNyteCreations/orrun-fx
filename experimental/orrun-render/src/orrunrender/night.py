# SPDX-License-Identifier: GPL-3.0-or-later
"""The night sky: stars, a milky way and moons behind everything, added to whatever world the scene has
(docs/plans/night-sky-and-move.md; the shader is ``slang/night.slang``).

``Scene.night`` is a plain dict (``orrunfx.look.Night`` as saved; ``DEFAULTS`` and ``MOON`` fill what is missing), so
the renderer never imports the app. ``arrays`` turns it into the shader's buffers; ``radiance`` is the same sky worked
out separately in numpy, which the tests hold the shader against.

Directions: +Y is north, +X east, +Z up; an azimuth is degrees clockwise from north, as Blender's Sun Rotation.
Angles are degrees in the dict and radians in the buffers. Brightness: a star of magnitude 0 brings ``STAR_FLUX`` at
the camera (radiance x solid angle), so its light in the picture doesn't depend on the picture's size; a moon's
``brightness`` is the radiance of a white, fully lit piece of it.
"""

from __future__ import annotations

import functools
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / "data"
DEFAULTS = {
    "stars": True, "catalog": "invented", "seed": 0, "density": 1.0, "brightness": 1.0, "faintest": 7.0,
    "size": 0.02, "saturation": 1.0, "twinkle": 0.0, "latitude": 45.0, "turn": 0.0, "turn_speed": 0.0, "haze": 0.5,
    "below_horizon": False, "milky_way": 1.0, "milky_way_color": (1.0, 0.96, 0.92), "milky_way_dust": 1.0,
    "milky_way_tilt": 60.0, "milky_way_turn": 0.0, "moons": (), "time": 0.0,
}  # fmt: skip
MOON = {
    "name": "Moon", "azimuth": 0.0, "elevation": 25.0, "size": 0.52, "phase": 0.5, "tilt": 0.0,
    "color": (1.0, 0.98, 0.94), "color2": (0.5, 0.42, 0.36), "brightness": 2.0, "surface": "moon", "seed": 0,
    "contrast": 1.0, "relief": 1.0, "surface_turn": 0.0, "roll": 0.0, "glow": 0.3, "glow_size": 3.0, "dark_side": 0.01,
    "light": 0.0, "light_color": (0.72, 0.82, 1.0), "enabled": True,
}  # fmt: skip
SURFACES = ("moon", "cratered", "smooth", "banded", "ice", "lava")
CATALOGS = ("invented", "earth")
MAX_MOONS = 8
STAR_FLUX = 3.2e-6
BAND_GAIN = 0.03  # radiance of the milky way's bright parts at milky_way = 1
FAINTEST = 8.0  # the catalogue stops here
EXTINCTION = np.array([0.10, 0.17, 0.32])  # magnitudes-ish (nepers) a unit of air mass takes, red, green, blue
CELLS = 48  # a cube face's star cells across (1.9 degrees each at its middle)
STAR_REACH = 3.0  # a star is drawn out to this many of its radii
STAR_MOST = math.radians(0.3)  # and no further than this
FAR = 1.0e6  # where the second and later moons' lamps stand [scene units]
MAP_W, MAP_H = 2048, 1024
LEVELS = 6  # copies of a moon's map, each half the size of the one before
BAND_W, BAND_H = 2048, 1024
SLOPE = 0.5  # the slope a map's byte ends at
GALACTIC_POLE, GALACTIC_CENTRE = (192.8595, 27.1283), (266.405, -28.936)  # ra, dec (J2000)
MOON_ROWS = 7


def filled(night: dict) -> dict:
    """``night`` with every setting, moons too (those that are off left out)."""
    n = {**DEFAULTS, **{k: v for k, v in dict(night).items() if v is not None}}
    n["moons"] = [{**MOON, **dict(m)} for m in n["moons"] or ()]
    n["moons"] = [m for m in n["moons"] if m["enabled"]][:MAX_MOONS]
    return n


def plain(night: dict) -> dict:
    """``filled``, as numbers, words and lists only (what a saved scene holds)."""
    def tidy(v):
        if isinstance(v, dict):
            return {k: tidy(x) for k, x in v.items()}
        if isinstance(v, (list, tuple, np.ndarray)):
            return [tidy(x) for x in v]
        return v.item() if isinstance(v, np.generic) else v

    return tidy({k: v for k, v in filled(night).items() if k in DEFAULTS})


# -- directions ---------------------------------------------------------------------------------------------------------
def direction(azimuth: float, elevation: float) -> np.ndarray:
    a, e = math.radians(azimuth), math.radians(elevation)
    return np.array([math.cos(e) * math.sin(a), math.cos(e) * math.cos(a), math.sin(e)])


def radec(ra, dec) -> np.ndarray:
    a, d = np.radians(ra), np.radians(dec)
    return np.stack([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)], -1)


def sky_matrix(latitude: float, turn: float) -> np.ndarray:
    """World directions to the star map's (right ascension 0 = x, its pole = z): seen from ``latitude`` with the right
    ascension ``turn`` (the local sidereal time, in degrees) due south."""
    p, t = math.radians(latitude), math.radians(turn)
    east = np.array([-math.sin(t), math.cos(t), 0.0])
    up = np.array([math.cos(p) * math.cos(t), math.cos(p) * math.sin(t), math.sin(p)])
    north = np.cross(up, east)
    return np.stack([east, north, up], 1)


def air(z, haze: float, below: bool) -> np.ndarray:
    """What the air lets through towards directions of height ``z`` (their z), against straight up: (..., 3)."""
    z = np.asarray(z, np.float64)
    if haze <= 0.0:
        t = np.ones((*z.shape, 3))
    else:
        s = np.clip(z, 0.0, 1.0)
        deg = np.degrees(np.arcsin(s))
        mass = 1.0 / (s + 0.50572 * (deg + 6.07995) ** -1.6364)  # Kasten and Young 1989
        t = np.exp(-haze * EXTINCTION * np.maximum(mass - 1.0, 0.0)[..., None])
    if not below:
        t = t * _smooth(-0.004, 0.004, z)[..., None]
    return t


def _smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# -- noise on the sphere ------------------------------------------------------------------------------------------------
def _hash(ix, iy, iz, seed: int) -> np.ndarray:
    h = (ix.astype(np.uint32) * np.uint32(374761393)) ^ (iy.astype(np.uint32) * np.uint32(668265263)) \
        ^ (iz.astype(np.uint32) * np.uint32(2147483647)) ^ np.uint32((seed * 2654435761) & 0xFFFFFFFF)
    h = (h ^ (h >> np.uint32(13))) * np.uint32(1274126177)
    h = (h ^ (h >> np.uint32(16))) * np.uint32(2246822519)
    return (h ^ (h >> np.uint32(13))).astype(np.float32) / np.float32(4294967296.0)


def _noise(p: np.ndarray, seed: int) -> np.ndarray:
    """Value noise 0..1 at points (..., 3)."""
    i = np.floor(p).astype(np.int32)
    f = (p - i).astype(np.float32)
    f = f * f * (3.0 - 2.0 * f)
    out = np.zeros(p.shape[:-1], np.float32)
    for k in range(8):
        o = (k & 1, (k >> 1) & 1, k >> 2)
        w = 1.0
        for a in range(3):
            w = w * (f[..., a] if o[a] else 1.0 - f[..., a])
        out += w * _hash(i[..., 0] + o[0], i[..., 1] + o[1], i[..., 2] + o[2], seed)
    return out


_POOL = ThreadPoolExecutor(min(8, os.cpu_count() or 1), thread_name_prefix="night")  # numpy lets go of the lock


def _fbm(p: np.ndarray, seed: int, octaves: int, gain: float = 0.5, ridged: bool = False) -> np.ndarray:
    """Octaves of ``_noise`` at points (rows, ..., 3), 0..1; ``ridged`` has sharp crests. Worked out in blocks of rows."""
    blocks = np.array_split(p, max(1, min(8, len(p))))
    return np.concatenate(list(_POOL.map(lambda q: _octaves(q, seed, octaves, gain, ridged), blocks)))


def _lines(p: np.ndarray, seed: int, wide: float) -> np.ndarray:
    """Thin winding cracks, 0..1: where a warped noise crosses its middle, ``wide`` being half their width."""
    w = np.stack([_fbm(p * 2.6 + 11.0 * k, seed + k, 5, 0.6) - 0.5 for k in range(3)], -1)
    out = np.zeros(p.shape[:-1], np.float32)
    for k, f in enumerate((1.7, 3.4)):
        n = np.abs(_fbm(p * f + 1.5 * w + 31.0 * k, seed + 5 + k, 1) - 0.5)
        out = np.maximum(out, (1.0 - 0.35 * k) * _smooth(wide * f, 0.25 * wide * f, n))
    return out


def _octaves(p: np.ndarray, seed: int, octaves: int, gain: float, ridged: bool) -> np.ndarray:
    out, amp, total = np.zeros(p.shape[:-1], np.float32), 1.0, 0.0
    q = p.astype(np.float32)
    for o in range(octaves):
        n = _noise(q, seed * 31 + o)
        out += amp * ((1.0 - np.abs(2.0 * n - 1.0)) if ridged else n)
        total += amp
        amp *= gain
        q = q * 2.03 + 17.3
    return out / total


def _sphere(w: int, h: int) -> np.ndarray:
    """Unit vectors of an equirect map's texels: longitude 0 in the middle column, latitude 90 in the top row."""
    lon = ((np.arange(w) + 0.5) / w - 0.5) * 2.0 * math.pi
    lat = (0.5 - (np.arange(h) + 0.5) / h) * math.pi
    lon, lat = np.meshgrid(lon, lat)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1).astype(np.float32)


# -- the stars ----------------------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def earth_stars() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Earth's stars to magnitude 8 (Hipparcos, through d3-celestial, BSD-3): directions (n, 3), magnitudes, B-V."""
    with np.load(DATA / "stars.npz") as z:
        ra, dec = z["ra"].astype(np.float64) * 360.0 / 2**24, z["dec"].astype(np.float64) * 90.0 / 2**22
        return radec(ra, dec), z["mag"].astype(np.float64) / 100.0, z["bv"].astype(np.float64) / 100.0


def band_frame(n: dict) -> np.ndarray:
    """Rows: the milky way's centre, the direction along it, its pole, in the star map's directions."""
    if n["catalog"] == "earth":
        c, z = radec(*GALACTIC_CENTRE), radec(*GALACTIC_POLE)
    else:
        z = radec(n["milky_way_turn"], 90.0 - n["milky_way_tilt"])
        c = np.cross(z, np.cross([0.0, 0.0, 1.0] if abs(z[2]) < 0.999 else [1.0, 0.0, 0.0], z))
        c /= np.linalg.norm(c)
    z = z - c * (z @ c)
    z /= np.linalg.norm(z)
    return np.stack([c, np.cross(z, c), z])


def _count(mag: float) -> float:
    """How many stars a real sky has down to a magnitude (a fit to the Hipparcos counts, 0 to 8)."""
    return 41000.0 * 10.0 ** (0.46 * (mag - 8.0))


@functools.lru_cache(maxsize=4)
def _invented(seed: int, density: float, faintest: float, tilt: float, turn: float):
    rng = np.random.default_rng([seed, 7])
    n = int(round(density * _count(faintest)))
    # magnitudes in order of brightness, so asking for more stars (fainter ones) never moves those already there
    u = np.sort(rng.random(int(round(density * _count(FAINTEST)))))
    mag = 8.0 + np.log10(np.maximum(u, 1e-9)) / 0.46
    rng = np.random.default_rng([seed, 8])
    d = rng.normal(size=(len(u), 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    # fainter stars crowd towards the milky way
    crowd = rng.random(len(u)) < np.clip(0.10 + 0.05 * mag, 0.1, 0.5)
    F = band_frame({"catalog": "invented", "milky_way_tilt": tilt, "milky_way_turn": turn})
    b = rng.normal(size=len(u)) * 0.16
    lon = rng.random(len(u)) * 2.0 * math.pi
    lon = np.where(rng.random(len(u)) < 0.3, rng.normal(size=len(u)) * 0.6, lon)
    near = np.stack([np.cos(b) * np.cos(lon), np.cos(b) * np.sin(lon), np.sin(b)], -1) @ F
    d = np.where(crowd[:, None], near, d)
    bv = rng.choice(np.array([-0.18, -0.08, 0.0, 0.1, 0.28, 0.45, 0.62, 0.9, 1.05, 1.25, 1.55]), len(u),
                    p=[0.07, 0.13, 0.13, 0.1, 0.08, 0.1, 0.07, 0.08, 0.13, 0.06, 0.05]) + rng.normal(size=len(u)) * 0.05
    return d[:n], mag[:n], bv[:n]


def star_list(night: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(directions in the star map (n, 3), magnitude, colour (n, 3) of luminance 1) of the stars drawn."""
    n = filled(night)
    if not n["stars"] or n["brightness"] <= 0.0:
        return np.zeros((0, 3)), np.zeros(0), np.zeros((0, 3))
    faintest = min(float(n["faintest"]), FAINTEST)
    if n["catalog"] == "earth":
        d, mag, bv = earth_stars()
        keep = mag <= faintest
        d, mag, bv = d[keep], mag[keep], bv[keep]
    else:
        d, mag, bv = _invented(int(n["seed"]), float(n["density"]), faintest, float(n["milky_way_tilt"]),
                               float(n["milky_way_turn"]))
    c = star_colour(bv)
    c = 1.0 + (c - 1.0) * float(n["saturation"])
    c = np.maximum(c, 0.02)
    return d, mag, c / (c @ [0.2126, 0.7152, 0.0722])[:, None]


def star_colour(bv) -> np.ndarray:
    """Linear Rec.709 of a star's black body from its B-V (Ballesteros 2012 for the temperature), luminance 1."""
    bv = np.clip(np.asarray(bv, np.float64), -0.35, 2.0)
    t = 4600.0 * (1.0 / (0.92 * bv + 1.7) + 1.0 / (0.92 * bv + 0.62))
    lam = np.array([610.0, 550.0, 465.0]) * 1e-9
    white = 1.0 / (np.exp(1.4388e-2 / (lam * 6500.0)) - 1.0)
    rgb = 1.0 / (np.exp(1.4388e-2 / (lam * t[..., None])) - 1.0) / white
    return rgb / (rgb @ [0.2126, 0.7152, 0.0722])[..., None]


def star_radius(mag, size: float) -> np.ndarray:
    """A star's drawn radius [radians] before the pixel's own: bright ones a little larger, as film and eyes have them."""
    return math.radians(max(size, 1e-4)) * (1.0 + 0.25 * np.clip(3.0 - np.asarray(mag, np.float64), 0.0, 6.0))


def cube_cell(d: np.ndarray, cells: int = CELLS) -> np.ndarray:
    """The star cell each direction (n, 3) falls in."""
    ad = np.abs(d)
    ax = np.where((ad[:, 0] >= ad[:, 1]) & (ad[:, 0] >= ad[:, 2]), 0, np.where(ad[:, 1] >= ad[:, 2], 1, 2))
    i = np.arange(len(d))
    m = ad[i, ax]
    uv = np.stack([np.where(ax == 0, d[:, 1], d[:, 0]), np.where(ax == 2, d[:, 1], d[:, 2])], -1) / m[:, None]
    face = 2 * ax + (d[i, ax] < 0.0)
    g = np.clip(((uv * 0.5 + 0.5) * cells).astype(np.int64), 0, cells - 1)
    return (face * cells + g[:, 1]) * cells + g[:, 0]


def _cells(d: np.ndarray, reach: float) -> tuple[np.ndarray, np.ndarray]:
    """(first star of each cell (6 cells^2 + 1), star numbers): every cell a star's drawn disc can touch lists it."""
    if not len(d):
        return np.zeros(6 * CELLS * CELLS + 1, np.int64), np.zeros(0, np.int64)
    up = np.where(np.abs(d[:, 2:3]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]])
    a = np.cross(up, d)
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = np.cross(d, a)
    r = math.tan(reach) * 1.02
    # the corners of a square round the disc; on each cube face they touch, every cell between their columns and rows
    at = [cube_cell(d + r * (x * a + y * b)) for x, y in ((0, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))]
    n, face = np.arange(len(d)), CELLS * CELLS
    pairs = []
    for c in at:
        for e in at:
            same = c // face == e // face
            cell = c // CELLS * CELLS + e % CELLS  # the row of one, the column of the other
            pairs.append(np.stack([cell[same], n[same]], 1))
    p = np.unique(np.concatenate(pairs), axis=0)
    first = np.searchsorted(p[:, 0], np.arange(6 * CELLS * CELLS + 1))
    return first, p[:, 1]


# -- the milky way ------------------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=2)
def band_map(seed: int, dust: float) -> np.ndarray:
    """The milky way in its own frame, (h, w, 3) 0..about 1, its centre in the middle: a glowing band with a brighter,
    warmer middle, clumps, and dust lanes in front."""
    s = _sphere(BAND_W, BAND_H)
    rows = np.abs(s[:, 0, 2]) < 0.75  # nothing further from the band than this
    p = s[rows]
    lat, lon = np.arcsin(np.clip(p[..., 2], -1, 1)), np.arctan2(p[..., 1], p[..., 0])
    warp = np.stack([_fbm(p * 2.5 + 5.0 * k, seed + 40 + k, 3) - 0.5 for k in range(2)], -1)
    b = lat + 0.10 * warp[..., 0]
    core = np.exp(-((lon / 0.42) ** 2) - (b / 0.17) ** 2)
    along = 0.55 + 0.45 * np.exp(-((lon / 1.3) ** 2))
    disc = along * (0.72 * np.exp(-((b / 0.10) ** 2)) + 0.28 * np.exp(-np.abs(b) / 0.20))
    clumps = _fbm(p * 7.0, seed + 50, 6, 0.6)
    glow = disc * (0.35 + 1.5 * np.clip(clumps - 0.22, 0.0, 1.0)) + 1.1 * core * (0.7 + 0.6 * clumps)
    lane = _fbm(p * np.array([5.0, 5.0, 11.0], np.float32) + 2.0 * warp[..., :1], seed + 60, 7, 0.6, ridged=True)
    fine = _fbm(p * 16.0, seed + 61, 5, 0.6)
    near = np.exp(-(((b - 0.015 + 0.05 * warp[..., 1]) / 0.075) ** 2))
    patch = _smooth(0.3, 0.62, _fbm(p * 3.0 + 7.0, seed + 62, 3))
    depth = dust * 3.0 * near * (0.35 + 0.65 * patch) * _smooth(0.50, 0.80, 0.75 * lane + 0.25 * fine)
    c = glow[..., None] * (np.array([0.86, 0.95, 1.12]) + (np.array([1.22, 1.0, 0.74]) - np.array([0.86, 0.95, 1.12]))
                           * np.clip(1.3 * core, 0.0, 1.0)[..., None])
    c = c * np.exp(-depth[..., None] * np.array([0.7, 1.0, 1.35]))
    out = np.zeros((BAND_H, BAND_W, 3), np.float32)
    edge = _smooth(0.75, 0.6, np.abs(p[..., 2]))[..., None]
    out[rows] = c * edge
    return out


def pack_rgb(c: np.ndarray) -> np.ndarray:
    """Colours 0..4 as 11, 11 and 10 bits of their square root."""
    q = np.sqrt(np.clip(c, 0.0, 4.0) / 4.0)
    r, g, b = (np.round(q[..., i] * m).astype(np.uint32) for i, m in enumerate((2047.0, 2047.0, 1023.0)))
    return (r | (g << np.uint32(11)) | (b << np.uint32(22))).ravel()


def unpack_rgb(u: np.ndarray) -> np.ndarray:
    u = np.asarray(u, np.uint32)
    q = np.stack([(u & 2047) / 2047.0, ((u >> 11) & 2047) / 2047.0, (u >> 22) / 1023.0], -1)
    return 4.0 * q * q


# -- the moons' surfaces ------------------------------------------------------------------------------------------------
def _slopes(height: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Slope east and north of a height map in radii."""
    h, w = height.shape
    lat = (0.5 - (np.arange(h) + 0.5) / h) * math.pi
    dx = 2.0 * math.pi / w * np.maximum(np.cos(lat), 0.02)[:, None]
    east = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) / (2.0 * dx)
    p = np.pad(height, ((1, 1), (0, 0)), mode="edge")
    north = (p[:-2] - p[2:]) / (2.0 * math.pi / h)
    return east, north


def _craters(rng, height: np.ndarray, albedo: np.ndarray, n: int, big: float, fresh: float) -> None:
    """Bowls with raised rims stamped onto the maps, many small and few large (cumulative count ~ size^-2)."""
    h, w = height.shape
    small = 0.006
    u = rng.random(n)
    size = small / np.sqrt(1.0 - u * (1.0 - (small / big) ** 2))
    size = np.sort(size)[::-1]
    c = rng.normal(size=(n, 3))
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    s = _sphere(w, h)
    bright = rng.random(n) < fresh
    for k in range(n):
        r = float(size[k])
        lat, lon = math.asin(c[k, 2]), math.atan2(c[k, 1], c[k, 0])
        reach = r * (7.0 if bright[k] and r > 0.02 else 1.9)
        y0 = max(int((0.5 - (lat + reach) / math.pi) * h), 0)
        y1 = min(int((0.5 - (lat - reach) / math.pi) * h) + 2, h)
        cl = max(math.cos(min(abs(lat) + reach, math.pi / 2)), 1e-3)
        half = min(int(reach / cl / (2 * math.pi) * w) + 2, w // 2)
        xs = (int((lon / (2 * math.pi) + 0.5) * w) + np.arange(-half, half)) % w
        q = s[y0:y1][:, xs]
        t = np.arccos(np.clip(q @ c[k].astype(np.float32), -1.0, 1.0)) / r
        deep = r * (0.22 if r < 0.03 else 0.22 * (0.03 / r) ** 0.6)
        bowl = np.where(t < 1.0, deep * (np.maximum(t * t, 0.18 if r > 0.02 else 0.0) * 1.25 - 1.0), 0.0)
        rim = 0.25 * deep * np.where(t < 1.0, np.clip((t - 0.7) / 0.3, 0, 1) ** 2, np.clip(1.9 - t, 0, 0.9) ** 3 / 0.729)
        block = np.ix_(np.arange(y0, y1), xs)
        # an old floor is wiped by the new bowl
        keep = np.clip(1.25 - t, 0.0, 1.0) * 0.7
        height[block] = height[block] * (1.0 - keep) + bowl + rim
        if bright[k]:
            a = np.arctan2(q[..., 2] - c[k, 2], np.sin(np.arctan2(q[..., 1], q[..., 0]) - lon) * math.cos(lat) + 1e-9)
            spokes = 0.5 + 0.5 * np.sin(a * rng.integers(5, 12) + rng.random() * 6.3) * np.sin(a * rng.integers(13, 29))
            albedo[block] += 0.22 * np.exp(-np.maximum(t - 1.0, 0.0) * 0.9) * np.where(t < 1.2, 0.8, spokes)


@functools.lru_cache(maxsize=4)
def moon_map(surface: str, seed: int) -> np.ndarray:
    """A moon's surface as texels (h, w, 4) uint8: how bright it is, its slope east and north (128: level, +-``SLOPE``),
    and how much of the second colour it has. The near side's middle is the middle of the map."""
    if surface == "moon" and not (DATA / "moon.npz").exists():
        surface = "cratered"  # until the measured map is in the package
    if surface == "moon":
        with np.load(DATA / "moon.npz") as z:
            base = np.stack([z["albedo"], z["east"], z["north"]], -1)
        return np.concatenate([base, np.zeros((*base.shape[:2], 1), np.uint8)], -1)
    s = _sphere(MAP_W, MAP_H)
    rng = np.random.default_rng([seed, 11])
    if surface == "banded":
        warp = _fbm(s * np.array([2.0, 2.0, 5.0], np.float32), seed + 5, 5) - 0.5
        fine = _fbm(s * np.array([5.0, 5.0, 26.0], np.float32) + 0.8 * warp[..., None], seed + 6, 5)
        z = s[..., 2] + 0.09 * warp + 0.03 * (fine - 0.5)
        k = np.sin(z * 21.0 + 3.0 * np.sin(z * 7.0 + seed)) * 0.5 + 0.5
        k2 = np.sin(z * 47.0 + seed * 1.7) * 0.5 + 0.5
        mix = np.clip(0.7 * k + 0.3 * k2 + 0.6 * (fine - 0.5), 0.0, 1.0)
        albedo, e, n = 0.72 + 0.28 * fine, np.zeros_like(fine), np.zeros_like(fine)
    else:
        height = 0.010 * (_fbm(s * 2.2, seed + 1, 7, 0.55) - 0.5)
        albedo = 0.62 + 0.30 * (_fbm(s * 3.0, seed + 2, 6, 0.6) - 0.5)
        mix = np.zeros_like(albedo)
        if surface == "cratered":
            low = _fbm(s * 1.5 + 9.0, seed + 3, 7, 0.55)
            sea = _smooth(0.52, 0.62, low)
            _craters(rng, height, albedo, 2600, 0.16, 0.012)
            height = height * (1.0 - 0.8 * sea)
            _craters(rng, height, albedo, 500, 0.03, 0.03)
            albedo, mix = albedo * (1.0 - 0.3 * sea), 0.8 * sea
        elif surface == "smooth":
            height *= 0.4
            mix = _smooth(0.35, 0.7, _fbm(s * 2.0 + 4.0, seed + 4, 5))
        elif surface == "ice":
            _craters(rng, height, albedo, 160, 0.03, 0.05)
            mix = _lines(s, seed + 7, 0.016)
            albedo = 0.86 + 0.14 * (albedo - 0.62) / 0.3 - 0.12 * mix
            height = height + 0.0015 * mix
        else:  # lava
            _craters(rng, height, albedo, 900, 0.08, 0.0)
            mix = _lines(s, seed + 9, 0.028) * _smooth(0.35, 0.55, _fbm(s * 2.0, seed + 20, 4))
            albedo = 0.30 * albedo + 0.05
            height = height - 0.004 * mix
        e, n = _slopes(height)

    def byte(x):
        return np.clip(np.round(x), 0, 255).astype(np.uint8)

    return np.stack([byte(255 * albedo), byte(128 + 127 * e / SLOPE), byte(128 + 127 * n / SLOPE), byte(255 * mix)], -1)


def mips(tex: np.ndarray, levels: int = LEVELS) -> list[np.ndarray]:
    out = [tex]
    for _ in range(levels - 1):
        t = out[-1].astype(np.uint16)
        out.append(((t[::2, ::2] + t[1::2, ::2] + t[::2, 1::2] + t[1::2, 1::2] + 2) >> 2).astype(np.uint8))
    return out


@functools.lru_cache(maxsize=4)
def _moon_texels(surface: str, seed: int) -> np.ndarray:
    return np.concatenate([m.astype(np.uint32) @ np.array([1, 1 << 8, 1 << 16, 1 << 24], np.uint32)
                           for m in (x.reshape(-1, 4) for x in mips(moon_map(surface, seed)))]).astype(np.uint32)


def moon_frame(m: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(right, up, towards): the moon's disc as it is seen, up being up."""
    c = direction(m["azimuth"], m["elevation"])
    right = np.cross(c, [0.0, 0.0, 1.0] if abs(c[2]) < 0.9999 else [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    return right, np.cross(right, c), c


def moon_sun(m: dict) -> np.ndarray:
    """Where a moon's sun is, as its disc is seen (right, up, towards us): phase 0 new, 0.25 the right half lit, 0.5
    full, 0.75 the left half, turned by ``tilt`` (degrees anticlockwise)."""
    a, t = 2.0 * math.pi * float(m["phase"]), math.radians(float(m["tilt"]))
    return np.array([math.sin(a) * math.cos(t), math.sin(a) * math.sin(t), -math.cos(a)])


def moon_up(n: dict, m: dict) -> bool:
    return bool(n["below_horizon"]) or float(m["elevation"]) + 0.5 * float(m["size"]) > 0.0


def lamps(night: dict | None, sun_taken: bool) -> list[dict]:
    """The moons' light on the scene, as lamps of a look (``look.lamp_from_look``): the strongest as the sun lamp when
    the scene has none, the others as far discs that bring the same light."""
    if not night:
        return []
    n = filled(night)
    lit = sorted((m for m in n["moons"] if m["light"] > 0.0 and moon_up(n, m)), key=lambda m: -m["light"])
    out = []
    for m in lit:
        c = direction(m["azimuth"], m["elevation"])
        d = {"name": f"moon {m['name']}", "color": tuple(m["light_color"]), "direction": tuple(float(-x) for x in c),
             "enabled": True}
        if not sun_taken:
            out.append({**d, "kind": "sun", "power": float(m["light"]), "size": float(m["size"])})
            sun_taken = True
            continue
        wide = 2.0 * FAR * math.tan(math.radians(0.5 * float(m["size"])))
        out.append({**d, "kind": "area", "shape": "disk", "size": wide, "power": float(m["light"]) * math.pi * FAR * FAR,
                    "position": tuple(float(FAR * x) for x in c)})
    return out


# -- the shader's buffers -----------------------------------------------------------------------------------------------
_KIND = {"moon": 0.0, "cratered": 0.0, "smooth": 1.0, "banded": 1.0, "ice": 0.6, "lava": 0.3}  # how much like chalk


def heavy_key(night: dict) -> tuple:
    """What ``heavy`` depends on: nights with the same key share its buffers."""
    n = filled(night)
    band = n["stars"] and n["milky_way"] > 0.0
    stars = tuple(n[k] for k in ("catalog", "seed", "density", "faintest", "size", "saturation", "milky_way_tilt", "milky_way_turn")) \
        if n["stars"] and n["brightness"] > 0.0 else None
    faces = tuple(dict.fromkeys((m["surface"], 0 if m["surface"] == "moon" else int(m["seed"])) for m in n["moons"]))
    return stars, (int(n["seed"]) if n["catalog"] == "invented" else 1, float(n["milky_way_dust"])) if band else None, faces


@functools.lru_cache(maxsize=2)
def _star_buffers(key: tuple | None) -> tuple[np.ndarray, np.ndarray]:
    if key is None:
        return np.zeros((2, 4), np.float32), np.zeros(6 * CELLS * CELLS + 1, np.int32)
    names = ("catalog", "seed", "density", "faintest", "size", "saturation", "milky_way_tilt", "milky_way_turn")
    n = dict(zip(names, key, strict=True))
    d, mag, col = star_list(n)
    stars = np.zeros((max(len(d), 1), 2, 4), np.float32)
    if len(d):
        stars[:, 0, :3], stars[:, 0, 3] = d, star_radius(mag, float(n["size"]))
        stars[:, 1, :3] = col * (STAR_FLUX * 10.0 ** (-0.4 * mag))[:, None]
        stars[:, 1, 3] = np.random.default_rng(3).random(len(d))
    first, numbers = _cells(d, STAR_MOST)
    return stars.reshape(-1, 4), np.concatenate([first, numbers]).astype(np.int32)


@functools.lru_cache(maxsize=1)
def _texels(band: tuple | None, faces: tuple) -> np.ndarray:
    return np.concatenate([pack_rgb(band_map(*band)) if band else np.zeros(1, np.uint32), *(_moon_texels(*f) for f in faces)])


def heavy(night: dict) -> dict[str, np.ndarray]:
    """The buffers that change only with the stars, the milky way's shape and the moons' surfaces: seconds of work the
    first time, then the same arrays again."""
    stars, band, faces = heavy_key(night)
    star, cell = _star_buffers(stars)
    return {"g_night_star": star, "g_night_cell": cell, "g_night_map": _texels(band, faces)}


def rows(night: dict) -> np.ndarray:
    """``g_night``: what a drag or a frame changes (night.slang reads it row by row)."""
    n = filled(night)
    stars, band, faces = heavy_key(n)
    first = BAND_W * BAND_H if band else 1
    size = sum((MAP_W >> k) * (MAP_H >> k) for k in range(LEVELS))
    time = float(n["time"])
    M = sky_matrix(float(n["latitude"]), float(n["turn"]) + float(n["turn_speed"]) * time)
    r = np.zeros((9 + MOON_ROWS * MAX_MOONS, 4))
    r[0] = [float(n["brightness"]) if stars else 0.0, float(n["milky_way"]) * BAND_GAIN if band else 0.0, len(n["moons"]), CELLS]
    r[1] = [float(n["haze"]), float(bool(n["below_horizon"])), float(n["twinkle"]), time]
    r[2:5, :3] = M
    r[5:8, :3] = band_frame(n) @ M
    r[8, :3] = n["milky_way_color"]
    for i, m in enumerate(n["moons"]):
        at = first + size * faces.index((m["surface"], 0 if m["surface"] == "moon" else int(m["seed"])))
        right, up, c = moon_frame(m)
        q = r[9 + MOON_ROWS * i:]
        q[0] = [*c, math.radians(0.5 * float(m["size"]))]
        q[1] = [*right, math.radians(float(m["glow_size"]))]
        q[2] = [*up, at]
        q[3] = [*moon_sun(m), float(m["dark_side"])]
        q[4] = [*(np.asarray(m["color"], float) * float(m["brightness"])), float(m["contrast"])]
        q[5] = [*(np.asarray(m["color2"], float) * float(m["brightness"])), float(m["glow"])]
        q[6] = [math.radians(float(m["roll"])), math.radians(float(m["surface_turn"])), float(m["relief"]),
                _KIND[m["surface"]] + (2.0 if m["surface"] == "lava" else 0.0)]
    return r.astype(np.float32)


def arrays(night: dict) -> dict[str, np.ndarray]:
    """``g_night`` (rows of float4: night.slang), ``g_night_star`` (two rows a star), ``g_night_cell`` (each cell's first
    star, then the numbers) and ``g_night_map`` (the milky way's texels, then each surface's with its smaller copies)."""
    return {"g_night": rows(night), **heavy(night)}


# -- the same sky in numpy (tests, and the picture Blender gets) --------------------------------------------------------
def _bilinear(tex: np.ndarray, u, v) -> np.ndarray:
    h, w = tex.shape[:2]
    x, y = u * w - 0.5, np.clip(v * h - 0.5, 0.0, h - 1.0)
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    y1 = np.minimum(y0 + 1, h - 1)
    a = tex[y0, x0 % w] * (1 - fx) + tex[y0, (x0 + 1) % w] * fx
    b = tex[y1, x0 % w] * (1 - fx) + tex[y1, (x0 + 1) % w] * fx
    return a * (1 - fy) + b * fy


def _moon_radiance(m: dict, d: np.ndarray, px: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(surface light (n, 3), how much of the ray the moon covers (n,), its glow (n, 3))."""
    right, up, c = moon_frame(m)
    R = math.radians(0.5 * float(m["size"]))
    off = d - c
    ang = 2.0 * np.arcsin(np.clip(0.5 * np.linalg.norm(off, axis=1), 0.0, 1.0))
    cover = np.clip((R - ang) / max(px, 1e-7) + 0.5, 0.0, 1.0)
    base = np.asarray(m["color"], float) * float(m["brightness"])
    sun = moon_sun(m)
    lit = 0.5 * (1.0 + sun[2])
    g = math.radians(float(m["glow_size"]))
    t = np.maximum(ang - R, 0.0) / g
    glow = (0.05 * float(m["glow"]) * lit * base) * (np.exp(-t * 3.0) + 0.25 / (1.0 + 20.0 * t * t) * np.exp(-t * 0.35))[:, None]
    out = np.zeros((len(d), 3))
    on = cover > 0.0
    if on.any():
        o = off[on]
        x, y = o @ right / math.sin(R), o @ up / math.sin(R)
        k = np.maximum(np.hypot(x, y), 1.0)
        x, y = x / k * 0.99999, y / k * 0.99999
        z = np.sqrt(np.maximum(1.0 - x * x - y * y, 0.0))
        a = math.radians(float(m["roll"]))
        xs, ys = math.cos(a) * x + math.sin(a) * y, -math.sin(a) * x + math.cos(a) * y
        lon, lat = np.arctan2(xs, z) + math.radians(float(m["surface_turn"])), np.arcsin(np.clip(ys, -1, 1))
        tex = moon_map(m["surface"], 0 if m["surface"] == "moon" else int(m["seed"]))
        texel = px / R * MAP_W / (2 * math.pi) / np.maximum(z, 0.2)
        level = np.clip(np.floor(np.log2(np.maximum(texel, 1.0))), 0, LEVELS - 1)
        s = np.zeros((len(z), 4))
        for k, copy in enumerate(mips(tex)):
            a_ = level == k
            s[a_] = _bilinear(copy, (lon[a_] / (2 * math.pi) + 0.5) % 1.0, 0.5 - lat[a_] / math.pi) / 255.0
        e, nn = (s[:, 1] * 255 - 128) / 127 * SLOPE, (s[:, 2] * 255 - 128) / 127 * SLOPE
        N = np.stack([xs, ys, z], 1)
        east = np.stack([z, 0 * z, -xs], 1) / np.maximum(np.hypot(xs, z), 1e-4)[:, None]
        north = np.cross(N, east)
        N = N - float(m["relief"]) * (e[:, None] * east + nn[:, None] * north)
        N /= np.linalg.norm(N, axis=1, keepdims=True)
        S = np.array([math.cos(a) * sun[0] + math.sin(a) * sun[1], -math.sin(a) * sun[0] + math.cos(a) * sun[1], sun[2]])
        flat = np.stack([xs, ys, z], 1) @ S
        mu0 = np.maximum(N @ S, 0.0) * _smooth(-0.12, 0.02, flat)
        mu = np.maximum(z, 0.05)
        chalk = _KIND[m["surface"]]
        shade = (1.0 - chalk) * 2.0 * mu0 / (mu0 + mu) + chalk * mu0
        alb = np.maximum(0.6 + (s[:, 0] - 0.6) * float(m["contrast"]), 0.0) / 0.6
        c2 = np.asarray(m["color2"], float) * float(m["brightness"])
        if m["surface"] == "lava":
            col = alb[:, None] * base * (shade + float(m["dark_side"]))[:, None] + s[:, 3:4] * c2
        else:
            col = alb[:, None] * (base + (c2 - base) * s[:, 3:4]) * (shade + float(m["dark_side"]))[:, None]
        out[on] = col
    return out, cover, glow


def radiance(night: dict, d: np.ndarray, px: float = 0.0, stars: bool = True) -> np.ndarray:
    """The night's light towards unit directions ``d`` (n, 3), a pixel being ``px`` radians wide."""
    n = filled(night)
    d = np.asarray(d, np.float64).reshape(-1, 3)
    T = air(d[:, 2], float(n["haze"]), bool(n["below_horizon"]))
    M = sky_matrix(float(n["latitude"]), float(n["turn"]) + float(n["turn_speed"]) * float(n["time"]))
    q = d @ M.T
    back = np.zeros((len(d), 3))
    if n["stars"] and n["milky_way"] > 0.0:
        g = q @ band_frame(n).T
        lon, lat = np.arctan2(g[:, 1], g[:, 0]), np.arcsin(np.clip(g[:, 2], -1, 1))
        tex = band_map(int(n["seed"]) if n["catalog"] == "invented" else 1, float(n["milky_way_dust"])).astype(np.float64)
        back += _bilinear(tex, (lon / (2 * math.pi) + 0.5) % 1.0, 0.5 - lat / math.pi) \
            * np.asarray(n["milky_way_color"], float) * float(n["milky_way"]) * BAND_GAIN
    if stars:
        from scipy.spatial import cKDTree

        sd, mag, col = star_list(n)
        if len(sd):
            r = np.minimum(np.maximum(star_radius(mag, float(n["size"])), 0.6 * px), STAR_MOST / STAR_REACH)
            flux = STAR_FLUX * float(n["brightness"]) * 10.0 ** (-0.4 * mag)
            for i, near in enumerate(cKDTree(sd).query_ball_point(q, STAR_MOST)):
                if near:
                    o2 = ((sd[near] - q[i]) ** 2).sum(1)
                    f = np.where(o2 < (STAR_REACH * r[near]) ** 2, np.exp(-o2 / r[near] ** 2), 0.0) / (math.pi * r[near] ** 2)
                    back[i] += (col[near] * (flux[near] * f)[:, None]).sum(0)
    for m in n["moons"]:
        surface, cover, glow = _moon_radiance(m, d, px)
        back = back * (1.0 - cover)[:, None] + surface * cover[:, None] + glow * (1.0 - cover)[:, None]
    return back * T


def picture(night: dict, width: int = 4096) -> np.ndarray:
    """The night as an equirect map in the renderer's HDRI convention (envmap.py), rows from the top."""
    from .envmap import uv_to_directions

    h = width // 2
    out = np.zeros((h, width, 3), np.float32)
    u = (np.arange(width) + 0.5) / width
    for y in range(h):
        d = uv_to_directions(np.stack([u, np.full(width, 1.0 - (y + 0.5) / h)], -1))
        out[y] = radiance(night, d, math.pi / h)
    return out
