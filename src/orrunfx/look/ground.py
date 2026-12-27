# SPDX-License-Identifier: GPL-3.0-or-later
"""Ground and rock surfaces: photo-scanned layers (rock, scree, soil, grass, sand, snow, moss ...) that a brick store
mixes by weights kept in its bricks. Orrastra Render's ``slang/ground.slang`` shades them; this module is its numpy twin,
which the builders use to put the same textures' height into the bricks as real geometry (docs/plans/rocks-and-ground.md).

One place on the surface, given its position in the object's own metres:

- **Weights:** ``Ground.weights`` holds 5 x 5 x 5 samples a level-0 brick (its corners included, so neighbours agree
  on their shared face): six layer weights, a tint (0.5 = none) and ``up``, how much the texture is laid on from above.
- **Projection:** from above by ``up``, the rest from the two sides by the normal's x and y.
- **No repeats:** each projection is cut in a triangle lattice; every lattice corner shows the texture from its own
  random offset, and the three corners' pictures blend (hex tiling, Mikkelsen 2022, *Practical Real-Time
  Hex-Tiling*, JCGT 11(3); written from the paper's method, without its histogram step).
- **Height blend:** where layers meet the higher one shows, so sand fills between stones and does not fade over them.

Textures: CC0 scans from Poly Haven (component ``ground-textures``), read from ``ORRUNFX_GROUND_DIR``. Without them
every material falls back to a plain procedural one with the same mean colour, so nothing depends on the download.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from ..core import native

LAYERS = 6  # layers a palette holds
SIDE = 5  # weight samples a brick side, corners included
HEX = 2.0  # lattice triangles a texture tile
SHARP = 7.0  # how firmly the nearest lattice corner wins
DEPTH = 0.15  # height blend: how far below the highest layer another still shows
CUT = 0.02  # projections and layers under this weight are skipped
GEO_CELLS = 1.5  # bricks hold the texture's height down to this many cells; finer is the shader's normal
CRYSTAL, GLINT_FAR, GLINT_ROUGH = 0.0005, 0.02, 0.15  # snow's glinting crystals (ground.slang gd_crystals)
TINT = 1.6  # stops of brightness over the tint channel's range
ENV = "ORRUNFX_GROUND_DIR"


@dataclass(frozen=True)
class Material:
    """One scanned surface: ``stem`` its Poly Haven name, ``metres`` the width it covers, ``height`` the metres its
    height map spans (fitted to its normal map's slopes), ``gain`` a colour correction, ``rgb`` its mean colour."""

    stem: str
    metres: float
    height: float
    rgb: tuple
    gain: tuple = (1.0, 1.0, 1.0)
    grain: float = 6.0  # the procedural stand-in's features a tile
    snow: tuple = ()  # made here, not scanned: how strong its lumps, crumbs, grains and pits are
    glint: float = 0.0  # share of its crystals that can mirror the sun
    free: float = 0.0  # metres light goes on in it before its way is all changed (snow: blurs the shading of fine relief)


MATERIALS = {
    "grey rock": Material("rock_boulder_dry", 1.8, 0.041, (0.66, 0.61, 0.55)),
    "granite": Material("rock_08", 1.5, 0.028, (0.56, 0.49, 0.40), (1.0, 1.03, 1.12)),
    "scree": Material("rocks_ground_09", 3.0, 0.038, (0.49, 0.46, 0.42), grain=24.0),
    "dirt": Material("brown_mud_rocks_01", 1.3, 0.072, (0.32, 0.28, 0.21), grain=16.0),
    "grass": Material("forrest_ground_01", 2.0, 0.036, (0.57, 0.53, 0.37), grain=40.0),
    "sand": Material("gravelly_sand", 2.48, 0.088, (0.57, 0.43, 0.30), grain=40.0),
    "snow": Material("snow_02", 2.0, 0.060, (0.65, 0.65, 0.66), (1.95, 1.97, 2.0), grain=4.0),
    "sandstone": Material("cliff_side", 1.83, 0.099, (0.49, 0.32, 0.19)),
    "basalt": Material("seaside_rock", 2.0, 0.087, (0.27, 0.25, 0.22), grain=24.0),
    "limestone": Material("rock_2", 1.5, 0.042, (0.66, 0.56, 0.44)),
    "slate": Material("rock_face_04", 2.0, 0.099, (0.33, 0.28, 0.22), (0.95, 1.05, 1.25)),
    "marble": Material("marble_rock_02", 2.0, 0.083, (0.76, 0.71, 0.60), (1.05, 1.08, 1.2)),
    "tuff": Material("rock_3", 1.5, 0.038, (0.44, 0.38, 0.30)),
    "moss": Material("mossy_rock", 3.0, 0.110, (0.42, 0.42, 0.34), (0.8, 1.0, 0.55), grain=24.0),
    "lichen": Material("lichen_rock", 2.0, 0.076, (0.27, 0.22, 0.18), (1.7, 1.9, 1.7), grain=24.0),
    # Snow is made, not scanned (docs/plans/painted-areas.md): the free scans hold footprints. Colour: a thick layer's own white
    # for its grain size and dust. One tile is a metre and 0.5 mm a texel.
    "fresh snow": Material("", 1.0, 0.016, (0.955, 0.965, 0.975), snow=(1.0, 0.45, 0.10, 0.0), free=0.0055, glint=0.03),
    "packed snow": Material("", 1.0, 0.011, (0.915, 0.925, 0.94), snow=(0.8, 0.35, 0.16, 0.25), free=0.007, glint=0.03),
    "old snow": Material("", 1.0, 0.016, (0.83, 0.828, 0.825), snow=(0.8, 0.45, 0.13, 0.35), free=0.009, glint=0.035),
}
# Whole cliff faces, metres wide, laid over a rock layer: their cracks and broken blocks are height, their light and dark (no
# hue of their own) shades the rock's colour.
CRAGS = {
    "blocks": Material("marble_cliff_06", 8.14, 0.53, (0.735, 0.735, 0.735), grain=8.0),
    "beds": Material("marble_cliff_03", 5.75, 0.53, (0.735, 0.735, 0.735), grain=6.0),
}
CRAG = "crag "  # before a crag's name among the materials
CRAG_MEAN = 0.5  # a crag's mean brightness as its maps hold it: the shader's factor is 1 there
CRAG_SALT = 18  # its lattice corners' offsets are not those of the layer under it
MAPS = ("diff", "nor_gl", "arm", "disp")


@dataclass(frozen=True)
class Layer:
    """One layer of a palette: a material, a colour multiplier, its pattern's size and its height, both x its own; how far
    its middle height lies over the shape (a share of its height), and the strength of the relief that is only shading."""

    material: str
    tint: tuple = (1.0, 1.0, 1.0)
    scale: float = 1.0
    height: float = 1.0
    lift: float = 0.0
    fine: float = 1.0
    crag: str = ""  # one of CRAGS laid over it
    crags: float = 1.0  # how strongly
    crag_size: float = 1.0  # x its own

    def __post_init__(self):
        if self.crag and self.crag not in CRAGS:
            raise ValueError(f"no crag {self.crag!r} (one of {', '.join(CRAGS)})")
        if self.material not in MATERIALS:
            raise ValueError(f"no ground material {self.material!r} (one of {', '.join(MATERIALS)})")
        object.__setattr__(self, "tint", tuple(float(v) for v in self.tint))

    @property
    def metres(self) -> float:
        return MATERIALS[self.material].metres * self.scale

    @property
    def amp(self) -> float:
        """Metres its height map spans here."""
        return MATERIALS[self.material].height * self.scale * self.height

    @property
    def span(self) -> float:
        """Metres its height spans with the crag's."""
        return self.amp * (1 + abs(self.lift)) + (self.over[2] if self.crag else 0.0)

    @property
    def shade(self) -> float:
        """How much the crag's light and dark count."""
        return 0.75 * min(self.crags, 1.0)

    @property
    def over(self) -> tuple[str, float, float, float]:
        """The crag laid over it: its maps' name, metres a tile, metres of height, height factor."""
        m = CRAGS[self.crag]
        size = self.scale * self.crag_size
        return CRAG + self.crag, m.metres * size, m.height * size * self.height * self.crags, self.height * self.crags


def _made_of(name: str) -> Material:
    return CRAGS[name[len(CRAG):]] if name.startswith(CRAG) else MATERIALS[name]


@dataclass
class Ground:
    """A store's surface: its palette, and the weights of its level-0 bricks (n, 125, 8) uint8, x fastest."""

    layers: tuple
    weights: np.ndarray = field(repr=False)
    cell: float = 0.0  # the cell the textures' height was put into the geometry at; 0 = not at all (normals only)

    def __post_init__(self):
        self.layers = tuple(self.layers)
        if not 1 <= len(self.layers) <= LAYERS:
            raise ValueError(f"a ground palette holds 1 to {LAYERS} layers, not {len(self.layers)}")
        self.weights = np.ascontiguousarray(self.weights, np.uint8).reshape(-1, SIDE**3, 8)


def layers_json(layers, cell: float = 0.0) -> str:
    return json.dumps({"layers": [asdict(x) for x in layers], "cell": float(cell)})


def layers_from_json(s: str) -> tuple[tuple, float]:
    d = json.loads(s)
    return tuple(Layer(**x) for x in d["layers"]), float(d["cell"])


# -- textures ---------------------------------------------------------------------------------------------------
def folder() -> Path | None:
    v = os.environ.get(ENV)
    return Path(v) if v else None


def files(material: str) -> dict[str, Path] | None:
    """The material's four maps on disk, None when any is missing."""
    d = folder()
    if d is None or _made_of(material).snow:
        return None
    out = {k: d / f"{_made_of(material).stem}_{k}_2k.jpg" for k in MAPS}
    return out if all(p.is_file() for p in out.values()) else None


def _read(path: Path) -> np.ndarray:
    """(h, w, 3) uint8 of an 8-bit picture."""
    try:
        import slangpy as spy

        a = np.asarray(spy.Bitmap(str(path)))
        a = a[..., None] if a.ndim == 2 else a
    except ImportError:
        from PySide6.QtGui import QImage

        q = QImage(str(path)).convertToFormat(QImage.Format.Format_RGB888)
        if q.isNull():
            raise ValueError(f"can't read {path}") from None
        a = np.frombuffer(q.constBits(), np.uint8).reshape(q.height(), q.bytesPerLine())[:, :q.width() * 3]
        a = a.reshape(q.height(), q.width(), 3)
    return np.repeat(a[..., :1], 3, -1) if a.shape[-1] < 3 else a[..., :3]


def _half(a: np.ndarray) -> np.ndarray:
    return 0.25 * (a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2])


def srgb_decode(c):
    c = np.asarray(c, np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((np.maximum(c, 0.04045) + 0.055) / 1.055) ** 2.4)


def srgb_encode(c):
    c = np.clip(np.asarray(c, np.float32), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.maximum(c, 0.0031308) ** (1 / 2.4) - 0.055)


_LUT = srgb_decode(np.arange(256) / 255.0)


def _tile_noise(res: int, cells: int, seed: int, octaves: int = 5) -> np.ndarray:
    """Tiling value noise in 0..1."""
    rng = np.random.default_rng(seed)
    out, amp, tot = np.zeros((res, res), np.float32), 1.0, 0.0
    for _ in range(octaves):
        if cells > res // 2:
            break
        g = rng.random((cells, cells), np.float32)
        x = np.arange(res) / res * cells
        i = np.floor(x).astype(int)
        f = x - i
        f = (f * f * (3 - 2 * f)).astype(np.float32)
        a, b = g[i % cells], g[(i + 1) % cells]
        rows = a * (1 - f[:, None]) + b * f[:, None]
        out += amp * (rows[:, i % cells] * (1 - f) + rows[:, (i + 1) % cells] * f)
        tot += amp
        amp *= 0.5
        cells *= 2
    return out / max(tot, 1e-6)


def _stand_in(material: str, res: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Linear colour, slopes, roughness and height of the procedural stand-in."""
    m = _made_of(material)
    seed = sum(ord(c) * (k + 1) for k, c in enumerate(material))
    h = _tile_noise(res, max(int(m.grain), 2), seed)
    h = (h - h.min()) / max(float(np.ptp(h)), 1e-6)
    base = srgb_decode(np.array(m.rgb))
    col = base * (0.7 + 0.6 * h[..., None])
    k = m.height * res / m.metres / 2
    sx, sy = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * k, (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * k
    return col.astype(np.float32), np.stack([sx, sy], -1).astype(np.float32), np.full((res, res), 0.85, np.float32), h


def _bands(res: int, seed: int, waves: tuple) -> np.ndarray:
    """Tiling noise from bands of waves: (shortest, longest [shares of the tile], strength) each."""
    rng = np.random.default_rng(seed)
    f = np.hypot(np.fft.fftfreq(res)[:, None], np.fft.rfftfreq(res)[None]) * res  # waves a tile
    out = np.zeros((res, res), np.float32)
    for a, b, much in waves:
        lo, hi = 1 / b, 1 / a
        keep = np.exp(-0.5 * (np.log(np.maximum(f, 1e-6) / math.sqrt(lo * hi)) / (0.5 * math.log(hi / lo) + 1e-6)) ** 2) / np.maximum(f, 1e-6)
        keep[0, 0] = 0
        n = np.fft.irfft2(np.fft.rfft2(rng.standard_normal((res, res), np.float32)) * keep, s=(res, res))
        out += (much * n / max(float(n.std()), 1e-12)).astype(np.float32)
    return out


def _made_snow(material: str, res: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A snow surface: lumps of a hand's width, crumbs of a centimetre or two, grains of a millimetre or two, and pits."""
    m = MATERIALS[material]
    lumps, crumbs, grains, pits = m.snow
    seed = 77 + sum(ord(c) * (k + 1) for k, c in enumerate(material))
    broad = _bands(res, seed, ((0.12, 0.4, lumps),))
    small = _bands(res, seed + 1, ((0.005, 0.05, 1.0), (0.01, 0.025, 0.5)))
    fine = _bands(res, seed + 2, ((0.0016, 0.004, 1.0),))
    h = broad + crumbs * 0.35 * np.tanh(0.8 * small) + grains * fine * 0.35  # crumbs have flat tops: they are lumps, not waves
    if pits:
        h -= pits * np.maximum(_bands(res, seed + 3, ((0.03, 0.08, 1.0),)) - 0.6, 0.0)
    lo, hi = np.quantile(h, 0.0005), np.quantile(h, 0.9995)
    h = np.clip((h - lo) / (hi - lo), 0.0, 1.0)
    k = m.height * res / m.metres / 2
    # Light comes out of snow centimetres from where it went in, so what is finer than that is not shaded by its own slope: the light's
    # spread between two depths, one and 7/3 free paths (the dipole of Jensen et al. 2001 without absorption); the last sixth is light
    # that turned back at the first grains.
    f = 2 * math.pi * np.hypot(np.fft.fftfreq(res, m.metres / res)[:, None], np.fft.rfftfreq(res, m.metres / res)[None])
    soft = np.fft.irfft2(np.fft.rfft2(h) * (1 / 6 + 5 / 12 * (np.exp(-f * m.free) + np.exp(-f * m.free * 7 / 3))), s=h.shape)
    sx, sy = (np.roll(soft, -1, 1) - np.roll(soft, 1, 1)) * k, (np.roll(soft, -1, 0) - np.roll(soft, 1, 0)) * k
    shade = 1.0 - 0.10 * np.clip(-fine * grains * 3, 0, 1) - 0.06 * np.clip(-small * crumbs * 1.5, 0, 1)  # light is lost between grains
    col = srgb_decode(np.array(m.rgb)) * shade[..., None]
    return col.astype(np.float32), np.stack([sx, sy], -1).astype(np.float32), np.full((res, res), 0.75, np.float32), h.astype(np.float32)


@dataclass(frozen=True)
class Maps:
    """A material's mip chains: ``ca`` uint8 sRGB colour (cavities darkened) + height, ``nr`` uint8 the unit normal's
    x and y (x along the picture's rows, y down its columns) + roughness, and the mean height (0..1)."""

    ca: tuple
    nr: tuple
    mean: float
    real: bool


_LOCK = threading.Lock()


def maps(material: str, res: int = 1024) -> Maps:
    """The material's textures at ``res`` a side (a power of two up to 2048), kept in memory."""
    f = files(material)
    with _LOCK:  # two threads must not decode the same pictures
        return _maps(material, int(res), None if f is None else str(f["diff"].parent))


def mean_colour(material: str) -> np.ndarray:
    """The material's colour on average, linear light. Kept on disk for a scanned one: its pictures take a while to read, and the
    first look at a land waits for this."""
    f = files(material)
    if f is None:
        return srgb_decode(maps(material).ca[-1][0, 0, :3] / 255.0)
    m = _made_of(material)
    marks = [MEANS, material, m.gain, *((str(f[k]), f[k].stat().st_size, f[k].stat().st_mtime_ns) for k in ("diff", "arm"))]
    return srgb_decode(np.array(_mean_of(material, str(f["diff"].parent), json.dumps(marks))) / 255.0)


MEANS = 1  # how a mean colour is worked out: up when that changes


@functools.lru_cache(maxsize=256)
def _mean_of(material: str, where: str, marks: str) -> tuple:
    from ..core.import_nodes import cache_dir

    kept = cache_dir().parent / "ground-colours" / f"{hashlib.sha1(marks.encode()).hexdigest()[:24]}.json"
    try:
        r, g, b = (int(v) for v in json.loads(kept.read_text("utf-8")))
        return r, g, b
    except (OSError, ValueError, TypeError):
        pass
    col = _coloured(material, _scanned(material, where)[0])
    r, g, b = (int(v) for v in np.rint(srgb_encode(col.reshape(-1, 3).mean(0, dtype=np.float64)) * 255))
    try:
        kept.parent.mkdir(parents=True, exist_ok=True)
        part = kept.with_suffix(f".{os.getpid()}-{threading.get_ident()}")
        part.write_text(json.dumps([r, g, b]), "utf-8")
        part.replace(kept)
    except OSError:  # a full or locked disk: it is worked out again next time
        pass
    return r, g, b


def _scanned(material: str, where: str) -> tuple[np.ndarray, np.ndarray]:
    """A scanned material's colour in linear light, and its picture of cavities and roughness (0..1)."""
    diff, arm = (_read(Path(where) / f"{_made_of(material).stem}_{k}_2k.jpg") for k in ("diff", "arm"))
    arm = arm.astype(np.float32) / 255
    return _LUT[diff] * (0.4 + 0.6 * arm[..., :1]), arm  # cracks finer than the bricks stay dark


def _coloured(material: str, col: np.ndarray) -> np.ndarray:
    if material.startswith(CRAG):
        lum = col @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        col = np.repeat(np.minimum(lum * (CRAG_MEAN / float(lum.mean())), 1.0)[..., None], 3, -1).astype(np.float32)
    return col * np.asarray(_made_of(material).gain, np.float32)


@functools.lru_cache(maxsize=24)
def _maps(material: str, res: int, where: str | None) -> Maps:
    m = _made_of(material)
    if m.snow:
        col, slope, rough, h = _made_snow(material, res)
    elif where is None:
        col, slope, rough, h = _stand_in(material, min(res, 512))
    else:
        col, arm = _scanned(material, where)
        f = {k: _read(Path(where) / f"{m.stem}_{k}_2k.jpg") for k in ("disp", "nor_gl")}
        rough = arm[..., 1]
        h = f["disp"][..., 0].astype(np.float32) / 255
        n = f["nor_gl"].astype(np.float32) / 127.5 - 1
        nz = np.maximum(n[..., 2], 0.15)
        slope = np.stack([-n[..., 0] / nz, n[..., 1] / nz], -1)  # the green axis points up the picture, rows go down
        while len(h) > res:
            col, rough, h, slope = _half(col), _half(rough), _half(h), _half(slope)
    col = _coloured(material, col)
    ca, nr = [], []
    mean = float(h.mean())
    while True:
        nz = 1 / np.sqrt(1 + (slope**2).sum(-1))
        ca.append(np.rint(np.concatenate([srgb_encode(col), np.clip(h, 0, 1)[..., None]], -1) * 255).astype(np.uint8))
        nr.append(np.rint(np.clip(np.stack([slope[..., 0] * nz * 0.5 + 0.5, slope[..., 1] * nz * 0.5 + 0.5, rough,
                                            np.ones_like(rough)], -1), 0, 1) * 255).astype(np.uint8))
        if len(h) == 1:
            break
        col, rough, h, slope = _half(col), _half(rough), _half(h), _half(slope)
    return Maps(tuple(ca), tuple(nr), mean, where is not None)


def pick_res(n_materials: int) -> int:
    """Texture side for this many materials on the GPU: 2048 for one palette, less when a scene mixes many."""
    return 2048 if n_materials <= 7 else 1024


# -- the shader's numpy twin --------------------------------------------------------------------------------------
def hash2(i, j, k):
    """Two numbers in [0, 1) for lattice corner (i, j) of projection ``k`` (ground.slang gd_hash)."""
    with np.errstate(over="ignore"):
        h = (np.asarray(i, np.int64).astype(np.uint32) * np.uint32(0x8DA6B343)
             ^ np.asarray(j, np.int64).astype(np.uint32) * np.uint32(0xD8163841)
             ^ np.asarray(k, np.int64).astype(np.uint32) * np.uint32(0xCB1AB31F))
        h ^= h >> np.uint32(16)
        h *= np.uint32(0x7FEB352D)
        h ^= h >> np.uint32(15)
        h *= np.uint32(0x846CA68B)
        h ^= h >> np.uint32(16)
    return (h & np.uint32(0xFFFF)) / 65536.0, (h >> np.uint32(16)) / 65536.0


def lattice(u, v):
    """The three lattice corners round (u, v): their (i, j) and sharpened weights, each (3, m)."""
    u, v = u * HEX, v * HEX
    x, y = u - v / math.sqrt(3.0), 2 * v / math.sqrt(3.0)
    i, j = np.floor(x), np.floor(y)
    fx, fy = x - i, y - j
    s = (fx + fy > 1.0).astype(np.int64)
    z = 1 - fx - fy
    s2 = 2 * s - 1
    w = np.stack([-z * s2, s - fy * s2, s - fx * s2]) ** SHARP
    i, j = i.astype(np.int64), j.astype(np.int64)
    return np.stack([i + s, i + s, i + 1 - s]), np.stack([j + s, j + 1 - s, j + s]), w / w.sum(0)


def _bilinear(img: np.ndarray, u, v) -> np.ndarray:
    n = len(img)
    x, y = u * n - 0.5, v * n - 0.5
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    a, b, c, d = (img[(y0 + dy) % n, (x0 + dx) % n] for dy in (0, 1) for dx in (0, 1))
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def _tri(mips, lod, u, v, decode) -> np.ndarray:
    lod = min(max(lod, 0.0), len(mips) - 1.0)
    k = int(lod)
    out = _bilinear(decode(mips[k]), u, v)
    return out if lod == k else out * (1 - (lod - k)) + _bilinear(decode(mips[k + 1]), u, v) * (lod - k)


@functools.lru_cache(maxsize=64)
def _height_mip(material: str, res: int, where: str | None, k: int) -> np.ndarray:
    m = _maps(material, res, where)
    return (m.ca[min(k, len(m.ca) - 1)][..., 3:].astype(np.float32) / 255)


def _laid(a, b, t: float, u, v, salt: int) -> np.ndarray:
    """Heights at (u, v), in tiles, laid without a repeat, ``t`` of the way from mip level ``a`` to ``b`` (n, n, 1)."""
    return native.core("ground_heights").ground_heights(
        a[..., 0], b[..., 0], float(t), np.ascontiguousarray(u, np.float64), np.ascontiguousarray(v, np.float64), int(salt))


def _heights(material: str, res: int, lod: float, u, v, salt: int) -> np.ndarray:
    f = files(material)
    where = None if f is None else str(f["diff"].parent)
    with _LOCK:
        k = int(min(max(lod, 0.0), 11.0))
        a, b = _height_mip(material, res, where, k), _height_mip(material, res, where, k + 1)
    return _laid(a, b, max(lod, 0.0) - k, u, v, salt)


def projections(up, n) -> np.ndarray:
    """(m, 3) weights of the pictures laid on along x, y and z."""
    up = np.clip(np.asarray(up, np.float64), 0, 1)
    side = np.asarray(n, np.float64)[:, :2] ** 4 + 1e-6
    side /= side.sum(1, keepdims=True)
    w = np.concatenate([side * (1 - up)[:, None], up[:, None]], 1)
    w = np.where(w < CUT, 0.0, w)
    return w / w.sum(1, keepdims=True)


def plane(p, axis: int):
    """In-plane coordinates of a projection: the picture's x and its y (down)."""
    if axis == 0:
        return p[:, 1], -p[:, 2]
    if axis == 1:
        return p[:, 0], -p[:, 2]
    return p[:, 0], -p[:, 1]


def layer_height(material: str, metres: float, salt: int, p, proj, foot: float, res: int = 2048) -> np.ndarray:
    """A material's height map (0..1), ``metres`` a tile, at points ``p``, filtered to ``foot`` metres. ``salt``: 3 x its slot in
    the palette."""
    size = len(maps(material, res).ca[0])
    lod = math.log2(max(foot, 1e-9) * size / metres) if foot > 0 else 0.0
    out = np.zeros(len(p))
    for a in range(3):
        on = np.nonzero(proj[:, a] > 0)[0]
        if not len(on):
            continue
        u, v = plane(p[on], a)
        out[on] += _heights(material, res, lod, u / metres, v / metres, salt + a) * proj[on, a]
    return out


def blend(w, h) -> np.ndarray:
    """Layer shares (m, k) from weights and heights: the higher layer shows."""
    s = w * (1 + h)
    b = np.maximum(s - np.maximum(s.max(1, keepdims=True) - DEPTH, 0), 0)
    b = np.where(w > CUT, b, 0.0)
    t = b.sum(1, keepdims=True)
    return np.where(t > 0, b / np.maximum(t, 1e-12), np.eye(w.shape[1])[0])


def displacement(layers, w, up, p, n, foot: float, res: int = 2048) -> np.ndarray:
    """Metres the palette's textures raise the surface at points ``p`` (m, 3), given layer weights ``w`` (m, k), the
    weight ``up`` of the view from above and the unshaped surface's normals ``n``; filtered to ``foot`` metres."""
    p = np.asarray(p, np.float64).reshape(-1, 3)
    w = np.asarray(w, np.float64).reshape(len(p), -1)
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-9)
    proj = projections(np.broadcast_to(up, (len(p),)), np.broadcast_to(n, p.shape))
    h, d = np.zeros_like(w), np.zeros_like(w)
    for k, layer in enumerate(layers[: w.shape[1]]):
        on = np.nonzero(w[:, k] > CUT)[0]
        if len(on):
            h[on, k] = layer_height(layer.material, layer.metres, 3 * k, p[on], proj[on], foot, res)
            d[on, k] = layer.amp * (h[on, k] - maps(layer.material, res).mean + layer.lift)
            if layer.crag:
                name, metres, amp, _ = layer.over
                d[on, k] += amp * (layer_height(name, metres, 3 * k + CRAG_SALT, p[on], proj[on], foot, res) - maps(name, res).mean)
    return (blend(w, h) * d).sum(1)


def shade(layers, w, up, tint, p, n, foot: float, res: int = 2048) -> dict:
    """What ground.slang's ``gd_eval`` gives: linear ``colour``, ``rough``, ``height`` (metres) and ``grad``, the
    height's gradient in space (metres a metre) at footprint ``foot``."""
    p, n = np.asarray(p, np.float64).reshape(-1, 3), np.asarray(n, np.float64).reshape(-1, 3)
    w = np.asarray(w, np.float64).reshape(len(p), -1)
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-9)
    proj = projections(up, n)
    m, K = w.shape
    h, c, r, g = np.zeros((m, K)), np.zeros((m, K, 3)), np.zeros((m, K)), np.zeros((m, K, 3))
    over = np.zeros((m, K))
    for k, layer in enumerate(layers[:K]):
        parts = [(layer.material, layer.metres, layer.height, 3 * k)]
        if layer.crag:
            name, metres, amp, tall = layer.over
            parts.append((name, metres, tall, 3 * k + CRAG_SALT))
        for o, (name, metres, tall, salt) in enumerate(parts):
            mp = maps(name, res)
            lod = math.log2(max(foot, 1e-9) * len(mp.ca[0]) / metres) if foot > 0 else 0.0
            light = np.zeros(m)
            for a in range(3):
                on = np.nonzero((w[:, k] > CUT) & (proj[:, a] > 0))[0]
                if not len(on):
                    continue
                u, v = plane(p[on], a)
                u, v = u / metres, v / metres
                ci, cj, lw = lattice(u, v)
                for q in range(3):
                    ox, oy = hash2(ci[q], cj[q], salt + a)
                    ca = _tri(mp.ca, lod, u + ox, v + oy, lambda t: np.concatenate(
                        [_LUT[t[..., :3]], t[..., 3:].astype(np.float32) / 255], -1))
                    nr = _tri(mp.nr, lod, u + ox, v + oy, lambda t: t.astype(np.float32) / 255)
                    f = lw[q] * proj[on, a]
                    g[on, k] += unplane(slopes(nr), a) * (f * tall * layer.fine)[:, None]
                    if o:
                        light[on] += ca[:, 0] * f
                        over[on, k] += amp * (ca[:, 3] - mp.mean) * f
                    else:
                        c[on, k] += ca[:, :3] * f[:, None]
                        h[on, k] += ca[:, 3] * f
                        r[on, k] += nr[:, 2] * f
            if o:
                c[:, k] *= np.maximum(1 + layer.shade * (light / CRAG_MEAN - 1), 0)[:, None]
        c[:, k] *= np.asarray(layer.tint)
    b = blend(w, h)
    amp = np.array([x.amp for x in layers[:K]])
    mean = np.array([maps(x.material, res).mean for x in layers[:K]])
    lift = 2.0 ** ((np.asarray(tint) - 0.5) * TINT)
    at, glint = snow_layer(layers[:K])
    rough, grad = crystals(glint, b[:, at], p, foot, (r * b).sum(1), (g * b[..., None]).sum(1))
    return {"colour": np.clip((c * b[..., None]).sum(1) * lift[:, None], 0, 1), "rough": rough,
            "height": (((h - mean) * amp + over) * b).sum(1), "grad": grad}


def slopes(nr) -> np.ndarray:
    xy = nr[:, :2] * 2 - 1
    return xy / np.sqrt(np.maximum(1 - (xy**2).sum(1, keepdims=True), 0.02))


def unplane(s, axis: int) -> np.ndarray:
    """A picture's slopes (along its x and down its y) as a gradient in space."""
    z = np.zeros(len(s))
    if axis == 0:
        return np.stack([z, s[:, 0], -s[:, 1]], 1)
    if axis == 1:
        return np.stack([s[:, 0], z, -s[:, 1]], 1)
    return np.stack([s[:, 0], -s[:, 1], z], 1)


# -- weights: from voxel samples to the renderer's corner grid ------------------------------------------------------
def corner_weights(values: np.ndarray, coord: np.ndarray, find) -> np.ndarray:
    """(n, 125, 8) uint8 from a store's ``ground`` voxel channel, ``values`` (n, 4, 4, 4, 8) uint8 indexed z, y, x at
    the middles of 2-cell voxels: each corner is the mean of the voxels round it, neighbours' included.
    ``find(coords) -> rows`` (-1 absent)."""
    n = len(coord)
    pad = np.zeros((n, 6, 6, 6, 8), np.uint16)  # 0 where there is no brick
    have = np.zeros((n, 6, 6, 6), np.uint8)
    rng = {-1: (slice(0, 1), slice(3, 4)), 0: (slice(1, 5), slice(0, 4)), 1: (slice(5, 6), slice(0, 1))}
    for oz in (-1, 0, 1):
        for oy in (-1, 0, 1):
            for ox in (-1, 0, 1):
                j = np.arange(n) if ox == oy == oz == 0 else np.asarray(find(coord + np.array([ox, oy, oz])))
                on = np.nonzero(j >= 0)[0]
                if not len(on):
                    continue
                (dz, sz), (dy, sy), (dx, sx) = rng[oz], rng[oy], rng[ox]
                pad[on, dz, dy, dx] = values[j[on]][:, sz, sy, sx]
                have[on, dz, dy, dx] = 1
    acc, cnt = np.zeros((n, 5, 5, 5, 8), np.uint16), np.zeros((n, 5, 5, 5), np.uint8)
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                s = np.s_[:, dz:dz + 5, dy:dy + 5, dx:dx + 5]
                acc += pad[s]
                cnt += have[s]
    return np.rint(acc / np.maximum(cnt, 1)[..., None].astype(np.float32)).astype(np.uint8).reshape(n, 125, 8)


# -- packing for the shader -----------------------------------------------------------------------------------------
LAYER_DT = np.dtype([("tex", "<i4"), ("inv_m", "<f4"), ("amp", "<f4"), ("mean", "<f4"), ("tint", "<f4", 3),
                     ("texel", "<f4"), ("height", "<f4"), ("tex2", "<i4"), ("inv2", "<f4"), ("amp2", "<f4"), ("mean2", "<f4"),
                     ("texel2", "<f4"), ("height2", "<f4"), ("light2", "<f4")])  # the crag over it (inv2 0: none)
STORE_DT = np.dtype([("pal", "<i4"), ("n", "<i4"), ("first", "<i4"), ("base", "<i4"), ("cell", "<f4"),
                     ("glint", "<f4"), ("gl_k", "<i4"), ("pad", "<f4")])


def snow_layer(layers) -> tuple[int, float]:
    """The first layer with crystals that mirror the sun, and their share; (0, 0): none has."""
    return next(((k, _made_of(x.material).glint) for k, x in enumerate(layers) if _made_of(x.material).glint > 0), (0, 0.0))


def crystals(glint: float, share, p, foot: float, rough, grad) -> tuple[np.ndarray, np.ndarray]:
    """``rough`` and ``grad`` with snow's glinting crystals (ground.slang gd_crystals)."""
    if glint <= 0 or not 0 < foot < GLINT_FAR:
        return rough, grad
    lv = max(math.ceil(math.log2(foot / CRYSTAL)), 0)
    c = np.floor(np.asarray(p, np.float64) / (CRYSTAL * 2.0**lv)).astype(np.int64)
    k = c[:, 2] * 64 + lv
    u, v = np.stack(hash2(c[:, 0], c[:, 1], k * 4 + 1), -1), np.stack(hash2(c[:, 0], c[:, 1], k * 4 + 2), -1)
    on = u[:, 0] < glint * np.asarray(share)
    tilt = (np.column_stack([u[:, 1], v]) * 2 - 1) * 0.3
    return np.where(on, GLINT_ROUGH + (rough - GLINT_ROUGH) * foot / GLINT_FAR, rough), np.where(on[:, None], grad + tilt, grad)


def pack(grounds: list, bases: list) -> dict:
    """The renderer's arrays for the scene's grounds in order (InstInfo.fx.w - 1) and their first brick rows, plus
    ``textures``: the materials in the order of the texture arrays' slices, and their side ``res``."""
    names = list(dict.fromkeys(n for g in grounds for x in g.layers for n in ((x.material, x.over[0]) if x.crag else (x.material,))))
    res = pick_res(len(names))
    tex = [maps(n, res) for n in names]
    res = max((len(t.ca[0]) for t in tex), default=1)
    lay = np.zeros(max(len(grounds), 1) * LAYERS, LAYER_DT)
    st = np.zeros(max(len(grounds), 1), STORE_DT)
    first = 0
    for g, (gd, base) in enumerate(zip(grounds, bases)):
        st[g]["pal"], st[g]["n"], st[g]["first"], st[g]["base"] = g * LAYERS, len(gd.layers), first, base
        st[g]["cell"] = gd.cell
        st[g]["gl_k"], st[g]["glint"] = snow_layer(gd.layers)
        first += len(gd.weights)
        for k, x in enumerate(gd.layers):
            r = lay[g * LAYERS + k]
            r["tex"], r["inv_m"], r["amp"] = names.index(x.material), 1.0 / x.metres, x.amp
            r["mean"], r["tint"], r["texel"] = tex[r["tex"]].mean, x.tint, x.metres / res
            r["height"] = x.height * x.fine
            if x.crag:
                name, metres, amp, tall = x.over
                r["tex2"], r["inv2"], r["amp2"], r["mean2"] = names.index(name), 1.0 / metres, amp, tex[names.index(name)].mean
                r["texel2"], r["height2"], r["light2"] = metres / res, tall * x.fine, x.shade
    w = np.concatenate([g.weights for g in grounds]).reshape(-1) if grounds else np.zeros(8, np.uint8)
    return {"g_gd_layer": lay, "g_gd_store": st, "g_gd_w": np.ascontiguousarray(w).view(np.uint32),
            "textures": names, "res": res}


def texture_mips(names: list, res: int) -> tuple[list, list]:
    """Per material its mip chains at side ``res`` (stand-ins come smaller: enlarged by repeating texels)."""
    ca, nr = [], []
    for n in names:
        m = maps(n, pick_res(len(names)))
        a, b = list(m.ca), list(m.nr)
        while len(a[0]) < res:
            a.insert(0, a[0].repeat(2, 0).repeat(2, 1))
            b.insert(0, b[0].repeat(2, 0).repeat(2, 1))
        ca.append(a)
        nr.append(b)
    return ca, nr


def weights_at(weights: np.ndarray, b, pc) -> np.ndarray:
    """(m, 8) weights 0..1 at in-brick cell coordinates ``pc`` (0..8) of bricks ``b`` (ground.slang gd_weights)."""
    q = np.clip(np.asarray(pc, np.float64) * 0.5, 0, 4)
    i = np.minimum(q.astype(np.int64), 3)
    f = q - i
    out = np.zeros((len(q), 8))
    for c in range(8):
        o = np.array([c & 1, (c >> 1) & 1, c >> 2])
        j = i + o
        t = np.where(o == 1, f, 1 - f).prod(1)
        out += t[:, None] * weights[b, (j[:, 2] * SIDE + j[:, 1]) * SIDE + j[:, 0]] / 255.0
    return out
