# SPDX-License-Identifier: GPL-3.0-or-later
"""Ready-made clouds that cover the whole sky (docs/WEATHER.md "The whole sky"). Nothing here is simulated.

A film's storm sky is a library of cloud pieces with the one simulated hero storm among them (ILM's Twisters; Pixar's
Lightyear wrapped a repeating cloud texture round a planet). Here a *cover* is one patch of sky some 38 km
wide that joins up with itself on every side. The renderers hold it in memory once and place it over and over
(``copies``), so a sky 100 km across costs what one patch does.

Its shape comes from waves whose crests travel with the wind and slowly change among themselves, so a cover moves and
boils for as long as the shot runs, and any moment can be drawn without the ones before it. Simulated clouds are
laid into it (``join``): near them the cover breaks up, so the storm stands in an opening of its own.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .look import DARKEST, G_DRAWN, SIMILARITY, THIN, Sky, extinction, refine

MOST = 512, 256  # voxels across a period, in final renders and in the viewport, whose voxels are twice as wide: both show
# the same 38 km of sky at 75 m and 150 m. A multiple of look.NOISE_N, so the billows join up too
REACH_LEAVES = 260  # and are drawn less far out
REACH = 80_000.0  # [m] the sky is covered this far out: from the ground its rim is a degree over the horizon
WAVES = 48  # crests across a period at most: 800 m, and finer lumps come from look.refine
OPENING = 4000.0  # [m] round the simulated clouds within which the cover breaks up


@dataclass(frozen=True)
class Cover:
    label: str
    help: str
    base: float  # [m] over the ground
    thick: float  # [m]
    amount: float  # share of the sky covered
    water: float  # [g/m^3]
    size: float  # [m] of the patches
    lumps: float = 2200.0  # [m]
    radius: float = 10.0  # [um] of its droplets or crystals
    uneven: float = 0.12  # how far the underside waves up and down, in thicknesses
    pouches: float = 0.0  # [m] how far round pouches hang from the underside
    scud: float = 0.0  # how many torn scraps drift under it
    rain: float = 0.0  # [mm/h] in the showers under it
    patchy: float = 0.0  # how much thicker and thinner its water gets from patch to patch
    streaky: bool = False
    speed: float = 1.0  # times the wind


COVERS: dict[str, Cover] = {
    "storm": Cover("Storm ceiling", "A dark, heaving ceiling from edge to edge, with torn scraps and showers under it.",
                   1500.0, 2400.0, 1.0, 0.16, 9000.0, uneven=0.22, scud=0.5, rain=12.0, patchy=0.7),
    "pouches": Cover("Hanging pouches", "The underside of a storm's top: rows of round pouches (mammatus).",
                     3600.0, 1800.0, 1.0, 0.35, 12000.0, lumps=2600.0, radius=20.0, uneven=0.05, pouches=900.0, patchy=0.4),
    "grey": Cover("Grey layer", "An even grey layer, the kind steady rain or snow falls from.",
                  1100.0, 2600.0, 1.0, 0.12, 14000.0, uneven=0.08, patchy=0.3),
    "broken": Cover("Broken clouds", "Banks of cloud with blue sky and sunbeams between them.",
                    1400.0, 1100.0, 0.6, 0.4, 5500.0, lumps=1700.0),
    "fair": Cover("Fair-weather clouds", "Small white clouds scattered to the horizon.",
                  1200.0, 1200.0, 0.28, 0.4, 2600.0, lumps=1300.0),
    "high": Cover("High ice clouds", "Thin streaks of ice far above everything.",
                  9000.0, 900.0, 0.55, 0.02, 7000.0, radius=40.0, uneven=0.3, streaky=True, speed=2.0),
}


# -- waves ---------------------------------------------------------------------------------------------------------
def _waves(shape: tuple[int, int, int], h: tuple[float, float], size: float, seed: int, time: float, wind, boil: float,
           stretch: tuple | None = None) -> np.ndarray:
    """Smooth noise, mean 0 and spread 1, on ``shape`` voxels ``h`` = (across, up) metres wide that joins up with itself
    across x and y: lumps of ``size`` metres. Every wave travels with ``wind`` and turns over in about ``boil``
    seconds. ``stretch``: a direction the lumps are five times longer in. A finer grid draws the same waves."""
    nx, ny, nz = shape
    up = max(nz * h[1], 2.0 * size) if nz > 1 else 0.0  # (its height repeats too, further apart than anyone sees)
    m = WAVES
    k = np.arange(-m, m + 1) / (nx * h[0])
    kz = np.arange(0, 7) / up if nz > 1 else np.zeros(1)
    KX, KY, KZ = np.meshgrid(k, k, kz, indexing="ij")
    k2 = KX**2 + KY**2 + KZ**2
    if stretch is not None:
        a = np.asarray(stretch, float)[:2] / max(float(np.hypot(*stretch[:2])), 1e-9)
        k2 = k2 + 24.0 * (KX * a[0] + KY * a[1]) ** 2
    K = np.sqrt(k2) * size
    rng = np.random.default_rng(seed)
    c = (rng.standard_normal((*KX.shape, 2)) @ np.array([1.0, 1.0j])) * np.exp(-(((K - 1.0) / 0.45) ** 2))
    turn = rng.normal(0.0, 1.0, KX.shape) / (math.pi * max(boil, 1e-9))
    c = c * np.exp(2.0j * np.pi * time * (turn - KX * wind[0] - KY * wind[1]))
    c[(KX == 0) & (KY == 0)] = 0.0
    z = np.exp(2.0j * np.pi * np.outer(kz, (np.arange(nz) + 0.5) * h[1]))
    levels = np.tensordot(c, z, axes=(2, 0))  # (x waves, y waves, z)
    full = np.zeros((nx, ny, nz), np.complex64)
    i, j = np.arange(-m, m + 1) % nx, np.arange(-m, m + 1) % ny
    if min(nx, ny) <= 2 * m:
        raise ValueError(f"a cloud cover needs more than {2 * m} voxels across, got {nx} x {ny}")
    full[np.ix_(i, j)] = levels
    shift = np.exp(1.0j * np.pi * np.arange(-m, m + 1) / nx).astype(np.complex64)  # (voxel centres)
    full[np.ix_(i, j)] *= (shift[:, None] * shift[None, :])[..., None]
    out = np.fft.ifft2(full, axes=(0, 1)).real
    # (the spread the waves have on average, not this moment's: that would make the whole sky pulse)
    return (out * nx * ny / math.sqrt(max(float((np.abs(c) ** 2).sum()) / 2.0, 1e-30))).astype(np.float32)


def _rise(x) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _falls(kind: str, rate: float) -> float:
    """Extinction to draw [1/m] of falling water (it bends light forwards, as the clouds' droplets do)."""
    from .falling import extinction as seen

    return seen(kind, rate) * SIMILARITY


def patch(c: Cover, h: float, nz: int, *, seed: int = 0, time: float = 0.0, wind=(0.0, 0.0), amount: float | None = None,
          height: float | None = None, falling: float = 0.0, opening: np.ndarray | None = None, at=(0, 0),
          most: int = 128) -> np.ndarray:
    """One period of a cover as extinction to draw [1/m], ``most`` x ``most`` x ``nz`` voxels of size ``h`` from the
    ground up (the first level lies under it). ``falling``: extinction to draw [1/m] of what falls everywhere under it, besides its showers.
    ``opening`` (0..1): how far it is broken up, over a piece of sky of its own size whose first voxel is ``at``; the
    result is that piece."""
    n = most
    piece = None if opening is None else np.ix_(*((k + np.arange(m)) % n for k, m in zip(at, opening.shape, strict=True)))
    base = c.base if height is None else height
    amount = c.amount if amount is None else amount
    v = (wind[0] * c.speed, wind[1] * c.speed)
    ways = wind if np.hypot(*wind) > 0.1 else (1.0, 0.0)

    def flat(size, s, boil, stretch=None):
        w = _waves((n, n, 1), (h, h), size, seed * 101 + s, time, v, boil, stretch)[..., 0]
        return w if piece is None else w[piece]

    stretch = ways if c.streaky else None
    big = 0.8 * flat(c.size, 1, 2400.0, stretch) + 0.45 * flat(0.45 * c.size, 2, 1200.0, stretch)
    big /= math.hypot(0.8, 0.45)
    # the share of a normal spread over the threshold is the share of the sky that is covered
    from statistics import NormalDist

    thr = NormalDist().inv_cdf(min(max(1.0 - amount, 0.002), 0.998)) if amount < 0.995 else -6.0
    over = (big - thr) / 1.1
    if amount >= 0.995:
        over = 1.0 + 0.0 * big
    if opening is not None:
        over = np.minimum(over, big + 1.2) * (1.0 - _rise(opening)) + (big - 1.0) * _rise(opening)
    body = _rise(over)  # 0 clear, 1 in the thick of it
    top = base + c.thick * (0.35 + 0.65 * body) * (1.0 + 0.18 * np.clip(big, -2.0, 2.0))
    under = base + c.thick * c.uneven * np.clip(0.6 * flat(0.5 * c.size, 3, 900.0) + 0.4 * flat(0.22 * c.size, 4, 600.0), -2.0, 2.0)
    if c.pouches > 0.0:
        cell = flat(c.lumps, 5, 1500.0)  # round bellies with narrow creases between
        under = under - c.pouches * np.clip(1.0 - np.abs(cell) * 0.75, 0.0, 1.0) ** 0.6 * _rise(0.9 + 0.5 * flat(c.size, 6, 2400.0))
    z = ((np.arange(nz) - 0.5) * h).astype(np.float32)
    soft = max(1.2 * h, 120.0)
    lump = np.abs(_waves((n, n, nz), (h, h), c.lumps, seed * 101 + 7, time, v, 700.0, stretch))
    if piece is not None:
        lump = lump[piece]
    d = np.clip((z - under[..., None]) / soft, 0.0, 1.0) * np.clip((top[..., None] - z - 0.5 * soft * lump) / (2.0 * soft), 0.0, 1.0)
    if c.patchy > 0.0:
        d *= np.exp(c.patchy * np.clip(big, -2.0, 1.5))[..., None].astype(np.float32)
    d *= body[..., None] * np.clip(1.25 - 0.4 * lump, 0.35, 1.0)
    none = np.zeros(1)
    peak = float(extinction(np.array([c.water * 1e-3]), none, none, np.ones(1), c.radius * 1e-6, 1.0)[0]) * SIMILARITY
    out = np.asarray(d * peak, np.float32)
    if c.scud > 0.0:
        low = _waves((n, n, nz), (h, h), 1500.0, seed * 101 + 8, time, (1.3 * v[0], 1.3 * v[1]), 420.0)
        if piece is not None:
            low = low[piece]
        band = np.exp(-(((z - 0.66 * base) / (0.16 * base)) ** 2))
        out += np.float32(0.25 * peak) * _rise((low * band - (2.1 - 1.2 * c.scud)) / 0.8)
    reach = np.clip((under[..., None] + soft - z) / soft, 0.0, 1.0)
    if c.rain > 0.0:  # showers here and there: curtains with clear air between, slanting with the wind
        veil = _rise((flat(0.6 * c.size, 9, 1500.0) - 0.75) / 0.9) * np.minimum(body * 1.5, 1.0)
        out += np.float32(_falls("rain", c.rain)) * veil[..., None].astype(np.float32) * reach
    if falling > 0.0:
        out += np.float32(falling) * reach
    out[out <= THIN] = 0.0
    return out


# -- over the whole sky --------------------------------------------------------------------------------------------
def _leaves_of(a: np.ndarray) -> np.ndarray:
    x, y, z = (n // 8 for n in a.shape)
    return a.reshape(x, 8, y, 8, z, 8).transpose(0, 2, 4, 1, 3, 5)


PAD = 8  # voxels round a patch that look.refine takes to give what the whole sky would


def _finer(a: np.ndarray, detail: float, seed: int, base: float, h: float, drift, at=None) -> np.ndarray:
    """``look.refine`` on a patch that joins up with itself; or, with ``at`` (its first voxel), on a piece of sky that is
    ``PAD`` voxels wider on every side than what comes back. ``drift``: how far its air has moved, in voxels."""
    p = PAD
    b = np.pad(a, ((p, p), (p, p), (0, 0)), mode="wrap") if at is None else a
    x, y = (-p, -p) if at is None else at
    b = np.pad(b, ((0, 0), (0, 0), (p, p)), mode="edge")
    f = refine(b, detail, (x, y, -p), seed, (*drift, 0.0), 0, None, Sky(base=base / h, flat=600.0 / h))
    return f[2 * p : -2 * p, 2 * p : -2 * p, 2 * p : -2 * p]


def sky(c: Cover, h: float, origin, *, storm: dict | None = None, gap: float = 1.0, detail: float = 0.5, centre=(0.0, 0.0),
        seed: int = 0, dark: float = 0.0, most: int = MOST[0], keep: dict | None = None, **kw) -> dict | None:
    """The cover all round ``centre`` as a volume in the renderers' sparse layout (look.volume's dict), voxels ``h`` wide
    on the lattice whose voxel (0, 0, 0) has its low corner at ``origin`` (its height is the ground's). ``copies`` =
    (leaves, the row of ``density`` each repeats). ``storm``: simulated clouds on the same lattice, laid into it; the
    cover opens round them by ``gap`` (0..1). ``keep``: a dict of the caller's that remembers the last patch.
    ``stops``: how many stops darker the ground under it is than under a clear sky."""
    kw["most"] = most // 2
    h2 = 2.0 * h  # drawn from waves at twice the size, then given finer billows
    top = (c.base if kw.get("height") is None else kw["height"]) + 1.5 * c.thick
    nz = 4 * math.ceil((top / h2 + 1) / 4)  # levels of the coarse patch, one of them under the ground
    keep = {} if keep is None else keep
    key = (c, h, nz, detail, seed, *((k, str(v)) for k, v in sorted(kw.items())))
    if keep.get("patch", (None,))[0] != key:
        keep["patch"] = key, _leaves_of(_fine(c, h2, nz, detail, seed, kw))
    rows = keep["patch"][1]
    m, mz = rows.shape[0], rows.shape[2]
    live = rows.max(axis=(3, 4, 5)) > THIN
    o = np.asarray(origin, float)
    mid = np.floor((np.asarray(centre, float)[:2] - o[:2]) / (8.0 * h)).astype(np.int64)
    r = min(math.ceil(REACH / (8.0 * h)), REACH_LEAVES)
    a = np.arange(-r, r + 1)
    X, Y = (v.ravel() for v in np.meshgrid(a, a, indexing="ij"))
    disc = X * X + Y * Y <= r * r
    cols = np.stack([X[disc], Y[disc]], 1) + mid
    own_t, own_d = np.zeros((0, 3), np.int64), np.zeros((0, 8, 8, 8), np.float32)
    shared = None
    if storm is not None and len(storm["tiles"]):
        cols, own_t, own_d, shared = _round(c, storm, cols, h, rows, detail, gap, seed, nz, kw, key, keep)
    q = np.mod(cols, m)
    k = np.arange(mz)
    there = live[q[:, 0], q[:, 1]]  # (columns, levels)
    if shared is not None:
        there[shared] = False  # the storm has these leaves of its own
    i, j = np.nonzero(there)
    tiles = np.concatenate([cols[i], (k[j] - 1)[:, None]], 1)
    number = np.full(live.shape, -1, np.int64)
    used = np.zeros(live.shape, bool)
    used[q[i, 0], q[i, 1], j] = True
    number[used] = np.arange(int(used.sum()))
    row = number[q[i, 0], q[i, 1], j]
    # the copy that is lit for all the others (the viewport): one whose neighbours are cover on every side
    calm = np.abs(np.linalg.norm((cols[i] - mid).astype(float), axis=1) / r - 0.62)
    order = np.lexsort((calm, row))
    first = order[np.unique(row[order], return_index=True)[1]]
    rest = np.ones(len(row), bool)
    rest[first] = False
    dens = np.concatenate([rows[used], own_d])
    if not len(dens):
        return None
    # light through a slab of tau: 1 / (1 + 3/4 (1 - g) tau), the diffusion limit
    tau = rows.sum(axis=(2, 5)) * h
    through = float(np.mean(1.0 / (1.0 + 0.75 * (1.0 - G_DRAWN) * tau)))
    return {"tiles": np.concatenate([tiles[first], own_t]).astype(np.int32), "voxel_size": float(h),
            "translation": tuple(float(v) for v in o + 0.5 * h), "ambient": 293.15, "look": "cloud", "density": dens,
            "copies": (tiles[rest].astype(np.int32), row[rest].astype(np.int32)), "dark": float(dark),
            "period": 8 * m, "stops": -math.log2(max(through, 1e-3))}


SUNK = 2  # levels of the fine patch that lie under the ground


def _fine(c: Cover, h2: float, nz: int, detail: float, seed: int, kw: dict, opening=None, at=None) -> np.ndarray:
    """A patch in voxels of half ``h2``, its first leaf the one under the ground. ``opening``, ``at``: see ``patch`` and
    ``_finer``; a piece of sky comes back without its rim of ``PAD``."""
    wind, time = kw.get("wind", (0.0, 0.0)), kw.get("time", 0.0)
    drift = [v * c.speed * time / h2 for v in wind]
    a = _finer(patch(c, h2, nz, seed=seed, opening=opening, at=(0, 0) if at is None else at, **kw), detail, seed + 11,
               c.base if kw.get("height") is None else kw["height"], h2, drift, at)
    under, over = (np.zeros((*a.shape[:2], n), np.float32) for n in (8 - SUNK, SUNK))
    return np.concatenate([under, a, over], 2)


def _round(c, storm, cols, h, rows, detail, gap, seed, nz, kw, key, keep):
    """The columns of leaves near the simulated clouds, where the cover breaks up towards them: (the other columns, leaves
    of their own, their voxels, (column, level) of the others' leaves that the storm reaches into). ``rows``: the
    patch's leaves. Nothing of the storm is lost: where the cover has cloud as well, both are there."""
    from scipy.ndimage import distance_transform_edt, zoom

    m, mz = rows.shape[0], rows.shape[2]
    st, sd = np.asarray(storm["tiles"], np.int64), np.asarray(storm["density"], np.float32)
    base = c.base if kw.get("height") is None else kw["height"]
    low = st[((st[:, 2] + 1) * 8 * h > 0.4 * base) & (st[:, 2] * 8 * h < base + 1.5 * c.thick)]  # at the cover's height
    t, d = np.zeros((0, 3), np.int64), np.zeros((0, 8, 8, 8), np.float32)
    if len(low):
        rim = PAD // 4  # leaves
        pad = math.ceil(OPENING / (8.0 * h)) + 1 + rim
        lo, hi = low[:, :2].min(0) - pad, low[:, :2].max(0) + pad + 1
        seen = np.zeros(tuple(hi - lo), bool)
        seen[tuple((low[:, :2] - lo).T)] = True
        far = distance_transform_edt(~seen) * 8.0 * h
        # how open, at the coarse patch's voxels: smooth between the leaves
        wide = np.clip(1.6 * (1.0 - far / OPENING), 0.0, 1.0) * gap
        opening = np.clip(zoom(wide.astype(np.float32), 4, order=1, grid_mode=True, mode="nearest"), 0.0, 1.0)
        key = (key, gap, tuple(lo), tuple(hi), seen.tobytes())
        if keep.get("round", (None,))[0] != key:
            keep["round"] = key, _leaves_of(_fine(c, 2.0 * h, nz, detail, seed, kw, opening, tuple(int(v) for v in 4 * lo)))
        own = keep["round"][1]
        near = (far < OPENING)[rim:-rim, rim:-rim]
        lo, hi = lo + rim, hi - rim
        i, j = np.nonzero(near)
        t = np.stack([np.repeat(i + lo[0], mz), np.repeat(j + lo[1], mz), np.tile(np.arange(mz) - 1, len(i))], 1)
        d = own[i, j].reshape(-1, 8, 8, 8).copy()
        inside = ((cols >= lo) & (cols < hi)).all(1)
        drop = np.zeros(len(cols), bool)
        drop[inside] = near[tuple((cols[inside] - lo).T)]
        cols = cols[~drop]
    row_of = {tuple(v): n for n, v in enumerate(t.tolist())}
    at = np.array([row_of.get(tuple(v), -1) for v in st.tolist()], np.int64)
    d[at[at >= 0]] += sd[at >= 0]
    live = d.max(axis=(1, 2, 3)) > THIN if len(d) else np.zeros(0, bool)
    extra, more = st[at < 0], sd[at < 0].copy()
    # the rest of the storm stands over, or in, the untouched cover
    col_of = {tuple(v): n for n, v in enumerate(cols.tolist())}
    col = np.array([col_of.get((x, y), -1) for x, y, _ in extra.tolist()], np.int64)
    both = np.flatnonzero((col >= 0) & (extra[:, 2] >= -1) & (extra[:, 2] < mz - 1))
    x, y, k = np.mod(extra[both, 0], m), np.mod(extra[both, 1], m), extra[both, 2] + 1
    more[both] += rows[x, y, k]
    return cols, np.concatenate([t[live], extra]), np.concatenate([d[live], more]), (col[both], k)


def whole(vol: dict) -> tuple[np.ndarray, np.ndarray]:
    """(every leaf of a volume, copies included; the row of ``density`` each shows)."""
    t = np.asarray(vol["tiles"], np.int64)
    rows = np.arange(len(t))
    if vol.get("copies") is None:
        return t, rows
    ct, cr = vol["copies"]
    return np.concatenate([t, np.asarray(ct, np.int64)]), np.concatenate([rows, np.asarray(cr, np.int64)])


# -- a scene's -----------------------------------------------------------------------------------------------------
PLAIN_CELL = 150.0, 75.0  # [m] voxels of a cover without simulated clouds: in the viewport, in final renders
NONE = "none"


def names() -> tuple[str, ...]:
    return (NONE, *COVERS)


def describe() -> list[dict]:
    """The tray: every cover's name, label and what it is."""
    return [{"name": k, "label": c.label, "help": c.help} for k, c in COVERS.items()]


def plain(w, seconds: float, wind, rain: float, snow: float, full: bool, keep: dict) -> dict | None:
    """The cover of a Weather ``w`` without simulated clouds after ``seconds`` of weather. ``wind``: at the ground;
    ``rain`` and ``snow`` fall under it [mm/h]."""
    if w.cover == NONE:
        return None
    lattice = PLAIN_CELL[1 if full else 0], tuple(w.ground_center)
    return over(w, None, lattice, seconds, (1.8 * wind[0], 1.8 * wind[1]), veil(rain, snow), full, keep)  # (stronger up there)


VEIL = 0.15  # of the asked rain's haze lies under the whole of a cover: showers are a few kilometres wide, and as much
# from here to the horizon would hide the sky


def veil(rain: float, snow: float) -> float:
    """Extinction to draw [1/m] under the whole of a cover of what falls there [mm/h]."""
    return VEIL * (_falls("rain", rain) + _falls("snow", snow))


def over(w, storm: dict | None, lattice: tuple, time: float, wind, falling: float, full: bool, keep: dict) -> dict | None:
    """The cover a scene's Weather ``w`` asks for, with its simulated clouds ``storm`` laid in. ``lattice``: (voxel size,
    low corner) of the clouds; ``time``: seconds the cover has been moving; ``wind``: at its height; ``falling``:
    extinction to draw [1/m] of what falls under it."""
    from dataclasses import replace

    c = COVERS[w.cover]
    c = replace(c, base=c.base * w.cover_height, amount=min(c.amount * w.cover_amount, 1.0), water=c.water * w.cover_thickness)
    h, origin = lattice
    if np.hypot(*wind) < 1.0:
        wind = (4.0, 1.5)  # a sky never stands quite still
    if not full:  # while working it moves in steps of a quarter voxel, and stands still in between
        step = 0.5 * h / max(float(np.hypot(*wind)) * c.speed, 1.0)
        time = math.floor(time / step) * step
    return sky(c, h, origin, storm=storm, gap=w.cover_gap, detail=w.detail, centre=w.ground_center[:2], seed=w.seed,
               dark=DARKEST * w.darkness, most=MOST[0 if full else 1], keep=keep, time=time, wind=tuple(wind), falling=falling)


ADAPT = 0.6  # of the light a cover takes away is given back by the camera: a storm still looks darker than noon
FILM = 0.6  # and renders open up by this share of that: they see all the light that bounces about under the cover, which the
# Lit view leaves out


def adapted(look, snap):
    """``look`` with the exposure a camera would take under the snapshot's cover (Weather "Eye adjusts")."""
    from dataclasses import replace

    w = getattr(snap, "weather", None) if snap is not None else None
    stops = float(w.get("stops", 0.0)) if w else 0.0
    return look if look is None or stops <= 0.0 else replace(look, exposure=float(look.exposure) + FILM * stops)
