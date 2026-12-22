# SPDX-License-Identifier: GPL-3.0-or-later
"""Clouds as a volume to draw (docs/WEATHER.md): how much light each voxel's water stops, and detail finer than the
simulation's voxels.

- Extinction = 3 q rho / (2 rho_w r): the cross-section of droplets of effective radius r (about 10 um in clouds,
  0.5 mm in rain; falling snow stops light like 40 um drops of the same water).
- Water does not absorb visible light (albedo 1) and scatters it sharply forwards (g = 0.85). Drawn with g' = 0.6 and
  the extinction scaled by (1 - g) / (1 - g'), which leaves how deep light gets unchanged (similarity theory, van de
  Hulst 1980) and needs far fewer bounces. ``SIMILARITY`` is that factor; ``anisotropy`` in ``GAS_LOOKS`` is g'.
- Detail: every voxel is split in two (or four) a side, and noise that drifts with the wind cuts the cloud's outside
  into billows; every neighbourhood of ``KEEP`` voxels keeps the water it had (``refine``).
"""

from __future__ import annotations

import numpy as np

G_WATER, G_DRAWN = 0.85, 0.6
SIMILARITY = (1.0 - G_WATER) / (1.0 - G_DRAWN)
RAIN_RADIUS, SNOW_RADIUS = 0.5e-3, 40.0e-6  # [m]
DARKEST = 0.12  # light lost at each drawn scattering at darkness 1: a look, real water loses none. Thick cloud falls
# to a third of its brightness, thin cloud hardly changes
THIN = 2.0e-5  # 1/m drawn: less than this is clear air (200 km of it halve the light by less than a tenth)
MAX_FINE = 40_000_000  # voxels of the refined clouds; past it the detail drops a step
NOISE_N = 64

_noise: dict[int, np.ndarray] = {}


def _tile_noise(seed: int) -> np.ndarray:
    """A 64^3 tile of billowy noise that repeats: three octaves of |n| (round lumps with sharp clefts between),
    mean 0, spread 1."""
    if seed not in _noise:
        rng = np.random.default_rng(seed + 401)
        f = np.fft.fftfreq(NOISE_N) * NOISE_N
        k = np.sqrt(f[:, None, None] ** 2 + f[None, :, None] ** 2 + (np.fft.rfftfreq(NOISE_N) * NOISE_N)[None, None] ** 2)
        out = np.zeros((NOISE_N,) * 3)
        for freq, amp in ((5.0, 1.0), (10.0, 0.6), (20.0, 0.36)):
            band = np.exp(-(((k - freq) / (0.35 * freq)) ** 2))
            n = np.fft.irfftn(np.fft.rfftn(rng.standard_normal((NOISE_N,) * 3)) * band, (NOISE_N,) * 3, axes=(0, 1, 2))
            out += amp * np.abs(n / n.std())
        _noise[seed] = ((out - out.mean()) / out.std()).astype(np.float32)
    return _noise[seed]


def split(a: np.ndarray) -> np.ndarray:
    """Every voxel in two along each axis, smooth between voxel centres."""
    for ax in range(3):
        p = np.moveaxis(a, ax, 0)
        e = np.concatenate([p[:1], p, p[-1:]])
        out = np.empty((2 * len(p), *p.shape[1:]), np.float32)
        out[0::2] = 0.75 * p + 0.25 * e[:-2]
        out[1::2] = 0.75 * p + 0.25 * e[2:]
        a = np.moveaxis(out, 0, ax)
    return a


def _means(a: np.ndarray) -> np.ndarray:
    x, y, z = (n // 2 for n in a.shape)
    return a.reshape(x, 2, y, 2, z, 2).mean(axis=(1, 3, 5))


def refine(a: np.ndarray, detail: float, origin_voxel, seed: int, drift, level: int = 0) -> np.ndarray:
    """``a`` with every voxel split in 8 and its outside cut into round billows (``detail`` 0..1); every neighbourhood
    ``KEEP`` voxels wide keeps its water. ``origin_voxel``: the parent grid's index of ``a[0, 0, 0]``; ``drift``: how
    far the air has moved, in parents."""
    from scipy.ndimage import maximum_filter, uniform_filter

    f = split(a)
    if detail > 0.0:
        N = _tile_noise(seed + level)
        ix = [np.arange(n) + 2 * int(o) - 2.0 * float(d) for n, o, d in zip(f.shape, origin_voxel, drift, strict=True)]
        lo = [np.floor(i).astype(np.int64) for i in ix]
        t = [(i - np.floor(i)).astype(np.float32) for i in ix]
        n = np.zeros(f.shape, np.float32)
        for c in range(8):
            w = np.float32(1.0)
            idx = []
            for ax in range(3):
                o = (c >> ax) & 1
                idx.append((lo[ax] + o) % NOISE_N)
                wa = t[ax] if o else 1.0 - t[ax]
                w = w * wa.reshape([-1 if q == ax else 1 for q in range(3)])
            if np.max(w) > 0.0:
                n += w * N[np.ix_(*idx)]
        # how far inside the cloud a voxel is, against the thickest near it: the noise's clefts cut into the outside
        top = split(maximum_filter(a, 5))
        thick = np.clip(f / np.maximum(top, 1e-12), 0.0, 1.0)
        cut = np.clip(detail * (0.45 - 0.4 * n), 0.0, 0.9)
        f = top * np.clip((thick - cut) / (1.0 - cut), 0.0, 1.0)
    was, now = uniform_filter(a, KEEP, mode="nearest"), uniform_filter(_means(f), KEEP, mode="nearest")
    return f * split(np.clip(was / np.maximum(now, 1e-12), 0.0, 4.0).astype(np.float32))


KEEP = 5  # voxels
BLOCK, APRON = 6, 6  # leaves a side refined at once, and the voxels round them it takes to give what the whole would


def refine_leaves(tiles: np.ndarray, dens: np.ndarray, detail: float, seed: int, drift, level: int = 0):
    """``refine`` over 8^3 leaves (n, 3), (n, 8, 8, 8): (leaves of the twice finer lattice that hold something, their
    voxels)."""
    from concurrent.futures import ThreadPoolExecutor

    at = {tuple(t): k for k, t in enumerate(tiles.tolist())}
    near = np.stack(np.meshgrid(*[[-1, 0, 1]] * 3, indexing="ij"), -1).reshape(-1, 3)
    blocks = np.unique((tiles[:, None] + near).reshape(-1, 3) // BLOCK, axis=0)
    side, fine = BLOCK * 8, 2 * BLOCK
    inner, cut = (slice(8 - APRON, APRON - 8),) * 3, (slice(2 * APRON, -2 * APRON),) * 3

    def one(b):
        box = np.zeros((side + 16,) * 3, np.float32)
        for i, j, k in np.ndindex((BLOCK + 2,) * 3):
            q = at.get(tuple(int(v) for v in b * BLOCK - 1 + (i, j, k)))
            if q is not None:
                box[8 * i : 8 * i + 8, 8 * j : 8 * j + 8, 8 * k : 8 * k + 8] = dens[q]
        f = refine(box[inner], detail, b * side - APRON, seed, drift, level)[cut]
        leaves = f.reshape(fine, 8, fine, 8, fine, 8).transpose(0, 2, 4, 1, 3, 5)
        live = leaves.max(axis=(3, 4, 5)) > THIN
        return np.argwhere(live) + fine * b, leaves[live]

    with ThreadPoolExecutor() as pool:
        parts = list(pool.map(one, blocks))
    t, d = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    if len(d):  # what the neighbourhoods rounded off
        d = d * np.float32(8.0 * float(dens.sum(dtype=np.float64)) / float(d.sum(dtype=np.float64)))
    return t, d


def extinction(qc: np.ndarray, qr: np.ndarray, qs: np.ndarray, rho: np.ndarray, droplet: float) -> np.ndarray:
    """Physical extinction [1/m] of cloud, rain and snow water [kg/kg] in air of density ``rho``; ``droplet``: the
    cloud droplets' effective radius [m]."""
    return 1.5e-3 * rho * (qc / droplet + qr / RAIN_RADIUS + qs / SNOW_RADIUS)


def volume(w, droplet: float = 10e-6, detail: float = 0.6, splits: int = 1,
           darkness: float = 0.0) -> dict | None:
    """This moment's clouds and rain shafts as a volume in the renderers' sparse layout (the same dict as
    ``solvers.gas.GasDomainSolver.volume``): ``density`` is the extinction to draw [1/m], look ``cloud``,
    ``dark`` the share of light lost at every scattering (``darkness`` 0..1 of ``DARKEST``)."""
    from .sounding import rain_share
    from .vk import QC, RHO

    g = w.grid
    if not g.n_active:
        return None
    c = g.voxel_coords()
    rho = w.level_values(RHO).astype(np.float32)
    qc = np.maximum(w.level_values(QC) + g.values("qc"), 0.0)
    qp = g.values("qp")
    wet = rain_share(w.temperature())
    s = extinction(qc, qp * wet, qp * (1.0 - wet), rho, droplet) * SIMILARITY
    s[(c[:, 2] < 0) | (c[:, 2] >= g.shape[2])] = 0.0  # (the sides are open: clouds sail on past the sky's box)
    s[s <= THIN] = 0.0
    d = s.reshape(-1, 8, 8, 8)
    live = d.max(axis=(1, 2, 3)) > 0.0
    if not live.any():
        return None
    t, d = c.reshape(-1, 512, 3)[live, 0] // 8, d[live]
    dx, origin = float(g.dx), np.asarray(g.origin, float)
    drift = np.zeros(3)
    if w.time:
        mid = int(np.clip(np.median(t[:, 2]) * 8 + 4, 0, w.nz - 1)) + 1
        drift[:2] = w.base[mid, 6:8] * w.time / dx  # the wind where the clouds are carries the detail with them
    for level in range(splits):
        if len(t) * 512 * 8 > MAX_FINE:
            break
        t, d = refine_leaves(t, d, detail, w.w.seed, drift, level)
        dx, drift = dx * 0.5, drift * 2.0
    return {**_leaves(t, d, dx, origin), "dark": DARKEST * darkness} if len(t) else None


def _leaves(t, d, dx: float, origin) -> dict:
    return {"tiles": np.asarray(t, np.int32), "voxel_size": float(dx),
            "translation": tuple(float(v) for v in np.asarray(origin, float) + 0.5 * dx), "ambient": 293.15,
            "look": "cloud", "density": d}


def sparse(box: np.ndarray, lo, dx: float, origin) -> dict | None:
    """A dense box of extinctions whose voxel (0, 0, 0) is voxel ``lo`` of the lattice, as 8^3 leaves."""
    t0 = np.floor_divide(np.asarray(lo, np.int64), 8)
    pad = np.asarray(lo, np.int64) - t0 * 8
    n = -(-(pad + box.shape) // 8)
    full = np.zeros(n * 8, np.float32)
    full[tuple(slice(p, p + s) for p, s in zip(pad, box.shape, strict=True))] = box
    blocks = full.reshape(n[0], 8, n[1], 8, n[2], 8).transpose(0, 2, 4, 1, 3, 5)
    live = blocks.max(axis=(3, 4, 5)) > THIN
    if not live.any():
        return None
    return _leaves(np.argwhere(live) + t0, blocks[live], dx, origin)


def transmittance(vol: dict, point, direction) -> float:
    """The share of straight light that reaches ``point`` from ``direction`` through a cloud volume."""
    h, t = float(vol["voxel_size"]), np.asarray(vol["tiles"], np.int64)
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    p = (np.asarray(point, float) - np.asarray(vol["translation"], float)) / h  # in voxels, centres on whole numbers
    lo, hi = t.min(0) * 8.0 - 0.5, t.max(0) * 8.0 + 7.5
    with np.errstate(divide="ignore", invalid="ignore"):
        a, b = (lo - p) / d, (hi - p) / d
    near, far = np.nanmax(np.minimum(a, b)), np.nanmin(np.maximum(a, b))
    near = max(near, 0.0)
    if far <= near:
        return 1.0
    v = np.floor(p + d * (near + np.arange(0.5, far - near + 0.5))[:, None] + 0.5).astype(np.int64)
    n = t.max(0) - t.min(0) + 3
    q = v // 8 - t.min(0) + 1
    inside = ((q >= 0) & (q < n)).all(1)
    v, q = v[inside], q[inside]
    keys = np.ravel_multi_index((t - t.min(0) + 1).T, n)
    order = np.argsort(keys)
    k = np.ravel_multi_index(q.T, n)
    at = np.minimum(np.searchsorted(keys[order], k), len(keys) - 1)
    hit = keys[order][at] == k
    s = np.asarray(vol["density"])[(order[at][hit], *(v[hit] % 8).T)]
    return float(np.exp(-float(s.sum()) * h))


def write_vdb(path, vol: dict):
    """A cloud volume as an OpenVDB file with one fog grid, ``density`` [1/m]: draw it with density 1, scattering
    colour 1, no absorption and anisotropy 0.6."""
    from ..gas.vdb import VdbGrid
    from ..gas.vdb import write_vdb as write

    return write(path, [VdbGrid("density", vol["tiles"], np.asarray(vol["density"], np.float32), vol["voxel_size"],
                                vol["translation"], threshold=THIN, metadata={"orrunfx_anisotropy": G_DRAWN})])
