# SPDX-License-Identifier: GPL-3.0-or-later
"""Surface heat of models, for the Heatmap view (docs/plans/sim-heat-map.md).

Numpy only: no Warp, no Qt, so the sim process and the tests use it alike. Every model carries *surface samples*
(points on its skin). Each sample is a thin skin of the material that relaxes toward what touches it:

    C dT/dt = h (T_env - T),     C = rho c delta  [J/(m^2 K)],     tau = C / h

``T_env`` is the hottest or coldest gas around the sample (the gas solver's temperature channel is kelvin above
ambient; the seven voxels at and next to the sample are looked at, so the side facing a fire is the hot one) or,
where liquid particles touch it, their mean temperature. ``h`` is convection plus radiation from the gas
(4 sigma eps T^3), so flames heat much faster than warm air. The exact exponential step is used, so any frame
step is stable and the sample approaches ``T_env`` without overshoot.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree  # ty: ignore[missing-module-member]

AMBIENT = 293.15  # K
SIGMA = 5.670374419e-8  # W/(m^2 K^4)
H_CONV = 15.0  # W/(m^2 K): still-air convection
H_LIQUID = 600.0  # W/(m^2 K): a liquid touching the surface
FIRST_STEP = 2.0  # s
MAX_SAMPLES = 20_000  # per model; a bigger mesh is sampled every k-th vertex

# kind -> (rho * c [J/(m^3 K)], skin depth [m], emissivity): the skin that follows the surroundings within seconds
SKINS = {
    "rigid": (3.0e6, 0.003, 0.85),
    "cloth": (1.6e6, 0.0006, 0.9),
    "character": (3.6e6, 0.002, 0.95),
    "geo": (2.5e6, 0.003, 0.85),
}


@dataclass
class GasLookup:
    """Gas temperature (K above ambient) at points, from ``GasAdapter.volume()``'s sparse leaves (8^3 voxels each)."""

    keys: np.ndarray  # sorted linear leaf keys
    rows: np.ndarray  # their row in ``temp``
    lo: np.ndarray  # smallest leaf coordinate
    dim: np.ndarray  # leaves per axis
    temp: np.ndarray  # (n, 8, 8, 8) float32
    voxel: float
    origin: np.ndarray  # centre of voxel 0
    ambient: float

    @classmethod
    def from_volume(cls, vol: dict | None) -> GasLookup | None:
        if not vol or vol.get("temperature") is None or not len(vol["tiles"]):
            return None
        tiles = np.asarray(vol["tiles"], np.int64).reshape(-1, 3)
        lo = tiles.min(0)
        dim = tiles.max(0) - lo + 1
        lin = np.ravel_multi_index(tuple((tiles - lo).T), tuple(dim))
        order = np.argsort(lin)
        return cls(lin[order], order, lo, dim, np.asarray(vol["temperature"], np.float32), float(vol["voxel_size"]),
                   np.asarray(vol["translation"], np.float64), float(vol.get("ambient", AMBIENT)))

    def at(self, p: np.ndarray) -> np.ndarray:
        """Temperature above ambient [K] at points ``p`` (S, 3); 0 outside every leaf."""
        v = np.floor((np.asarray(p, np.float64) - self.origin) / self.voxel + 0.5).astype(np.int64)
        t = v // 8
        local = v - 8 * t
        rel = t - self.lo
        inside = np.all((rel >= 0) & (rel < self.dim), axis=1)
        out = np.zeros(len(v), np.float32)
        if not inside.any():
            return out
        lin = np.ravel_multi_index(tuple(rel[inside].T), tuple(self.dim))
        k = np.minimum(np.searchsorted(self.keys, lin), len(self.keys) - 1)
        hit = self.keys[k] == lin
        idx = np.flatnonzero(inside)[hit]
        row = self.rows[k[hit]]
        lx = local[idx]
        out[idx] = self.temp[row, lx[:, 0], lx[:, 1], lx[:, 2]]
        return out

    def around(self, p: np.ndarray) -> np.ndarray:
        """The strongest (largest magnitude) temperature above ambient among the voxel at ``p`` and its six
        neighbours: a surface sees the gas on its open side, whichever voxel that is."""
        p = np.asarray(p, np.float64)
        best = self.at(p)
        for ax in range(3):
            for s in (-1.0, 1.0):
                q = p.copy()
                q[:, ax] += s * self.voxel
                t = self.at(q)
                best = np.where(np.abs(t) > np.abs(best), t, best)
        return best


def box_samples(position, quat, half_extents, n: int = 5) -> np.ndarray:
    """Surface points of a box: an ``n`` x ``n`` grid on each of its six faces, world space (6 n^2, 3)."""
    g = np.linspace(-1.0, 1.0, n)
    a, b = np.meshgrid(g, g, indexing="ij")
    a, b, one = a.ravel(), b.ravel(), np.ones(n * n)
    faces = []
    for s in (-1.0, 1.0):
        faces += [np.stack([s * one, a, b], 1), np.stack([a, s * one, b], 1), np.stack([a, b, s * one], 1)]
    local = np.concatenate(faces) * np.asarray(half_extents, np.float64)
    x, y, z, w = (float(q) for q in quat)
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return (local @ r.T + np.asarray(position, np.float64)).astype(np.float32)


def thin(points: np.ndarray, cap: int = MAX_SAMPLES) -> np.ndarray:
    """Every k-th point, the same ones every frame, when a mesh has more than ``cap``."""
    k = max(1, -(-len(points) // cap))
    return np.asarray(points[::k], np.float32)


@dataclass
class ThermalState:
    """Temperatures [K] of every model's samples, carried from frame to frame."""

    temps: dict[str, np.ndarray] = field(default_factory=dict)
    time: float = -1.0

    def reset(self) -> None:
        self.temps.clear()
        self.time = -1.0

    def step(self, time: float, models: dict[str, tuple[str, np.ndarray]], gas: GasLookup | None,
             liquid: tuple[np.ndarray, np.ndarray, float] | None = None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Advance to ``time`` [s]. ``models``: name -> (kind, sample points (S, 3)). ``liquid``: (particle points,
        their K, touch distance). Returns name -> (points, K). A time that goes backwards (scrubbing) starts
        again from ambient: the history is the sim's, and replaying it is the only exact answer."""
        if self.time >= 0.0 and time < self.time - 1e-9:
            self.reset()
        # the first frame seen (a cache opened mid-shot, a headless snapshot) starts from ambient with at most
        # FIRST_STEP seconds of heating, so a late first look is not wildly hot
        dt = min(max(time, 0.0), FIRST_STEP) if self.time < 0.0 else max(0.0, time - self.time)
        self.time = time
        tree = None
        l_pts, l_k, l_reach = liquid if liquid is not None else (np.zeros((0, 3)), np.zeros(0), 0.0)
        if len(l_pts):
            tree = cKDTree(np.asarray(l_pts, np.float64))
        out = {}
        amb = gas.ambient if gas is not None else AMBIENT
        for name, (kind, pts) in models.items():
            pts = np.asarray(pts, np.float32)
            if not len(pts):
                continue
            t = self.temps.get(name)
            if t is None or len(t) != len(pts):
                t = np.full(len(pts), amb, np.float32)
            rho_c, delta, eps = SKINS.get(kind, SKINS["geo"])
            env = np.full(len(pts), amb, np.float64)
            h = np.full(len(pts), H_CONV, np.float64)
            if gas is not None:
                excess = gas.around(pts).astype(np.float64)
                hot = amb + excess
                h += 4.0 * SIGMA * eps * np.maximum(hot, 1.0) ** 3 * (np.abs(excess) > 1.0)
                env = hot
            if tree is not None:
                d, i = tree.query(np.asarray(pts, np.float64), distance_upper_bound=l_reach)
                near = np.isfinite(d)
                env = np.where(near, l_k[np.minimum(i, len(l_k) - 1)], env)
                h = np.where(near, H_LIQUID, h)
            tau = rho_c * delta / h
            t = (env + (t - env) * np.exp(-dt / tau)).astype(np.float32)
            self.temps[name] = t
            out[name] = (pts, t)
        for gone in set(self.temps) - set(out):
            del self.temps[gone]
        return out


def to_celsius(kelvin) -> np.ndarray:
    return np.asarray(kelvin, np.float64) - 273.15


def vertex_values(vertices: np.ndarray, sample_points: np.ndarray, sample_values: np.ndarray) -> np.ndarray:
    """Each mesh vertex takes the value of its nearest sample (same index when the mesh is the sample set)."""
    if len(vertices) == len(sample_points) and np.array_equal(vertices, sample_points):
        return np.asarray(sample_values, np.float32)
    _, i = cKDTree(np.asarray(sample_points, np.float64)).query(np.asarray(vertices, np.float64))
    return np.asarray(sample_values, np.float32)[i]
