# SPDX-License-Identifier: GPL-3.0-or-later
"""Volumes on geometry wires as grids to read and work on (docs/VALUES.md "Volumes").

A volume is what the gas nodes make (core/gas_nodes.py): a point for each voxel that counts, in the group ``gas``, with any
attributes. So every node for points works on it, and what these nodes make can be lit, simulated and rendered as gas."""

from __future__ import annotations

import numpy as np

from . import gas_nodes as gas  # (the module: it may still be loading)
from .geometry import Geometry, GeometryError
from .lookup import Surface, tree

OUTSIDE = "outside_"  # detail attribute: what a channel is where there are no voxels
_BIG = 1 << 21  # voxel numbers fit in 21 bits each way


def _keys(ijk: np.ndarray) -> np.ndarray:
    a = np.asarray(ijk, np.int64) + (_BIG >> 1)
    ok = ((a >= 0) & (a < _BIG)).all(1)
    return np.where(ok, (a[:, 0] << 42) | (a[:, 1] << 21) | a[:, 2], -1)


class Grid:
    """The voxels of a geometry's volume, found by their numbers."""

    def __init__(self, g: Geometry, who: str = "volume"):
        self.g, self.vol = g, gas.Volume.of(g, who)
        self.rows = np.flatnonzero(gas.gas_mask(g))
        self.ijk = np.asarray(g.read("point", "voxel"), np.int64)[self.rows] if len(self.rows) else np.zeros((0, 3), np.int64)
        k = _keys(self.ijk)
        self.order = np.argsort(k, kind="stable")
        self.keys = k[self.order]

    @property
    def dx(self) -> float:
        return self.vol.dx

    @property
    def first(self) -> np.ndarray:
        """The middle of voxel 0, 0, 0."""
        return self.vol.origin + 0.5 * self.vol.dx

    def find(self, ijk: np.ndarray) -> np.ndarray:
        """Which of the volume's voxels these numbers are, -1 for none."""
        k = _keys(ijk)
        if not len(self.keys):
            return np.full(len(k), -1)
        at = np.minimum(np.searchsorted(self.keys, k), len(self.keys) - 1)
        return np.where((self.keys[at] == k) & (k >= 0), self.order[at], -1)

    def outside(self, name: str, size: int) -> np.ndarray:
        """What a channel is where there are no voxels: 0 unless Set Volume Background set it."""
        a = np.asarray(self.g.read("detail", OUTSIDE + name), float).reshape(-1) if self.g.has_attrib("detail", OUTSIDE + name) else np.zeros(1)
        return np.resize(a, size) if len(a) in (1, size) else np.zeros(size)

    def at(self, a: np.ndarray, ijk: np.ndarray, out: np.ndarray) -> np.ndarray:
        """The values ``a`` (one row a voxel) at voxel numbers, ``out`` where there is none."""
        i = self.find(ijk)
        a = a.reshape(len(a), -1)
        got = np.empty((len(i), a.shape[1]))
        got[:] = out
        got[i >= 0] = a[i[i >= 0]]
        return got

    def mixed(self, a: np.ndarray, p: np.ndarray, out: np.ndarray, how: str = "smooth") -> np.ndarray:
        """Values at places: smooth (between 8 voxels), nearest, or cubic (between 27, as OpenVDB's quadratic sampler)."""
        x = (np.asarray(p, float) - self.first) / self.dx
        x = np.clip(np.nan_to_num(x), -_BIG, _BIG)
        if how == "nearest":
            return self.at(a, np.floor(x + 0.5).astype(np.int64), out)
        base = np.floor(x).astype(np.int64)
        f = x - base
        total = np.zeros((len(x), a.reshape(len(a), -1).shape[1]))
        if how == "smooth":
            for c in np.ndindex(2, 2, 2):
                w = np.prod(np.where(np.array(c) == 1, f, 1.0 - f), axis=1)
                total += w[:, None] * self.at(a, base + c, out)
            return total
        # through the three voxels round the place on each axis, one axis after another
        k = np.stack([0.5 * f * (f - 1.0), 1.0 - f * f, 0.5 * f * (f + 1.0)], 2)
        for c in np.ndindex(3, 3, 3):
            total += (k[:, 0, c[0]] * k[:, 1, c[1]] * k[:, 2, c[2]])[:, None] * self.at(a, base + np.array(c) - 1, out)
        return total

    def slopes(self, a: np.ndarray, out: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """How a value changes along x, y and z at every voxel, (n, 3, size), and its Laplacian (n, size)."""
        a = a.reshape(len(a), -1)
        d, lap = np.empty((len(a), 3, a.shape[1])), -6.0 * a
        for k in range(3):
            step = np.eye(3, dtype=np.int64)[k]
            hi, lo = self.at(a, self.ijk + step, out), self.at(a, self.ijk - step, out)
            d[:, k] = (hi - lo) / (2.0 * self.dx)
            lap = lap + hi + lo
        return d, lap / self.dx**2


def build(origin, dx: float, ijk: np.ndarray, channels: dict[str, np.ndarray], keep: Geometry | None = None, outside: dict | None = None) -> Geometry:
    """A volume with voxels ``ijk`` and their channels; ``origin``: the low corner of voxel 0, 0, 0."""
    if len(ijk) > gas.MAX_GAS_VOXELS:
        raise GeometryError(f"the volume would have {len(ijk):,} voxels; the most is {gas.MAX_GAS_VOXELS:,}. Use bigger voxels")
    for c in channels:
        if c in gas.RESERVED:
            raise GeometryError(f"{c!r} is kept for the volume itself; pick another name")
    low = ijk.min(0) // 8 * 8 if len(ijk) else np.zeros(3, np.int64)
    ijk = ijk - low
    origin = np.asarray(origin, float) + low * dx
    out = Geometry.from_points(origin + (ijk + 0.5) * dx)
    out.set_attrib("point", "voxel", ijk, type="int")
    for c, a in channels.items():
        out.set_attrib("point", c, np.asarray(a, float), type="float")
    out.set_group("point", "gas", np.ones(len(ijk), bool))
    size = ijk.max(0) + 1 if len(ijk) else np.ones(3, np.int64)
    vol = gas.Volume(origin, dx, size, 0, [c for c, a in channels.items() if np.ndim(a) == 1])
    got = vol.replace(keep if keep is not None else Geometry(), out)
    for c, v in (outside or {}).items():
        got.set_detail(OUTSIDE + c, float(v) if np.ndim(v) == 0 else [float(x) for x in v])
    return got


def _cells(lo: np.ndarray, hi: np.ndarray, size: float) -> np.ndarray:
    n = np.maximum(np.ceil((hi - lo) / size - 1e-9), 1).astype(np.int64)
    if float(np.prod(n.astype(float))) > 3e7:
        raise GeometryError("the voxels are too small for a shape of this size; use bigger ones")
    return np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1).reshape(-1, 3)


def shape_distance(g: Geometry, dx: float, out_band: float, in_band: float, all_inside: bool) -> tuple[np.ndarray, np.ndarray]:
    """Voxels within a band round a closed surface and their signed distance; ``all_inside``: every voxel inside too. Voxel
    ``i`` has its middle at ``i * dx``."""
    s = Surface(g)
    if s.q is None:
        raise GeometryError("a volume needs a shape with faces, and there are none; for points choose points")
    P = np.asarray(g.P)
    B = 8 * dx
    lo = np.floor((P.min(0) - out_band) / B) * B
    cells = _cells(lo, P.max(0) + out_band + dx, B)  # boxes of 8 voxels: most are far from the surface and need one question
    mid = lo + cells * B + 3.5 * dx
    d = s.q.query(mid)[0]
    r = 3.5 * dx * np.sqrt(3.0)
    near = (d > -in_band - r) & (d < out_band + r) if not all_inside else d < out_band + r
    cells = cells[near]
    if len(cells) * 512 > 4 * gas.MAX_GAS_VOXELS:
        raise GeometryError(f"the volume would have about {len(cells) * 512:,} voxels; the most is {gas.MAX_GAS_VOXELS:,}. Use bigger voxels")
    local = np.stack(np.meshgrid(*[np.arange(8)] * 3, indexing="ij"), -1).reshape(-1, 3)
    base = np.round(lo / dx).astype(np.int64)
    ijk = (base + cells[:, None] * 8 + local[None]).reshape(-1, 3)
    d = s.q.query(ijk * dx)[0]
    keep = (d <= out_band) & (d >= -in_band) if not all_inside else d <= out_band
    return ijk[keep], d[keep]


def ball_distance(P: np.ndarray, radius: np.ndarray, dx: float, band: float) -> tuple[np.ndarray, np.ndarray]:
    """Voxels within ``band`` of balls round points, or inside them, and the signed distance to the balls together."""
    P, radius = np.asarray(P, float), np.asarray(radius, float)
    if not len(P):
        return np.zeros((0, 3), np.int64), np.zeros(0)
    reach = radius + band
    parts = []
    for size in np.unique(np.ceil(reach / dx).astype(np.int64)):  # one stamp for balls of about the same size
        rows = np.flatnonzero(np.ceil(reach / dx).astype(np.int64) == size)
        if (2 * size + 1) ** 3 * len(rows) > 6e8:
            raise GeometryError("the points are too big or too many for voxels this small; use bigger voxels")
        a = np.stack(np.meshgrid(*[np.arange(-size, size + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
        a = a[np.linalg.norm(a, axis=1) <= size + 1]
        for s in range(0, len(rows), max(1, 4_000_000 // len(a))):
            c = np.floor(P[rows[s:s + max(1, 4_000_000 // len(a))]] / dx + 0.5).astype(np.int64)
            parts.append(np.unique(_keys((c[:, None] + a[None]).reshape(-1, 3))))
    k: np.ndarray = np.unique(np.concatenate(parts)).astype(np.int64)
    ijk = np.column_stack([k >> 42, (k >> 21) & (_BIG - 1), k & (_BIG - 1)]) - (_BIG >> 1)
    if len(ijk) > 4 * gas.MAX_GAS_VOXELS:
        raise GeometryError(f"the volume would have about {len(ijk):,} voxels; the most is {gas.MAX_GAS_VOXELS:,}. Use bigger voxels")
    x = ijk * dx
    d = np.full(len(x), np.inf)
    sizes, which = np.unique(radius, return_inverse=True)
    if len(sizes) > 64:  # many sizes: the nearest centres hold the nearest surface but for the spread of the sizes
        t = tree(P)
        k_ = min(24, len(P))
        far, i = t.query(x, k=k_, workers=-1)
        far, i = far.reshape(len(x), -1), i.reshape(len(x), -1)
        d = (far - radius[i]).min(1)
        left = np.flatnonzero(d > far[:, -1] - radius.max()) if k_ < len(P) else []
        for r in left:
            rows = np.array(t.query_ball_point(x[r], max(d[r], 0) + radius.max()), np.int64)
            if len(rows):
                d[r] = min(d[r], (np.linalg.norm(P[rows] - x[r], axis=1) - radius[rows]).min())
    else:
        for j, r in enumerate(sizes):
            d = np.minimum(d, tree(P[which.reshape(-1) == j]).query(x, workers=-1)[0] - r)
    keep = d <= band
    return ijk[keep], d[keep]


__all__ = ["Grid", "OUTSIDE", "ball_distance", "build", "shape_distance"]
