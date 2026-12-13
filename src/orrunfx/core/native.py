# SPDX-License-Identifier: GPL-3.0-or-later
"""The compiled core (Rust, native/orrunfx-core) with a numpy twin for every kernel.

Orrun FX uses the compiled kernels when the ``orrunfx_core`` wheel is installed and the numpy twins when it
is not, so the app and the tests work either way. ``ORRUNFX_NATIVE=0`` forces the twins. Each twin does the
same operations in the same order as its kernel, so both give the same bits (tests/core/test_native.py).
docs/NATIVE_CORE.md explains when a loop belongs here.
"""

from __future__ import annotations

import os

import numpy as np

try:
    if os.environ.get("ORRUNFX_NATIVE", "1") == "0":
        raise ImportError("ORRUNFX_NATIVE=0")
    import orrunfx_core as _core
except ImportError:
    _core = None


def available() -> bool:
    """True when the compiled kernels are in use."""
    return _core is not None


def version() -> str | None:
    return getattr(_core, "__version__", None)


def _f64x3(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64).reshape(-1, 3)


# -- transform ------------------------------------------------------------------------------------
def _transform_np(p: np.ndarray, m: np.ndarray, pivot: np.ndarray, offset: np.ndarray,
                  mask: np.ndarray | None) -> np.ndarray:
    src = p if mask is None else p[mask]
    x, y, z = (src[:, 0] - pivot[0]), (src[:, 1] - pivot[1]), (src[:, 2] - pivot[2])
    res = np.empty_like(src)
    for r in range(3):
        res[:, r] = ((x * m[r, 0] + y * m[r, 1]) + z * m[r, 2]) + offset[r]
    if mask is None:
        return res
    out = p.copy()
    out[mask] = res
    return out


def transform_points(p, m, pivot=(0.0, 0.0, 0.0), translate=(0.0, 0.0, 0.0), mask=None,
                     use_native: bool | None = None) -> np.ndarray:
    """``(p - pivot) @ m.T + pivot + translate`` for every point, or only where ``mask`` is true (the rest
    are copied). Always returns a new (n, 3) float64 array. A mask that is all true is treated as none."""
    p = _f64x3(p)
    m = np.asarray(m, dtype=np.float64).reshape(3, 3)
    pivot = np.asarray(pivot, dtype=np.float64).reshape(3)
    offset = pivot + np.asarray(translate, dtype=np.float64).reshape(3)
    if mask is not None:
        mask = np.ascontiguousarray(mask, dtype=bool)
        if mask.shape != (len(p),):
            raise ValueError(f"mask has {mask.size} entries for {len(p)} points")
        if mask.all():
            mask = None
    if (available() if use_native is None else use_native):
        return _core.transform_points(p, m.tolist(), pivot.tolist(), offset.tolist(), mask)
    return _transform_np(p, m, pivot, offset, mask)


def unit_rows(a: np.ndarray, mask=None, use_native: bool | None = None) -> np.ndarray:
    """Divide each row of a contiguous (n, 3) float64 array (or the rows where ``mask`` is true) by its
    length, in place; zero rows stay zero. Returns ``a``."""
    if a.dtype != np.float64 or a.ndim != 2 or a.shape[1:] != (3,) or not a.flags.c_contiguous or not a.flags.writeable:
        raise ValueError("unit_rows needs a writable contiguous (n, 3) float64 array")
    if mask is not None:
        mask = np.ascontiguousarray(mask, dtype=bool)
        if mask.shape != (len(a),):
            raise ValueError(f"mask has {mask.size} entries for {len(a)} rows")
        if mask.all():
            mask = None
    if (available() if use_native is None else use_native):
        _core.unit_rows(a, mask)
        return a
    return _unit_rows_np(a, mask)


def _unit_rows_np(a, mask):
    sel = a if mask is None else a[mask]
    ln = np.linalg.norm(sel, axis=1, keepdims=True)
    sel = np.divide(sel, ln, out=sel, where=ln > 0)
    if mask is not None:
        a[mask] = sel
    return a


# -- primitive checks -----------------------------------------------------------------------------
def any_out_of_range(verts, n_points: int, use_native: bool | None = None) -> bool:
    """True when any vertex refers to a point outside ``0..n_points``."""
    v = np.ascontiguousarray(verts, dtype=np.int64).ravel()
    if not len(v):
        return False
    if (available() if use_native is None else use_native):
        return bool(_core.any_out_of_range(v, int(n_points)))
    return bool(v.min() < 0 or v.max() >= n_points)


# -- segment reductions (attribute promote) ---------------------------------------------------------
def _owners(owner, n_out: int, check: bool = True) -> np.ndarray:
    o = np.ascontiguousarray(owner, dtype=np.int64).ravel()
    if check and len(o) and (o.min() < 0 or o.max() >= n_out):  # the kernels check as they go
        raise ValueError(f"owner {int(o.min() if o.min() < 0 else o.max())} is outside 0..{n_out}")
    return o


def segment_first(owner, n_out: int, use_native: bool | None = None) -> np.ndarray:
    """Index of the first element of each owner (-1 where an owner has none)."""
    use = available() if use_native is None else use_native
    o = _owners(owner, n_out, check=not use)
    if use:
        return _core.segment_first(o, int(n_out))
    first = np.full(n_out, -1, dtype=np.int64)
    # assigning in reverse leaves the earliest index of each owner (numpy keeps the last write)
    first[o[::-1]] = np.arange(len(o) - 1, -1, -1, dtype=np.int64)
    return first


def segment_reduce(values, owner, n_out: int, op: str, use_native: bool | None = None) -> np.ndarray:
    """Reduce ``values`` (m,) or (m, k) into ``n_out`` rows by owner with "sum", "min" or "max", in element
    order. Rows no element reaches stay 0 (sum) or +inf / -inf (min / max). Returns float64 shaped like
    the input with n_out rows."""
    if op not in ("sum", "min", "max"):
        raise ValueError(f"op must be sum, min or max, not {op!r}")
    vals = np.asarray(values, dtype=np.float64)
    shape = (n_out, *vals.shape[1:])
    v2 = np.ascontiguousarray(vals.reshape(len(vals), -1)) if vals.ndim != 2 else np.ascontiguousarray(vals)
    use = available() if use_native is None else use_native
    o = _owners(owner, n_out, check=not use)
    if len(v2) != len(o):
        raise ValueError(f"{len(v2)} values for {len(o)} owners")
    if use:
        out = _core.segment_reduce(v2, o, int(n_out), op)
    else:
        if op == "sum":  # bincount adds in element order, like the kernel and np.add.at, but faster
            out = np.stack([np.bincount(o, v2[:, c], minlength=n_out) for c in range(v2.shape[1])], axis=1)
            out = out.reshape(n_out, v2.shape[1])
        else:
            out = np.full((n_out, v2.shape[1]), np.inf if op == "min" else -np.inf)
            (np.minimum if op == "min" else np.maximum).at(out, o, v2)
    return out.reshape(shape)


# -- chunks (the scale core: docs/NATIVE_CORE.md "Chunks") ------------------------------------------
def _points3(points) -> np.ndarray:
    p = np.ascontiguousarray(points, dtype=np.float32)
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError("points must be (n, 3)")
    return p


def chunk_bounds(points, chunk: int, use_native: bool | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(lo, hi), each (ceil(n / chunk), 3) float32: the bounds of every run of ``chunk`` points. A NaN in a
    chunk makes its bounds NaN on that axis (numpy's minimum rule)."""
    p = _points3(points)
    if chunk < 1:
        raise ValueError("chunk must be at least 1")
    if (available() if use_native is None else use_native):
        return _core.chunk_bounds(p, int(chunk))
    starts = np.arange(0, len(p), chunk)
    if not len(starts):
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32)
    return np.minimum.reduceat(p, starts, axis=0), np.maximum.reduceat(p, starts, axis=0)


_LEVELS = 2097152.0  # 2^21 Morton cells per axis


def _spread(x: np.ndarray) -> np.ndarray:
    x = x & np.uint64(0x1FFFFF)
    for shift, mask in ((32, 0x1F00000000FFFF), (16, 0x1F0000FF0000FF), (8, 0x100F00F00F00F00F),
                        (4, 0x10C30C30C30C30C3), (2, 0x1249249249249249)):
        x = (x | (x << np.uint64(shift))) & np.uint64(mask)
    return x


def morton_order(points, lo=None, hi=None, use_native: bool | None = None) -> np.ndarray:
    """A permutation (int64) that sorts points in Z-order inside lo..hi (default: their bounds), so that
    fixed-size index chunks of the sorted points are compact in space. Ties keep index order."""
    p = _points3(points)
    lo, hi = _box(p, lo, hi)
    if (available() if use_native is None else use_native):
        return _core.morton_order(p, lo, hi)
    return np.argsort(morton_codes(p, lo, hi, use_native=False), kind="stable").astype(np.int64)


def _box(p: np.ndarray, lo, hi):
    if lo is None or hi is None:
        finite = p[np.isfinite(p).all(axis=1)]
        lo = finite.min(axis=0) if len(finite) else np.zeros(3)
        hi = finite.max(axis=0) if len(finite) else np.ones(3)
    return [float(x) for x in lo], [float(x) for x in hi]


def morton_codes(points, lo=None, hi=None, use_native: bool | None = None) -> np.ndarray:
    """The 63-bit Z-order code (uint64) of each point inside lo..hi: 21 bits per axis, x in the lowest bit.
    Points sharing ``code >> 3 * L`` share an octree cell L levels above the finest."""
    p = _points3(points)
    lo, hi = _box(p, lo, hi)
    if (available() if use_native is None else use_native):
        return _core.morton_codes(p, lo, hi)
    w = np.asarray(hi) - np.asarray(lo)
    scale = np.where(w > 0, _LEVELS / np.where(w > 0, w, 1.0), 0.0)
    q = np.floor((p.astype(np.float64) - np.asarray(lo)) * scale)
    q = np.where(np.isnan(q) | (q < 0), 0.0, np.minimum(q, _LEVELS - 1.0)).astype(np.uint64)
    return _spread(q[:, 0]) | (_spread(q[:, 1]) << np.uint64(1)) | (_spread(q[:, 2]) << np.uint64(2))


def lod_cluster(points, radius, first, use_native: bool | None = None):
    """LOD nodes from runs of leaves (run i = first[i]:first[i + 1], the last to the end): (centres (m, 3)
    float32, the mean summed in float64; radii (m,) float32, the largest |leaf - centre| + leaf radius, one
    float32 step up so rounding never shrinks it; counts (m,) int64)."""
    p = _points3(points)
    r = np.ascontiguousarray(radius, dtype=np.float32).ravel()
    f = np.ascontiguousarray(first, dtype=np.int64).ravel()
    n = len(p)
    if len(r) != n:
        raise ValueError("one radius per point")
    if not len(f) or f[0] != 0 or (np.diff(f) <= 0).any() or f[-1] >= n:
        raise ValueError("first must start at 0 and rise, inside the points")
    if (available() if use_native is None else use_native):
        return _core.lod_cluster(p, r, f)
    cnt = np.diff(np.append(f, n))
    p64 = p.astype(np.float64)
    c = (np.add.reduceat(p64, f, axis=0) / cnt[:, None].astype(np.float64)).astype(np.float32)
    d = p64 - np.repeat(c, cnt, axis=0).astype(np.float64)
    reach = np.sqrt(d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2]) + r.astype(np.float64)
    rad = np.nextafter(np.maximum.reduceat(reach, f).astype(np.float32), np.float32(np.inf))
    return c, rad, cnt.astype(np.int64)
