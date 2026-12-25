# SPDX-License-Identifier: GPL-3.0-or-later
"""The compiled core (Rust, native/orrunfx-core) with a numpy twin for every kernel.

Orrun FX uses the compiled kernels when the ``orrunfx_core`` wheel is installed and the numpy twins when it
is not, so the app and the tests work either way. ``ORRUNFX_NATIVE=0`` forces the twins. CI and render jobs set
``ORRUNFX_REQUIRE_NATIVE=1``: a missing wheel is then an ImportError, never a silent (and 10x slower) fallback; only
an explicit ``ORRUNFX_NATIVE=0`` still gets the twins. Each twin does the
same operations in the same order as its kernel, so both give the same bits (tests/core/test_native.py).
docs/NATIVE_CORE.md explains when a loop belongs here.
"""

from __future__ import annotations

import os
import sys

import numpy as np

from . import rows, spill

try:
    if os.environ.get("ORRUNFX_NATIVE", "1") == "0":
        raise ImportError("ORRUNFX_NATIVE=0")
    import orrunfx_core as _core
except ImportError as _err:
    _core = None
    if os.environ.get("ORRUNFX_REQUIRE_NATIVE") == "1" and os.environ.get("ORRUNFX_NATIVE", "1") != "0":
        raise ImportError(
            "ORRUNFX_REQUIRE_NATIVE=1 but the compiled core (orrunfx_core) is not installed; build it with "
            "`maturin develop -m native/orrunfx-core/Cargo.toml --release` or set ORRUNFX_NATIVE=0 to run the numpy twins"
        ) from _err


def available() -> bool:
    """True when the compiled kernels are in use."""
    return _core is not None


def has(name: str) -> bool:
    """True when the compiled core is in use and has kernel ``name``: an older wheel may lack new ones, and then
    that kernel's twin runs instead of an AttributeError."""
    return available() and hasattr(_core, name)


def twins_allowed() -> bool:
    """Whether the numpy twins may stand in for a missing compiled core. They are the reference the tests check the
    kernels against, so tests may run them (pytest loaded, or ``ORRUNFX_ALLOW_TWINS=1``, which tests/conftest.py sets
    so the worker processes a test starts inherit it), and ``ORRUNFX_NATIVE=0`` asks for them by name. Anywhere else
    a missing core is a broken setup: running the twins there only makes the work about 10x slower without a word."""
    return ("pytest" in sys.modules or os.environ.get("ORRUNFX_ALLOW_TWINS") == "1"
            or os.environ.get("ORRUNFX_NATIVE", "1") == "0")


class NativeCoreMissing(RuntimeError):
    """The compiled core (orrunfx_core) is needed outside tests and is not installed."""


def _refuse_twin(name: str) -> None:
    raise NativeCoreMissing(
        f"compiled kernel {name!r} is not available (orrunfx_core {'is too old' if available() else 'is not installed'}), "
        "and the numpy twins run only in tests. Install the prebuilt wheel (release core-wheel-<tree hash of "
        "native/orrunfx-core>, docs/NATIVE_CORE.md), build it with `maturin develop -m native/orrunfx-core/Cargo.toml "
        "--release`, or set ORRUNFX_NATIVE=0 to run the twins on purpose")


def wants(name: str, use_native: bool | None = None) -> bool:
    """Whether a wrapper runs compiled kernel ``name``: ``use_native`` when given (tests), else ``has(name)``.
    Every wrapper decides through this. Without the kernel its twin (TWINS below) runs only where
    ``twins_allowed()``; elsewhere this raises NativeCoreMissing instead of a silent slow fallback."""
    if use_native is not None:
        return bool(use_native)
    if has(name):
        return True
    if not twins_allowed():
        _refuse_twin(name)
    return False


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
    native_ = wants("transform_points", use_native)
    if spill.would_spill(p.nbytes):  # the output goes to disk (core/spill.py): fill it span by span
        out = spill.empty(p.shape, np.float64)
        for s, e in rows.spans(len(p)):  # the Rust core is parallel inside a span; the twin per span
            pm = None if mask is None else mask[s:e]
            out[s:e] = (_core.transform_points(p[s:e], m.tolist(), pivot.tolist(), offset.tolist(), pm) if native_
                        else _transform_np(p[s:e], m, pivot, offset, pm))
        return out
    if native_:
        return _core.transform_points(p, m.tolist(), pivot.tolist(), offset.tolist(), mask)
    if not rows.parallel(len(p)):
        return _transform_np(p, m, pivot, offset, mask)
    out = np.empty_like(p)  # the twin span by span across threads (core/rows.py): same rows, same numbers
    rows.run(lambda s, e: out.__setitem__(slice(s, e), _transform_np(p[s:e], m, pivot, offset,
                                                                     None if mask is None else mask[s:e])), len(p))
    return out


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
    if wants("unit_rows", use_native):
        _core.unit_rows(a, mask)
        return a
    rows.run(lambda s, e: _unit_rows_np(a[s:e], None if mask is None else mask[s:e]), len(a))  # in place, by span
    return a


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
    if wants("any_out_of_range", use_native):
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
    use = wants("segment_first", use_native)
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
    use = wants("segment_reduce", use_native)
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


def segment_reduce_into(out: np.ndarray, values, owner, op: str, use_native: bool | None = None) -> np.ndarray:
    """Fold ``values`` into ``out`` (float64, (n_out,) or (n_out, k), contiguous) by owner with "sum", "min" or
    "max", in element order. Calling it span after span gives the same bits as one ``segment_reduce`` over
    everything when ``out`` starts at 0 (sum) or +inf / -inf (min / max). Returns ``out``."""
    if op not in ("sum", "min", "max"):
        raise ValueError(f"op must be sum, min or max, not {op!r}")
    if out.dtype != np.float64 or not out.flags.c_contiguous or not out.flags.writeable:
        raise ValueError("out must be a writable contiguous float64 array")
    n_out = len(out)
    o2 = out.reshape(n_out, -1)
    vals = np.asarray(values, dtype=np.float64)
    v2 = np.ascontiguousarray(vals.reshape(len(vals), -1))
    if v2.shape[1] != o2.shape[1]:
        raise ValueError("out and values differ in columns")
    use = wants("segment_reduce_into", use_native)
    o = _owners(owner, n_out, check=not use)
    if len(v2) != len(o):
        raise ValueError(f"{len(v2)} values for {len(o)} owners")
    if use and hasattr(_core, "segment_reduce_into"):  # an older wheel lacks it: the twin gives the same bits
        _core.segment_reduce_into(o2, v2, o, op)
    else:  # ufunc.at adds / compares in element order, like the kernel (and bincount for sums)
        {"sum": np.add, "min": np.minimum, "max": np.maximum}[op].at(o2, o, v2)
    return out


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
    if wants("chunk_bounds", use_native):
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
    if wants("morton_order", use_native):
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
    if wants("morton_codes", use_native):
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
    if wants("lod_cluster", use_native):
        return _core.lod_cluster(p, r, f)
    cnt = np.diff(np.append(f, n))
    p64 = p.astype(np.float64)
    c = (np.add.reduceat(p64, f, axis=0) / cnt[:, None].astype(np.float64)).astype(np.float32)
    d = p64 - np.repeat(c, cnt, axis=0).astype(np.float64)
    reach = np.sqrt(d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2]) + r.astype(np.float64)
    rad = np.nextafter(np.maximum.reduceat(reach, f).astype(np.float32), np.float32(np.inf))
    return c, rad, cnt.astype(np.int64)


# -- LOD selection and mesh levels (docs/NATIVE_CORE.md "Streamed results") ------------------------------
def lod_select(max_error, nodes, lo, hi, eye, ppu: float, max_error_px: float, budget: int | None = None,
               visible=None, use_native: bool | None = None) -> tuple[np.ndarray, float]:
    """(level per chunk, error bound used): ``PointLOD.select``'s choice for one view. ``max_error``/``nodes``
    (levels, k), ``lo``/``hi`` (k, 3) float64 chunk boxes, ``ppu`` pixels per unit at distance 1. Level -1 =
    not drawn (``visible`` False). Over ``budget`` nodes, the bound rises (binary search) until it fits."""
    if wants("lod_select", use_native):
        vis = None if visible is None else np.ascontiguousarray(visible, dtype=bool)
        lvl, tau = _core.lod_select(np.ascontiguousarray(max_error, np.float64), np.ascontiguousarray(nodes, np.int64),
                                    np.ascontiguousarray(lo, np.float64), np.ascontiguousarray(hi, np.float64),
                                    [float(x) for x in eye], float(ppu), float(max_error_px),
                                    -1 if budget is None else int(budget), vis)
        return lvl, tau
    import math

    e = np.asarray(eye, dtype=np.float64)
    d = np.maximum(np.maximum(lo - e, e - hi), 0.0)
    dist = np.maximum(np.sqrt((d * d).sum(axis=1)), 1e-6)
    k = max_error.shape[1]
    vis = np.ones(k, bool) if visible is None else np.asarray(visible, bool)
    n_levels = max_error.shape[0]

    def pick(tau: float) -> np.ndarray:
        ok = max_error * ppu / dist[None, :] <= tau  # (levels, k): fine enough
        # coarsest fine-enough level; level 0 (the points themselves) is always fine enough
        lvl = np.where(ok.any(axis=0), n_levels - 1 - np.argmax(ok[::-1], axis=0), 0)
        return np.where(vis, lvl, -1)

    def total(lvl: np.ndarray) -> int:
        on = lvl >= 0
        return int(nodes[lvl[on], np.flatnonzero(on)].sum())

    lvl, tau = pick(max_error_px), float(max_error_px)
    if budget is not None and total(lvl) > budget:
        lo_t, hi_t = tau, tau
        while total(pick(hi_t)) > budget and hi_t < 1e12:
            hi_t *= 4.0
        for _ in range(40):  # the smallest error bound that fits the budget
            mid = math.sqrt(lo_t * hi_t)
            if total(pick(mid)) > budget:
                lo_t = mid
            else:
                hi_t = mid
            if hi_t / lo_t < 1.01:
                break
        tau, lvl = hi_t, pick(hi_t)
    return lvl.astype(np.int64), tau


def mesh_levels(sc, so, inv, pu, chunk: int, depth: int, use_native: bool | None = None):
    """The coarse levels of one mesh bucket (core/meshstream.py): ``sc``/``so`` the Morton-sorted codes of the
    corner points and their order, ``inv`` (m, 3) each triangle's corner points, ``pu`` (nu, 3) the points.
    Returns ([(corners (t, 3, 3) float32, chunk of each triangle)], max_error (levels, k))."""
    inv = np.ascontiguousarray(inv, np.int64).reshape(-1, 3)
    nu = len(sc)
    if len(so) != nu or np.size(pu) != 3 * nu or chunk <= 0 or not len(inv) or not 0 < depth <= 21:
        raise ValueError("mesh_levels: sc, so and pu need one row per corner point")  # the kernel's checks
    if (len(so) and (np.min(so) < 0 or np.max(so) >= nu)) or np.min(inv) < 0 or np.max(inv) >= nu:
        raise ValueError("mesh_levels: an index is outside the corner points")
    if wants("mesh_levels", use_native):
        return _core.mesh_levels(np.ascontiguousarray(sc, np.uint64), np.ascontiguousarray(so, np.int64), inv,
                                 np.ascontiguousarray(pu, np.float64), int(chunk), int(depth))
    return _mesh_levels_np(np.asarray(sc, np.uint64), np.asarray(so, np.int64), inv, np.asarray(pu, np.float64),
                           int(chunk), int(depth))


def _canonical(T: np.ndarray) -> np.ndarray:
    """Each triangle's cluster ids rotated so the smallest comes first (winding kept)."""
    r = np.argmin(T, axis=1)
    i = np.arange(len(T))
    return np.stack([T[i, r], T[i, (r + 1) % 3], T[i, (r + 2) % 3]], axis=1)


def _dedupe(ck: np.ndarray, T: np.ndarray, ncl: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Triangles once per chunk, sorted by chunk then cluster ids (one 64-bit key when they fit in it)."""
    if float(ncl) ** 3 * k < 2.0 ** 63:
        n = np.uint64(ncl)
        key = ((ck.astype(np.uint64) * n + T[:, 0].astype(np.uint64)) * n + T[:, 1].astype(np.uint64)) * n \
            + T[:, 2].astype(np.uint64)
        _, first = np.unique(key, return_index=True)
    else:
        o = np.lexsort((T[:, 2], T[:, 1], T[:, 0], ck))
        r = np.concatenate([ck[o, None], T[o]], axis=1)
        keep = np.ones(len(o), bool)
        keep[1:] = (r[1:] != r[:-1]).any(axis=1)
        first = o[keep]
    return ck[first], T[first]


def _mesh_levels_np(sc, so, inv, PU, chunk: int, depth: int):
    """numpy twin of the ``mesh_levels`` kernel (same bits)."""
    m = len(inv)
    chunk_id = np.arange(m, dtype=np.int64) // chunk
    k = int(chunk_id[-1]) + 1
    starts = np.minimum(np.arange(k + 1, dtype=np.int64) * chunk, m)
    levels = []
    errors = [np.zeros(k)]
    nu = len(sc)
    last = m
    last_clusters = nu
    for d in range(depth - 1, -1, -1):
        key = sc >> np.uint64(3 * (depth - d))
        new = np.empty(nu, bool)
        new[0] = True
        np.not_equal(key[1:], key[:-1], out=new[1:])
        ncl = int(new.sum())
        if ncl == last_clusters and d:
            continue  # nothing merged since the last check: same triangles
        last_clusters = ncl
        cid = np.empty(nu, np.int64)
        cid[so] = np.cumsum(new) - 1
        T = cid[inv]
        ok = (T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])
        Tk, ck = _canonical(T[ok]), chunk_id[ok]
        if len(Tk):
            ck, Tk = _dedupe(ck, Tk, ncl, k)
        count = len(Tk)
        if count * 2 > last and count:
            continue
        cnt = np.bincount(cid, minlength=ncl).astype(np.float64)
        mean = np.stack([np.bincount(cid, PU[:, a], minlength=ncl) for a in range(3)], axis=1) / cnt[:, None]
        moved = np.sqrt(((PU - mean[cid]) ** 2).sum(axis=1))
        err = np.maximum.reduceat(moved[inv].max(axis=1), starts[:-1])
        errors.append(np.maximum(err, errors[-1]))  # a coarser level is never finer than the one before
        levels.append((mean[Tk].astype(np.float32), ck))
        last = count
        if not count:
            break
    return levels, np.stack(errors)


def splat_levels(p, scale, rot, color, opacity, material, shell, order, firsts) -> list[tuple]:
    """Call only through ``lod.splat_levels``, which picks this or its twin (``lod.native_splat_levels``).
    The levels of one splat LOD (compiled): the leaves in LOD order,
    then per entry of ``firsts`` (each coarse level's node starts, finest first), (center, color, scale, rot,
    opacity, material, shell).
    Float inputs must already be float32 (or float16): the caller falls back to the twin otherwise."""
    f32 = lambda a, w: np.ascontiguousarray(a, np.float32).reshape(-1, w)
    return list(_core.splat_levels(f32(p, 3), f32(scale, 3), f32(rot, 4), f32(color, 3),
                                   np.ascontiguousarray(opacity, np.float32).ravel(),
                                   np.ascontiguousarray(material, np.int64).ravel(),
                                   np.ascontiguousarray(shell, np.int64).ravel(),
                                   np.ascontiguousarray(order, np.int64).ravel(),
                                   [np.ascontiguousarray(f, np.int64).ravel() for f in firsts]))


def unique_pairs(a, b, use_native: bool | None = None) -> np.ndarray:
    """Each pair (a[i], b[i]) once as (min, max), sorted: np.unique(np.sort(pairs, axis=1), axis=0)."""
    a = np.ascontiguousarray(a, dtype=np.int64).ravel()
    b = np.ascontiguousarray(b, dtype=np.int64).ravel()
    if len(a) != len(b):
        raise ValueError("a and b need the same length")
    if wants("unique_pairs", use_native):
        return _core.unique_pairs(a, b)
    return np.unique(np.sort(np.stack([a, b], axis=1), axis=1), axis=0).reshape(-1, 2)


# -- compact splats (docs/NATIVE_CORE.md "Compact splats") -------------------------------------------------
# One 20-byte record per splat; positions are stored beside it (float32, or uint16 steps of the chunk's box).
SPLAT_RECORD = np.dtype([("rot", "<u4"), ("log_scale", "<f2", (3,)), ("albedo", "<f2", (3,)),
                         ("material", "<u2"), ("opacity", "u1"), ("flags", "u1")])
_SQRT2 = float(np.sqrt(2.0))
_ROT_HALF = 511.5  # 10 bits per component: (c * sqrt2 + 1) * 511.5 in 0..1023
_EXP_TABLE: np.ndarray | None = None


def _exp_table() -> np.ndarray:
    """exp of every float16 value, indexed by its bits (float32): decoding a log scale is a lookup."""
    global _EXP_TABLE
    if _EXP_TABLE is None:
        h = np.arange(65536, dtype=np.uint16).view(np.float16).astype(np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            _EXP_TABLE = np.exp(h).astype(np.float32)
    return _EXP_TABLE


def _rows(a, cols: int, n: int, what: str, dtype) -> np.ndarray:
    a = np.ascontiguousarray(a, dtype=dtype)
    if a.shape != (n, cols):
        raise ValueError(f"{what} must be ({n}, {cols}), not {a.shape}")
    return a


def _pack_rot_np(r: np.ndarray) -> np.ndarray:
    q = r.astype(np.float64)
    norm = np.sqrt(((q[:, 0] * q[:, 0] + q[:, 1] * q[:, 1]) + q[:, 2] * q[:, 2]) + q[:, 3] * q[:, 3])
    u = q / norm[:, None]
    big = np.argmax(np.abs(u), axis=1)  # first largest, like the kernel
    rows = np.arange(len(u))
    u = np.where((u[rows, big] < 0)[:, None], -u, u)
    others = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])[big]
    c = np.take_along_axis(u, others, axis=1)
    v = np.clip(np.rint((c * _SQRT2 + 1.0) * _ROT_HALF), 0.0, 1023.0).astype(np.uint32)
    return (big.astype(np.uint32) << np.uint32(30)) | (v[:, 0] << np.uint32(20)) | (v[:, 1] << np.uint32(10)) | v[:, 2]


def _unpack_rot_np(bits: np.ndarray) -> np.ndarray:
    big = (bits >> np.uint32(30)).astype(np.int64)
    c = np.stack([((bits >> np.uint32(s)) & np.uint32(0x3FF)).astype(np.float64) for s in (20, 10, 0)], axis=1)
    c = (c / _ROT_HALF - 1.0) / _SQRT2
    rest = 1.0 - ((c[:, 0] * c[:, 0] + c[:, 1] * c[:, 1]) + c[:, 2] * c[:, 2])
    u = np.empty((len(bits), 4))
    others = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])[big]
    rows = np.arange(len(bits))
    u[rows, big] = np.sqrt(np.maximum(rest, 0.0))
    np.put_along_axis(u, others, c, axis=1)
    norm = np.sqrt(((u[:, 0] * u[:, 0] + u[:, 1] * u[:, 1]) + u[:, 2] * u[:, 2]) + u[:, 3] * u[:, 3])
    return (u / norm[:, None]).astype(np.float32)


def pack_splats(scale, rot, albedo, opacity, material=None, flags=None, use_native: bool | None = None) -> np.ndarray:
    """(n,) SPLAT_RECORD array: rotation (wxyz, any length) as smallest-three 32 bits, scales (standard
    deviations, >= 0) as float16 log (0 stays exactly 0), albedo float16, opacity uint8 of 0..1 (clamped),
    material uint16 and a flags byte as given."""
    o = np.ascontiguousarray(opacity, dtype=np.float32).ravel()
    n = len(o)
    s = _rows(scale, 3, n, "scale", np.float32)
    r = _rows(rot, 4, n, "rot", np.float32)
    a = _rows(albedo, 3, n, "albedo", np.float32)
    m = np.zeros(n, np.uint16) if material is None else np.asarray(material)
    if m.shape != (n,) or m.dtype.kind not in "iub" or (len(m) and (m.min() < 0 or m.max() > 65535)):
        raise ValueError("material must be one index 0..65535 per splat")
    m = np.ascontiguousarray(m, dtype=np.uint16)
    f = np.zeros(n, np.uint8) if flags is None else np.ascontiguousarray(flags, dtype=np.uint8)
    if f.shape != (n,):
        raise ValueError("one flags byte per splat")
    if wants("pack_splats", use_native):
        return _core.pack_splats(s, r, a, o, m, f).view(SPLAT_RECORD)
    bad = ((~np.isfinite(s)) | (s < 0)).any(axis=1) | (~np.isfinite(r)).any(axis=1) | (r == 0).all(axis=1) \
        | (~np.isfinite(a)).any(axis=1) | ~np.isfinite(o)
    if bad.any():
        raise ValueError(f"splat {int(np.argmax(bad))}: scales must be finite and >= 0, rotations finite and not "
                         "zero, albedo and opacity finite")
    out = np.empty(n, SPLAT_RECORD)
    out["rot"] = _pack_rot_np(r)
    with np.errstate(divide="ignore"):
        out["log_scale"] = np.log(s.astype(np.float64)).astype(np.float16)
    with np.errstate(over="ignore"):  # beyond 65504 is inf, as in the kernel
        out["albedo"] = a.astype(np.float64).astype(np.float16)
    out["material"] = m
    out["opacity"] = np.rint(np.clip(o.astype(np.float64), 0.0, 1.0) * 255.0).astype(np.uint8)
    out["flags"] = f
    return out


def unpack_splats(records, use_native: bool | None = None) -> dict:
    """pack_splats() back: scale, rot (unit wxyz), albedo, opacity (float32), material (uint16), flags."""
    rec = np.ascontiguousarray(records)
    if rec.dtype != SPLAT_RECORD:
        raise ValueError("records must be SPLAT_RECORD")
    if wants("unpack_splats", use_native):
        s, r, a, o, m, f = _core.unpack_splats(rec.view(np.uint8).ravel(), _exp_table())
        return {"scale": s, "rot": r, "albedo": a, "opacity": o, "material": m, "flags": f}
    return {
        "scale": _exp_table()[rec["log_scale"].view(np.uint16)],
        "rot": _unpack_rot_np(rec["rot"]),
        "albedo": rec["albedo"].astype(np.float32),
        "opacity": rec["opacity"].astype(np.float32) / np.float32(255),
        "material": rec["material"].copy(),
        "flags": rec["flags"].copy(),
    }


def _chunk_boxes(n: int, lo, hi, chunk: int):
    if chunk < 1:
        raise ValueError("chunk must be at least 1")
    k = -(-n // chunk)
    return _rows(lo, 3, k, "lo", np.float32), _rows(hi, 3, k, "hi", np.float32), k


def quantize_chunks(points, lo, hi, chunk: int, use_native: bool | None = None) -> np.ndarray:
    """(n, 3) uint16: each position in steps of its chunk's box (rows c*chunk.. are chunk c), the encoding of
    lod.quantize: rint((p - lo) / max(hi - lo, 1e-9) * 65535), clamped."""
    p = _points3(points)
    lo, hi, _ = _chunk_boxes(len(p), lo, hi, chunk)
    if wants("quantize_chunks", use_native):
        return _core.quantize_chunks(p, lo, hi, int(chunk))
    if not np.isfinite(p).all():
        raise ValueError("positions must be finite")
    c = np.arange(len(p)) // chunk
    lo64 = lo.astype(np.float64)[c]
    ext = np.maximum(hi.astype(np.float64)[c] - lo64, 1e-9)
    return np.clip(np.rint((p.astype(np.float64) - lo64) / ext * 65535.0), 0, 65535).astype(np.uint16)


def dequantize_chunks(q, lo, hi, chunk: int, use_native: bool | None = None) -> np.ndarray:
    """quantize_chunks() back to (n, 3) float32: lo + q * (hi - lo) / 65535."""
    q = np.asarray(q)
    if q.dtype != np.uint16 or q.ndim != 2 or q.shape[1] != 3:
        raise ValueError("q must be (n, 3) uint16")
    q = np.ascontiguousarray(q)
    lo, hi, _ = _chunk_boxes(len(q), lo, hi, chunk)
    if wants("dequantize_chunks", use_native):
        return _core.dequantize_chunks(q, lo, hi, int(chunk))
    c = np.arange(len(q)) // chunk
    lo64 = lo.astype(np.float64)[c]
    return (lo64 + q * (hi.astype(np.float64)[c] - lo64) / 65535.0).astype(np.float32)


# -- concatenation (Geometry.merge) ------------------------------------------------------------------
CONCAT_MIN_BYTES = 32 << 20  # below this numpy is as quick (the allocator reuses warm pages for it)


def _bytes_of(a: np.ndarray) -> np.ndarray:
    return a.reshape(-1).view(np.uint8)


def concat(arrays, use_native: bool | None = None) -> np.ndarray:
    """``np.concatenate(arrays)`` along the first axis, the copy spread over threads by the compiled core when
    the arrays are big, of one numeric dtype and one row shape. The same bytes as numpy either way."""
    arrays = [np.asarray(a) for a in arrays]
    use = wants("concat_bytes", use_native)
    if not use or not arrays or len({(a.dtype, a.shape[1:]) for a in arrays}) != 1 or arrays[0].dtype == object \
            or arrays[0].ndim == 0 or sum(a.nbytes for a in arrays) < CONCAT_MIN_BYTES:
        if arrays and arrays[0].ndim and spill.would_spill(sum(a.nbytes for a in arrays)):
            return np.concatenate(arrays, out=spill.empty((sum(len(a) for a in arrays),) + arrays[0].shape[1:],
                                                          np.result_type(*arrays)))
        return np.concatenate(arrays)
    out = spill.empty((sum(len(a) for a in arrays),) + arrays[0].shape[1:], dtype=arrays[0].dtype)
    _core.concat_bytes(_bytes_of(out), [_bytes_of(np.ascontiguousarray(a)) for a in arrays])
    return out


def concat_offset(arrays, offsets, use_native: bool | None = None) -> np.ndarray:
    """``np.concatenate([a + o for a, o in zip(arrays, offsets)])`` for int64 index arrays (vertex -> point,
    prim starts), in one pass over threads by the compiled core."""
    arrays = [np.ascontiguousarray(a, dtype=np.int64).ravel() for a in arrays]
    offsets = [int(o) for o in offsets]
    use = wants("concat_offset_i64", use_native)
    if not use or sum(a.nbytes for a in arrays) < CONCAT_MIN_BYTES:
        return np.concatenate([a + np.int64(o) for a, o in zip(arrays, offsets)]) if arrays \
            else np.zeros(0, dtype=np.int64)
    out = spill.empty(sum(len(a) for a in arrays), dtype=np.int64)
    _core.concat_offset_i64(out, arrays, offsets)
    return out


# -- twins ----------------------------------------------------------------------------------------------
# Every kernel of the compiled core, the wrapper that runs it or its numpy twin, and how close the twin is
# (docs/NATIVE_CORE.md "Twin tiers"). Code reaches a kernel only through these wrappers;
# tests/core/test_native_twins.py checks that every ``_core.<name>`` in the source is listed here and that each
# wrapper still gives the twin's answer when the wheel lacks that one kernel (an older or partial build).
BIT_EXACT = "same bits"
CLOSE = "within rounding"
TWINS: dict[str, tuple[str, str]] = {
    "transform_points": ("orrunfx.core.native.transform_points", BIT_EXACT),
    "unit_rows": ("orrunfx.core.native.unit_rows", BIT_EXACT),
    "any_out_of_range": ("orrunfx.core.native.any_out_of_range", BIT_EXACT),
    "segment_first": ("orrunfx.core.native.segment_first", BIT_EXACT),
    "segment_reduce": ("orrunfx.core.native.segment_reduce", BIT_EXACT),
    "segment_reduce_into": ("orrunfx.core.native.segment_reduce_into", BIT_EXACT),
    "chunk_bounds": ("orrunfx.core.native.chunk_bounds", BIT_EXACT),
    "morton_order": ("orrunfx.core.native.morton_order", BIT_EXACT),
    "morton_codes": ("orrunfx.core.native.morton_codes", BIT_EXACT),
    "lod_cluster": ("orrunfx.core.native.lod_cluster", BIT_EXACT),
    "lod_select": ("orrunfx.core.native.lod_select", BIT_EXACT),
    "mesh_levels": ("orrunfx.core.native.mesh_levels", BIT_EXACT),
    "splat_levels": ("orrunfx.core.lod.splat_levels", CLOSE),
    "unique_pairs": ("orrunfx.core.native.unique_pairs", BIT_EXACT),
    "pack_splats": ("orrunfx.core.native.pack_splats", BIT_EXACT),
    "unpack_splats": ("orrunfx.core.native.unpack_splats", BIT_EXACT),
    "quantize_chunks": ("orrunfx.core.native.quantize_chunks", BIT_EXACT),
    "dequantize_chunks": ("orrunfx.core.native.dequantize_chunks", BIT_EXACT),
    "concat_bytes": ("orrunfx.core.native.concat", BIT_EXACT),
    "concat_offset_i64": ("orrunfx.core.native.concat_offset", BIT_EXACT),
    "CacheWriter": ("orrunfx.core.framecache.open_writer", BIT_EXACT),
    "CacheReader": ("orrunfx.core.framecache.open_reader", BIT_EXACT),
    # bricks: the twin samples the same field program through sdf_eval in the same batches (same bits)
    "brick_build": ("orrunfx.unified.bricks.build", BIT_EXACT),
    # field programs: the twin is the recipe itself, whose BLAS matmul and einsum order depend on the CPU
    "sdf_eval": ("orrunfx.unified.sdf_native.distance", CLOSE),
    "SdfProgram": ("orrunfx.unified.sdf_native.distance", CLOSE),  # the same, its program kept parsed
    "brick_index": ("orrunfx.unified.layout.index", BIT_EXACT),
    "brick_find": ("orrunfx.unified.layout.lookup", BIT_EXACT),
    "brick_apron": ("orrunfx.unified.bricks.apron", BIT_EXACT),
    "brick_edges": ("orrunfx.unified.bricks.find_edges", BIT_EXACT),
    # brick generations and edits (docs/BRICK_EDITS.md): pages, dirty lists, hashes and byte counts
    "BrickGen": ("orrunfx.unified.gen.BrickGen", BIT_EXACT),
    "tile_lsq": ("orrunfx.unified.colour_quality.lsq", CLOSE),
    # the rest of the tile bake (brick core phase 4): the twins sum in the same fixed order (same bits)
    "tile_raster": ("orrunfx.unified.colour_quality.raster", BIT_EXACT),
    "tile_fit_prep": ("orrunfx.unified.colour_quality.Tiles", BIT_EXACT),
    "brick_rows": ("orrunfx.unified.bricks.Level", BIT_EXACT),
    "triplanar_read": ("orrunfx.paint.fills._triplanar", BIT_EXACT),
    "tile_dilate": ("orrunfx.unified.colour._dilate", BIT_EXACT),
    "bc7_encode": ("orrunfx.unified.blocks.bc7_encode", BIT_EXACT),
    "bc7_decode": ("orrunfx.unified.blocks.bc7_decode", BIT_EXACT),
    "bc4_encode": ("orrunfx.unified.blocks.bc4_encode", BIT_EXACT),
    "bc4_decode": ("orrunfx.unified.blocks.bc4_decode", BIT_EXACT),
    # mesh closest points and rays (skin, prop baking, hair growth; replaced Warp's wp.Mesh): same answers up to
    # which of two equally near triangles is picked and the last bits of the barycentrics
    "MeshBvh": ("orrunfx.unified.meshquery.MeshQuery", CLOSE),
    # the same answer for every point that is not on the surface (the sum of angles is rounded differently)
    "winding_inside": ("orrunfx.destruction.fracture.winding_inside", CLOSE),
    "voxel_fill": ("orrunfx.audio.modal.tetmesh.inside_cells", BIT_EXACT),
    "cliff_cut": ("orrunfx.terrain.cliffs.Cliffs", CLOSE),
    "rock_waves": ("orrunfx.rocks.noise._waves", BIT_EXACT),
    "ground_heights": ("orrunfx.look.ground._laid", CLOSE),
    "feather_beside": ("orrunfx.hair.feather_layers.beside", BIT_EXACT),
    "phasor_sums": ("orrunfx.terrain.phasor._sums", BIT_EXACT),
    "quad_positions": ("orrunfx.unified.quadmesh._pos_sweeps", BIT_EXACT),
}
# Kernels with no numpy twin: features built on them need the compiled core and say so without it (owner rule
# 2026-12-15: no new numpy brick code; docs/NATIVE_CORE.md "Compiled only"). Kernel -> the module that uses it,
# which refuses with a readable error when the wheel lacks it.
COMPILED_ONLY: dict[str, str] = {
    "fbx_scene": "orrunfx.interchange.fbx_in",
    "SculptStroke": "orrunfx.sculpt.gens",
    "sculpt_correction": "orrunfx.sculpt.gens",
    "sculpt_correction_stats": "orrunfx.sculpt.gens",
    "sculpt_layer_distance": "orrunfx.sculpt.gens",
    "sculpt_changed": "orrunfx.sculpt.gens",
}

