# SPDX-License-Identifier: GPL-3.0-or-later
"""The compiled core (Rust, native/orrunfx-core): checked, numpy-friendly wrappers around its kernels.

The app needs the ``orrunfx_core`` wheel. Without it (or with one too old to have a kernel) the first call that needs
it raises ``NativeCoreMissing``, which says how to install it. docs/NATIVE_CORE.md explains when a loop belongs here.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import rows, spill

try:
    import orrunfx_core as _core
except ImportError:  # said by core() at the first use: tools that need no kernel (CI scripts) import this too
    _core = None


def available() -> bool:
    """True when the compiled core is installed."""
    return _core is not None


def has(name: str) -> bool:
    """True when the compiled core is installed and has kernel ``name`` (an older wheel may lack new ones)."""
    return available() and hasattr(_core, name)


class NativeCoreMissing(RuntimeError):
    """The compiled core (orrunfx_core) is not installed, or too old for this version of the app."""


def core(name: str) -> Any:
    """The compiled core, for its kernel ``name``. Every wrapper gets the core through this."""
    if not has(name):
        raise NativeCoreMissing(
            f"The compiled core (orrunfx_core) is {'too old: it lacks' if available() else 'not installed; it is needed for'} "
            f"{name!r}. Install the prebuilt wheel (release core-wheel-<tree hash of native/orrunfx-core>, "
            "docs/NATIVE_CORE.md) or build it with `maturin develop -m native/orrunfx-core/Cargo.toml --release`")
    return _core


def wants(name: str, use_native: bool | None = None) -> bool:
    """For ``destruction/fracture.py`` and ``look/ground.py`` only, which still carry a numpy copy while other work
    changes them. Use :func:`core` everywhere else."""
    return use_native if use_native is not None else core(name) is not None


def version() -> str | None:
    return getattr(_core, "__version__", None)


def _f64x3(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64).reshape(-1, 3)


# -- transform ------------------------------------------------------------------------------------
def transform_points(p, m, pivot=(0.0, 0.0, 0.0), translate=(0.0, 0.0, 0.0), mask=None) -> np.ndarray:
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
    kernel = core("transform_points").transform_points
    if spill.would_spill(p.nbytes):  # the output goes to disk (core/spill.py): fill it span by span
        out = spill.empty(p.shape, np.float64)
        for b, e in rows.spans(len(p)):
            out[b:e] = kernel(p[b:e], m.tolist(), pivot.tolist(), offset.tolist(), None if mask is None else mask[b:e])
        return out
    return kernel(p, m.tolist(), pivot.tolist(), offset.tolist(), mask)


def unit_rows(a: np.ndarray, mask=None) -> np.ndarray:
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
    core("unit_rows").unit_rows(a, mask)
    return a


# -- primitive checks -----------------------------------------------------------------------------
def any_out_of_range(verts, n_points: int) -> bool:
    """True when any vertex refers to a point outside ``0..n_points``."""
    v = np.ascontiguousarray(verts, dtype=np.int64).ravel()
    if not len(v):
        return False
    return bool(core("any_out_of_range").any_out_of_range(v, int(n_points)))


# -- segment reductions (attribute promote) ---------------------------------------------------------
def _owners(owner) -> np.ndarray:
    return np.ascontiguousarray(owner, dtype=np.int64).ravel()


def segment_first(owner, n_out: int) -> np.ndarray:
    """Index of the first element of each owner (-1 where an owner has none)."""
    return core("segment_first").segment_first(_owners(owner), int(n_out))


def segment_reduce(values, owner, n_out: int, op: str) -> np.ndarray:
    """Reduce ``values`` (m,) or (m, k) into ``n_out`` rows by owner with "sum", "min" or "max", in element
    order. Rows no element reaches stay 0 (sum) or +inf / -inf (min / max). Returns float64 shaped like
    the input with n_out rows."""
    if op not in ("sum", "min", "max"):
        raise ValueError(f"op must be sum, min or max, not {op!r}")
    vals = np.asarray(values, dtype=np.float64)
    shape = (n_out, *vals.shape[1:])
    v2 = np.ascontiguousarray(vals.reshape(len(vals), -1)) if vals.ndim != 2 else np.ascontiguousarray(vals)
    o = _owners(owner)
    if len(v2) != len(o):
        raise ValueError(f"{len(v2)} values for {len(o)} owners")
    return core("segment_reduce").segment_reduce(v2, o, int(n_out), op).reshape(shape)


def segment_reduce_into(out: np.ndarray, values, owner, op: str) -> np.ndarray:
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
    o = _owners(owner)
    if len(v2) != len(o):
        raise ValueError(f"{len(v2)} values for {len(o)} owners")
    core("segment_reduce_into").segment_reduce_into(o2, v2, o, op)
    return out


# -- chunks (the scale core: docs/NATIVE_CORE.md "Chunks") ------------------------------------------
def _points3(points) -> np.ndarray:
    p = np.ascontiguousarray(points, dtype=np.float32)
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError("points must be (n, 3)")
    return p


def chunk_bounds(points, chunk: int) -> tuple[np.ndarray, np.ndarray]:
    """(lo, hi), each (ceil(n / chunk), 3) float32: the bounds of every run of ``chunk`` points. A NaN in a
    chunk makes its bounds NaN on that axis (numpy's minimum rule)."""
    p = _points3(points)
    if chunk < 1:
        raise ValueError("chunk must be at least 1")
    return core("chunk_bounds").chunk_bounds(p, int(chunk))


def morton_order(points, lo=None, hi=None) -> np.ndarray:
    """A permutation (int64) that sorts points in Z-order inside lo..hi (default: their bounds), so that
    fixed-size index chunks of the sorted points are compact in space. Ties keep index order."""
    p = _points3(points)
    lo, hi = _box(p, lo, hi)
    return core("morton_order").morton_order(p, lo, hi)


def _box(p: np.ndarray, lo, hi):
    if lo is None or hi is None:
        finite = p[np.isfinite(p).all(axis=1)]
        lo = finite.min(axis=0) if len(finite) else np.zeros(3)
        hi = finite.max(axis=0) if len(finite) else np.ones(3)
    return [float(x) for x in lo], [float(x) for x in hi]


def morton_codes(points, lo=None, hi=None) -> np.ndarray:
    """The 63-bit Z-order code (uint64) of each point inside lo..hi: 21 bits per axis, x in the lowest bit.
    Points sharing ``code >> 3 * L`` share an octree cell L levels above the finest."""
    p = _points3(points)
    lo, hi = _box(p, lo, hi)
    return core("morton_codes").morton_codes(p, lo, hi)


def lod_cluster(points, radius, first):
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
    return core("lod_cluster").lod_cluster(p, r, f)


# -- LOD selection and mesh levels (docs/NATIVE_CORE.md "Streamed results") ------------------------------
def lod_select(max_error, nodes, lo, hi, eye, ppu: float, max_error_px: float, budget: int | None = None,
               visible=None) -> tuple[np.ndarray, float]:
    """(level per chunk, error bound used): ``PointLOD.select``'s choice for one view. ``max_error``/``nodes``
    (levels, k), ``lo``/``hi`` (k, 3) float64 chunk boxes, ``ppu`` pixels per unit at distance 1. Level -1 =
    not drawn (``visible`` False). Over ``budget`` nodes, the bound rises (binary search) until it fits."""
    vis = None if visible is None else np.ascontiguousarray(visible, dtype=bool)
    lvl, tau = core("lod_select").lod_select(
        np.ascontiguousarray(max_error, np.float64), np.ascontiguousarray(nodes, np.int64),
        np.ascontiguousarray(lo, np.float64), np.ascontiguousarray(hi, np.float64), [float(x) for x in eye], float(ppu),
        float(max_error_px), -1 if budget is None else int(budget), vis)
    return lvl, tau


def mesh_levels(sc, so, inv, pu, chunk: int, depth: int):
    """The coarse levels of one mesh bucket (core/meshstream.py): ``sc``/``so`` the Morton-sorted codes of the
    corner points and their order, ``inv`` (m, 3) each triangle's corner points, ``pu`` (nu, 3) the points.
    Returns ([(corners (t, 3, 3) float32, chunk of each triangle)], max_error (levels, k))."""
    inv = np.ascontiguousarray(inv, np.int64).reshape(-1, 3)
    nu = len(sc)
    if len(so) != nu or np.size(pu) != 3 * nu or chunk <= 0 or not len(inv) or not 0 < depth <= 21:
        raise ValueError("mesh_levels: sc, so and pu need one row per corner point")  # the kernel's checks
    if (len(so) and (np.min(so) < 0 or np.max(so) >= nu)) or np.min(inv) < 0 or np.max(inv) >= nu:
        raise ValueError("mesh_levels: an index is outside the corner points")
    return core("mesh_levels").mesh_levels(np.ascontiguousarray(sc, np.uint64), np.ascontiguousarray(so, np.int64), inv,
                                           np.ascontiguousarray(pu, np.float64), int(chunk), int(depth))


def splat_levels(p, scale, rot, color, opacity, material, shell, order, firsts) -> list[tuple]:
    """Call only through ``lod.splat_levels``, which picks this or its twin (``lod.native_splat_levels``).
    The levels of one splat LOD (compiled): the leaves in LOD order,
    then per entry of ``firsts`` (each coarse level's node starts, finest first), (center, color, scale, rot,
    opacity, material, shell).
    Float inputs must already be float32 (or float16): the caller falls back to the twin otherwise."""
    f32 = lambda a, w: np.ascontiguousarray(a, np.float32).reshape(-1, w)
    return list(core("splat_levels").splat_levels(f32(p, 3), f32(scale, 3), f32(rot, 4), f32(color, 3),
                                   np.ascontiguousarray(opacity, np.float32).ravel(),
                                   np.ascontiguousarray(material, np.int64).ravel(),
                                   np.ascontiguousarray(shell, np.int64).ravel(),
                                   np.ascontiguousarray(order, np.int64).ravel(),
                                   [np.ascontiguousarray(f, np.int64).ravel() for f in firsts]))


def unique_pairs(a, b) -> np.ndarray:
    """Each pair (a[i], b[i]) once as (min, max), sorted: np.unique(np.sort(pairs, axis=1), axis=0)."""
    a = np.ascontiguousarray(a, dtype=np.int64).ravel()
    b = np.ascontiguousarray(b, dtype=np.int64).ravel()
    if len(a) != len(b):
        raise ValueError("a and b need the same length")
    return core("unique_pairs").unique_pairs(a, b)


# -- compact splats (docs/NATIVE_CORE.md "Compact splats") -------------------------------------------------
# One 20-byte record per splat; positions are stored beside it (float32, or uint16 steps of the chunk's box).
SPLAT_RECORD = np.dtype([("rot", "<u4"), ("log_scale", "<f2", (3,)), ("albedo", "<f2", (3,)),
                         ("material", "<u2"), ("opacity", "u1"), ("flags", "u1")])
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


def pack_splats(scale, rot, albedo, opacity, material=None, flags=None) -> np.ndarray:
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
    return core("pack_splats").pack_splats(s, r, a, o, m, f).view(SPLAT_RECORD)


def unpack_splats(records) -> dict:
    """pack_splats() back: scale, rot (unit wxyz), albedo, opacity (float32), material (uint16), flags."""
    rec = np.ascontiguousarray(records)
    if rec.dtype != SPLAT_RECORD:
        raise ValueError("records must be SPLAT_RECORD")
    s, r, a, o, m, f = core("unpack_splats").unpack_splats(rec.view(np.uint8).ravel(), _exp_table())
    return {"scale": s, "rot": r, "albedo": a, "opacity": o, "material": m, "flags": f}


def _chunk_boxes(n: int, lo, hi, chunk: int):
    if chunk < 1:
        raise ValueError("chunk must be at least 1")
    k = -(-n // chunk)
    return _rows(lo, 3, k, "lo", np.float32), _rows(hi, 3, k, "hi", np.float32), k


def quantize_chunks(points, lo, hi, chunk: int) -> np.ndarray:
    """(n, 3) uint16: each position in steps of its chunk's box (rows c*chunk.. are chunk c), the encoding of
    lod.quantize: rint((p - lo) / max(hi - lo, 1e-9) * 65535), clamped."""
    p = _points3(points)
    lo, hi, _ = _chunk_boxes(len(p), lo, hi, chunk)
    return core("quantize_chunks").quantize_chunks(p, lo, hi, int(chunk))


def dequantize_chunks(q, lo, hi, chunk: int) -> np.ndarray:
    """quantize_chunks() back to (n, 3) float32: lo + q * (hi - lo) / 65535."""
    q = np.asarray(q)
    if q.dtype != np.uint16 or q.ndim != 2 or q.shape[1] != 3:
        raise ValueError("q must be (n, 3) uint16")
    q = np.ascontiguousarray(q)
    lo, hi, _ = _chunk_boxes(len(q), lo, hi, chunk)
    return core("dequantize_chunks").dequantize_chunks(q, lo, hi, int(chunk))


# -- concatenation (Geometry.merge) ------------------------------------------------------------------
CONCAT_MIN_BYTES = 32 << 20  # below this numpy is as quick (the allocator reuses warm pages for it)


def _bytes_of(a: np.ndarray) -> np.ndarray:
    return a.reshape(-1).view(np.uint8)


def concat(arrays) -> np.ndarray:
    """``np.concatenate(arrays)`` along the first axis, the copy spread over threads by the compiled core when
    the arrays are big, of one numeric dtype and one row shape. The same bytes as numpy either way."""
    arrays = [np.asarray(a) for a in arrays]
    if not arrays or len({(a.dtype, a.shape[1:]) for a in arrays}) != 1 or arrays[0].dtype == object \
            or arrays[0].ndim == 0 or sum(a.nbytes for a in arrays) < CONCAT_MIN_BYTES:
        if arrays and arrays[0].ndim and spill.would_spill(sum(a.nbytes for a in arrays)):
            return np.concatenate(arrays, out=spill.empty((sum(len(a) for a in arrays),) + arrays[0].shape[1:],
                                                          np.result_type(*arrays)))
        return np.concatenate(arrays)
    out = spill.empty((sum(len(a) for a in arrays),) + arrays[0].shape[1:], dtype=arrays[0].dtype)
    core("concat_bytes").concat_bytes(_bytes_of(out), [_bytes_of(np.ascontiguousarray(a)) for a in arrays])
    return out


def concat_offset(arrays, offsets) -> np.ndarray:
    """``np.concatenate([a + o for a, o in zip(arrays, offsets)])`` for int64 index arrays (vertex -> point,
    prim starts), in one pass over threads by the compiled core."""
    arrays = [np.ascontiguousarray(a, dtype=np.int64).ravel() for a in arrays]
    offsets = [int(o) for o in offsets]
    if sum(a.nbytes for a in arrays) < CONCAT_MIN_BYTES:
        return np.concatenate([a + np.int64(o) for a, o in zip(arrays, offsets)]) if arrays \
            else np.zeros(0, dtype=np.int64)
    out = spill.empty(sum(len(a) for a in arrays), dtype=np.int64)
    core("concat_offset_i64").concat_offset_i64(out, arrays, offsets)
    return out
