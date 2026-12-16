# SPDX-License-Identifier: GPL-3.0-or-later
"""Level of detail for huge point and splat sets (docs/NATIVE_CORE.md "Level of detail").

``PointLOD.build`` sorts the points in Z-order (``native.morton_order``) and cuts them into chunks of CHUNK
points. Each coarser level groups the points of an octree cell (points sharing a Morton code prefix), never
across a chunk, taking the next cell size that at least halves the nodes, until each chunk is one node. A node
sits at its points' mean, with the smallest sphere about it that holds every point's own sphere, so its radius
is the most any point can be off when the node stands in for them.

``select`` picks, per chunk and per view, the coarsest level whose error, projected to pixels from the
chunk's nearest point to the camera, stays under ``max_error_px``. If the result is over the point budget, it
raises the error bound until it fits (a binary search), so a view never takes more than its share.
``select_views`` splits one budget over several views by weight (a hero view gets most of it).

Simulation never reads LOD: solvers keep the full points, and LOD only chooses what to draw and stream.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import native

CHUNK = 1 << 16  # points per chunk (chunks.CHUNK; kept here so reading stores needs no Warp import)

FANOUT = 8  # smallest chunk: a chunk must hold at least one octree split


@dataclass
class Level:
    P: np.ndarray  # (m, 3) float32 node centres
    R: np.ndarray  # (m,) float32 bounding radius (the node's error)
    count: np.ndarray  # (m,) int64 leaves under each node
    chunk_start: np.ndarray  # (k + 1,) int64: the nodes of chunk c are chunk_start[c]:chunk_start[c + 1]
    first: np.ndarray | None = None  # (m,) int64: node i holds sorted leaves first[i]:first[i + 1] (None: one each)
    # per-node attributes (name -> (m, w) array): the mean over the node's leaves, e.g. colour ``Cd``
    attrs: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.R)


class PointLOD:
    def __init__(self, order: np.ndarray, levels: list[Level], lo: np.ndarray, hi: np.ndarray, chunk: int,
                 max_error: np.ndarray | None = None):
        self.order, self.levels, self.lo, self.hi, self.chunk = order, levels, lo, hi, chunk
        self.k = len(lo)
        # the largest error of each level in each chunk, (n_levels, k): what select() compares. A streamed LOD
        # (core/stream.py) passes it in, so its levels on disk are never read whole.
        if max_error is None:
            max_error = np.stack([np.maximum.reduceat(lv.R, lv.chunk_start[:-1]) if len(lv) else np.zeros(self.k)
                                  for lv in levels])
        self.max_error = np.asarray(max_error, dtype=np.float64)
        self.nodes = np.stack([np.diff(lv.chunk_start) for lv in levels])  # (n_levels, k)

    @classmethod
    def build(cls, points, radius=0.0, chunk: int = CHUNK, attrs: dict | None = None) -> PointLOD:
        """``attrs`` (name -> one row per point, e.g. colour ``Cd``) are carried to every level as the mean over
        each node's leaves (float32), for drawing coarse nodes in their points' colour."""
        p = np.ascontiguousarray(points, dtype=np.float32)
        n = len(p)
        if n == 0:
            raise ValueError("no points")
        if chunk < FANOUT:
            raise ValueError(f"chunk must be at least {FANOUT}")
        order = native.morton_order(p)
        P = p[order]
        if np.ndim(radius):
            R = np.asarray(radius, dtype=np.float32).reshape(n)[order]
        else:
            R = np.full(n, radius, dtype=np.float32)
        codes = native.morton_codes(P)  # sorted, so every octree cell is a contiguous run
        chunk_id = np.arange(n, dtype=np.int64) // chunk
        k = int(chunk_id[-1]) + 1
        starts = np.minimum(np.arange(k + 1, dtype=np.int64) * chunk, n)
        lo, hi = native.chunk_bounds(P, chunk)
        A = {k: _rows2d(v, n)[order] for k, v in (attrs or {}).items()}
        levels = [Level(P, R, np.ones(n, dtype=np.int64), starts, attrs=A)]
        shift = 0
        while (np.diff(levels[-1].chunk_start) > 1).any():
            # the next octree level that at least halves the nodes (a cell, never across a chunk)
            while True:
                shift += 3
                key_change = np.flatnonzero((np.diff(codes >> np.uint64(min(shift, 63))) != 0)
                                            | (np.diff(chunk_id) != 0)) + 1
                first = np.concatenate([[0], key_change]).astype(np.int64)
                if len(first) * 2 <= len(levels[-1]) or shift >= 63:
                    break
            levels.append(_cluster(P, R, first, chunk_id, A))
        return cls(order, levels, lo, hi, chunk)

    # -- choosing a level per chunk ----------------------------------------------------------------------
    def chunk_distance(self, eye) -> np.ndarray:
        """Distance from the eye to each chunk's box (0 inside it)."""
        e = np.asarray(eye, dtype=np.float64)
        d = np.maximum(np.maximum(self.lo - e, e - self.hi), 0.0)
        return np.sqrt((d * d).sum(axis=1))

    def select(self, eye, fov_y: float, height_px: int, max_error_px: float = 1.0, budget: int | None = None,
               visible: np.ndarray | None = None) -> Selection:
        """The level of each chunk for one view. ``visible`` (bool per chunk, e.g. from ChunkTable relevance)
        leaves out chunks the view can't see; level -1 means not drawn."""
        if max_error_px <= 0:
            raise ValueError("max_error_px must be above 0")
        px_per_unit = height_px / (2.0 * math.tan(fov_y / 2.0))
        box = getattr(self, "_box64", None)
        if box is None or box[2] is not self.lo or box[3] is not self.hi:
            box = self._box64 = (np.asarray(self.lo, np.float64), np.asarray(self.hi, np.float64), self.lo, self.hi)
        lvl, tau = native.lod_select(self.max_error, self.nodes, box[0], box[1], eye, px_per_unit, max_error_px,
                                     budget, visible)
        return Selection(self, lvl, tau)

    def select_views(self, views: list[dict], budget: int) -> list[Selection]:
        """One selection per view; ``views`` are dicts of select()'s arguments plus ``weight`` (share of the
        budget, default 1). The views share one resident set: what two views both need is streamed once."""
        w = np.array([float(v.get("weight", 1.0)) for v in views])
        shares = np.floor(budget * w / w.sum()).astype(int)
        out = []
        for v, share in zip(views, shares, strict=True):
            args = {k: x for k, x in v.items() if k != "weight"}
            out.append(self.select(budget=int(share), **args))
        return out


def frustum_visible(lo: np.ndarray, hi: np.ndarray, eye, forward, right, up, fov_y: float, aspect: float,
                    margin: float = 0.0) -> np.ndarray:
    """Which boxes (lo, hi per chunk) a camera can see: the box's bounding sphere is not wholly outside any of
    the four side planes or behind the eye (conservative: a box near a corner may be kept). ``forward``,
    ``right``, ``up`` are the camera's unit axes; ``margin`` (a number or one per box) grows the spheres."""
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    c = 0.5 * (lo + hi) - np.asarray(eye, np.float64)
    rad = 0.5 * np.linalg.norm(hi - lo, axis=1) + np.asarray(margin, np.float64)
    f, r, u = (np.asarray(v, np.float64) for v in (forward, right, up))
    ty = math.tan(fov_y / 2.0)
    tx = ty * aspect
    ok = c @ f >= -rad
    for n in (ty * f - u, ty * f + u, tx * f - r, tx * f + r):
        ok &= c @ (n / np.linalg.norm(n)) >= -rad
    return ok


@dataclass
class Selection:
    lod: PointLOD
    level: np.ndarray  # (k,) level per chunk, -1 not drawn
    error_px: float  # the error bound used (above the request when the budget forced it)

    @property
    def count(self) -> int:
        on = self.level >= 0
        return int(self.lod.nodes[self.level[on], np.flatnonzero(on)].sum())

    def gather(self) -> tuple[np.ndarray, np.ndarray]:
        """(points, radii) to draw: every chunk at its level, in chunk order."""
        P, R = [], []
        for c in np.flatnonzero(self.level >= 0):
            lv = self.lod.levels[self.level[c]]
            a, b = lv.chunk_start[c], lv.chunk_start[c + 1]
            P.append(lv.P[a:b])
            R.append(lv.R[a:b])
        if not P:
            return np.zeros((0, 3), np.float32), np.zeros(0, np.float32)
        return np.concatenate(P), np.concatenate(R)

    def gather_attrs(self, names) -> dict:
        """Per-node attributes of the same nodes as ``gather``, in the same order: each name of the LOD's
        ``attrs`` (the leaves' mean), or ``count`` (leaves under each node; 1 = an original point)."""
        out: dict = {}
        on = np.flatnonzero(self.level >= 0)
        for name in names:
            parts = []
            for c in on:
                lv = self.lod.levels[self.level[c]]
                a, b = lv.chunk_start[c], lv.chunk_start[c + 1]
                parts.append(lv.count[a:b] if name == "count" else lv.attrs[name][a:b])
            if parts:
                out[name] = np.concatenate(parts)
            elif name == "count":
                out[name] = np.zeros(0, np.int64)
            else:
                w = self.lod.levels[0].attrs[name].shape[1]
                out[name] = np.zeros((0, w), self.lod.levels[0].attrs[name].dtype)
        return out


def _rows2d(a, n: int) -> np.ndarray:
    a = np.asarray(a)
    if len(a) != n:
        raise ValueError(f"an attribute needs one row per point ({n}), got {len(a)}")
    return np.ascontiguousarray(a.reshape(n, -1), dtype=np.float32)


def mean_runs(a: np.ndarray, first: np.ndarray) -> np.ndarray:
    """The mean of each run of rows (run i = first[i]:first[i + 1], the last to the end), summed in float64."""
    if not len(first):
        return np.zeros((0, a.shape[1]), np.float32)
    s = np.add.reduceat(a.astype(np.float64), first, axis=0)
    cnt = np.diff(np.append(first, len(a)))
    return (s / cnt[:, None]).astype(np.float32)


def _cluster(P: np.ndarray, R: np.ndarray, first: np.ndarray, chunk_id: np.ndarray, attrs: dict | None = None) -> Level:
    """One node per run of leaves starting at ``first``: the leaves' mean, and the smallest sphere about it
    that holds every leaf's own sphere (exact over the leaves, not grown level on level)."""
    C, Rn, cnt = native.lod_cluster(P, R, first)
    per_chunk = np.bincount(chunk_id[first], minlength=int(chunk_id[-1]) + 1)
    A = {k: mean_runs(v, first) for k, v in (attrs or {}).items()}
    return Level(C, Rn, cnt, np.concatenate([[0], np.cumsum(per_chunk)]).astype(np.int64), first, A)


# -- splats: what a coarse node looks like ----------------------------------------------------------------
HAIR_KIND = 3  # surfel kind of hair fibres: they never merge with surface splats


def _quat_from_matrix(m: np.ndarray) -> np.ndarray:
    """(n, 3, 3) rotations (columns = axes) to (n, 4) unit quaternions w, x, y, z."""
    t = np.trace(m, axis1=1, axis2=2)
    q = np.empty((len(m), 4))
    w = np.sqrt(np.maximum(0.0, 1.0 + t)) / 2.0
    x = np.sqrt(np.maximum(0.0, 1.0 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2])) / 2.0
    y = np.sqrt(np.maximum(0.0, 1.0 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2])) / 2.0
    z = np.sqrt(np.maximum(0.0, 1.0 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2])) / 2.0
    q[:, 0] = w
    q[:, 1] = np.copysign(x, m[:, 2, 1] - m[:, 1, 2])
    q[:, 2] = np.copysign(y, m[:, 0, 2] - m[:, 2, 0])
    q[:, 3] = np.copysign(z, m[:, 1, 0] - m[:, 0, 1])
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def _matrix_from_quat(q: np.ndarray) -> np.ndarray:
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack(
        [
            np.stack(
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                axis=1,
            ),
            np.stack(
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                axis=1,
            ),
            np.stack(
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
                axis=1,
            ),
        ],
        axis=1,
    )


def _area(scale: np.ndarray) -> np.ndarray:
    s = np.sort(scale, axis=1)
    return np.pi * s[:, 2] * s[:, 1]  # the splat's footprint: its two largest axes


def _majority(
    values: np.ndarray, weight: np.ndarray, owner: np.ndarray, m: int
) -> np.ndarray:
    """Per node, the value with the most weight (ties: the smallest value)."""
    v = np.asarray(values, dtype=np.int64)
    if not len(v):
        return np.zeros(m, dtype=np.int64)
    lo = int(v.min())
    k = int(v.max()) - lo + 1
    if m * k >= 1 << 62:  # (owner, value) won't pack into one int64: rows of pairs
        keys, inv = np.unique(np.stack([owner, v], axis=1), axis=0, return_inverse=True)
        node, val, inv = keys[:, 0], keys[:, 1], inv.ravel()
        tot = np.bincount(inv, weights=weight, minlength=len(keys))
        order = np.lexsort((val, -tot, node))
        best = order[np.r_[True, np.diff(node[order]) != 0]]
        out = np.zeros(m, dtype=np.int64)
        out[node[best]] = val[best]
        return out
    if m * k <= max(4 * len(v), 1 << 16):  # few distinct values (materials, shells): a dense table per node
        tot = np.bincount(owner * k + (v - lo), weights=weight, minlength=m * k).reshape(m, k)
        return tot.argmax(axis=1) + lo  # argmax takes the first of equals: the smallest value
    keys, inv = np.unique(owner * k + (v - lo), return_inverse=True)  # (owner, value) as one int64
    tot = np.bincount(inv.ravel(), weights=weight, minlength=len(keys))
    node, val = keys // k, keys % k + lo
    order = np.lexsort((val, -tot, node))  # by node, most weight first, smallest value first
    best = order[np.r_[True, np.diff(node[order]) != 0]]
    out = np.zeros(m, dtype=np.int64)
    out[node[best]] = val[best]
    return out


class SplatLOD:
    """LOD of a Gaussian splat set: PointLOD levels plus, per node, what the renderer draws in place of the
    splats under it (renderer thread's spec, Dec 13):

    - ``center``: the opacity x area weighted mean position;
    - ``color``: the opacity x area weighted mean (band 0 only at coarse levels);
    - ``scale``/``rot`` (wxyz): moment-matched covariance, the weighted mean of the children's covariances plus
      the spread of their centres;
    - ``opacity``: keeps coverage, 1 - prod(1 - a_i A_i / A_node) clamped to [0, 1];
    - ``material``, ``shell``: the majority by weight.

    Hair fibres (``kind == HAIR_KIND``) are a separate LOD (``hair``) and never merge with surface splats."""

    def __init__(
        self,
        points,
        scale,
        rot,
        color,
        opacity,
        material=None,
        shell=None,
        kind=None,
        chunk: int = CHUNK,
    ):
        p = np.asarray(points, dtype=np.float32)
        n = len(p)
        kind = np.zeros(n, np.int64) if kind is None else np.asarray(kind)
        attrs = {
            "scale": np.asarray(scale, np.float32),
            "rot": np.asarray(rot, np.float32),
            "color": np.asarray(color, np.float32),
            "opacity": np.asarray(opacity, np.float32),
            "material": np.zeros(n, np.int64)
            if material is None
            else np.asarray(material),
            "shell": np.zeros(n, np.int64) if shell is None else np.asarray(shell),
        }
        hair = kind == HAIR_KIND
        self.surface = (
            _SplatSet(p[~hair], {k: v[~hair] for k, v in attrs.items()}, chunk)
            if (~hair).any()
            else None
        )
        self.hair = (
            _SplatSet(p[hair], {k: v[hair] for k, v in attrs.items()}, chunk)
            if hair.any()
            else None
        )


def splat_radius(scale) -> np.ndarray:
    """A splat's bounding radius for the LOD: it reaches 3 sigma along its longest axis."""
    return (3.0 * np.asarray(scale, np.float64).max(axis=1)).astype(np.float32)


class _SplatSet:
    def __init__(self, p: np.ndarray, attrs: dict, chunk: int):
        self.lod = PointLOD.build(p, splat_radius(attrs["scale"]), chunk)
        self.attrs = splat_levels(self.lod, p, attrs)

    def gather(self, sel: Selection) -> dict:
        """Every attribute of the selected nodes, in chunk order."""
        parts: dict[str, list] = {k: [] for k in self.attrs[0]}
        for c in np.flatnonzero(sel.level >= 0):
            lv = self.lod.levels[sel.level[c]]
            a, b = lv.chunk_start[c], lv.chunk_start[c + 1]
            for k, v in self.attrs[sel.level[c]].items():
                parts[k].append(v[a:b])
        return {
            k: (np.concatenate(v) if v else self.attrs[0][k][:0])
            for k, v in parts.items()
        }


_SPLAT_KEYS = ("center", "color", "scale", "rot", "opacity", "material", "shell")
_LOW_FLOATS = (np.float16, np.float32)


def native_splat_levels(p, attrs: dict) -> bool:
    """True when ``splat_levels`` runs compiled for these inputs: the wheel has it, every float input is
    float32/float16 and the albedo is (n, 3). Otherwise the numpy twin runs (and needs ~3x the RAM)."""
    if not native.has("splat_levels"):
        return False
    floats = [p] + [attrs[k] for k in ("scale", "rot", "color", "opacity")]
    if not all(np.asarray(a).dtype in _LOW_FLOATS for a in floats):
        return False
    c = np.asarray(attrs["color"])
    return c.ndim == 2 and c.shape[1] == 3


def splat_levels(lod: PointLOD, p: np.ndarray, attrs: dict, use_native: bool | None = None) -> list[dict]:
    """Per level of ``lod`` (built on ``p``), what each node draws as (SplatLOD's rules): center, color, scale,
    rot, opacity, material, shell. Exact over each node's leaves (core/stream.py writes these out of core).

    The compiled core does it when ``native_splat_levels`` (float32/float16 inputs, (n, 3) albedo: what SplatLOD
    and the stream pass): one read of the splats, coarser levels from their children, ~24 bytes a splat. It agrees with this numpy
    twin within rounding, not bit for bit (docs/NATIVE_CORE.md "Splat levels")."""
    if use_native is None:
        use_native = native_splat_levels(p, attrs)
    coarse = [lv.first for lv in lod.levels[1:]]
    if use_native and lod.levels[0].first is None and all(f is not None for f in coarse):  # leaves, then nodes
        rows = native.splat_levels(p, attrs["scale"], attrs["rot"], attrs["color"], attrs["opacity"],
                                   attrs["material"], attrs["shell"], lod.order, coarse)
        return [dict(zip(_SPLAT_KEYS, r)) for r in rows]  # the leaves first, then each coarse level
    scale = np.asarray(attrs["scale"], np.float64)
    o = lod.order
    P = p[o].astype(np.float64)
    S = scale[o]
    Rm = _matrix_from_quat(np.asarray(attrs["rot"])[o].astype(np.float64))
    cov = np.einsum("nij,nj,nkj->nik", Rm, S * S, Rm)
    col = np.asarray(attrs["color"])[o].astype(np.float64)
    a = np.clip(np.asarray(attrs["opacity"])[o].astype(np.float64), 0.0, 1.0)
    area = _area(S)
    w = a * area
    w = np.where(w > 0, w, 1e-30)  # a fully transparent node still gets a shape
    mat, shell = np.asarray(attrs["material"])[o], np.asarray(attrs["shell"])[o]
    out: list[dict] = []
    for lv in lod.levels:
        if lv.first is None:
            out.append(
                {
                    "center": P.astype(np.float32),
                    "color": col.astype(np.float32),
                    "scale": S.astype(np.float32),
                    "rot": np.asarray(attrs["rot"])[o].astype(np.float32),
                    "opacity": a.astype(np.float32),
                    "material": mat.astype(np.int32),
                    "shell": shell.astype(np.int32),
                }
            )
            continue
        f, m = lv.first, len(lv)
        owner = np.repeat(np.arange(m), lv.count)
        W = np.add.reduceat(w, f)
        mu = np.add.reduceat(P * w[:, None], f, axis=0) / W[:, None]
        d = P - mu[owner]
        C = (
            np.add.reduceat(
                (cov + d[:, :, None] * d[:, None, :]) * w[:, None, None], f, axis=0
            )
            / W[:, None, None]
        )
        ev, vec = np.linalg.eigh(C)  # ascending; columns are the axes
        vec[np.linalg.det(vec) < 0, :, 0] *= -1  # a proper rotation
        s_node = np.sqrt(np.maximum(ev, 0.0))
        a_node = _area(s_node)
        cover = np.clip(a * area / np.maximum(a_node[owner], 1e-30), 0.0, 1.0)
        keep = np.exp(np.add.reduceat(np.log1p(-np.minimum(cover, 1 - 1e-12)), f))
        out.append(
            {
                "center": mu.astype(np.float32),
                "color": (
                    np.add.reduceat(col * w[:, None], f, axis=0) / W[:, None]
                ).astype(np.float32),
                "scale": s_node.astype(np.float32),
                "rot": _quat_from_matrix(vec).astype(np.float32),
                "opacity": np.clip(1.0 - keep, 0.0, 1.0).astype(np.float32),
                "material": _majority(mat, w, owner, m).astype(np.int32),
                "shell": _majority(shell, w, owner, m).astype(np.int32),
            }
        )
    return out


# -- 16-bit positions per chunk (renderer thread's encoding) ---------------------------------------------
Q16 = 65535


def quantize(sel: Selection) -> dict:
    """The selection with positions as uint16 relative to each chunk's box: q = round((p - lo) / max(hi - lo,
    1e-9) * 65535), decoded as lo + q * (hi - lo) / 65535; radius as uint16 of r / max(hi - lo) (same scale).
    Returns lo, hi (float32, per drawn chunk), start (per drawn chunk, into the points), chunk ids, q, qr."""
    L = sel.lod
    chunks = np.flatnonzero(sel.level >= 0)
    qs, qrs, start = [], [], [0]
    for c in chunks:
        lv = L.levels[sel.level[c]]
        a, b = lv.chunk_start[c], lv.chunk_start[c + 1]
        lo, hi = L.lo[c].astype(np.float64), L.hi[c].astype(np.float64)
        ext = np.maximum(hi - lo, 1e-9)
        q = np.rint((lv.P[a:b].astype(np.float64) - lo) / ext * Q16)
        qs.append(np.clip(q, 0, Q16).astype(np.uint16))
        qrs.append(
            np.clip(np.rint(lv.R[a:b] / ext.max() * Q16), 0, Q16).astype(np.uint16)
        )
        start.append(start[-1] + (b - a))
    return {
        "chunks": chunks.astype(np.int32),
        "lo": L.lo[chunks],
        "hi": L.hi[chunks],
        "start": np.asarray(start, np.int64),
        "q": np.concatenate(qs) if qs else np.zeros((0, 3), np.uint16),
        "qr": np.concatenate(qrs) if qrs else np.zeros(0, np.uint16),
    }


def dequantize(packed: dict) -> tuple[np.ndarray, np.ndarray]:
    """Positions and radii back from quantize() (what the renderer's decoder does)."""
    P, R = [], []
    for i in range(len(packed["chunks"])):
        a, b = packed["start"][i], packed["start"][i + 1]
        lo, hi = packed["lo"][i].astype(np.float64), packed["hi"][i].astype(np.float64)
        P.append(lo + packed["q"][a:b] * (hi - lo) / Q16)
        R.append(packed["qr"][a:b] * np.maximum(hi - lo, 1e-9).max() / Q16)
    if not P:
        return np.zeros((0, 3)), np.zeros(0)
    return np.concatenate(P), np.concatenate(R)
