"""FR0: the unified material field as Orrun Render reads it, and the CPU reference that later phases test against.

The unified field (``docs/UNIFIED_FIELD.md``) keeps one object as a sparse tree of 8x8x8-cell bricks. The U1 brick
store writes them as an ``orrunfx.stream/1`` folder of raw arrays; Orrun Render reads those arrays with numpy and
never imports ``orrunfx``. Until the U1 reader lands (phase FR3), :class:`BrickSet` holds exactly the arrays that
contract names, and :func:`from_sdf` builds one from any distance function (the U0 objects, an analytic sphere).

Contract (agreed with the U1 thread, 2026-12-14):

- Level ``l`` has cell ``cell * 2**l``; bricks are 8 cells a side, at integer brick coords ``coord`` (int32, n x 3)
  from the shared ``origin``, sorted by Morton key. Level ``l + 1`` brick ``(i, j, k)`` is the parent of level ``l``
  bricks ``(2i..2i+1, 2j..2j+1, 2k..2k+1)``. The top level is dense over the object's bounds.
- Distance: ``sdf`` (n x 512, uint8) at the brick's 8^3 cell corners, x fastest; the +1 corner of each axis lives
  in the neighbour brick. ``d = (q / 255 * 2 - 1) * band * cell_l``, ``band`` = 4 cells, negative inside, clamped at
  +-band. A corner whose neighbour brick is absent is read (trilinearly) from the next coarser level.

The reference intersector finds the exact first zero of the trilinear distance along a ray: bricks are visited in
the order the ray enters them, cells by a 3D DDA, cells whose eight corners share one sign are skipped, and in a
cell with a sign change the distance along the ray (a cubic) is split at its extrema and the first bracketed root is
refined by bisection. It is plain Python per ray: a correctness reference for the Warp kernels of FR1, not a
renderer.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

BRICK = 8  # cells per brick side
BAND = 4.0  # distance band in cells (the U1 store's meta.band)
_OFF = 1 << 20  # brick coords are offset by this before Morton interleaving (21 bits a coord)


def morton(coord: np.ndarray) -> np.ndarray:
    """Morton (z-order) keys, uint64, of int brick coords (n x 3), each coord offset by 2^20 first."""
    c = (np.asarray(coord, np.int64) + _OFF).astype(np.uint64)
    key = np.zeros(len(c), np.uint64)
    for bit in range(21):
        for axis in range(3):
            key |= ((c[:, axis] >> np.uint64(bit)) & np.uint64(1)) << np.uint64(3 * bit + axis)
    return key


@dataclass
class BrickLevel:
    """One level of a brick set: brick coords (int32, n x 3, Morton order) and 8-bit distances (n x 512)."""

    coord: np.ndarray
    sdf: np.ndarray
    # FR2 surface tiles (orrunrender.field_tiles): per brick a 6-bit facing mask (+x, -x, +y, -y, +z, -z) and the
    # index of its first tile; ``tiles`` maps a channel name to its stored blocks (or raw texels). None = no tiles.
    facing: np.ndarray | None = None
    tile_first: np.ndarray | None = None
    tiles: dict = field(default_factory=dict)
    key: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        self.coord = np.ascontiguousarray(self.coord, np.int32).reshape(-1, 3)
        self.sdf = np.ascontiguousarray(self.sdf, np.uint8).reshape(-1, BRICK**3)
        if self.facing is not None:
            self.facing = np.ascontiguousarray(self.facing, np.uint8).reshape(-1)
            if len(self.facing) and int(self.facing.max()) >= 64:
                raise ValueError("a brick's facing mask has bits past the six facings (corrupt or newer format)")
            if self.tile_first is None:  # tiles follow the bricks in the order given
                pop = np.array([bin(i).count("1") for i in range(64)], np.int64)[self.facing]
                self.tile_first = (np.cumsum(pop) - pop).astype(np.uint32)
            self.tile_first = np.ascontiguousarray(self.tile_first, np.uint32).reshape(-1)
        self.key = morton(self.coord)
        if len(self.key) > 1 and np.any(np.diff(self.key.astype(np.int64)) <= 0):
            order = np.argsort(self.key, kind="stable")
            self.coord, self.sdf, self.key = self.coord[order], self.sdf[order], self.key[order]
            if self.facing is not None:  # tile_first points into the tile arrays: it moves with its brick
                self.facing = self.facing[order]
                self.tile_first = self.tile_first[order]

    @property
    def ntiles(self) -> int:
        if self.facing is None:
            return 0
        return int(np.unpackbits(self.facing[:, None], axis=1)[:, 2:].sum())

    def __len__(self) -> int:
        return len(self.coord)

    def find(self, coord: np.ndarray) -> np.ndarray:
        """Index of each brick coord (m x 3) in this level, -1 where the level has no such brick."""
        k = morton(np.asarray(coord).reshape(-1, 3))
        i = np.searchsorted(self.key, k)
        i = np.minimum(i, max(len(self.key) - 1, 0))
        hit = (len(self.key) > 0) & (self.key[i] == k) if len(self.key) else np.zeros(len(k), bool)
        return np.where(hit, i, -1)


@dataclass
class BrickSet:
    """One object's bricks: level 0 is the finest. See the module docstring for the contract."""

    cell: float
    origin: np.ndarray
    levels: list[BrickLevel]
    band: float = BAND
    channels: dict = field(default_factory=dict)  # FR2: tile channel name -> field_tiles.TileChannel
    _aprons: dict = field(default_factory=dict, init=False, repr=False)

    def cell_at(self, level: int) -> float:
        return self.cell * (1 << level)

    def dequant(self, q: np.ndarray, level: int) -> np.ndarray:
        """Distances in metres from 8-bit samples of ``level``."""
        return (np.asarray(q, np.float64) / 255.0 * 2.0 - 1.0) * self.band * self.cell_at(level)

    def quant(self, d: np.ndarray, level: int) -> np.ndarray:
        x = np.clip(np.asarray(d, np.float64) / (self.band * self.cell_at(level)), -1.0, 1.0)
        return np.rint((x + 1.0) * 0.5 * 255.0).astype(np.uint8)

    @property
    def top(self) -> int:
        return len(self.levels) - 1

    def brick_box(self, level: int) -> tuple[np.ndarray, np.ndarray]:
        """World-space boxes (lo, hi; n x 3) of a level's bricks."""
        size = BRICK * self.cell_at(level)
        lo = self.origin + self.levels[level].coord * size
        return lo, lo + size

    # -- sampling --------------------------------------------------------------------------------------------
    def corners(self, level: int) -> np.ndarray:
        """Own corner distances of each brick, metres, indexed [brick, x, y, z] (8 x 8 x 8)."""
        lv = self.levels[level]
        return self.dequant(lv.sdf, level).reshape(-1, BRICK, BRICK, BRICK).transpose(0, 3, 2, 1)

    def apron(self, level: int) -> np.ndarray:
        """Corner distances with the +1 apron, metres, [brick, x, y, z] (9 x 9 x 9): the 9th corner of each axis
        is the neighbour brick's first, or the next coarser level's value there when that brick is absent."""
        if level in self._aprons:
            return self._aprons[level]
        lv = self.levels[level]
        n = len(lv)
        out = np.empty((n, BRICK + 1, BRICK + 1, BRICK + 1))
        out[:, :BRICK, :BRICK, :BRICK] = self.corners(level)
        idx = np.stack(np.meshgrid(*[np.arange(BRICK + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
        edge = idx[(idx == BRICK).any(1)]  # the 217 apron corners of a brick
        # corner (brick b, local e) = brick b + e // 8, local e % 8
        nb = lv.coord[:, None, :] + edge[None, :, :] // BRICK  # n x 217 x 3
        loc = edge % BRICK
        j = lv.find(nb.reshape(-1, 3)).reshape(n, -1)
        flat = loc[:, 0] + BRICK * loc[:, 1] + BRICK * BRICK * loc[:, 2]
        vals = np.empty(j.shape)
        have = j >= 0
        vals[have] = self.dequant(lv.sdf[j[have], np.broadcast_to(flat, j.shape)[have]], level)
        if (~have).any():
            pos = self.origin + (lv.coord[:, None, :] * BRICK + edge[None, :, :]) * self.cell_at(level)
            vals[~have] = self.sample(pos[~have], level + 1) if level < self.top else self.band * self.cell_at(level)
        out[:, edge[:, 0], edge[:, 1], edge[:, 2]] = vals
        self._aprons[level] = out
        return out

    def sample(self, p: np.ndarray, level: int = 0) -> np.ndarray:
        """Trilinear distance at world points (m x 3), from ``level`` or, where it has no brick, coarser ones.
        Outside every top-level brick the result is the band's edge (outside)."""
        p = np.asarray(p, np.float64).reshape(-1, 3)
        out = np.empty(len(p))
        if level > self.top:
            out[:] = self.band * self.cell_at(self.top)
            return out
        c = self.cell_at(level)
        u = (p - self.origin) / c
        b = np.floor(u / BRICK).astype(np.int64)
        j = self.levels[level].find(b)
        have = j >= 0
        if have.any():
            a = self.apron(level)
            f = u[have] - b[have] * BRICK
            i0 = np.clip(np.floor(f).astype(np.int64), 0, BRICK - 1)
            w = f - i0
            jj = j[have]
            acc = np.zeros(len(jj))
            for dx in (0, 1):
                for dy in (0, 1):
                    for dz in (0, 1):
                        wt = ((w[:, 0] if dx else 1 - w[:, 0]) * (w[:, 1] if dy else 1 - w[:, 1])
                              * (w[:, 2] if dz else 1 - w[:, 2]))
                        acc += wt * a[jj, i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz]
            out[have] = acc
        if (~have).any():
            out[~have] = self.sample(p[~have], level + 1)
        return out

    def gradient(self, p: np.ndarray, level: int = 0, h: float = 0.5) -> np.ndarray:
        """Central-difference gradient of :meth:`sample` with step ``h`` cells (the smooth normal option)."""
        p = np.asarray(p, np.float64).reshape(-1, 3)
        e = h * self.cell_at(level)
        g = np.empty_like(p)
        for k in range(3):
            o = np.zeros(3)
            o[k] = e
            g[:, k] = (self.sample(p + o, level) - self.sample(p - o, level)) / (2 * e)
        return g

    def nbytes(self, level: int | None = None) -> int:
        """Bytes of the stored arrays (coords + distances), one level or all."""
        lv = self.levels if level is None else [self.levels[level]]
        return int(sum(x.coord.nbytes + x.sdf.nbytes for x in lv))


# -- building a stand-in from a distance function -----------------------------------------------------------
def from_sdf(distance, lo, hi, cell: float, band: float = BAND, lipschitz: float = 1.0,
             top_bricks: int = 2, chunk: int = 1 << 18) -> BrickSet:
    """A brick set from ``distance(points (m x 3)) -> (m,)`` over the box ``lo``..``hi`` at level-0 ``cell``.

    A brick is kept at a level when the surface can pass through it (``|d(centre)| <= lipschitz * half
    diagonal``); the top level (the first whose bricks span the box in ``top_bricks`` or fewer a side) is dense.
    This is the stand-in for the U1 writer: same arrays, same rules, no layers, tiles or instances."""
    lo = np.asarray(lo, np.float64)
    hi = np.asarray(hi, np.float64)
    pad = (band + 1) * cell
    origin = lo - pad
    extent = (hi + pad) - origin
    top = 0
    while np.ceil(extent / (BRICK * cell * (1 << top))).max() > top_bricks:
        top += 1
    idx = np.stack(np.meshgrid(np.arange(BRICK), np.arange(BRICK), np.arange(BRICK), indexing="ij"), -1)
    local = idx[..., ::-1].reshape(-1, 3)  # [z, y, x] grid flattened -> x fastest, as (x, y, z) offsets
    bs = BrickSet(cell=float(cell), origin=origin, levels=[], band=band)
    levels = []
    for lvl in range(top + 1):
        c = cell * (1 << lvl)
        nb = np.ceil(extent / (BRICK * c)).astype(np.int64)
        grid = np.stack(np.meshgrid(*[np.arange(k) for k in nb], indexing="ij"), -1).reshape(-1, 3)
        if lvl < top:
            centre = origin + (grid + 0.5) * BRICK * c
            dc = np.concatenate([distance(centre[i:i + chunk]) for i in range(0, len(centre), chunk)])
            grid = grid[np.abs(dc) <= lipschitz * 0.5 * np.sqrt(3.0) * BRICK * c]
        pts = origin + (grid[:, None, :] * BRICK + local[None, :, :]) * c
        flat = pts.reshape(-1, 3)
        d = np.concatenate([distance(flat[i:i + chunk]) for i in range(0, len(flat), chunk)])
        levels.append(BrickLevel(grid.astype(np.int32), bs.quant(d, lvl).reshape(-1, BRICK**3)))
    bs.levels = levels
    return bs


def from_arrays(z) -> BrickSet:
    """A brick set from a mapping of arrays (an ``np.load``-ed .npz): ``cell``, ``origin``, ``band`` and per level
    ``L{l}.coord`` / ``L{l}.sdf``, the U1 file names without their dtype suffix."""
    from . import field_tiles as FT

    n = 0
    while f"L{n}.coord" in z:
        n += 1
    channels = FT.channels_from_json(str(z["channels"])) if "channels" in z else {}
    levels = []
    for l in range(n):
        has = f"L{l}.facing" in z
        levels.append(BrickLevel(z[f"L{l}.coord"], z[f"L{l}.sdf"], z[f"L{l}.facing"] if has else None,
                                 z[f"L{l}.tile_first"] if has else None,
                                 {k: np.asarray(z[f"L{l}.{k}"]) for k in channels if f"L{l}.{k}" in z}))
    return BrickSet(cell=float(z["cell"]), origin=np.asarray(z["origin"], np.float64), levels=levels,
                    band=float(z["band"]), channels=channels)


def to_arrays(bs: BrickSet, prefix: str = "") -> dict:
    out = {f"{prefix}cell": np.float64(bs.cell), f"{prefix}origin": bs.origin, f"{prefix}band": np.float64(bs.band)}
    for l, lv in enumerate(bs.levels):
        out[f"{prefix}L{l}.coord"] = lv.coord
        out[f"{prefix}L{l}.sdf"] = lv.sdf
        if lv.facing is not None:
            out[f"{prefix}L{l}.facing"] = lv.facing
            out[f"{prefix}L{l}.tile_first"] = lv.tile_first
            for k, v in lv.tiles.items():
                out[f"{prefix}L{l}.{k}"] = np.asarray(v)
    if bs.channels:
        from . import field_tiles as FT

        out[f"{prefix}channels"] = np.array(FT.channels_to_json(bs.channels))
    return out


# -- exact ray / trilinear-surface intersection (CPU reference) ---------------------------------------------
@dataclass
class FieldHit:
    t: np.ndarray  # hit distance along each ray (inf = miss)
    normal: np.ndarray  # unit normals (trilinear gradient of the hit cell); zero on misses
    brick: np.ndarray  # brick index in the level, -1 on misses
    cell: np.ndarray  # (x, y, z) cell in the brick
    entering: np.ndarray  # True where the ray goes from outside to inside

    @property
    def hit(self) -> np.ndarray:
        return np.isfinite(self.t)


def _trilinear(c: np.ndarray, w: np.ndarray) -> float:
    x, y, z = w
    c00 = c[0, 0, 0] * (1 - x) + c[1, 0, 0] * x
    c10 = c[0, 1, 0] * (1 - x) + c[1, 1, 0] * x
    c01 = c[0, 0, 1] * (1 - x) + c[1, 0, 1] * x
    c11 = c[0, 1, 1] * (1 - x) + c[1, 1, 1] * x
    return (c00 * (1 - y) + c10 * y) * (1 - z) + (c01 * (1 - y) + c11 * y) * z


def _trilinear_grad(c: np.ndarray, w: np.ndarray) -> np.ndarray:
    x, y, z = w
    gx = ((c[1, 0, 0] - c[0, 0, 0]) * (1 - y) * (1 - z) + (c[1, 1, 0] - c[0, 1, 0]) * y * (1 - z)
          + (c[1, 0, 1] - c[0, 0, 1]) * (1 - y) * z + (c[1, 1, 1] - c[0, 1, 1]) * y * z)
    gy = ((c[0, 1, 0] - c[0, 0, 0]) * (1 - x) * (1 - z) + (c[1, 1, 0] - c[1, 0, 0]) * x * (1 - z)
          + (c[0, 1, 1] - c[0, 0, 1]) * (1 - x) * z + (c[1, 1, 1] - c[1, 0, 1]) * x * z)
    gz = ((c[0, 0, 1] - c[0, 0, 0]) * (1 - x) * (1 - y) + (c[1, 0, 1] - c[1, 0, 0]) * x * (1 - y)
          + (c[0, 1, 1] - c[0, 1, 0]) * (1 - x) * y + (c[1, 1, 1] - c[1, 1, 0]) * x * y)
    return np.array([gx, gy, gz])


_VINV = np.linalg.inv(np.vander(np.array([0.0, 1 / 3, 2 / 3, 1.0]), 4, increasing=True))


def _first_root(c: np.ndarray, a: np.ndarray, b: np.ndarray) -> float | None:
    """First s in [0, 1] where the trilinear corners ``c`` (2x2x2) change sign along cell coords ``a + s b``."""
    g = np.array([_trilinear(c, a + s * b) for s in (0.0, 1 / 3, 2 / 3, 1.0)])
    k = _VINV @ g  # g(s) = k0 + k1 s + k2 s^2 + k3 s^3, exact for a trilinear along a line
    # split [0, 1] at the extrema (roots of 3 k3 s^2 + 2 k2 s + k1)
    cuts = [0.0]
    crit = np.roots([3 * k[3], 2 * k[2], k[1]]) if abs(k[3]) + abs(k[2]) > 0 else []
    cuts += sorted(float(r.real) for r in np.atleast_1d(crit) if abs(r.imag) < 1e-12 and 0.0 < r.real < 1.0)
    cuts.append(1.0)

    def ev(s: float) -> float:
        return k[0] + s * (k[1] + s * (k[2] + s * k[3]))

    for lo, hi in zip(cuts[:-1], cuts[1:]):
        glo, ghi = ev(lo), ev(hi)
        if (glo < 0) == (ghi < 0):
            continue
        for _ in range(48):  # bisection to ~1e-14 of a cell
            mid = 0.5 * (lo + hi)
            if (ev(mid) < 0) == (glo < 0):
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)
    return None


def intersect(bs: BrickSet, origins: np.ndarray, dirs: np.ndarray, tmax: float = np.inf, level: int = 0,
              tmin: float = 0.0) -> FieldHit:
    """First crossing of the trilinear zero surface of ``level`` by each ray (directions need not be unit; ``t`` is
    in units of the direction's length). A ray that starts inside reports its exit (``entering`` False)."""
    o = np.asarray(origins, np.float64).reshape(-1, 3)
    d = np.asarray(dirs, np.float64).reshape(-1, 3)
    n = len(o)
    t_out = np.full(n, np.inf)
    nrm = np.zeros((n, 3))
    brick = np.full(n, -1, np.int64)
    cell_out = np.zeros((n, 3), np.int64)
    enter = np.zeros(n, bool)
    blo, bhi = bs.brick_box(level)
    apron = bs.apron(level)
    c = bs.cell_at(level)
    with np.errstate(divide="ignore", invalid="ignore"):
        for r in range(n):
            inv = 1.0 / d[r]
            t0 = (blo - o[r]) * inv
            t1 = (bhi - o[r]) * inv
            tn = np.nanmax(np.minimum(t0, t1), axis=1)
            tf = np.nanmin(np.maximum(t0, t1), axis=1)
            tn = np.maximum(tn, tmin)
            tf = np.minimum(tf, tmax)
            cand = np.nonzero(tn < tf)[0]
            for b in cand[np.argsort(tn[cand])]:
                res = _walk_brick(apron[b], (o[r] - blo[b]) / c, d[r] / c, tn[b], tf[b], inv)
                if res is not None:
                    t, cl, w = res
                    corners = apron[b, cl[0]:cl[0] + 2, cl[1]:cl[1] + 2, cl[2]:cl[2] + 2]
                    g = _trilinear_grad(corners, w)
                    ln = np.linalg.norm(g)
                    t_out[r], brick[r], cell_out[r] = t, b, cl
                    nrm[r] = g / ln if ln > 0 else 0.0
                    enter[r] = float(np.dot(g, d[r])) < 0
                    break
    return FieldHit(t_out, nrm, brick, cell_out, enter)


def _walk_brick(a: np.ndarray, o: np.ndarray, d: np.ndarray, tn: float, tf: float, inv: np.ndarray):
    """3D DDA over one brick's cells in brick-cell coords (o, d); returns (t, cell, weights) or None."""
    eps = 1e-9 * max(1.0, abs(tf))
    p = o + d * (tn + eps)
    cell = np.clip(np.floor(p).astype(np.int64), 0, BRICK - 1)
    step = np.where(d > 0, 1, -1)
    t = tn
    while True:
        bound = cell + (step > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            tx = np.where(d != 0, (bound - o) / d, np.inf)
        t_exit = min(float(np.min(tx)), tf)
        cs = a[cell[0]:cell[0] + 2, cell[1]:cell[1] + 2, cell[2]:cell[2] + 2]
        if cs.min() < 0 <= cs.max():
            pa = o + d * t - cell
            pb = o + d * t_exit - cell
            s = _first_root(cs, pa, pb - pa)
            if s is not None:
                th = t + s * (t_exit - t)
                w = np.clip(o + d * th - cell, 0.0, 1.0)
                return th, cell.copy(), w
        if t_exit >= tf:
            return None
        k = int(np.argmin(tx))
        cell[k] += step[k]
        if not 0 <= cell[k] < BRICK:
            return None
        t = t_exit


# -- harness metrics -----------------------------------------------------------------------------------------
def compare(hit: FieldHit, t_true: np.ndarray, n_true: np.ndarray, dirs: np.ndarray, cell: float) -> dict:
    """Agreement of field hits with true hits (``t_true`` inf where the true surface is missed): hit-mask
    agreement; the distance error along the ray in cells; the surface error in cells (that error times the
    cosine to the true normal, which does not blow up at grazing angles); the normal error in degrees."""
    th = np.isfinite(t_true)
    both = hit.hit & th
    d = np.asarray(dirs, np.float64).reshape(-1, 3)[both]
    d = d / np.linalg.norm(d, axis=1, keepdims=True)
    err = np.abs(hit.t[both] - t_true[both]) / cell
    surf = err * np.abs(np.einsum("ij,ij->i", d, n_true[both]))
    cos = np.clip(np.einsum("ij,ij->i", hit.normal[both], n_true[both]), -1.0, 1.0)
    ang = np.degrees(np.arccos(cos))

    def q(x, p):
        return float(np.percentile(x, p)) if len(x) else 0.0

    return {"rays": int(len(th)), "true_hits": int(th.sum()), "field_hits": int(hit.hit.sum()),
            "mask_mismatch": float(np.mean(hit.hit != th)),
            "t_err_cells_p50": q(err, 50), "t_err_cells_p99": q(err, 99),
            "surface_err_cells_p99": q(surf, 99), "surface_err_cells_max": q(surf, 100),
            "normal_err_deg_p50": q(ang, 50), "normal_err_deg_p99": q(ang, 99)}


def camera_rays(eye, target, res: int, fov_deg: float = 40.0, up=(0.0, 0.0, 1.0)) -> tuple[np.ndarray, np.ndarray]:
    """Pinhole rays (unit directions) through pixel centres of a ``res`` x ``res`` image."""
    eye = np.asarray(eye, np.float64)
    fwd = np.asarray(target, np.float64) - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    upv = np.cross(right, fwd)
    h = np.tan(np.radians(fov_deg) / 2)
    s = (np.arange(res) + 0.5) / res * 2 - 1
    sx, sy = np.meshgrid(s, -s)
    d = fwd + h * (sx[..., None] * right + sy[..., None] * upv)
    d = d.reshape(-1, 3)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return np.broadcast_to(eye, d.shape).copy(), d
