"""S1: render splat sets far bigger than memory, read from Orrun FX's streamed LOD folders.

The compiled core keeps a huge point or splat result on disk as an ``orrunfx.stream/1`` folder (docs/NATIVE_CORE.md
"Streamed results" in the main repo): points cut into Z-order chunks, and per chunk a chain of coarser levels,
each node standing in for a run of the finer ones with a known error (its bounding radius). This module reads
that folder with numpy alone (Orrun Render imports nothing from Orrun FX), picks a level per chunk for a camera
and a splat budget, and hands the chosen nodes to the renderer as ordinary Gaussians. Only the chosen chunks'
bytes are read (memory maps), so the source may be ten billion splats; what reaches the GPU is the budget.

What a node looks like:

- Level 0 is the splats themselves. With ``meta["kind"] == "splats"`` (stream.build_splats, agreed with the
  compiled core) each level carries ``center`` (3, the opacity x area weighted centre), ``scale`` (3, sigma),
  ``rot`` (4, wxyz), ``opacity``, ``Cd`` (albedo), ``material`` and ``shell``: a coarse node is lod.SplatLOD's
  moment-matched Gaussian whose opacity keeps coverage. A coarse node that came out flat (its thinnest axis under
  ``FLAT`` of its widest) is drawn as a surfel, so a far surface still has a crisp normal.
- A plain point stream (no splat attributes) gives every node an isotropic Gaussian of sigma = radius / 3 (the
  radius reaches 3 sigma), coloured by ``Cd`` when the folder has it, else grey.

Picking levels (``StreamedSplats.select``): a chunk takes the coarsest level whose error, projected to pixels
from the chunk's nearest point, stays under ``max_error_px``. A path tracer also needs what the camera can't
see (shadows, bounce light, reflections), so chunks outside the view frustum are kept, at ``offscreen`` times
the error. Over ``budget`` the bound is raised for all chunks (binary search) until the set fits.

Moving cameras: ``ChunkCache`` keeps decoded (chunk, level) blocks under a byte budget, least recently used out
first, so a new frame reads only the chunks whose level changed.
"""

from __future__ import annotations

import json
import math
import warnings
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .scene import Camera, Gaussians

FORMAT = "orrunfx.stream/1"
FLAT = 0.05  # a coarse node thinner than this share of its widest axis is drawn as a surfel
# A moment-matched node stands for a solid patch, but a Gaussian of peak opacity 1 covers only 2 pi s1 s2 of
# area (its integral) where a uniform disc with the same second moments covers 4 pi s1 s2 (a ball, seen from
# any side: 5 pi s^2). Unwidened, tiled coarse nodes leave light through at their seams (+2 to +8% image
# brightness on the test scenes). Widening keeps the covered area: sqrt(2) in plane for flat nodes, sqrt(2.5)
# for round ones.
WIDEN_FLAT = math.sqrt(2.0)
WIDEN_ROUND = math.sqrt(2.5)
_SUFFIX = {"<f2": "f16", "<f4": "f32", "<f8": "f64", "<i4": "i32", "<i8": "i64", "|u1": "u8", "<u2": "u16"}
SPLAT_ATTRS = ("center", "scale", "rot", "opacity", "Cd", "material", "shell")


def _map(path: Path, dtype: str, shape: tuple):
    if not shape[0]:
        return np.zeros(shape, dtype)
    return np.memmap(path, dtype=dtype, mode="r", shape=shape)


@dataclass
class Selection:
    level: np.ndarray  # (chunks,) level per chunk, -1 = left out
    error_px: float  # the bound used for chunks in view (above the request when the budget forced it)
    count: int  # nodes selected
    over_budget: bool = False  # even the coarsest level of every chunk is over the budget (warned)


class StreamedSplats:
    """One ``orrunfx.stream/1`` folder, memory mapped. Nothing but the small per-chunk tables is read until
    ``gather``."""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        meta_path = self.folder / "meta.json"
        if not meta_path.exists():
            raise ValueError(f"{self.folder}: no meta.json (not a stream folder, or an unfinished build)")
        self.meta = meta = json.loads(meta_path.read_text())
        if meta.get("format") != FORMAT:
            raise ValueError(f"{self.folder}: not an {FORMAT} folder")
        self.n = int(meta["n"])
        self.levels = int(meta["levels"])
        self.lo = np.load(self.folder / "lo.npy").astype(np.float64)
        self.hi = np.load(self.folder / "hi.npy").astype(np.float64)
        self.k = len(self.lo)
        self.max_error = np.load(self.folder / "max_error.npy").astype(np.float64)  # (levels, k)
        self.nodes = np.load(self.folder / "nodes.npy").astype(np.int64)  # (levels, k)
        self.start = np.zeros((self.levels, self.k + 1), np.int64)
        self.start[:, 1:] = np.cumsum(self.nodes, axis=1)
        self.attrs = {k: (int(a["width"]), str(a["dtype"])) for k, a in meta.get("attrs", {}).items()}
        for k, (_w, dt) in self.attrs.items():
            if dt not in _SUFFIX:
                raise ValueError(f"{self.folder}: attribute {k!r} has dtype {dt}, which this reader doesn't know")
        self.splats = meta.get("kind") == "splats" and all(a in self.attrs for a in SPLAT_ATTRS[1:])
        # what identifies the data for ChunkCache: the folder and when its build was committed
        self.key = (str(self.folder.resolve()), meta_path.stat().st_mtime_ns)
        self._maps: dict = {}

    # -- files ---------------------------------------------------------------------------------------------
    def _level(self, lev: int, name: str):
        key = (lev, name)
        m = self._maps.get(key)
        if m is None:
            rows = int(self.meta["level_nodes"][lev])
            if name == "P":
                m = _map(self.folder / f"L{lev}.P.f32", "<f4", (rows, 3))
            elif name == "R":
                m = _map(self.folder / f"L{lev}.R.f32", "<f4", (rows,))
            else:
                w, dt = self.attrs[name]
                m = _map(self.folder / f"L{lev}.{name}.{_SUFFIX[dt]}", dt, (rows, w))
            self._maps[key] = m
        return m

    def block(self, c: int, lev: int) -> dict:
        """Chunk c at level lev as float32/int arrays (positions, scales, rotations, opacities, albedos, material,
        shell)."""
        a, b = int(self.start[lev, c]), int(self.start[lev, c + 1])
        P = np.array(self._level(lev, "P")[a:b], np.float32)  # copies: blocks outlive the maps' pages
        m = b - a
        if self.splats:
            centre = (np.array(self._level(lev, "center")[a:b], np.float32) if "center" in self.attrs else P)
            scales = np.array(self._level(lev, "scale")[a:b], np.float32)
            rot = np.array(self._level(lev, "rot")[a:b], np.float32)
            op = np.array(self._level(lev, "opacity")[a:b], np.float32).reshape(m)
            alb = np.array(self._level(lev, "Cd")[a:b], np.float32)
            mat = np.array(self._level(lev, "material")[a:b]).reshape(m).astype(np.int32)
            shell = np.array(self._level(lev, "shell")[a:b]).reshape(m).astype(np.int64)
            if lev > 0:
                # SplatLOD sorts the axes ascending (eigh): put the widest two first and the thinnest on z, so a
                # flat node becomes a surfel with its normal on local z
                rot, scales = _thin_axis_last(rot, scales)
                flat = scales[:, 2] < FLAT * scales[:, 0]
                scales[flat, 2] = 0.0
                scales[flat, :2] *= WIDEN_FLAT
                scales[~flat] *= WIDEN_ROUND
        else:
            centre = P
            sig = np.asarray(self._level(lev, "R")[a:b], np.float32) / 3.0  # a round node, already wide
            scales = np.repeat(np.maximum(sig, 1e-9)[:, None], 3, axis=1)
            rot = np.tile(np.float32([1, 0, 0, 0]), (m, 1))
            if lev == 0 and "scale" in self.attrs and self.attrs["scale"][0] == 3:
                scales = np.array(self._level(lev, "scale")[a:b], np.float32)
                if "rot" in self.attrs and self.attrs["rot"][0] == 4:
                    rot = np.array(self._level(lev, "rot")[a:b], np.float32)
            op = np.ones(m, np.float32)
            if lev == 0 and "opacity" in self.attrs:
                op = np.array(self._level(lev, "opacity")[a:b], np.float32).reshape(m)
            alb = (np.array(self._level(lev, "Cd")[a:b], np.float32) if "Cd" in self.attrs
                   else np.full((m, 3), 0.5, np.float32))
            mat = np.full(m, -1, np.int32)
            shell = np.zeros(m, np.int64)
        return {"positions": centre, "scales": scales, "rotations": rot, "opacities": op,
                "albedos": np.clip(alb[:, :3], 0.0, 1.0), "material": mat, "shell": shell}

    # -- picking levels ------------------------------------------------------------------------------------
    def chunk_distance(self, eye) -> np.ndarray:
        e = np.asarray(eye, np.float64)
        d = np.maximum(np.maximum(self.lo - e, e - self.hi), 0.0)
        return np.linalg.norm(d, axis=1)

    def in_view(self, camera: Camera) -> np.ndarray:
        """Chunks whose bounding sphere touches the camera's view pyramid."""
        pos, right, up, fwd = camera.basis()
        tx = math.tan(math.radians(camera.fov_deg) / 2.0)
        ty = tx * camera.height / camera.width
        c = (self.lo + self.hi) * 0.5 - pos
        r = np.linalg.norm(self.hi - self.lo, axis=1) * 0.5
        z, x, y = c @ fwd, c @ right, c @ up
        ok = z > -r
        for t, w in ((tx, x), (ty, y)):  # side planes |w| <= t z, as signed distances
            nrm = math.sqrt(1.0 + t * t)
            ok &= (t * z - w) / nrm > -r
            ok &= (t * z + w) / nrm > -r
        return ok

    def select(self, camera: Camera, max_error_px: float = 1.0, budget: int | None = None,
               offscreen: float = 8.0) -> Selection:
        if max_error_px <= 0:
            raise ValueError("max_error_px must be above 0")
        px_per_unit = camera.width / (2.0 * math.tan(math.radians(camera.fov_deg) / 2.0))
        dist = np.maximum(self.chunk_distance(camera.position), 1e-6)
        scale = np.where(self.in_view(camera), 1.0, float(offscreen))
        err_px = self.max_error * px_per_unit / dist[None, :] / scale[None, :]  # (levels, k)
        cols = np.arange(self.k)

        def pick(tau: float) -> np.ndarray:
            ok = err_px <= tau
            return np.where(ok.any(axis=0), self.levels - 1 - np.argmax(ok[::-1], axis=0), 0)

        def total(lvl: np.ndarray) -> int:
            return int(self.nodes[lvl, cols].sum())

        tau = float(max_error_px)
        lvl = pick(tau)
        if budget is not None and total(lvl) > budget:
            lo_t, hi_t = tau, tau
            while total(pick(hi_t)) > budget and hi_t < 1e12:
                hi_t *= 4.0
            for _ in range(60):
                mid = math.sqrt(lo_t * hi_t)
                if total(pick(mid)) > budget:
                    lo_t = mid
                else:
                    hi_t = mid
                if hi_t / lo_t < 1.01:
                    break
            tau, lvl = hi_t, pick(hi_t)
            if total(lvl) > budget:
                lvl = np.full(self.k, self.levels - 1)
                warnings.warn(f"{self.folder}: even the coarsest level ({total(lvl)} nodes) is over the budget "
                              f"({budget}); raise the budget or render a smaller region", stacklevel=2)
                return Selection(lvl, math.inf, total(lvl), True)
        return Selection(lvl, tau, total(lvl))

    def gather(self, sel: Selection, cache: ChunkCache | None = None, material_map=None) -> Gaussians:
        """The selected nodes as Gaussians. ``material_map`` maps the stream's material numbers (look/ indices)
        to Scene material indices (a dict or an array; unmapped = -1, the plain splat surface)."""
        parts, rows = [], []
        for c in np.flatnonzero(sel.level >= 0):
            lev = int(sel.level[c])
            parts.append(cache.get(self, c, lev) if cache is not None else self.block(c, lev))
            rows.append(len(parts[-1]["positions"]))
        if not parts:
            raise ValueError("nothing selected")
        cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        mat = _map_materials(cat["material"], material_map)
        return Gaussians(cat["positions"], cat["scales"], cat["rotations"], cat["opacities"], cat["albedos"],
                         material=mat, shell=cat["shell"].astype(np.int64), chunks=np.array(rows, np.int64))

    def chunk_gaussians(self, c: int, lev: int, cache: ChunkCache | None = None, material_map=None) -> Gaussians:
        """One chunk at one level as Gaussians (a single renderer chunk)."""
        b = cache.get(self, c, lev) if cache is not None else self.block(c, lev)
        return Gaussians(b["positions"], b["scales"], b["rotations"], b["opacities"], b["albedos"],
                         material=_map_materials(b["material"], material_map), shell=b["shell"].astype(np.int64))


class StreamedView:
    """S2: keeps a Renderer's splats in step with a moving camera. Each ``update(camera)`` selects levels, then
    swaps out the (chunk, level) blocks no longer wanted and swaps in the new ones (Renderer.swap_chunks): a block
    that stays keeps its rows and its BVH, so a small camera move rebuilds a few chunk BVHs and the top level,
    never the whole set. Make the Renderer with ``splat_capacity`` >= the budget (``renderer_capacity``)."""

    def __init__(self, source: str | Path | StreamedSplats, renderer, max_error_px: float = 1.0,
                 budget: int | None = 16_000_000, offscreen: float = 8.0, material_map=None,
                 cache: ChunkCache | None = None):
        self.source = source if isinstance(source, StreamedSplats) else StreamedSplats(source)
        self.renderer = renderer
        self.max_error_px, self.budget, self.offscreen = float(max_error_px), budget, float(offscreen)
        self.material_map = material_map
        self.cache = cache if cache is not None else ChunkCache()
        self.resident: dict[tuple[int, int], int] = {}  # (chunk, level) -> renderer chunk handle
        self.selection: Selection | None = None
        self.last = {"in": 0, "out": 0, "kept": 0}

    def update(self, camera: Camera) -> Selection:
        sel = self.source.select(camera, self.max_error_px, self.budget, self.offscreen)
        want = {(int(c), int(sel.level[c])) for c in np.flatnonzero(sel.level >= 0)}
        gone = [k for k in self.resident if k not in want]
        new = sorted(k for k in want if k not in self.resident)
        handles = self.renderer.swap_chunks(
            remove=[self.resident.pop(k) for k in gone],
            add=[self.source.chunk_gaussians(c, lev, self.cache, self.material_map) for c, lev in new])
        hit = iter(handles)
        for k in new:  # empty blocks get no handle
            if self.source.nodes[k[1], k[0]]:
                self.resident[k] = next(hit)
        self.last = {"in": len(new), "out": len(gone), "kept": len(want) - len(new)}
        self.selection = sel
        return sel


def renderer_capacity(budget: int, slack: float = 1.25) -> int:
    """Splat rows to reserve for a StreamedView: the budget plus room for chunks that arrive before the ones they
    replace leave (swap_chunks frees first, so fragmentation is the only reason to go above the budget)."""
    return int(math.ceil(budget * slack))


class ChunkCache:
    """Decoded (chunk, level) blocks kept between frames, least recently used out first past ``max_bytes``."""

    def __init__(self, max_bytes: int = 2 << 30):
        self.max_bytes = int(max_bytes)
        self.bytes = 0
        self.hits = 0
        self.misses = 0
        self._d: OrderedDict = OrderedDict()

    def get(self, s: StreamedSplats, c: int, lev: int) -> dict:
        key = (s.key, c, lev)
        b = self._d.get(key)
        if b is not None:
            self._d.move_to_end(key)
            self.hits += 1
            return b
        self.misses += 1
        b = s.block(c, lev)
        self._d[key] = b
        self.bytes += sum(v.nbytes for v in b.values())
        while self.bytes > self.max_bytes and len(self._d) > 1:
            _, old = self._d.popitem(last=False)
            self.bytes -= sum(v.nbytes for v in old.values())
        return b


def _map_materials(mat: np.ndarray, material_map) -> np.ndarray:
    if material_map is None:
        return np.full(len(mat), -1, np.int64)
    if isinstance(material_map, dict):
        if any(int(k) < 0 for k in material_map):
            raise ValueError("material_map keys are stream material numbers, 0 or more")
        lut = np.full(int(max(list(material_map) + [int(mat.max(initial=0))])) + 1, -1, np.int64)
        for k, v in material_map.items():
            lut[int(k)] = int(v)
    else:
        lut = np.asarray(material_map, np.int64)
    out = np.full(len(mat), -1, np.int64)
    ok = (mat >= 0) & (mat < len(lut))
    out[ok] = lut[mat[ok]]
    return out


def _thin_axis_last(rot: np.ndarray, scales: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reorder each node's axes to (widest, middle, thinnest), keeping a proper rotation."""
    from .scene import quat_to_matrix
    m = quat_to_matrix(rot.astype(np.float64))  # columns = axes
    order = np.argsort(-scales, axis=1)
    rows = np.arange(len(m))[:, None]
    m2 = m[rows, :, order].transpose(0, 2, 1)  # columns reordered
    flip = np.linalg.det(m2) < 0
    m2[flip, :, 2] *= -1.0
    s2 = np.take_along_axis(scales, order, axis=1)
    return _quat_from_matrix(m2).astype(np.float32), s2.astype(np.float32)


def _quat_from_matrix(m: np.ndarray) -> np.ndarray:
    """(n, 3, 3) rotations (columns = axes) to (n, 4) unit wxyz, by Shepperd's method: branch on the largest of
    w, x, y, z, so half turns keep their axis signs."""
    m = np.asarray(m, np.float64)
    t = np.trace(m, axis1=1, axis2=2)
    d = np.stack([t, m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]], axis=1)
    big = np.argmax(d, axis=1)
    q = np.empty((len(m), 4))
    s21, s12 = m[:, 2, 1], m[:, 1, 2]
    s02, s20 = m[:, 0, 2], m[:, 2, 0]
    s10, s01 = m[:, 1, 0], m[:, 0, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.sqrt(np.maximum(1.0 + t, 0.0)) * 2.0  # 4w
        cand_w = np.stack([r / 4, (s21 - s12) / r, (s02 - s20) / r, (s10 - s01) / r], 1)
        r = np.sqrt(np.maximum(1.0 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2], 0.0)) * 2.0  # 4x
        cand_x = np.stack([(s21 - s12) / r, r / 4, (s01 + s10) / r, (s02 + s20) / r], 1)
        r = np.sqrt(np.maximum(1.0 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2], 0.0)) * 2.0  # 4y
        cand_y = np.stack([(s02 - s20) / r, (s01 + s10) / r, r / 4, (s12 + s21) / r], 1)
        r = np.sqrt(np.maximum(1.0 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2], 0.0)) * 2.0  # 4z
        cand_z = np.stack([(s10 - s01) / r, (s02 + s20) / r, (s12 + s21) / r, r / 4], 1)
    for k, c in enumerate((cand_w, cand_x, cand_y, cand_z)):
        q[big == k] = c[big == k]
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def streamed_gaussians(folder: str | Path | StreamedSplats, camera: Camera, max_error_px: float = 1.0,
                       budget: int | None = 16_000_000, offscreen: float = 8.0, material_map=None,
                       cache: ChunkCache | None = None) -> tuple[Gaussians, Selection]:
    """One call: open, select for ``camera`` and gather. Add the result to a Scene with ``add_gaussians``."""
    s = folder if isinstance(folder, StreamedSplats) else StreamedSplats(folder)
    sel = s.select(camera, max_error_px, budget, offscreen)
    return s.gather(sel, cache, material_map), sel
