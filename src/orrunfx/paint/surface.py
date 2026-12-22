# SPDX-License-Identifier: GPL-3.0-or-later
"""Brick tile texels as paint samples (P1): every level-0 tile texel of every brick facing is one sample, found on
the GPU (paint.slang ``ps_surface``): the point where the field's zero set crosses the texel's line along the facing
axis, the field normal there and the texel's footprint. Bakes (curvature, cavity, AO, thickness) are read off the
SDF on the GPU too (``ps_bakes``), in the ranges splatchar's bakes give, so smart materials carry over unchanged.

A field made of several stores (an import's parts, placed by matrices) is one sample set: positions and normals
in world space, so noise and masks run across the parts as across one object."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..unified.bricks import BRICK, DIRS, BrickStore, TileChannel
from .quick import breathe

DEFAULT_R = 8  # tile texels a side for a store that has no colour tiles yet
BAKES = ("curvature", "ao", "cavity", "thickness")  # bake slots 0-3 (paint.slang ps_bakes)
NB0 = len(BAKES)
AXES = ((1, 2), (0, 2), (0, 1))  # in-tile axes of each facing axis (unified.colour_quality _AX)


def hemisphere(k: int) -> np.ndarray:
    """k cosine-weighted directions about +z (splatchar.paint.bake._hemisphere)."""
    i = np.arange(k) + 0.5
    r = np.sqrt(i / k)
    phi = i * np.pi * (3 - np.sqrt(5))
    return np.stack([r * np.cos(phi), r * np.sin(phi), np.sqrt(np.maximum(1 - r * r, 0))], 1)


@dataclass
class Part:
    """One store's samples: its tiles (brick index, facing, in tile order), r, local points and normals."""

    store: BrickStore
    matrix: np.ndarray  # 3x4 local to world
    bi: np.ndarray
    f: np.ndarray
    r: int
    p: np.ndarray  # (t * r * r, 3) local
    n: np.ndarray
    found: np.ndarray  # the texel's line crossed the surface (else: the nearest point of the zero set)
    raw: object = None  # the (n, 8) float32 sample buffer on the device
    source: Any = None  # the store whose tiles this one was laid out again from (another texel size), or None

    @property
    def scale(self) -> float:
        return float(abs(np.linalg.det(self.matrix[:, :3])) ** (1.0 / 3.0))


def tile_r(store) -> int:
    for name in ("colour", "roughmetal", "normal"):
        if name in store.tile_channels:
            return int(store.tile_channels[name].r)
    return DEFAULT_R


def _dab_rows(dabs) -> np.ndarray:
    d = np.zeros((len(dabs), 8), np.float32)
    for i, x in enumerate(dabs):
        x = np.asarray(x, np.float64)[:8]
        d[i, : len(x)] = x
    return d


def ensure_layout(store, model=None, r: int = DEFAULT_R, mesh: tuple | None = None) -> None:
    """Give a store with no surface tiles a tile layout (a flat grey colour channel) from its field's mesh, so
    paint has texels to land on. ``model``: the field it was baked from (its exact distance and gradient); ``mesh``:
    that field's ``surface_mesh`` when it is there already."""
    L0 = store.levels[0]
    if L0.facing is not None and L0.ntiles:
        return
    from ..unified.budget import samples_on, surface_mesh

    if mesh is None:
        mesh = surface_mesh(model if model is not None else store, store)
    p, f = samples_on(mesh, store, BRICK * store.cell / r / 2.0)
    store.bake_tiles(TileChannel("colour", "bc7", r, "srgb"), p, f, np.full((len(p), 3), 128.0), iters=0)


REACH = 1.7321  # a dab reaches at most this many radii (the square tip's corners)


LINKS = 1 << 17  # places whose neighbours are looked up at a time (BrickSamples.flood)
COVER_BYTES = 1 << 28  # how much of brush strokes' coverage is worked out ahead


class BrickSamples:
    """The paint samples of a set of stores placed by 3x4 matrices (``import_nodes.store_instances``)."""

    _covered: dict = {}  # noqa: RUF012 - replaced, never changed in place: coverage made ahead (``cover``)
    _ahead: list = []  # noqa: RUF012 - replaced, never changed in place: strokes to come (``cover``)
    hold = False  # a cook in batches asks for the same fills and projections every time: none is dropped before its end

    def __init__(self, instances: list, gpu=None, r: int | None = None):
        """``r``: texels a tile side to paint at (``detail``); a store with tiles of another size is laid out again
        at ``r`` and its own tiles are read at the new texels. None keeps each store's own size."""
        from ..simkit.bricks import SimBricks
        from .gpu import gpu as get_gpu

        self.gpu = g = gpu or get_gpu()
        self.parts: list[Part] = []
        self._bricks = []
        want = None if r is None else int(r)
        for store, m in instances:
            m = np.asarray(m, np.float64).reshape(3, 4)
            source = None
            if (want is not None and want != tile_r(store) and store.levels[0].ntiles
                    and "aniso" not in store.tile_channels):  # highlight directions don't resample: kept as is
                source, store = store, relaid(store)
            bi, f = store.tile_layout()
            r = tile_r(store) if want is None or "aniso" in store.tile_channels else want
            n = len(bi) * r * r
            sb = SimBricks(g.dev, [store])
            self._bricks.append(sb)
            L0 = store.levels[0]
            tiles = np.zeros((max(len(bi), 1), 4), np.int32)
            if len(bi):
                tiles[: len(bi), :3] = L0.coord[bi]
                tiles[: len(bi), 3] = f
            par = np.array([*store.origin, store.cell], np.float32)  # float32 origin: fine at prop scale
            out = g.buffer(nbytes=32 * max(n, 1))
            if n:
                g.run("ps_surface", n, sb.info, [g.buffer(tiles), g.buffer(par), out], [r, 0])
            raw = g.read(out, np.float32, (n, 8))
            self.parts.append(Part(store, m, bi, f, r, raw[:, :3].astype(np.float64), raw[:, 4:7].astype(np.float64),
                                   raw[:, 3] > 0.5, out, source))
        P, N, rad = [], [], []
        for pt in self.parts:
            M = pt.matrix
            P.append(pt.p @ M[:, :3].T + M[:, 3])
            nw = pt.n @ M[:, :3].T
            N.append(nw / np.maximum(np.linalg.norm(nw, axis=1, keepdims=True), 1e-12))
            rad.append(np.full(len(pt.p), 0.5 * BRICK * pt.store.cell / pt.r * pt.scale))
        self.positions = np.concatenate(P) if P else np.zeros((0, 3))
        self.normals = np.concatenate(N) if N else np.zeros((0, 3))
        self.radius = np.concatenate(rad) if rad else np.zeros(0)
        self._bakes: dict[str, np.ndarray] = {}
        self._base: dict[str, np.ndarray] | None = None
        self._projected: list[tuple[str, np.ndarray]] = []
        self._balls: tuple[np.ndarray, np.ndarray] | None = None
        self.near: dict[bytes, np.ndarray] = {}  # a stroke's dabs -> the tiles they can touch (TileSamples)
        self._starts: np.ndarray | None = None
        self.kept: dict = {}  # paint layers' strokes as last laid down (paint.replay)
        self.under: dict = {}  # what lay under each filter layer at the last cook (paint.replay)
        self.filtered: dict = {}  # filtered masks: they don't change with a brush stroke (paint.stack)
        self.near_kept: dict = {}  # neighbours of the samples for blur and warp (paint.filters)
        self._floods: dict = {}  # the last few floods
        self._links: tuple | None = None  # which samples are next to each other (flood)
        self.quick: BrickSamples | None = None  # these tiles at fewer texels, for a picture at once (paint.quick)
        self._tree: Any = None
        self.median_radius = float(np.median(self.radius)) if len(self.radius) else 0.0

    def __len__(self) -> int:
        return len(self.positions)

    def heights(self, axis: np.ndarray) -> tuple[float, float]:
        """The object's lowest and highest sample along ``axis`` (a height mask's own range)."""
        h = self.positions @ axis if len(self) else np.zeros(1)
        return float(np.min(h)), float(np.max(h))

    def tile_starts(self) -> np.ndarray:
        """The first sample of every tile, over all parts (a tile's samples are next to each other)."""
        if self._starts is None:
            o = self.offsets()
            self._starts = np.concatenate([o[j] + np.arange(len(pt.bi)) * pt.r * pt.r for j, pt in enumerate(self.parts)]
                                          or [np.zeros(0, np.int64)]).astype(np.int64)
        return self._starts

    def tiles_near(self, dabs: np.ndarray) -> np.ndarray:
        """Numbers (over all parts) of the tiles that dabs [x, y, z, reach] can touch: a ball round each tile."""
        if self._balls is None:
            c, r = [], []
            for pt, p in zip(self.parts, np.split(self.positions, self.offsets()[1:-1]), strict=True):
                q = p.reshape(len(pt.bi), pt.r * pt.r, 3)
                m = q.mean(1) if len(q) else np.zeros((0, 3))
                c.append(m)
                r.append(np.sqrt(((q - m[:, None]) ** 2).sum(2).max(1)) if len(q) else np.zeros(0))
            self._balls = (np.concatenate(c), np.concatenate(r))
        c, r = self._balls
        dabs = np.asarray(dabs, np.float64).reshape(-1, 4)
        if not len(dabs) or not len(c):
            return np.zeros(0, np.int64)
        far = dabs[:, 3:] + r.max() + 1e-6  # only the tiles in the stroke's box are looked at one dab at a time
        near = np.nonzero(((c >= (dabs[:, :3] - far).min(0)) & (c <= (dabs[:, :3] + far).max(0))).all(1))[0]
        c, r, hit = c[near], r[near], np.zeros(len(near), bool)
        for d in dabs:
            hit |= ((c - d[:3]) ** 2).sum(1) <= (r + d[3] + 1e-6) ** 2
        return near[hit]

    def tiles_within(self, tiles: np.ndarray, far: float) -> np.ndarray:
        """``tiles`` and every tile that comes within ``far`` metres of one of them."""
        tiles = np.asarray(tiles, np.int64)
        if far <= 0 or not len(tiles):
            return tiles
        self.tiles_near(np.zeros((0, 4)))  # makes the balls
        assert self._balls is not None
        c, r = self._balls
        from scipy.spatial import cKDTree  # ty: ignore[missing-module-member]

        hit = np.zeros(len(c), bool)
        hit[tiles] = True
        d, _ = cKDTree(c[tiles]).query(c, distance_upper_bound=far + 2.0 * float(r.max()))
        hit |= d <= far + r + float(r[tiles].max()) + 1e-6
        return np.nonzero(hit)[0]

    def nearest(self, p: np.ndarray) -> np.ndarray:
        """The sample nearest each point."""
        from scipy.spatial import cKDTree  # ty: ignore[missing-module-member]

        if self._tree is None:
            self._tree = cKDTree(self.positions)
        return self._tree.query(p, workers=-1)[1]

    def flood(self, point, angle: float, by: str, rows=slice(None)) -> np.ndarray:
        """1 on the samples a fill from ``point`` reaches, else 0. ``by``: ``angle`` walks from sample to sample while
        the surface turns less than ``angle`` degrees between them (a face with its rounded edges, a smooth part),
        ``flat`` also stops where it faces more than ``angle`` from the start, ``connected`` takes the whole piece.
        ``rows``: the samples to answer for."""
        n = len(self)
        if not n:
            return np.zeros(0, np.float32)
        asked = (tuple(np.asarray(point, np.float64).tolist()), float(angle), by)
        kept = self._floods.get(asked)
        if kept is not None:
            return kept[rows].astype(np.float32)
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        tree, N, a, b, dot, of = self.links()
        start = int(tree.query(np.asarray(point, np.float64))[1])
        ok = dot > -0.2  # the other side of a thin wall is never next door
        if by != "connected":
            ok &= dot >= np.cos(np.radians(float(angle)))
        if by == "flat":
            faces = N @ N[start] >= np.cos(np.radians(float(angle)))
            ok &= faces[a] & faces[b]
        g = coo_matrix((np.ones(int(ok.sum()), np.int8), (a[ok], b[ok])), shape=(len(N), len(N)))
        del ok
        _k, label = connected_components(g, directed=False)
        self._floods[asked] = out = (label == label[start])[of]
        self._trim()
        return out[rows].astype(np.float32)

    def links(self) -> tuple:
        """``_neighbours``, looked up once."""
        if self._links is None:
            self._links = self._neighbours()
        return self._links

    def _neighbours(self) -> tuple:
        """What ``flood`` walks: a tree of the places samples lie at, their normals, the pairs (a, b) of places next to
        each other with how far their normals agree, and each sample's place. Made a run of places at a time: all
        pairs at once took over 1 KB a sample."""
        import os
        from concurrent.futures import ThreadPoolExecutor

        from scipy.spatial import cKDTree  # ty: ignore[missing-module-member]

        P, N, n = self.positions, self.normals, len(self)
        # texels of neighbouring facings lie on the same spot: they are one place, or a place's nearest are all itself
        whole = (N * N).sum(1) > 0.25  # (a texel off the surface has no normal: it goes with the nearest place)
        real = np.nonzero(whole)[0]
        grid = 0.5 * float(np.median(self.radius)) + 1e-12
        keys = np.empty((len(real), 4), np.int64)
        for c in range(3):
            keys[:, c] = np.floor(P[real, c] / grid)
        axis = np.abs(N).argmax(1)
        keys[:, 3] = (2 * axis + (N[np.arange(n), axis] < 0))[real]
        if len(real):
            keys -= keys.min(0)
            wide = keys.max(0) + 1
            if np.prod(wide.astype(np.float64)) < 2.0**62:  # one number a place sorts far faster than four
                keys = ((keys[:, 0] * wide[1] + keys[:, 1]) * wide[2] + keys[:, 2]) * wide[3] + keys[:, 3]
        _u, first, spot = np.unique(keys, axis=0, return_index=True, return_inverse=True)
        del _u, keys, axis
        keep = real[first] if len(real) else np.arange(n)
        of = np.empty(n, np.int32)
        of[real] = spot.ravel()
        del first, spot, real
        P, N, R = P[keep], N[keep], self.radius[keep]
        tree, m = cKDTree(P, balanced_tree=False, compact_nodes=False), len(keep)  # (built three times as fast)
        if m and not whole.all():
            of[~whole] = tree.query(self.positions[~whole], workers=-1)[1]
        far = np.zeros(m)  # how far each place's last neighbour is

        def run(lo: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            d, i = tree.query(P[lo:lo + LINKS], k=min(16, m))
            d, i = d.reshape(len(d), -1), i.reshape(len(d), -1)
            far[lo:lo + LINKS] = d[:, -1]
            a = np.repeat(np.arange(lo, lo + len(d)), d.shape[1] - 1)
            b, d = i[:, 1:].ravel(), d[:, 1:].ravel()
            near = d < 5.0 * np.maximum(R[a], R[b])
            # a pair both its ends found is kept once: from the later place only when the earlier did not list it (or
            # is in another run, not worth the wait: a pair may come twice)
            near &= (a < b) | (b < lo) | (d >= far[b])
            a, b = a[near], b[near]
            return a.astype(np.int32), b.astype(np.int32), (N[a] * N[b]).sum(1)

        with ThreadPoolExecutor(min(16, os.cpu_count() or 1)) as pool:
            runs = []
            for got in pool.map(run, range(0, m, LINKS)):
                breathe(stop=False)
                runs.append(got)
        a, b, dot = (np.concatenate([r[k] for r in runs]) if runs else np.zeros(0, t)
                     for k, t in enumerate((np.int32, np.int32, np.float64)))
        return tree, N, a, b, dot, of

    def _trim(self) -> None:
        """Forget all but the last few fills and projections, unless a cook in batches is still asking for them."""
        while not self.hold and len(self._floods) > 4:
            del self._floods[next(iter(self._floods))]
        if not self.hold:
            del self._projected[4:]

    def ours(self) -> bool:
        """Whether an anisotropy channel the stores bring is kept as painting keeps it (a file from elsewhere may
        differ, and a batch without anisotropy writes in the store's own way)."""
        return all(pt.store.tile_channels["aniso"].codec == "f16" for pt in self.parts if "aniso" in pt.store.tile_channels)

    def let_go(self) -> None:
        self.hold = False
        self._trim()

    def offsets(self) -> list[int]:
        return list(np.cumsum([0] + [len(p.p) for p in self.parts]))

    def extent(self) -> float:
        if not len(self):
            return 0.0
        return float(np.max(np.ptp(self.positions, axis=0)))

    def bakes(self, names) -> dict[str, np.ndarray]:
        """The SDF bakes ``names`` (of BAKES) per sample, made on first use: curvature (edge width 1 cm), cavity
        (3 mm creases), AO (24 rays, a fifth of the object's size) and thickness (16 inward rays, 5%)."""
        need = [b for b in names if b not in self._bakes]
        if need and len(self):
            g = self.gpu
            want = sum(1 << BAKES.index(b) for b in need)
            ext = self.extent()
            dirs = g.buffer(hemisphere(24).astype(np.float32))
            outs = []
            for pt, sb in zip(self.parts, self._bricks, strict=True):
                n = len(pt.p)
                out = g.buffer(nbytes=4 * NB0 * max(n, 1))
                u = 1.0 / pt.scale  # local units a metre
                par = np.array([0.01, 0.003, 0.2 * ext, 0.05 * ext, pt.store.cell, 24, 16, u], np.float32)
                if n:
                    g.run("ps_bakes", n, sb.info, [pt.raw, dirs, g.buffer(par), out], [want, 0, NB0])
                outs.append(g.read(out, np.float32, (n, NB0)))
            allb = np.concatenate(outs)
            for b in need:
                self._bakes[b] = allb[:, BAKES.index(b)].astype(np.float64)
        return {b: self._bakes[b] for b in names}

    def coverage(self, dabs) -> np.ndarray:
        """A brush stroke's coverage per sample (paint.slang ``ps_dabs``): dabs [x, y, z, radius, hardness,
        flow, tip, seed] (the last two may be left out: a round tip) in world metres, as ``splatchar.paint.layers.stroke_coverage``."""
        out = np.zeros(len(self))
        at, cov = self.covered(dabs)
        out[at] = cov
        return out

    def covered(self, dabs) -> tuple[np.ndarray, np.ndarray]:
        """(the samples a brush stroke touches, its coverage there): ``coverage`` without the zeros."""
        d = _dab_rows(dabs)
        key = d.tobytes()
        if key not in self._covered:
            at = next((i for i, (k, _d) in enumerate(self._ahead) if k == key), None)
            if at is None:
                return self._cover([d])[0]
            end = at + max(1, COVER_BYTES // (8 * max(len(self), 1)))
            now, self._ahead = self._ahead[at:end], self._ahead[end:]
            self._covered = {}  # the last run of strokes is laid down
            self._covered = {k: c for (k, _d), c in zip(now, self._cover([d for _k, d in now]), strict=True)}
        return self._covered[key]

    def cover(self, strokes: list) -> None:
        """The strokes' dabs ``covered`` will be asked for next, in order: it works out as many as fit ``COVER_BYTES``
        in one go on the GPU."""
        self._ahead = [(d.tobytes(), d) for d in map(_dab_rows, strokes)]
        self._covered = {}

    def _reached(self, d: np.ndarray) -> np.ndarray:
        """The samples of the tiles a stroke's dabs can touch."""
        starts, tiles = self.tile_starts(), self.tiles_near(np.concatenate([d[:, :3], d[:, 3:4] * REACH], 1))
        sizes = np.diff(np.append(starts, len(self)))[tiles]
        return np.repeat(starts[tiles] - (np.cumsum(sizes) - sizes), sizes) + np.arange(int(sizes.sum()))

    def _cover(self, rows: list) -> list[tuple[np.ndarray, np.ndarray]]:
        out = [(np.zeros(0, np.int64), np.zeros(0)) for _ in rows]
        near = {k: at for k, d in enumerate(rows) if len(d) and len(at := self._reached(d))}
        if not near:
            return out
        g = self.gpu
        both = np.unique(np.concatenate(list(near.values()))) if len(near) > 1 else next(iter(near.values()))
        n = len(both)
        smp = np.zeros((n, 8), np.float32)
        smp[:, :3] = self.positions[both]
        pos = g.buffer(smp)
        reach, most = list(near), max(1, (1 << 26) // n)
        for a in range(0, len(reach), most):
            now = reach[a:a + most]
            first = np.cumsum([0] + [len(rows[k]) for k in now])
            dabs, cov = g.buffer(np.concatenate([rows[k] for k in now])), g.buffer(nbytes=4 * n * len(now))
            g.run_all("ps_dabs", n, [([pos, (dabs, 32 * first[i]), (cov, 4 * n * i)], [len(rows[k])])
                                     for i, k in enumerate(now)])
            got = g.read(cov, np.float32, (len(now), n))
            for i, k in enumerate(now):
                on = np.nonzero(got[i])[0]
                out[k] = both[on], got[i][on].astype(np.float64)
        return out

    def project(self, spec: dict, rows=slice(None)) -> np.ndarray:
        """rgba (sRGB colour, alpha) per sample of an image projected from a camera (paint.slang ``ps_project``):
        ``{"image": path, "camera": {"position", "target", "up", "fov"}}`` (metres, fov across the image in
        degrees). Alpha is 0 where the surface faces away or something nearer hides it. The last few are kept."""
        import json
        import os

        img = spec["image"]
        key = None
        if isinstance(img, str) and os.path.isfile(img):
            stt = os.stat(img)
            key = json.dumps([{k: spec[k] for k in sorted(spec) if k != "rgba"}, stt.st_mtime_ns, stt.st_size], default=str)
            for k, v in self._projected:
                if k == key:
                    return v[rows].astype(np.float64)
        out = self._project(spec)
        if key is not None:
            self._projected.insert(0, (key, out))
            self._trim()
        return out[rows].astype(np.float64)

    def _project(self, spec: dict) -> np.ndarray:
        img = read_image(spec["image"])
        h, w = img.shape[:2]
        cam = spec.get("camera", {})
        pos = np.asarray(cam.get("position", (0.0, -1.0, 0.0)), np.float64)
        fw = np.asarray(cam.get("target", (0.0, 0.0, 0.0)), np.float64) - pos
        fw /= max(np.linalg.norm(fw), 1e-12)
        up0 = np.asarray(cam.get("up", (0.0, 0.0, 1.0)), np.float64)
        rt = np.cross(fw, up0)
        if np.linalg.norm(rt) < 1e-9:
            rt = np.cross(fw, [1.0, 0.0, 0.0] if abs(fw[0]) < 0.9 else [0.0, 1.0, 0.0])
        rt /= np.linalg.norm(rt)
        up = np.cross(rt, fw)
        tanx = float(np.tan(np.radians(float(cam.get("fov", 40.0))) / 2.0))
        g = self.gpu
        ib = g.buffer(np.ascontiguousarray(img, np.float32))
        out = []
        for pt, sb in zip(self.parts, self._bricks, strict=True):
            n = len(pt.p)
            inv = np.linalg.inv(pt.matrix[:, :3])
            to_local = np.concatenate([inv, (-inv @ pt.matrix[:, 3])[:, None]], 1)
            par = np.concatenate([pos, [1.0], rt, [tanx], up, [h / w], fw, [pt.store.cell], pt.matrix.ravel(),
                                  to_local.ravel()]).astype(np.float32)
            o = g.buffer(nbytes=16 * max(n, 1))
            if n:
                g.run("ps_project", n, sb.info, [pt.raw, g.buffer(par), ib, o], [w, h, 0])
            out.append(g.read(o, np.float32, (n, 4)))
        return np.concatenate(out) if out else np.zeros((0, 4), np.float32)

    # -- tiles in and out ------------------------------------------------------------------------------------------
    def base(self) -> dict[str, np.ndarray]:
        """The stack's bottom: the stores' own tiles (colour, roughness + metal, normals, anisotropy), else
        mid grey, roughness 0.5, the field normal. Albedo in linear ACEScg as splatchar keeps it. Read once."""
        if self._base is None:
            self._base = {c: np.asarray(v, np.float32) for c, v in self._read_base().items()}  # (what the GPU reads)
        return dict(self._base)

    def _read_base(self) -> dict[str, np.ndarray]:
        from splatchar.paint.colors import srgb_to_acescg

        cols, rough, metal, nrm, tan, an, emi, msk = [], [], [], [], [], [], [], []
        for pt, nw in zip(self.parts, np.split(self.normals, self.offsets()[1:-1]), strict=True):
            st, k = pt.store, len(pt.p)
            if pt.source is not None:  # laid out again at another texel size: read the source's tiles there
                c, rm, nt, e, mk = _resampled(pt, nw)
                cols.append(srgb_to_acescg(c / 255.0) if c is not None else
                            np.full((k, 3), srgb_to_acescg([[0.5] * 3])[0]))
                rough.append(rm[:, 0] / 255.0 if rm is not None else np.full(k, 0.5))
                metal.append(rm[:, 1] / 255.0 if rm is not None else np.zeros(k))
                nrm.append(nt if nt is not None else nw)
                tan.append(_default_tangent(nw))
                an.append(np.zeros(k))
                emi.append(e if e is not None else np.zeros((k, 3)))
                msk.append(mk if mk is not None else np.tile([1.0, 1.0, 0.0], (k, 1)))
                continue
            e = _texels(st, "emission", k)
            emi.append(e if e is not None else np.zeros((k, 3)))
            mk = _texels(st, "openpbr_mask", k)
            msk.append(mk if mk is not None else np.tile([1.0, 1.0, 0.0], (k, 1)))
            c = _texels(st, "colour", k)
            cols.append(srgb_to_acescg(c / 255.0) if c is not None else np.full((k, 3), srgb_to_acescg([[0.5] * 3])[0]))
            rm = _texels(st, "roughmetal", k)
            rough.append(rm[:, 0] / 255.0 if rm is not None else np.full(k, 0.5))
            metal.append(rm[:, 1] / 255.0 if rm is not None else np.zeros(k))
            nt = _texels(st, "normal", k)
            nrm.append(_normal_from_tiles(st, nt, pt, nw) if nt is not None else nw)
            at = _texels(st, "aniso", k)
            if at is None:  # a steady direction, so anisotropy painted without a tangent has no facing seams
                tan.append(_default_tangent(nw))
                an.append(np.zeros(k))
            else:
                t, a = _aniso_from_tiles(at, pt, nw)
                tan.append(t)
                an.append(a)
        cat = (lambda x: np.concatenate(x)) if self.parts else (lambda x: np.zeros(0))
        mk = cat(msk).reshape(-1, 3) if self.parts else np.zeros((0, 3))
        return {"albedo": cat(cols), "roughness": cat(rough), "specular": np.full(len(self), 0.5),
                "metal": cat(metal), "normal": cat(nrm), "anisotropy": cat(an), "tangent": cat(tan),
                "emission": cat(emi).reshape(-1, 3) if self.parts else np.zeros((0, 3)),
                "height": mk[:, 2].copy(), "opacity": mk[:, 0].copy(), "coat": mk[:, 1].copy()}

    def write(self, ch: dict[str, np.ndarray]) -> list:
        """Copies of the stores with the stack's result as their tiles: colour (BC7 sRGB), roughness + metal
        (BC5), normals (BC5, the facing's axes) and, where anything is anisotropic, ``aniso`` (f16: the doubled
        angle of the highlight's tangent times the anisotropy, in the facing's in-tile axes)."""
        out = []
        o = self.offsets()
        for j, pt in enumerate(self.parts):
            st = _copy_store(pt.store)
            if len(pt.bi):
                for tc, v in _stored(pt, pt.f, {c: x[o[j]:o[j + 1]] for c, x in ch.items()}):
                    have = st.tile_channels.get(tc.name)
                    if have is not None and (have.codec, have.r, have.encoding) != (tc.codec, tc.r, tc.encoding):
                        _drop_channel(st, tc.name)  # a different codec or frame: the paint result replaces it whole
                    st.put_texels(tc, pt.bi, pt.f, v)
            out.append(st)
        return out

    def patch(self, stores: list, tiles: np.ndarray, ch: dict[str, np.ndarray]) -> list | None:
        """``stores`` (an earlier ``write``'s) with the stack's result ``ch`` for the samples of the tiles ``tiles``
        only (sorted numbers over all parts); None when a channel they don't have is needed now."""
        out = []
        t0 = n0 = 0
        for pt, was in zip(self.parts, stores, strict=True):
            ti = tiles[(tiles >= t0) & (tiles < t0 + len(pt.bi))] - t0
            t0 += len(pt.bi)
            if not len(ti):
                out.append(was)
                continue
            k = len(ti) * pt.r * pt.r
            st = _copy_store(was)
            put = dict((tc.name, v) for tc, v in _stored(pt, pt.f[ti], {c: x[n0:n0 + k] for c, x in ch.items()},
                                                         set(st.tile_channels)))
            n0 += k
            if not set(put) <= set(st.tile_channels):
                return None
            for name, v in put.items():
                st.patch_texels(name, ti, v)
            out.append(st)
        return out


class Batches:
    """A whole stack's result, stored batch after batch: the tiles of the samples, a run at a time, encoded as they come.
    ``stores()`` then gives what ``write`` of everything at once does, byte for byte."""

    def __init__(self, samples: BrickSamples):
        self.s = samples
        self.new = threading.Lock()  # batches are stored on several threads
        self.got: list[dict] = [{} for _ in samples.parts]  # channel -> [tile channel, blocks, asked for]

    def add(self, part: int, a: int, b: int, ch: dict[str, np.ndarray]) -> None:
        """The stack's result ``ch`` on tiles ``a`` to ``b`` of part ``part``."""
        pt = self.s.parts[part]
        for tc, v, asked in _stored(pt, pt.f[a:b], ch, every=True):
            plain = np.asarray(tc.default, np.float32)[:3]
            if not asked and not (v != plain).any():
                continue  # as the channel is where nothing was painted
            blocks = pt.store.encode_texels(tc, v)
            with self.new:
                at: list | None = self.got[part].get(tc.name)
                if at is None:
                    blank = pt.store.encode_texels(tc, np.broadcast_to(plain, (1, pt.r * pt.r, 3)))
                    at = self.got[part][tc.name] = [tc, np.repeat(blank, len(pt.bi), 0), False]
                at[0] = tc if asked == 2 else at[0]
                at[2] = at[2] or bool(asked)
            at[1][a:b] = blocks

    def stores(self) -> list:
        out = []
        for pt, got in zip(self.s.parts, self.got, strict=True):
            st = _copy_store(pt.store)
            put = []
            for tc, blocks, asked in got.values():
                if not asked:
                    continue
                have = st.tile_channels.get(tc.name)
                if have is not None and (have.codec, have.r, have.encoding) != (tc.codec, tc.r, tc.encoding):
                    _drop_channel(st, tc.name)
                put.append((tc, blocks))
            st.put_all_blocks(put, step=breathe)
            out.append(st)
        return out


class TileSamples(BrickSamples):
    """The samples of some tiles of a BrickSamples (a brush stroke's), for the stack to run on those alone. What the
    whole object decides (texel size, height range, SDF bakes, projections) comes from the whole object."""

    def __init__(self, whole: BrickSamples, tiles):
        """``tiles``: sorted tile numbers, or a slice of samples that holds whole tiles (a batch: nothing is copied)."""
        self.whole, self.gpu = whole, whole.gpu
        self.median_radius = whole.median_radius
        if isinstance(tiles, slice):
            self.index = ix = tiles
            a, b = np.searchsorted(whole.tile_starts(), [ix.start, ix.stop])
            self._tiles = np.arange(a, b)
            self.positions, self.normals, self.radius = whole.positions[ix], whole.normals[ix], whole.radius[ix]
            return
        self._tiles = np.asarray(tiles, np.int64)
        size = np.concatenate([np.full(len(pt.bi), pt.r * pt.r) for pt in whole.parts])[tiles]
        first = whole.tile_starts()[tiles]
        at = np.cumsum(size) - size
        self.index = ix = np.repeat(first - at, size) + np.arange(int(size.sum()))
        self.positions, self.normals, self.radius = whole.positions[ix], whole.normals[ix], whole.radius[ix]

    def _reached(self, d):
        """As for the whole object, found once for all of a cook's batches."""
        key, near = d.tobytes(), self.whole.near
        if key not in near:
            if len(near) >= 4096:
                near.clear()
            near[key] = self.whole.tiles_near(np.concatenate([d[:, :3], d[:, 3:4] * REACH], 1))
        got = near[key]
        lo, hi = np.searchsorted(got, [self._tiles[0], self._tiles[-1] + 1]) if len(self._tiles) else (0, 0)
        mine = np.searchsorted(self._tiles, got[lo:hi])
        mine = mine[self._tiles[mine] == got[lo:hi]] if len(mine) else mine
        if not len(mine):
            return np.zeros(0, np.int64)
        starts = np.append(self.whole.tile_starts(), len(self.whole))
        size = (starts[self._tiles + 1] - starts[self._tiles])
        first = (np.cumsum(size) - size)[mine]
        size = size[mine]
        return np.repeat(first - (np.cumsum(size) - size), size) + np.arange(int(size.sum()))

    def heights(self, axis):
        return self.whole.heights(axis)

    def extent(self) -> float:
        return self.whole.extent()

    def bakes(self, names):
        return {k: v[self.index] for k, v in self.whole.bakes(names).items()}

    def flood(self, point, angle, by, rows=slice(None)):
        return self.whole.flood(point, angle, by, self.index)[rows]

    def project(self, spec, rows=slice(None)):
        return self.whole.project(spec, self.index)[rows]

    def base(self):
        return {k: v[self.index] for k, v in self.whole.base().items()}


def _stored(pt: Part, f: np.ndarray, ch: dict[str, np.ndarray], keep=(), every: bool = False) -> list:
    """(tile channel, stored texels (t, r*r, 3)) of the stack's result on the tiles of a part whose facings are ``f``.
    The channels not every surface needs come only where painted, in the part's own store or in ``keep``; with ``every``
    all come, each with whether it was asked for."""
    from splatchar.paint.colors import acescg_to_srgb

    r2 = pt.r * pt.r
    t, k = len(f), len(f) * r2
    has = set(pt.store.tile_channels) | set(keep)
    Minv = np.linalg.inv(pt.matrix[:, :3])
    col = np.clip(acescg_to_srgb(ch["albedo"]), 0, 1) * 255.0
    rm = np.zeros((k, 3))
    rm[:, 0] = np.clip(ch["roughness"], 0, 1) * 255.0
    rm[:, 1] = np.clip(ch["metal"], 0, 1) * 255.0
    nl = ch["normal"] @ Minv.T  # world normal -> local (similarity: the same as the inverse transpose)
    nl /= np.maximum(np.linalg.norm(nl, axis=1, keepdims=True), 1e-12)
    ff = np.repeat(f, r2)
    ax = ff // 2
    rr = np.arange(k)
    uv = np.array(AXES)[ax]
    sgn = np.where(ff % 2 == 0, 1.0, -1.0)
    nv = np.stack([nl[rr, uv[:, 0]], nl[rr, uv[:, 1]], sgn * nl[rr, ax]], 1)
    nv = (np.clip(nv, -1, 1) + 1.0) * 127.5
    put: list[tuple] = [
        (TileChannel("colour", "bc7", pt.r, "srgb"), col),
        (TileChannel("roughmetal", "bc5", pt.r, "linear"), rm),
        (TileChannel("normal", "bc5", pt.r, "normal-axis", (128.0, 128.0, 255.0)), nv)]
    ask = [2, 2, 2]  # 2: painted (or a channel every surface has), 1: only there already, 0: neither
    an = np.clip(ch["anisotropy"], 0, 1)
    is_an = an.max(initial=0.0) > 1e-3
    if is_an or "aniso" in has or every:  # zeros where painted back to isotropic
        tl = ch["tangent"] @ Minv.T
        a = np.arctan2(tl[rr, uv[:, 1]], tl[rr, uv[:, 0]])
        av = np.stack([np.cos(2 * a) * an, np.sin(2 * a) * an, np.zeros(k)], 1) + 0.0  # (no -0: it has other bytes)
        put.append((pt.store.tile_channels.get("aniso") if not is_an and "aniso" in pt.store.tile_channels
                    else TileChannel("aniso", "f16", pt.r, "physical", (0.0, 0.0, 0.0)), av))
        ask.append(2 if is_an else int("aniso" in has))
    # OpenPBR inputs the base tiles don't carry (orrunrender.field_tiles.PHYSICAL), only where painted or
    # already there: emission (linear, the renderer's units) and openpbr_mask (opacity, coat weight, mm)
    em = np.maximum(np.asarray(ch["emission"], np.float64).reshape(k, 3), 0.0) + 0.0
    is_em = em.max(initial=0.0) > 1e-6
    if is_em or "emission" in has or every:
        put.append((TileChannel("emission", "f16", pt.r, "physical", (0.0, 0.0, 0.0)), em))
        ask.append(2 if is_em else int("emission" in has))
    mk = np.stack([np.clip(ch["opacity"], 0, 1), np.clip(ch["coat"], 0, 1), np.asarray(ch["height"], np.float64)], 1) + 0.0
    is_mk = np.abs(mk - [1.0, 1.0, 0.0]).max(initial=0.0) > 1e-4
    if is_mk or "openpbr_mask" in has or every:
        put.append((TileChannel("openpbr_mask", "f16", pt.r, "physical", (1.0, 1.0, 0.0)), mk))
        ask.append(2 if is_mk else int("openpbr_mask" in has))
    out = [(tc, np.asarray(v, np.float32).reshape(t, r2, 3)) for tc, v in put]
    return [(*x, q) for x, q in zip(out, ask, strict=True)] if every else out


def read_image(src) -> np.ndarray:
    """An image as (h, w, 4) float 0..1 (sRGB as stored, alpha 1 where it has none): a path (Qt reads it; pillow is
    not a core dependency) or an array."""
    if not isinstance(src, (str, bytes)) and not hasattr(src, "__fspath__"):
        a = np.asarray(src, np.float64)
        a = a[..., None] if a.ndim == 2 else a
        if a.max(initial=0.0) > 1.0:
            a = a / 255.0
        if a.shape[2] == 1:
            a = np.repeat(a, 3, 2)
        if a.shape[2] == 3:
            a = np.concatenate([a, np.ones(a.shape[:2] + (1,))], 2)
        return a[..., :4]
    import os

    from PySide6.QtGui import QImage

    q = QImage(os.fspath(src))
    if q.isNull():
        raise ValueError(f"can't read the image {os.fspath(src)!r}")
    q = q.convertToFormat(QImage.Format.Format_RGBA8888)
    w, h = q.width(), q.height()
    buf = np.frombuffer(q.constBits(), np.uint8, count=q.bytesPerLine() * h).reshape(h, q.bytesPerLine())
    return buf[:, : 4 * w].reshape(h, w, 4).astype(np.float64) / 255.0


def relaid(store):
    """A copy of ``store`` with the same tile layout (bricks and facings) and no tile channels: paint writes its
    channels at a new texel size."""
    st = _copy_store(store)
    st.tile_channels = {}
    for L in st.levels:
        L.tiles = {}
        L._decoded = {}
    return st


def _resampled(pt: Part, nw: np.ndarray):
    """The source store's colour, roughness + metal, world normals, emission and OpenPBR mask at a relaid part's
    texels (read through the store's own tile filter), each None where the source has none."""
    src, P, n = pt.source, pt.p, pt.n

    def has(name):
        return name in src.tile_channels and name in src.levels[0].tiles

    def get(name):
        if not has(name):
            return None
        v = np.asarray(src.sample(name, P, n), np.float64)
        tc = src.tile_channels[name]
        return tc.physical(v) if tc.scale is not None else v

    nt = None
    if has("normal"):
        from ..unified.texture_export import decode_normals

        nl = decode_normals(src, src.sample("normal", P, n), n)
        nt = nl @ pt.matrix[:, :3].T
        nt /= np.maximum(np.linalg.norm(nt, axis=1, keepdims=True), 1e-12)
    return get("colour"), get("roughmetal"), nt, get("emission"), get("openpbr_mask")


def _texels(store, name: str, k: int) -> np.ndarray | None:
    if name not in store.tile_channels or name not in store.levels[0].tiles:
        return None
    _bi, _f, img = store.tile_texels(name)
    v = store.tile_channels[name].physical(img) if store.tile_channels[name].scale is not None else img
    return np.asarray(v, np.float64).reshape(-1, 3)[:k]


def _normal_from_tiles(st, nt: np.ndarray, pt: Part, nw: np.ndarray) -> np.ndarray:
    """Normal tiles (0..255) -> world normals: the facing's own axes ("normal-axis") or the facing frame about the
    field normal ("normal"), z rebuilt from x and y (BC5)."""
    x = nt[:, 0] / 127.5 - 1.0
    y = nt[:, 1] / 127.5 - 1.0
    z = np.sqrt(np.maximum(1.0 - x * x - y * y, 0.0))
    ff = np.repeat(pt.f, pt.r * pt.r)
    k = len(ff)
    rr = np.arange(k)
    M = pt.matrix[:, :3]
    if st.tile_channels["normal"].encoding == "normal-axis":
        uv = np.array(AXES)[ff // 2]
        nl = np.zeros((k, 3))
        nl[rr, uv[:, 0]] = x
        nl[rr, uv[:, 1]] = y
        nl[rr, ff // 2] = np.where(ff % 2 == 0, 1.0, -1.0) * z
        out = nl @ M.T
    else:
        n = nw
        e = np.eye(3)[np.where(ff // 2 == 0, 1, 0)] @ M.T  # the facing's first in-plane axis, in world
        tf = e - (e * n).sum(1, keepdims=True) * n
        tf /= np.maximum(np.linalg.norm(tf, axis=1, keepdims=True), 1e-30)
        bf = np.cross(n, tf)
        out = x[:, None] * tf + y[:, None] * bf + z[:, None] * n
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def _default_tangent(n: np.ndarray) -> np.ndarray:
    """World x projected on the surface (world y where the normal is near x): smooth over the facings."""
    ax = np.where((np.abs(n[:, 0]) > 0.9)[:, None], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0])
    t = ax - (ax * n).sum(1, keepdims=True) * n
    return t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)


def _aniso_from_tiles(at: np.ndarray, pt: Part, nw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``aniso`` tiles -> world tangent and anisotropy (orrunrender.recipe.tension_axis's lift, in world)."""
    a = np.minimum(np.hypot(at[:, 0], at[:, 1]), 1.0)
    ang = 0.5 * np.arctan2(at[:, 1], at[:, 0])
    ff = np.repeat(pt.f, pt.r * pt.r)
    rr = np.arange(len(ff))
    uv = np.array(AXES)[ff // 2]
    v = np.zeros((len(ff), 3))
    v[rr, uv[:, 0]] = np.cos(ang)
    v[rr, uv[:, 1]] = np.sin(ang)
    nl = nw @ np.linalg.inv(pt.matrix[:, :3]).T  # lift along the facing axis onto the surface (local)
    ax = ff // 2
    na = nl[rr, ax]
    v[rr, ax] = -(v * nl).sum(1) / np.where(np.abs(na) < 1e-6, 1e-6, na)
    t = v @ pt.matrix[:, :3].T
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    return np.where((a < 1e-3)[:, None], _default_tangent(nw), t), a  # isotropic texels carry no direction


def _copy_store(st):
    """A store sharing its shape arrays but with its own tile channels and level-0 tile dict (paint replaces those
    and nothing else, so the input store stays as it was)."""
    import copy

    out = copy.copy(st)
    out.tile_channels = dict(st.tile_channels)
    out.levels = [copy.copy(L) for L in st.levels]
    for L in out.levels:
        L.tiles = dict(L.tiles)
        L._decoded = dict(getattr(L, "_decoded", {}))
    return out


def _drop_channel(st, name: str) -> None:
    st.tile_channels.pop(name, None)
    for L in st.levels:
        L.tiles.pop(name, None)


__all__ = ["BAKES", "DIRS", "BrickSamples", "Part", "TileSamples", "ensure_layout", "hemisphere", "relaid", "tile_r"]
