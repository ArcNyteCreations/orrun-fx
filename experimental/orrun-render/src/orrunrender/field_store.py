"""FR3: read a U1 brick store (an ``orrunfx.stream/1`` folder of kind ``bricks``) with numpy alone.

The U1 store (``orrunfx.unified.bricks``, contract in ``docs/handoff/notes/renderer-field.md``) writes one object as
raw little-endian arrays plus ``meta.json``. :func:`open_store` maps them into the renderer's own forms
(:class:`field.BrickSet` per store, :class:`field_tiles.TileChannel` per tile channel) without importing Orrastra,
so a scene can be rendered from a store on a machine that only has Orrastra Render.

What a store holds and how it is read:

- **Levels** ``L{l}.coord.i32`` / ``key.u64`` / ``sdf.u8``; the dense top's box (meta ``top0``, ``top``) clamps
  corners past it. **Sharp edges** ``L0.edge_cell.u32`` / ``L0.edge_planes.u8``: inside those cells the distance
  is the max (convex) or min (concave) of up to three planes, or both at a saddle corner, instead of trilinear
  (``field.edge_distance``).
- **Tiles** ``L{l}.facing.u8``, ``tile_first.u32`` and one block file per channel (``.bc7`` / ``.bc5`` / ``.bc4``).
  The renderer shades ``colour``, ``roughmetal``, ``occlusion`` and ``normal``; other channels are kept, unread.
- **Edit layers** (``layers/NN-name``, meta ``layers``): shape ops union, subtract, intersect, replace and offset
  (hard or smooth blend, opacity), applied in order by :meth:`Store.distance` exactly as U1 reads them, and baked
  into new bricks by :meth:`Store.flatten` for the GPU. Paint layers (tile edits) are not read: resolve the store
  with U1's ``resolve()`` first. An op this reader does not know is refused, never skipped.
- **Instances** ``instances.f32`` (m, 12: 3x4 local-to-world) and ``instances.ref.u32`` into meta ``refs``
  (sub-stores ``refs/NN``). A store with only instances is an assembly (a prop of several meshes, a forest).

:meth:`Store.distance`, :meth:`Store.normal` and :meth:`Store.read` are the CPU reference the golden store
(``tests/data/unified/golden-bricks``, written by U1's ``budget --golden``) checks; :meth:`Store.field_instances`
gives what ``Scene.add_field`` takes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from . import field as F
from . import field_tiles as FT

FORMAT = "orrunfx.stream/1"
KIND = "bricks"
VERSION = 3  # the newest store version this reader knows (3: saddle-corner edge records; 2: hero instances, bc6h/f16 tiles)
SHAPE_OPS = ("union", "subtract", "intersect", "replace", "offset")
KEEP = 1.8  # U1 keeps a brick below the top when a corner is within this many cells of the surface
_BC_BYTES = {"bc7": 16, "bc5": 16, "bc4": 8, "bc6h": 16, "f16": 96, "r32f": 64}  # FR6: skin, recipe
_DT = {"u8": "<u1", "u16": "<u2", "f16": "<f2", "f32": "<f4"}


@dataclass
class Layer:
    name: str
    op: str
    store: Store | None  # None for a paint layer (tile edits; not read here)
    blend: str = "hard"
    radius: float = 0.0
    opacity: float = 1.0
    enabled: bool = True


@dataclass
class Store:
    """One U1 brick store: its own bricks (``bricks``, None for an assembly), edit layers, and instances of other
    stores (``refs`` placed by ``inst_xf``, (m, 3, 4) local-to-world)."""

    name: str
    bricks: F.BrickSet | None
    meta: dict
    layers: list[Layer] = field(default_factory=list)
    refs: list[Store] = field(default_factory=list)
    inst_ref: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    inst_xf: np.ndarray = field(default_factory=lambda: np.zeros((0, 3, 4)))
    folder: Path | None = None
    # version 2 hero instances (C1): priority 0 = plain; above 0 the instance blends over what lies below it inside
    # its cover box (lo xyz, hi xyz in the referenced store's frame) with w = smoothstep(inside / band)
    inst_priority: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    inst_cover: np.ndarray = field(default_factory=lambda: np.zeros((0, 6)))
    inst_band: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def heroes(self) -> np.ndarray:
        """Hero instance numbers, lowest priority first (the order they apply in)."""
        if not len(self.inst_priority):
            return np.zeros(0, np.int64)
        h = np.nonzero(self.inst_priority > 0)[0]
        return h[np.argsort(self.inst_priority[h], kind="stable")]

    def hero_weight(self, p: np.ndarray, i: int) -> np.ndarray:
        """w of hero instance ``i`` at world points: smoothstep(clamp(inside / band, 0, 1)), inside = the local
        point's distance to the cover box's nearest face (0 outside)."""
        lp, _s, _A = self._local(np.asarray(p, np.float64).reshape(-1, 3), np.full(len(p), i, np.int64))
        lo, hi = self.inst_cover[i, :3], self.inst_cover[i, 3:]
        inside = np.minimum((lp - lo).min(1), (hi - lp).min(1))
        x = np.clip(inside / max(float(self.inst_band[i]), 1e-30), 0.0, 1.0)
        return x * x * (3.0 - 2.0 * x)

    # -- shape ---------------------------------------------------------------------------------------------------
    def far(self) -> float:
        """The distance a sparse store reads where it has no bricks (the band's edge at its top level)."""
        bs = self.bricks
        return float(bs.band * bs.cell_at(bs.top)) if bs is not None and bs.levels else 0.0

    def far_assembly(self) -> float:
        return max([r.far() for r in self.refs] + [0.0])

    def own_distance(self, p: np.ndarray, level: int = 0) -> np.ndarray:
        """This store's bricks with its shape layers applied (no instances); inf for an assembly."""
        p = np.asarray(p, np.float64).reshape(-1, 3)
        bs = self.bricks
        if bs is None or not bs.levels:
            return np.full(len(p), np.inf)
        d = bs.sample(p, min(level, bs.top))
        for ly in self.layers:
            if not ly.enabled or ly.op == "paint":
                continue
            ls = ly.store.bricks
            if ly.op == "offset":  # a signed displacement; nothing where the layer has no bricks
                e = _sample_absent(ls, p, min(level, ls.top), 0.0)
            else:
                e = ls.sample(p, min(level, ls.top))
            d = _combine(ly, d, e, lambda: _present(ls, p, level))
        return d

    def _pairs(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(point, instance) pairs whose point is within the instance's bounding sphere plus its band (U1's rule)."""
        m = len(self.inst_ref)
        if not m or not len(p):
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        cen = np.zeros((m, 3))
        rad = np.zeros(m)
        for ri, ref in enumerate(self.refs):
            sel = np.nonzero(self.inst_ref == ri)[0]
            if not len(sel):
                continue
            lo, hi = ref.bounds()
            xf = self.inst_xf[sel]
            cen[sel] = np.einsum("mij,j->mi", xf[:, :, :3], (lo + hi) / 2) + xf[:, :, 3]
            s = np.linalg.norm(xf[:, :, :3], ord=2, axis=(1, 2))
            rad[sel] = s * (np.linalg.norm(hi - lo) / 2 + ref.far())
        pts, insts = [], []
        for i in range(m):  # instances are few here; a forest goes to the GPU, not this reference
            k = np.nonzero(np.linalg.norm(p - cen[i], axis=1) <= rad[i])[0]
            pts.append(k)
            insts.append(np.full(len(k), i, np.int64))
        return np.concatenate(pts), np.concatenate(insts)

    def _local(self, p: np.ndarray, inst: np.ndarray):
        xf = self.inst_xf[inst]
        A, t = xf[:, :, :3], xf[:, :, 3]
        lp = np.einsum("mij,mj->mi", np.linalg.inv(A), p - t)
        smin = np.linalg.svd(A, compute_uv=False)[:, -1]
        return lp, smin, A

    def distance(self, p: np.ndarray, level: int = 0, nearest: bool = False):
        """Signed distance at world points (m, 3): own bricks with layers, and the nearest instance (U1's
        ``sample_sdf``; an instance's distance is scaled by its transform's smallest singular value). With
        ``nearest``, also which surface is nearest (-1 this store, else the instance number)."""
        p = np.asarray(p, np.float64).reshape(-1, 3)
        d, who = self._plain(p, level)
        for i in self.heroes():
            w = self.hero_weight(p, i)
            k = np.nonzero(w > 0)[0]
            if not len(k):
                continue
            lp, smin, _A = self._local(p[k], np.full(len(k), i, np.int64))
            e = self.refs[int(self.inst_ref[i])].distance(lp, level) * smin
            d[k] = d[k] + w[k] * (e - d[k])
            who[k[w[k] >= 0.5]] = i  # single-surface picks (material) switch to the hero at w >= 0.5
        return (d, who) if nearest else d

    def _plain(self, p: np.ndarray, level: int):
        """Own bricks and the nearest plain instance (the union below the heroes), and which surface it is."""
        d = self.own_distance(p, level)
        who = np.full(len(p), -1, np.int64)
        pt, inst = self._pairs(p)
        if len(self.inst_priority):  # heroes don't take part in the nearest-surface union; they blend after it
            keep = self.inst_priority[inst] == 0
            pt, inst = pt[keep], inst[keep]
        if len(pt):
            lp, smin, _A = self._local(p[pt], inst)
            e = np.empty(len(pt))
            for ri, ref in enumerate(self.refs):
                sel = np.nonzero(self.inst_ref[inst] == ri)[0]
                if len(sel):
                    e[sel] = ref.distance(lp[sel], level) * smin[sel]
            order = np.argsort(e, kind="stable")
            first = np.unique(pt[order], return_index=True)[1]
            bp, be, bi = pt[order][first], e[order][first], inst[order][first]
            closer = be < d[bp]
            d[bp[closer]] = be[closer]
            who[bp[closer]] = bi[closer]
        if self.bricks is None and not self.layers:
            d = np.where(np.isfinite(d), d, self.far_assembly())
        return d, who

    def finest_cell(self) -> float:
        cells = [self.bricks.cell] if self.bricks is not None else []
        cells += [r.finest_cell() for r in self.refs]
        return min(cells) if cells else 1.0

    def normal(self, p: np.ndarray, level: int = 0, h: float | None = None) -> np.ndarray:
        """Unit central-difference gradient of :meth:`distance` (step ``h``, default half the finest cell)."""
        p = np.asarray(p, np.float64).reshape(-1, 3)
        h = 0.5 * self.finest_cell() if h is None else h
        g = np.stack([self.distance(p + e, level) - self.distance(p - e, level) for e in np.eye(3) * h], 1)
        return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-30)

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Local box of the level-0 bricks and the instances' world boxes (U1's ``bounds``)."""
        los, his = [], []
        bs = self.bricks
        if bs is not None and bs.levels and len(bs.levels[0]):
            side = F.BRICK * bs.cell
            c = bs.levels[0].coord.astype(np.int64)
            los.append(bs.origin + c.min(0) * side)
            his.append(bs.origin + (c.max(0) + 1) * side)
        for ri, ref in enumerate(self.refs):
            sel = self.inst_ref == ri
            if not sel.any():
                continue
            lo, hi = ref.bounds()
            box = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            xf = self.inst_xf[sel]
            w = np.einsum("mij,kj->mki", xf[:, :, :3], box) + xf[:, None, :, 3]
            los.append(w.reshape(-1, 3).min(0))
            his.append(w.reshape(-1, 3).max(0))
        if not los:
            return np.zeros(3), np.zeros(3)
        return np.min(los, 0), np.max(his, 0)

    # -- tiles ---------------------------------------------------------------------------------------------------
    def read(self, name: str, p: np.ndarray, n: np.ndarray | None = None, level: int = 0) -> np.ndarray:
        """Tile channel ``name`` at world points, from the nearest surface (U1's ``sample``), as the store's raw
        values: 0..255 per component (sRGB-encoded colour; normals as facing-frame vectors, (v + 1) * 127.5). ``n``: world
        normals (default :meth:`normal`). Read order: own brick and facing, the nearest of 26 neighbours, the
        same for the second facing, the next coarser level, the channel's default."""
        p = np.asarray(p, np.float64).reshape(-1, 3)
        n = self.normal(p, level) if n is None else np.asarray(n, np.float64).reshape(-1, 3)
        _d, who = self.distance(p, level, nearest=True)
        own = who < 0
        ch = self.channel(name)
        width = 3 if ch is None or ch.encoding in FT.NORMALS else ch.width
        out = np.zeros((len(p), width))
        dv = np.zeros(width) if ch is None else np.asarray(ch.default, np.float64)[:width]
        if own.any():
            if self.bricks is None:
                out[own] = dv
            else:
                if any(ly.enabled and ly.op not in SHAPE_OPS for ly in self.layers):
                    raise ValueError(f"store {self.name!r} has paint layers: resolve() it with Orrastra first")
                out[own] = read_tiles(self.bricks, name, p[own], n[own], level)
        heroes = self.heroes()
        below = who
        if len(heroes):  # what lies below the heroes: the nearest plain surface (own or a plain instance)
            _d, below = self._plain(p, level)
            own = below < 0
            if own.any():
                out[own] = dv if self.bricks is None else read_tiles(self.bricks, name, p[own], n[own], level)
        for ri, ref in enumerate(self.refs):
            sel = np.nonzero(~own & (self.inst_ref[np.maximum(below, 0)] == ri))[0]
            if len(sel):
                lp, _s, A = self._local(p[sel], below[sel])
                out[sel] = ref.read(name, lp, np.einsum("mji,mj->mi", A, n[sel]), level)
        for i in heroes:  # tile channels blend by w like the distance (C1, docs/UNIFIED_FIELD.md version 2)
            w = self.hero_weight(p, i)
            k = np.nonzero(w > 0)[0]
            if len(k):
                lp, _s, A = self._local(p[k], np.full(len(k), i, np.int64))
                hv = self.refs[int(self.inst_ref[i])].read(name, lp, np.einsum("mji,mj->mi", A, n[k]), level)
                out[k] = out[k] + w[k, None] * (hv - out[k])
        return out

    def channel(self, name: str):
        ch = self.bricks.channels.get(name) if self.bricks is not None else None
        for ref in self.refs:
            ch = ch or ref.channel(name)
        return ch

    # -- for the renderer ------------------------------------------------------------------------------------
    def flatten(self) -> Store:
        """This store with its shape layers baked into its bricks (U1's ``resolve`` for shape): every level's
        bricks are the store's and its layers', resampled through the layers and kept by U1's rule (a corner
        within 1.8 cells of the surface; the top stays dense). Tiles stay with the bricks they belong to.
        Sharp-edge cells whose corners and centre the layers do not change are kept; the rest are dropped (the
        layers' own edges come from their bricks). Instances are flattened recursively."""
        refs = [r.flatten() for r in self.refs]
        live = [ly for ly in self.layers if ly.enabled]
        if any(ly.op not in SHAPE_OPS for ly in live):
            raise ValueError(f"store {self.name!r} has paint layers: resolve() it with Orrastra first")
        if self.bricks is None or not live:
            return Store(self.name, self.bricks, self.meta, [], refs, self.inst_ref, self.inst_xf, self.folder,
                         self.inst_priority, self.inst_cover, self.inst_band)
        return Store(self.name, _flatten(self, live), self.meta, [], refs, self.inst_ref, self.inst_xf, self.folder,
                     self.inst_priority, self.inst_cover, self.inst_band)

    def field_instances(self, matrix=None) -> list[tuple[str, F.BrickSet, np.ndarray]]:
        """(name, brick set, 3x4 local-to-world) for every object this store places, layers flattened, for
        ``Scene.add_field``; ``matrix`` places the whole store. Stores with hero instances: use :meth:`add_to`."""
        flat = self.flatten() if self.layers or self.refs else self
        out = _instances(flat, np.eye(4) if matrix is None else _m44(matrix))
        if any(len(x) > 3 for x in out):
            raise ValueError(f"store {self.name!r} has hero instances: place it with add_to(scene)")
        return out

    def add_to(self, scene, material: int = 0, matrix=None) -> list:
        """Add every object this store places to ``scene`` (``Scene.add_field``), heroes with their cover and band;
        ``material`` for all of them. Returns the FieldInstances."""
        flat = self.flatten() if self.layers or self.refs else self
        out = []
        for x in _instances(flat, np.eye(4) if matrix is None else _m44(matrix)):
            out.append(scene.add_field(x[0], x[1], material, x[2], x[3] if len(x) > 3 else None))
        return out


def _m44(m) -> np.ndarray:
    m = np.asarray(m, np.float64)
    out = np.eye(4)
    out[:3, :] = m[:3, :4]
    return out


def _instances(st: Store, m: np.ndarray) -> list:
    out = []
    if st.bricks is not None and st.bricks.levels and len(st.bricks.levels[0]):
        out.append((st.name, st.bricks, m[:3, :].copy()))
    for i, xf in enumerate(st.inst_xf):
        sub = _instances(st.refs[int(st.inst_ref[i])], m @ _m44(xf))
        if len(st.inst_priority) and st.inst_priority[i] > 0:
            if len(sub) != 1:
                raise ValueError(f"store {st.name!r}: hero instance {i} places {len(sub)} objects; a hero is one store")
            # cover and band are in the referenced store's frame, which is the placed object's own
            sub = [sub[0] + ((int(st.inst_priority[i]), st.inst_cover[i].copy(), float(st.inst_band[i])),)]
        out += sub
    return out


def _smin(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * k * 0.25


def _combine(ly: Layer, d: np.ndarray, e: np.ndarray, present) -> np.ndarray:
    k = ly.radius
    smooth = ly.blend == "smooth" and k > 0
    if ly.op == "union":
        r = _smin(d, e, k) if smooth else np.minimum(d, e)
    elif ly.op == "subtract":
        r = -_smin(-d, e, k) if smooth else np.maximum(d, -e)
    elif ly.op == "intersect":
        r = -_smin(-d, -e, k) if smooth else np.maximum(d, e)
    elif ly.op == "replace":
        r = np.where(present(), e, d)
    elif ly.op == "offset":
        r = d + e
    else:
        raise ValueError(f"layer op {ly.op!r} is not one this reader knows")
    return d + ly.opacity * (r - d) if ly.opacity < 1 else r


def _present(bs: F.BrickSet, p: np.ndarray, level: int) -> np.ndarray:
    lv = min(level, bs.top)
    b = np.floor((p - bs.origin) / (F.BRICK * bs.cell_at(lv))).astype(np.int64)
    return bs.levels[lv].find(b) >= 0


def _sample_absent(bs: F.BrickSet, p: np.ndarray, level: int, absent: float) -> np.ndarray:
    """``bs.sample`` but with ``absent`` (not the band's edge) where even the top level has no brick."""
    d = bs.sample(p, level)
    if bs.top_box is None:
        b = np.floor((p - bs.origin) / (F.BRICK * bs.cell_at(bs.top))).astype(np.int64)
        d = np.where(bs.levels[bs.top].find(b) >= 0, d, absent)
    return d


def read_tiles(bs: F.BrickSet, name: str, p: np.ndarray, n: np.ndarray, level: int = 0) -> np.ndarray:
    """U1's tile read on a brick set (raw 0..255 values; normals as facing-frame vectors blended in that encoding,
    (v + 1) * 127.5, z rebuilt per texel): own tile, nearest of
    26 neighbours, second facing, coarser levels, default."""
    ch = bs.channels.get(name)
    width = 3 if ch is not None and ch.encoding in FT.NORMALS else (ch.width if ch is not None else 3)
    out = np.zeros((len(p), width))
    if ch is None:
        return out
    f0 = FT.facing_of(n)
    f1 = FT.second_facing(n)[0]
    left = np.arange(len(p))
    for lv in range(level, len(bs.levels)):
        if not len(left):
            break
        if bs.levels[lv].facing is None or name not in bs.levels[lv].tiles:
            continue
        for f in (f0, f1):
            v, got = FT.read_facing(bs, name, p[left], f[left], lv, filt="clamped")  # U1 reads clamped bilinear
            v = v[got][:, :width]
            out[left[got]] = (v + 1.0) * 127.5 if ch.encoding in FT.NORMALS else v
            left = left[~got]
            if not len(left):
                break
    out[left] = np.asarray(ch.default, np.float64)[:width]
    return out


def _flatten(st: Store, live: list[Layer]) -> F.BrickSet:
    bs = st.bricks
    for ly in live:
        if not _same_grid(bs, ly.store.bricks):
            # the flat set only has bricks on the base grid; a layer on another grid could add surface where the
            # base has none, which would vanish from the render while ``Store.distance`` still shows it
            raise ValueError(f"layer {ly.name!r} is on another brick grid than its store; flattening it is not "
                             "supported (resample the layer onto the store's grid)")
    top_box = bs.top_box
    levels = []
    for lv in range(len(bs.levels)):
        old = bs.levels[lv]
        cand = [old.coord.astype(np.int64)]
        for ly in live:
            ls = ly.store.bricks
            if lv < len(ls.levels) and _same_grid(bs, ls):
                cand.append(ls.levels[lv].coord.astype(np.int64))
        coord = np.unique(np.concatenate(cand), axis=0)
        cl = bs.cell_at(lv)
        corner = np.array([(x, y, z) for z in range(F.BRICK) for y in range(F.BRICK) for x in range(F.BRICK)], np.int64)

        def resample(coord):
            sdf = np.empty((len(coord), F.BRICK ** 3), np.uint8)
            near = np.zeros(len(coord), bool)
            for s in range(0, len(coord), 2048):
                pts = bs.origin + ((coord[s:s + 2048, None, :] * F.BRICK + corner[None]) * cl).reshape(-1, 3)
                d = st.own_distance(pts, lv).reshape(-1, F.BRICK ** 3)
                sdf[s:s + 2048] = bs.quant(d, lv)
                near[s:s + 2048] = np.abs(d).min(1) <= KEEP * cl
            return sdf, near

        sdf, keep = resample(coord)
        if lv == bs.top and bs.top_box is not None:
            # the dense top stays dense: its box grows to take in any layer surface past it, and every brick in
            # the box is kept (corners past the box are clamped into it, so a brick outside it would read wrong)
            t0 = np.asarray(bs.top_box[0], np.int64)
            t1 = t0 + np.asarray(bs.top_box[1], np.int64)
            if keep.any():
                t0 = np.minimum(t0, coord[keep].min(0))
                t1 = np.maximum(t1, coord[keep].max(0) + 1)
            if [tuple(t0), tuple(t1 - t0)] != [tuple(bs.top_box[0]), tuple(bs.top_box[1])]:
                g = np.stack(np.meshgrid(*[np.arange(a, b) for a, b in zip(t0, t1)], indexing="ij"), -1).reshape(-1, 3)
                coord = g[np.lexsort(g.T[::-1])]
                sdf, keep = resample(coord)
                top_box = (tuple(int(v) for v in t0), tuple(int(v) for v in t1 - t0))
            keep[:] = True
        coord, sdf = coord[keep], sdf[keep]
        row_old = old.find(coord)
        facing = tile_first = None
        tiles = {}
        if old.facing is not None:
            facing = np.where(row_old >= 0, old.facing[np.maximum(row_old, 0)], 0).astype(np.uint8)
            pop = FT._POP[facing]
            tile_first = (np.cumsum(pop) - pop).astype(np.uint32)
            # gather each kept brick's tiles (in facing order) from the old arrays
            src = np.concatenate([old.tile_first[r] + np.arange(FT._POP[old.facing[r]]) for r in row_old if r >= 0]
                                 + [np.zeros(0, np.int64)]).astype(np.int64)
            for k, blocks in old.tiles.items():
                b = np.asarray(blocks)
                b = b.reshape(-1, (bs.channels[k].r // 4) ** 2, b.shape[-1])
                tiles[k] = b[src].reshape(-1, b.shape[-1])
        ec = ep = None
        if len(old.edge_cell):
            ec, ep = _kept_edges(st, bs, old, coord, row_old, lv)
        levels.append(F.BrickLevel(coord.astype(np.int32), sdf, facing, tile_first, tiles, ec, ep))
    ground = None
    if bs.ground is not None and len(bs.levels[0]):  # a brick a layer added takes the first brick's surface
        ground = replace(bs.ground, weights=bs.ground.weights[np.maximum(bs.levels[0].find(levels[0].coord), 0)])
    return F.BrickSet(cell=bs.cell, origin=bs.origin, levels=levels, band=bs.band, channels=dict(bs.channels),
                      top_box=top_box, recipe_singular=bs.recipe_singular, recipe_creases=bs.recipe_creases,
                      ground=ground)


def _same_grid(a: F.BrickSet, b: F.BrickSet) -> bool:
    return np.allclose(a.origin, b.origin) and abs(a.cell - b.cell) <= 1e-12 * a.cell


def _kept_edges(st: Store, bs: F.BrickSet, old: F.BrickLevel, coord: np.ndarray, row_old: np.ndarray, lv: int):
    """The level's edge cells the layers leave alone, renumbered to the new brick rows."""
    ec = old.edge_cell.astype(np.int64)
    ob, oc = ec // F.BRICK ** 3, ec % F.BRICK ** 3
    cell = np.stack([oc % F.BRICK, (oc // F.BRICK) % F.BRICK, oc // (F.BRICK * F.BRICK)], 1)
    base = old.coord[ob].astype(np.int64) * F.BRICK + cell
    c8 = np.array([(x, y, z) for z in (0, 1) for y in (0, 1) for x in (0, 1)] + [(0.5, 0.5, 0.5)])
    pts = bs.origin + (base[:, None, :] + c8[None]).reshape(-1, 3) * bs.cell_at(lv)
    plain = Store(st.name, bs, st.meta)
    same = np.all(np.abs(st.own_distance(pts, lv) - plain.own_distance(pts, lv)).reshape(-1, 9) <= 1e-9 * bs.cell, 1)
    new_row = np.full(len(old.coord), -1, np.int64)
    new_row[row_old[row_old >= 0]] = np.nonzero(row_old >= 0)[0]
    nb = new_row[ob]
    ok = same & (nb >= 0)
    ids = nb[ok] * F.BRICK ** 3 + oc[ok]
    order = np.argsort(ids, kind="stable")
    return ids[order].astype(np.uint32), np.asarray(old.edge_planes)[ok][order]


# -- disk ---------------------------------------------------------------------------------------------------------
def _map(path: Path, dtype: str, shape: tuple) -> np.ndarray:
    if not shape[0]:
        return np.zeros(shape, dtype)
    a = np.fromfile(path, dtype)
    if a.size != int(np.prod(shape)):
        raise ValueError(f"{path}: {a.size} values, the meta says {int(np.prod(shape))} (truncated or corrupt store)")
    return a.reshape(shape)


def _inside(folder: Path, sub: str) -> Path:
    """A layer's or reference's folder, which must lie inside the store's own (a store is one folder tree)."""
    p = (folder / sub).resolve()
    if folder.resolve() not in p.parents:
        raise ValueError(f"{folder}: sub-store path {sub!r} leaves the store's folder")
    return p


def _creases(c: dict | None) -> dict | None:
    """C2: the store's crease curves (meta "recipe" "creases"), or None."""
    if not c or not c.get("points"):
        return None
    return {"points": np.asarray(c["points"], np.float64).reshape(-1, 3),
            "depth_mm": np.asarray(c["depth_mm"], np.float64), "width_mm": np.asarray(c["width_mm"], np.float64),
            "start": np.asarray(c["start"], np.int64)}


def open_store(folder: str | Path) -> Store:
    """Read a U1 brick store folder (its layers and referenced stores too)."""
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text())
    if meta.get("format") != FORMAT or meta.get("kind") != KIND:
        raise ValueError(f"{folder}: not an {FORMAT} brick store")
    if int(meta.get("version", 1)) > VERSION:
        raise ValueError(f"{folder}: brick store version {meta['version']} is newer than this reader ({VERSION})")
    if int(meta.get("brick", F.BRICK)) != F.BRICK:
        raise ValueError(f"{folder}: bricks of {meta['brick']} cells; this reader reads {F.BRICK}")
    edges = meta.get("edges", {})
    if meta.get("level_edges") and any(meta["level_edges"]) and (
            int(edges.get("bytes", F.EDGE_BYTES)) != F.EDGE_BYTES or int(edges.get("planes", F.EDGE_PLANES)) != F.EDGE_PLANES
            or float(edges.get("offset_cells", F.EDGE_RANGE)) != F.EDGE_RANGE):
        raise ValueError(f"{folder}: sharp-edge records of another layout ({edges}) than this reader's")
    for m in meta.get("layers", []):
        if m["op"] not in SHAPE_OPS + ("paint",):
            raise ValueError(f"{folder}: layer op {m['op']!r} is newer than this reader")
    channels = {}
    for k, v in meta.get("tile_channels", {}).items():
        if v["codec"] not in _BC_BYTES:
            raise ValueError(f"{folder}: tile channel {k} has codec {v['codec']!r}, which this reader can't decode")
        channels[k] = FT.TileChannel(k, v["codec"], int(v["r"]), v["encoding"], tuple(v["default"]),
                                     scale=tuple(v["scale"]) if "scale" in v else None,
                                     offset=tuple(v["offset"]) if "offset" in v else None)
    bricks = None
    nlev = int(meta.get("levels", 0))
    if nlev:
        if not meta.get("shape", True):
            raise ValueError(f"{folder}: a store without shape (a paint layer) is not something to render")
        levels = []
        for lv in range(nlev):
            n = int(meta["level_bricks"][lv])
            t = int(meta["level_tiles"][lv]) if meta.get("level_tiles") else 0
            coord = _map(folder / f"L{lv}.coord.i32", "<i4", (n, 3))
            sdf = _map(folder / f"L{lv}.sdf.u8", "<u1", (n, F.BRICK ** 3))
            facing = tile_first = None
            tiles = {}
            if channels:
                facing = _map(folder / f"L{lv}.facing.u8", "<u1", (n,))
                tile_first = _map(folder / f"L{lv}.tile_first.u32", "<u4", (n,))
                for k, ch in channels.items():
                    tiles[k] = _map(folder / f"L{lv}.{k}.{ch.codec}", "<u1", (t * (ch.r // 4) ** 2, _BC_BYTES[ch.codec]))
            ne = int(meta.get("level_edges", [0] * nlev)[lv])
            ec = _map(folder / f"L{lv}.edge_cell.u32", "<u4", (ne,)) if ne else None
            ep = _map(folder / f"L{lv}.edge_planes.u8", "<u1", (ne, F.EDGE_BYTES)) if ne else None
            key = _map(folder / f"L{lv}.key.u64", "<u8", (n,))
            level = F.BrickLevel(coord, sdf, facing, tile_first, tiles, ec, ep)
            if n and not np.array_equal(np.argsort(key, kind="stable"), np.arange(n)):
                raise ValueError(f"{folder}: level {lv} bricks are not in key order (corrupt store)")
            levels.append(level)
        top_box = (tuple(meta.get("top0", (0, 0, 0))), tuple(meta["top"])) if meta.get("dense_top") else None
        sing = (meta.get("recipe") or {}).get("singular")  # FR6: the detail recipe's singular points (C2 format)
        bricks = F.BrickSet(cell=float(meta["cell"]), origin=np.asarray(meta["origin"], np.float64), levels=levels,
                            band=float(meta["band"]), channels=channels, top_box=top_box,
                            recipe_singular=None if not sing else np.asarray(sing, np.float64).reshape(-1, 7),
                            recipe_creases=_creases((meta.get("recipe") or {}).get("creases")))
    st = Store(meta.get("name", ""), bricks, meta, folder=folder)
    st.layers = [Layer(m["name"], m["op"], None if m["op"] == "paint" else open_store(_inside(folder, m["path"])),
                       m.get("blend", "hard"),
                       float(m.get("radius", 0.0)), float(m.get("opacity", 1.0)), bool(m.get("enabled", True)))
                 for m in meta.get("layers", [])]
    st.refs = [open_store(_inside(folder, r)) for r in meta.get("refs", [])]
    if int(meta.get("instances", 0)):
        m = int(meta["instances"])
        st.inst_xf = _map(folder / "instances.f32", "<f4", (m, 12)).reshape(m, 3, 4).astype(np.float64)
        st.inst_ref = _map(folder / "instances.ref.u32", "<u4", (m,)).astype(np.int64)
        if len(st.inst_ref) and int(st.inst_ref.max()) >= len(st.refs):
            raise ValueError(f"{folder}: an instance names a reference the store does not have")
        if meta.get("hero_instances"):
            st.inst_priority = _map(folder / "instances.priority.u8", "<u1", (m,)).astype(np.int64)
            st.inst_cover = _map(folder / "instances.cover.f32", "<f4", (m, 6)).astype(np.float64)
            st.inst_band = _map(folder / "instances.band.f32", "<f4", (m,)).astype(np.float64)
            hero = st.inst_priority > 0
            if hero.any() and ((st.inst_cover[hero, :3] >= st.inst_cover[hero, 3:]).any() or (st.inst_band[hero] <= 0).any()):
                raise ValueError(f"{folder}: a hero instance has an empty cover box or no band")
    return st
