# SPDX-License-Identifier: GPL-3.0-or-later
"""An imported skin stored as finely as its own pictures (docs/plans/import-skin-detail.md).

The skin's shape and its first skin fit are one store of 1 mm cells (``scan_skin.import_scan``). ``refine`` cuts that
store into pieces, one for each picture density, and gives each piece's surface tiles as many texels a side as its
pictures have there: a 4K face needs 64 where a 4K body needs about 40. The pieces keep the same bricks along their
borders, and a render draws each one only inside its own triangles' part of the shared shell (``ShellMap.carve``).

Skin values: the 1 mm fit has settled what is hair, lips and local blood. A fine texel starts there and moves melanin and
blood until the skin model gives the texel's own colour, with the fit's own price on blood that leaves its surroundings."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from . import scan_skin as SS
from . import skin_optics as SO

BASE_R = 8  # texels a tile side of the 1 mm store
MOST_R = 64  # 0.125 mm, the most the tile fit takes: finer pictures are averaged down to it
FULL_COLOUR_MM = 0.15  # pictures this fine keep every texel of their colour; coarser ones every other
CREASED = 3.8  # what a texel with moving wrinkles takes, beside one without
MOST_TEXELS = 160e6  # surface texels of a whole skin: about 1.3 GB of normals and roughness on the graphics card
FILL = 1.6  # stored texels for each one on the skin: tiles overhang the surface and turn corners twice
CHUNK = 2_000_000  # samples a thread works on at a time
THREADS = min(6, os.cpu_count() or 1)  # about 0.5 GB each
PIECE = 1.05  # parts whose tiles come within this of each other's share a store
HAIRY = 0.05  # hair cover from which a texel's colour is hair, not skin
FIT_ITERS = 8
CREASE = ("wrinkle1", "wrinkle2", "wrinkle3")  # orrunrender.field_tiles.WRINKLES, with their "_colour"


@dataclass
class Piece:
    materials: list[int]
    r: int  # texels a tile side: normal and roughness
    r_skin: int  # ... skin values and colour
    picture_mm: float  # what its pictures have

    def texel_mm(self, cell: float) -> float:
        return 8e3 * cell / self.r


def picture_mm(tri_area: np.ndarray, uv: np.ndarray, mat) -> float:
    """Millimetres of skin a texel of the material's finest picture covers (the median by area; 0 without pictures)."""
    size = max(
        (
            im.shape[0] * im.shape[1]
            for im in (mat.colour, mat.normal, mat.orm)
            if im is not None and min(im.shape[:2]) > 8
        ),
        default=0,
    )
    e = uv[:, 1:] - uv[:, :1]
    a = 0.5 * np.abs(e[:, 0, 0] * e[:, 1, 1] - e[:, 0, 1] * e[:, 1, 0])
    ok = (a > 1e-14) & (tri_area > 0)
    if not size or not ok.any():
        return 0.0
    mm = 1e3 * np.sqrt(tri_area[ok] / (a[ok] * size))
    order = np.argsort(mm)
    w = np.cumsum(tri_area[ok][order])
    return float(mm[order][np.searchsorted(w, 0.5 * w[-1])])


def plan(points, tris, look, sel, cell: float) -> tuple[list[Piece], list[str]]:
    """The pieces the skin triangles ``sel`` are stored in, and what the import says about them."""
    p = np.asarray(points, np.float64)
    t = tris[sel]
    area = 0.5 * np.linalg.norm(np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]), axis=1)
    of = look.material[sel]
    found = [(picture_mm(area[of == i], look.uv[sel][of == i], look.materials[i]), int(i), float(area[of == i].sum()))
             for i in np.unique(of)]  # fmt: skip
    side = 8e3 * cell  # a tile, mm

    def texels(mm: float, slack: float) -> int:
        return int(np.clip(4 * np.ceil(side / (mm * slack) / 4 - 0.05), BASE_R, MOST_R)) if mm > 0 else BASE_R

    creased = {i: look.materials[i].creases is not None for _mm, i, _a in found}  # (they get a piece of their own)
    slack = 1.0
    while sum(a * (CREASED if creased[i] else 1.0) * 1e6 * FILL * (texels(mm, slack) / side) ** 2 for mm, i, a in found) > MOST_TEXELS:
        slack *= 1.05
    out: list[Piece] = []
    for mm, i, _a in sorted(found, key=lambda x: (x[0] <= 0, x[0])):
        r = texels(mm, slack)
        near = next((q for q in out if q.r <= PIECE * r and creased[q.materials[0]] == creased[i]), None)
        if near is not None:
            near.materials.append(i)
            continue
        full = r if side / r <= FULL_COLOUR_MM else max(BASE_R, 4 * int(np.ceil(r / 8)))
        out.append(Piece([i], r, full, mm))
    notes = []
    if any(q.r > BASE_R for q in out):
        notes = [f"skin detail: {', '.join(look.materials[i].name or f'material {i}' for i in q.materials)} at "
                 f"{q.texel_mm(cell):.2f} mm (its pictures have {q.picture_mm:.2f})" for q in out]  # fmt: skip
    return out, notes


# -- skin values ----------------------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _table() -> tuple:
    """The skin fit's grid as (axes of melanin, eumelanin, blood, oxygenation, epidermis, scatter; Lab on them)."""
    P, feat = SS.cached_grid()
    axes = [np.unique(P[:, k]) for k in range(6)]
    return axes, feat[:, :3].reshape(*(len(a) for a in axes), 3).astype(np.float32)


def _model(P: np.ndarray) -> np.ndarray:
    """Lab (n, 3) of skin values (n, 6), read between the grid's points."""
    from scipy.ndimage import map_coordinates

    axes, lab = _table()
    at = np.stack([np.interp(np.log(P[:, k]) if k in (0, 2, 4) else P[:, k], np.log(a) if k in (0, 2, 4) else a,
                             np.arange(len(a))) for k, a in enumerate(axes)])  # fmt: skip
    return np.stack([map_coordinates(lab[..., j], at, order=1, mode="nearest") for j in range(3)], 1)


def follow_colour(P: np.ndarray, rgb: np.ndarray, r: int, rounds: int = 2) -> np.ndarray:
    """Skin values ``P`` (n, 6) of whole tiles of ``r`` x ``r`` texels with melanin and blood moved so that the skin model
    gives the colours ``rgb`` (n, 3; sRGB 0..255): least squares in Lab, with ``scan_skin.BLOOD_W`` against blood that
    leaves its start. The start changes slowly (it is the 1 mm fit), so four by four texels share the model's slopes."""
    _table()  # once, before the threads
    step = max(1, (1 << 16) // (r * r)) * r * r
    with ThreadPoolExecutor(os.cpu_count() or 1) as pool:
        got = list(pool.map(lambda a: _follow(P[a : a + step], rgb[a : a + step], r, rounds), range(0, len(P), step)))
    return np.concatenate(got) if got else np.array(P, np.float64)


def _follow(P: np.ndarray, rgb: np.ndarray, r: int, rounds: int) -> np.ndarray:
    axes, _lab = _table()
    want = SS.srgb_to_lab(rgb)
    P = np.array(P, np.float64)
    for k, a in enumerate(axes):
        P[:, k] = np.clip(P[:, k], a[0], a[-1])
    lo, hi = np.log([axes[0][0], axes[2][0]]), np.log([axes[0][-1], axes[2][-1]])
    x = np.log(P[:, [0, 2]])
    b0 = x[:, 1].copy()
    h = 0.12
    grid = np.arange(len(P)).reshape(-1, r, r)
    few = grid[:, 1::4, 1::4]
    of = np.arange(few.size).reshape(few.shape).repeat(4, 1).repeat(4, 2).ravel()
    few = few.ravel()
    base, J = _model(P[few]), []
    for j, k in enumerate((0, 2)):
        step = np.where(x[few, j] + h < hi[j], h, -h)
        Q = P[few].copy()
        Q[:, k] = np.exp(x[few, j] + step)
        J.append(((_model(Q) - base) / step[:, None])[of])
    for _ in range(rounds):
        P[:, [0, 2]] = np.exp(x)
        now = _model(P)
        off = want - now
        a11, a22 = (J[0] ** 2).sum(1) + 1e-3, (J[1] ** 2).sum(1) + SS.BLOOD_W**2
        a12 = (J[0] * J[1]).sum(1)
        g1, g2 = (J[0] * off).sum(1), (J[1] * off).sum(1) + SS.BLOOD_W**2 * (b0 - x[:, 1])
        det = a11 * a22 - a12 * a12
        dx = np.stack([(a22 * g1 - a12 * g2) / det, (a11 * g2 - a12 * g1) / det], 1)
        x = np.clip(x + np.clip(dx, -1.0, 1.0), lo, hi)
    P[:, [0, 2]] = np.exp(x)
    return P


# -- pieces ---------------------------------------------------------------------------------------------------------
def _linear(rgb: np.ndarray) -> np.ndarray:
    from .look_read import _to_linear

    return _to_linear(np.asarray(rgb, np.float32) / 255.0)


def carve(st, bricks: np.ndarray):
    """The part of ``st`` with the level-0 bricks numbered ``bricks``: the same shape there, no tiles."""
    from ..unified import bricks as B

    levels, want = [], st.levels[0].coord[bricks].astype(np.int64)
    for lv, L in enumerate(st.levels):
        keep = np.sort(np.unique(L.find(want)))
        keep = keep[keep >= 0]
        if lv == len(st.levels) - 1 and st.dense_top:
            keep = np.arange(len(L))
        levels.append(B.Level(np.asarray(L.coord)[keep], np.asarray(L.sdf)[keep]))
        want = want >> 1
    return replace(st, levels=levels, tile_channels={}, voxel_channels={}, layers=[], refs=[])


def _touched(st, p: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(triangle, brick) pairs: the store's bricks inside each triangle's box."""
    side = 8 * st.cell
    c = (p[tris] - st.origin) / side
    lo, hi = np.floor(c.min(1) - 1e-6).astype(np.int64), np.floor(c.max(1) + 1e-6).astype(np.int64)
    n = hi - lo + 1
    m = n.prod(1)
    tri = np.repeat(np.arange(len(tris)), m)
    k = np.arange(len(tri)) - np.repeat(np.cumsum(m) - m, m)
    n = n[tri]
    b = lo[tri] + np.stack([k % n[:, 0], k // n[:, 0] % n[:, 1], k // (n[:, 0] * n[:, 1])], 1)
    at = st.levels[0].find(b)
    return tri[at >= 0], at[at >= 0]


def _texel_points(tiles, p, d, side: float) -> tuple[np.ndarray, np.ndarray]:
    """Where each texel of ``tiles`` lies on the skin ((t r r, 3), relative to the grid's origin) and its facing."""
    from ..unified import colour as C

    r = tiles.r
    key, tx, ty = tiles.coords(p, d)
    at = (
        np.searchsorted(tiles.keys, key) * r * r
        + np.clip(ty.astype(np.int64), 0, r - 1) * r
        + np.clip(tx.astype(np.int64), 0, r - 1)
    )
    n = len(tiles.keys) * r * r
    cnt = np.bincount(at, minlength=n)
    f = (tiles.keys & 1023).astype(np.int64)
    axis = np.repeat(f // 2, r * r)
    deep = np.bincount(at, p[np.arange(len(p)), axis[at]], n) / np.maximum(cnt, 1)
    deep = C._dilate(np.repeat(deep.astype(np.float32).reshape(-1, r, r, 1), 3, 3), (cnt > 0).reshape(-1, r, r))[
        ..., 0
    ].ravel()
    bp = tiles.keys >> 10
    b = np.stack([bp >> 34, (bp >> 17) & ((1 << 17) - 1), bp & ((1 << 17) - 1)], 1)
    out = np.repeat(b * side, r * r, 0).astype(np.float64)
    u, v = np.tile((np.arange(r) + 0.5) / r, r), np.repeat((np.arange(r) + 0.5) / r, r)
    plane = np.array([[1, 2], [0, 2], [0, 1]])[axis]
    rows = np.arange(n)
    out[rows, plane[:, 0]] += np.tile(u, len(b)) * side
    out[rows, plane[:, 1]] += np.tile(v, len(b)) * side
    out[rows, axis] = deep
    return out, np.repeat(f, r * r)


def _skin_values(st, cover, pts: np.ndarray, f: np.ndarray, rgb: np.ndarray, r: int) -> tuple[np.ndarray, np.ndarray]:
    """The skin values (n, 6) of the texels of whole ``r`` x ``r`` tiles at ``pts``, facing ``f``, coloured ``rgb``, and that
    colour with the skin's own in place of hair's (n, 3; sRGB 0..255)."""
    n = np.zeros((len(pts), 3))
    n[np.arange(len(pts)), f // 2] = np.where(f % 2 == 0, 1.0, -1.0)
    e, d = (st._own_sample(k, pts, n, 0).astype(np.float64) for k in ("skin_epi", "skin_derm"))
    P = np.stack([e[:, 0], e[:, 1], d[:, 0], d[:, 1], e[:, 2], d[:, 2]], 1)
    out = follow_colour(P, rgb, r)
    if cover is not None:  # under hair the colour is the hair's: the 1 mm fit has told the two apart
        hairy = cover.query(pts, distance_upper_bound=1.2e-3, workers=-1)[0] < np.inf
        out[hairy] = P[hairy]
        rgb = rgb.copy()
        rgb[hairy] = np.clip(SO.lab_to_srgb(_model(P[hairy])), 0.0, 1.0) * 255.0
    return out, rgb


def _kept(st, new, chans) -> list:
    """The store's other tiles (our pores and relief, on a skin that brings no bump) for the bricks of ``new``."""
    from ..unified import blocks as BC

    bi, f = new.tile_layout()
    ti = st.levels[0].tile_index(st.levels[0].find(new.levels[0].coord[bi].astype(np.int64)), f)
    out = []
    for name, ch in st.tile_channels.items():
        if name in chans:
            continue
        k = (ch.r // 4) ** 2
        have = np.asarray(st.levels[0].tiles[name]).reshape(-1, k, BC.CODECS[ch.codec][0])
        none = np.broadcast_to(np.asarray(ch.default, np.float32)[:3], (1, ch.r * ch.r, 3))
        out.append((ch, np.where((ti >= 0)[:, None, None], have[np.maximum(ti, 0)], new.encode_texels(ch, none))))
    return out


def refine(
    st,
    maps: dict,
    of: np.ndarray,
    pieces: list[Piece],
    rough_from_file: list[bool],
    rougher: float = 0.0,
    log=lambda _s: None,
    shine: list | None = None,
    creases: list | None = None,
) -> list:
    """One store for each of ``pieces``, cut from ``st`` (``import_scan`` of the whole skin) with surface tiles as fine as
    the piece asks. ``maps``: the parts ``import_scan`` took, in the store's own axes; ``of``: each part's material;
    ``rough_from_file``: whether a part's roughness is a picture (else the store's own values are kept); ``rougher`` is added to it.
    ``shine``: each part's picture of how much of its specular is left (None: all), kept as what is missing in the metal channel, which skin has no use for.
    ``creases``: each part's moving wrinkles (``wrinkles.Creases``) or None. What each of their skins changes is kept beside the skin itself
    (``orrunrender.field_tiles.WRINKLES``): its bump and roughness as finely as the skin's, its colour at half that."""
    from scipy.spatial import cKDTree  # ty: ignore[missing-module-member]

    from ..character import stores as S
    from ..unified import bricks as B
    from ..unified import materials as UM
    from ..unified.colour_quality import Tiles, raster

    parts = [replace(pt, tangents=UM.green_up_tangents(pt)) for pt in maps["colour"]]
    first = np.cumsum([0] + [len(pt.tris) for pt in parts])
    pts = np.concatenate([pt.points for pt in parts])
    shift = np.cumsum([0] + [len(pt.points) for pt in parts])
    tris = np.concatenate([np.asarray(pt.tris) + s for pt, s in zip(parts, shift, strict=False)])
    t_of, b_of = _touched(st, pts, tris)
    material = np.repeat(of, np.diff(first))
    side = 8 * st.cell
    hair = getattr(st, "hair_cov", None)
    cover = cKDTree(hair[0][hair[1] > HAIRY]) if hair is not None and (hair[1] > HAIRY).any() else None
    mids = [cKDTree(pts[tris[np.isin(material, q.materials)]].mean(1)) for q in pieces]
    home = None if hair is None else np.argmin([m.query(hair[0], workers=-1)[0] for m in mids], 0)
    L0 = st.levels[0]
    out = []
    for g, q in enumerate(pieces):
        mine = np.unique(b_of[np.isin(material[t_of], q.materials)])
        c = L0.coord[mine].astype(np.int64)
        ring = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)])
        near = np.unique(L0.find((c[:, None] + ring).reshape(-1, 3)))
        new = carve(st, near[near >= 0])
        chans = {
            "normal": B.TileChannel("normal", "bc5", q.r, "normal-axis", (128.0, 128.0, 255.0)),
            "roughmetal": B.TileChannel("roughmetal", "bc5", q.r, "linear", (SS.ROUGH_BASE * 255, 0.0, 0.0)),
            "colour": B.TileChannel("colour", "bc7", q.r_skin, "srgb", (128.0, 128.0, 128.0)),
        }
        chans.update({k: v for k, v in S.skin_channels(SO.Skin(), "f16", q.r_skin).items() if k != "skin_surface"})
        mine_creased = creases is not None and any(c is not None and of[j] in q.materials for j, c in enumerate(creases))
        r_tint = max(BASE_R, 4 * int(np.ceil(q.r / 8)))
        if mine_creased:
            for k in range(3):
                chans[CREASE[k]] = B.TileChannel(CREASE[k], "f16", q.r, "physical", (0.0, 0.0, 0.0))
                chans[CREASE[k] + "_colour"] = B.TileChannel(CREASE[k] + "_colour", "f16", r_tint, "physical", (0.0, 0.0, 0.0))
        spacing = side / q.r / 2
        step = max(1, int(CHUNK / (1.5 * (2 * q.r) ** 2)))
        on = np.isin(b_of, mine)
        tt, bb = t_of[on], b_of[on]
        order = np.argsort(bb, kind="stable")
        tt, bb = tt[order], bb[order]

        def one(a: int, mine=mine, tt=tt, bb=bb, new=new, chans=chans, q=q, spacing=spacing, step=step,
                mine_creased=mine_creased, r_tint=r_tint):  # fmt: skip
            some = mine[a : a + step]
            i0, i1 = np.searchsorted(bb, [some[0], some[-1] + 1])
            use = np.unique(tt[i0:i1])
            P, D, V = [], [], {"normal": [], "orm": [], "colour": []}
            bent: list[list] = [[], [], []]  # each wrinkle skin's change of bump and roughness
            tint: list[list] = [[], [], []]  # ... and of colour
            for j, pt in enumerate(parts):
                u = use[(use >= first[j]) & (use < first[j + 1])] - first[j]
                if not len(u):
                    continue
                cut = replace(pt, tris=np.asarray(pt.tris)[u])
                src = replace(cut, texture=maps["normal"][j].texture)
                p, d, v, t, w = raster([src], spacing, st.origin, where=True)
                in_ = np.isin(L0.find(np.floor(p / np.float32(side)).astype(np.int64)), some)
                if not in_.any():
                    continue
                d = d.astype(np.int64) % 6
                V["normal"].append(UM.facing_normals(src, t[in_], w[in_], v[in_], d[in_], "normal-axis"))
                V["colour"].append(raster([cut], spacing, st.origin)[2][in_])
                if rough_from_file[j]:
                    o = raster([replace(cut, texture=maps["orm"][j].texture)], spacing, st.origin)[2][in_]
                    V["orm"].append(np.stack([o[:, 1], np.zeros(len(o)), np.zeros(len(o))], 1).astype(np.float32))
                else:
                    x = np.zeros((int(in_.sum()), 3))
                    x[np.arange(len(x)), d[in_] // 2] = np.where(d[in_] % 2 == 0, 1.0, -1.0)
                    o = st._own_sample("roughmetal", p[in_].astype(np.float64) + st.origin, x, 0)
                    V["orm"].append(np.stack([o[:, 0], np.zeros(len(o)), np.zeros(len(o))], 1).astype(np.float32))
                if shine is not None and shine[j] is not None:
                    lost = np.repeat(255 - shine[j][..., None], 3, -1)
                    V["orm"][-1][:, 1] = raster([replace(cut, texture=lost)], spacing, st.origin)[2][in_][:, 0]
                for k in range(3) if mine_creased else ():
                    skin = None if creases is None or creases[j] is None else creases[j].skins[k]
                    if skin is None:
                        bent[k].append(np.zeros((int(in_.sum()), 3), np.float32))
                        tint[k].append(np.zeros((int(in_.sum()), 3), np.float32))
                        continue
                    read = lambda tex: raster([replace(cut, texture=tex)], spacing, st.origin)[2][in_]  # noqa: B023, E731
                    n = UM.facing_normals(src, t[in_], w[in_], read(skin.normal), d[in_], "normal-axis") - V["normal"][-1]
                    rough = read(skin.orm)[:, 1:2] - read(maps["orm"][j].texture)[:, 1:2]
                    bent[k].append(np.concatenate([n[:, :2] / 127.5, rough / 255.0], 1).astype(np.float32))
                    tint[k].append((_linear(read(skin.colour)) - _linear(V["colour"][-1])).astype(np.float32))
                P.append(p[in_])
                D.append(d[in_])
            if not P:
                return None
            p, d = np.concatenate(P), np.concatenate(D)
            if rougher:
                V["orm"] = [np.clip(x + 255.0 * rougher * np.array([1.0, 0.0, 0.0]), 0.0, 255.0) for x in V["orm"]]
            tiles, made = {}, {}
            for name, key, r in (("normal", "normal", q.r), ("roughmetal", "orm", q.r), ("colour", "colour", q.r_skin)):
                tiles[name] = t = Tiles(side, r).fit(p, d, np.concatenate(V[key]).astype(np.float32), iters=FIT_ITERS)
                if name != "colour":
                    made[name] = new.encode_texels(chans[name], t.img)
            for k in range(3) if mine_creased else ():
                for name, vals, r in ((CREASE[k], bent[k], q.r), (CREASE[k] + "_colour", tint[k], r_tint)):
                    t = Tiles(side, r).fit(p, d, 127.5 * (np.concatenate(vals) + 1.0), iters=FIT_ITERS)  # (it keeps to 0..255)
                    made[name] = new.encode_texels(chans[name], t.img / 127.5 - 1.0)
            t = tiles["colour"]
            tp, tf = _texel_points(t, p, d, side)
            fit, shown = _skin_values(st, cover, tp + st.origin, tf, t.img.reshape(-1, 3), t.r)
            made["colour"] = new.encode_texels(chans["colour"], shown.reshape(t.img.shape).astype(np.float32))
            made["skin_epi"] = new.encode_texels(chans["skin_epi"], fit[:, [0, 1, 4]].reshape(-1, t.r * t.r, 3))
            made["skin_derm"] = new.encode_texels(chans["skin_derm"], fit[:, [2, 3, 5]].reshape(-1, t.r * t.r, 3))
            return t.keys, made

        with ThreadPoolExecutor(THREADS) as pool:
            done = [x for x in pool.map(one, range(0, len(mine), step)) if x is not None]
        blocks = {k: [m[k] for _w, m in done] for k in chans}
        where = [w for w, _m in done]
        keys = np.concatenate(where)
        bp = keys >> 10
        at = new.levels[0].find(np.stack([bp >> 34, (bp >> 17) & ((1 << 17) - 1), bp & ((1 << 17) - 1)], 1))
        f = (keys & 1023).astype(np.int64)
        for ch in chans.values():
            new._lay_out(0, ch, at, f)
        ti = new.levels[0].tile_index(at, f)
        put = _kept(st, new, chans)
        for name, ch in chans.items():
            got = np.concatenate(blocks.pop(name))
            whole = np.empty((new.levels[0].ntiles, *got.shape[1:]), np.uint8)
            whole[ti] = got
            put.append((ch, whole))
        new.put_all_blocks(put)
        if hair is not None:
            own = home == g
            new.hair_cov = (hair[0][own], hair[1][own], hair[2])
        new.scan_info = dict(getattr(st, "scan_info", {}), texel_mm=q.texel_mm(st.cell), picture_mm=q.picture_mm)
        log(f"skin piece {g}: {len(new.levels[0]):,} bricks, {new.levels[0].ntiles:,} tiles of {q.r} x {q.r}")
        out.append(new)
    return out
