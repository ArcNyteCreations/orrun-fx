# SPDX-License-Identifier: GPL-3.0-or-later
"""A field's paint for the ordinary views (docs/plans/everyday-interface.md, A1).

Solid and Lit trace a field's bricks for its shape (field_store.py). The colour, roughness, metal and glow painted on
it are in its surface tiles, which only Rendered read. ``pack`` puts those tiles in flat arrays the field pass can read
(``shaders/field_view.slang`` ``paint_at``): for each store its place, its bricks as sorted keys, and its texels.
``read`` is the shader's read on the processor, for the tests.

After a brush stroke only the tiles it changed are decoded, and ``Pack.runs`` says which texels a renderer that holds the
pack before has to take. Packing runs on the geometry thread; nothing here needs a graphics card."""

from __future__ import annotations

import threading
import weakref
from dataclasses import dataclass, field

import numpy as np

SIDE = 1023  # most bricks a store may be across: ten bits an axis in a key
MOST_TEXELS = 1 << 26  # of things that aren't painted (a scan's pictures); paint is always shown
CHANNELS = ("colour", "roughmetal", "emission")


@dataclass(eq=False)
class Pack:
    """The paint of one drawn field. ``rows`` (parts * 4, 4): the world-to-store matrix's three rows, then the store's
    origin and brick side. ``ints`` (parts * 3, 4): (lowest brick xyz, first brick), (bricks, colour texels a side, its
    first texel, roughness and metal's texels a side), (their first texel, glow's texels a side, its first texel, 0)."""

    rows: np.ndarray
    ints: np.ndarray
    keys: np.ndarray  # (bricks,) uint32, sorted within a part
    bricks: np.ndarray  # (bricks, 2) uint32: the facings it has tiles for, its first tile
    texels: dict  # channel -> (texels,) uint32
    painted: bool  # Paint Surface's: Solid shows it too
    stores: tuple
    blocks: tuple  # each store's tiles as stored, to find what the next stroke changed
    before: weakref.ref | None = None  # the pack this one was made from
    runs: dict = field(default_factory=dict)  # channel -> [(first texel, count)] that differ from ``before``

    @property
    def parts(self) -> int:
        return len(self.ints) // 3


def _rgba(ch: str, img: np.ndarray) -> np.ndarray:
    """Decoded texels (t, n, 3) as the pass's 32 bits: colour and roughness-metal 8 bits each, glow shared-exponent."""
    img = img.reshape(-1, 3)
    if ch == "emission":
        v = np.clip(np.nan_to_num(img.astype(np.float64)), 0.0, 1.0e6)
        e = np.ceil(np.log2(np.maximum(v.max(1), 1.0e-9))).clip(-120, 120)
        m = np.round(v / np.exp2(e)[:, None] * 255.0).astype(np.uint32)
        return m[:, 0] | m[:, 1] << 8 | m[:, 2] << 16 | (e + 128).astype(np.uint32) << 24
    q = np.clip(np.rint(img), 0, 255).astype(np.uint32)
    return q[:, 0] | q[:, 1] << 8 | q[:, 2] << 16


def _decode(store, ch: str, ti: np.ndarray) -> np.ndarray:
    c, L = store.tile_channels[ch], store.levels[0]
    out = [np.zeros(0, np.uint32)]
    for s in range(0, len(ti), 4096):  # a finely painted object's floats would be GBs at once
        out.append(_rgba(ch, store._decode_tiles(L, c, ti[s:s + 4096])))  # noqa: SLF001
    return np.concatenate(out)


def _tiles(store) -> dict:
    L = store.levels[0]
    return {c: np.asarray(L.tiles[c]) for c in CHANNELS if c in store.tile_channels and c in L.tiles}


def _key(b: np.ndarray) -> np.ndarray:
    b = b.astype(np.uint32)
    return b[..., 0] << 20 | b[..., 1] << 10 | b[..., 2]


def pack(parts: list, painted: bool, was: Pack | None = None) -> Pack | None:
    """``parts``: (store, 3x4 local-to-world) pairs. None when none of them has tiles this can hold. ``was``: the last
    pack of the same object, whose unchanged texels are taken over."""
    parts = [(st, m) for st, m in parts if st.levels and st.levels[0].ntiles and "colour" in st.levels[0].tiles
             and np.ptp(st.levels[0].coord, axis=0).max(initial=0) <= SIDE]
    if not parts:
        return None
    unique: dict[int, dict] = {}  # copies of one store share its bricks and texels
    n_tex = dict.fromkeys(CHANNELS, 0)
    stores, n_bricks = [], 0
    for st, _m in parts:
        if id(st) in unique:
            continue
        have = _tiles(st)
        at = {c: (int(st.tile_channels[c].r), n_tex[c]) for c in have}
        unique[id(st)] = {"first": n_bricks, "at": at}
        n_bricks += len(st.levels[0])
        for c, (r, _t) in at.items():
            n_tex[c] += st.levels[0].ntiles * r * r
        stores.append(st)
    if not painted and sum(n_tex.values()) > MOST_TEXELS:
        return None
    rows, ints = [], []
    for st, m in parts:
        u, m4 = unique[id(st)], np.eye(4)
        m4[:3] = np.asarray(m, np.float64).reshape(3, 4)
        try:
            inv = np.linalg.inv(m4)[:3]
        except np.linalg.LinAlgError:  # flattened to nothing
            continue
        rows += [*inv, [*np.asarray(st.origin, np.float64), 8.0 * float(st.cell)]]
        lo, at = st.levels[0].coord.min(0), u["at"]
        rm, em = at.get("roughmetal", (0, 0)), at.get("emission", (0, 0))
        ints += [[*lo, u["first"]], [len(st.levels[0]), *at["colour"], rm[0]], [rm[1], *em, 0]]
    if not ints:
        return None
    blocks = tuple(_tiles(st) for st in stores)
    same = was is not None and _alike(was, stores)
    if same:
        assert was is not None
        keys, bricks, texels, runs = was.keys, was.bricks, *_changed(was, stores, blocks, unique)
    else:
        ks, bs = [], []
        order = []
        for st in stores:
            L = st.levels[0]
            k = _key(L.coord - L.coord.min(0))
            o = np.argsort(k)
            order.append(o)
            ks.append(k[o])
            bs.append(np.stack([L.facing.astype(np.uint32), L.tile_first.astype(np.uint32)], 1)[o])
        keys, bricks, runs = np.concatenate(ks), np.concatenate(bs), {}
        texels = {c: np.concatenate([np.zeros(0, np.uint32)] + [_decode(st, c, np.arange(st.levels[0].ntiles))
                                                                for st, b in zip(stores, blocks, strict=True) if c in b])
                  for c in CHANNELS}
    return Pack(np.asarray(rows, np.float32), np.asarray(ints, np.int32), keys, bricks, texels, painted, tuple(stores),
                blocks, weakref.ref(was) if same else None, runs)


def _alike(was: Pack, stores: list) -> bool:
    """The same bricks, facings and texel sizes as ``was``: only what the texels say can differ."""
    if len(was.stores) != len(stores):
        return False
    for a, b, tiles in zip(was.stores, stores, was.blocks, strict=True):
        la, lb = a.levels[0], b.levels[0]
        if a is b:
            continue
        if len(la) != len(lb) or set(tiles) != set(_tiles(b)):
            return False
        if any((a.tile_channels[c].r, a.tile_channels[c].codec) != (b.tile_channels[c].r, b.tile_channels[c].codec) for c in tiles):
            return False
        if not all(x is y or np.array_equal(x, y) for x, y in ((la.coord, lb.coord), (la.facing, lb.facing),
                                                                (la.tile_first, lb.tile_first))):
            return False
    return True


def _changed(was: Pack, stores: list, blocks: tuple, unique: dict) -> tuple[dict, dict]:
    """(texels, runs): ``was``'s texels with the changed tiles decoded anew."""
    texels, runs = dict(was.texels), {}
    for st, old, new in zip(stores, was.blocks, blocks, strict=True):
        n = st.levels[0].ntiles
        for c in new:
            if new[c] is old[c]:
                continue
            ti = np.nonzero((new[c].reshape(n, -1) != old[c].reshape(n, -1)).any(1))[0]
            if not len(ti):
                continue
            r, t0 = unique[id(st)]["at"][c]
            rr = r * r
            if texels[c] is was.texels[c]:
                texels[c] = texels[c].copy()
            texels[c][t0:t0 + n * rr].reshape(n, rr)[ti] = _decode(st, c, ti).reshape(-1, rr)
            for run in np.split(ti, np.nonzero(np.diff(ti) != 1)[0] + 1):
                runs.setdefault(c, []).append((t0 + int(run[0]) * rr, len(run) * rr))
    return texels, runs


# -- which fields have paint ------------------------------------------------------------------------------------------
_recent: list = []  # weak references to the last packs: a stroke or a move takes its texels from one of them
_lock = threading.Lock()


def _like(parts: list) -> Pack | None:
    """A pack still in use that shows the same stores (a moved object), or ones that differ in texels only (a stroke)."""
    with _lock:
        packs = [p for r in _recent if (p := r()) is not None]
    stores = list({id(st): st for st, _m in parts}.values())
    return next((p for p in packs if len(p.stores) == len(stores) and all(a is b for a, b in zip(p.stores, stores, strict=True))),
                None) or next((p for p in packs if p.painted and _alike(p, stores)), None)


def of_field(f) -> Pack | None:
    """The paint of a FieldModel, or None. Kept with the field, so asking again costs nothing. (Geometry thread.)"""
    if f is None or not hasattr(f, "cached"):
        return None

    def make():
        from ..core.import_nodes import store_instances, textured_parts

        parts = textured_parts(f)
        if parts is None:
            return None
        parts = [x for st, m in parts for x in store_instances(st, m)]
        out = pack(parts, is_painted(f), _like(parts))
        if out is not None:
            with _lock:
                _recent.insert(0, weakref.ref(out))
                del _recent[16:]
        return out

    return f.cached(("paint_view",), make)


def is_painted(f) -> bool:
    """Whether a Paint Surface node made ``f``."""
    from ..core.field_nodes import unpainted

    return unpainted(f) is not f


# -- the shader's read, on the processor ---------------------------------------------------------------------------------
def read(p: Pack, x: np.ndarray, n: np.ndarray) -> dict | None:
    """What ``paint_at`` gives at one surface point ``x`` with normal ``n``: colour (sRGB 0..1), roughness, metal, glow;
    None where nothing is near."""
    x, n = np.asarray(x, np.float64), np.asarray(n, np.float64)
    near = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]
    for reach in (0, 1):
        for i in range(p.parts):
            inv, at = p.rows[4 * i:4 * i + 3].astype(np.float64), p.rows[4 * i + 3].astype(np.float64)
            g = (inv[:, :3] @ x + inv[:, 3] - at[:3]) / at[3]
            nl = inv[:, :3] @ n
            order = np.argsort(-np.abs(nl), kind="stable")
            for a in order[:2]:
                f, best, hit = 2 * int(a) + int(nl[a] < 0), 1e30, None
                for o in ([(0, 0, 0)] if reach == 0 else near):
                    loc = g - np.floor(g) - o
                    gap = float((np.maximum(-loc, 0) ** 2 + np.maximum(loc - 1, 0) ** 2).sum())
                    t = _tile(p, i, np.floor(g).astype(int) + o, f)
                    if t >= 0 and gap < best:
                        best, hit = gap, (t, loc)
                if hit is not None:
                    return _sample(p, i, *hit, int(a))
    return None


def _tile(p: Pack, i: int, b, f: int) -> int:
    lo, first, n = p.ints[3 * i, :3], int(p.ints[3 * i, 3]), int(p.ints[3 * i + 1, 0])
    b = np.asarray(b) - lo
    if (b < 0).any() or (b > SIDE).any():
        return -1
    k = _key(b)
    j = first + int(np.searchsorted(p.keys[first:first + n], k))
    if j >= first + n or p.keys[j] != k:
        return -1
    mask, t = (int(v) for v in p.bricks[j])
    return t + bin(mask & ((1 << f) - 1)).count("1") if mask >> f & 1 else -1


def _sample(p: Pack, i: int, t: int, loc, a: int) -> dict:
    uv = np.clip(np.delete(loc, a), 0.0, 1.0)
    (_, rc, tc, rr), (tr, re, te, _z) = p.ints[3 * i + 1], p.ints[3 * i + 2]

    def tex(ch, r, t0):
        q = np.clip(uv * r - 0.5, 0.0, r - 1.0)
        q0 = np.minimum(q.astype(int), r - 2)
        w = q - q0
        out = np.zeros(4)
        for du in (0, 1):
            for dv in (0, 1):
                v = int(p.texels[ch][t0 + t * r * r + (q0[1] + dv) * r + q0[0] + du])
                c = np.array([v & 255, v >> 8 & 255, v >> 16 & 255, 0], np.float64) / 255.0
                if ch == "emission":
                    c *= 2.0 ** ((v >> 24) - 128)
                out += c * (w[0] if du else 1 - w[0]) * (w[1] if dv else 1 - w[1])
        return out[:3]

    rm = tex("roughmetal", rr, tr) if rr else None
    return {"colour": tex("colour", rc, tc), "roughness": None if rm is None else rm[0], "metal": None if rm is None else rm[1],
            "emission": tex("emission", re, te) if re else np.zeros(3)}
