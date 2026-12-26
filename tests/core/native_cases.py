# SPDX-License-Identifier: GPL-3.0-or-later
"""One call per kernel of the compiled core, and harder cases for some, with the answers they must give.

``tests/data/native/reference.npz`` holds the answers of the numpy copies the kernels were written against, saved
before those copies were removed (docs/plans/remove-numpy-fallback.md). ``test_native_reference.py`` compares.
A new kernel adds a call to CALLS; ``python tests/core/native_cases.py NAME...`` then stores the compiled core's
answers for those names only, so check them against a formula first. Never rewrite an answer to make a test pass.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

from orrunfx.core import framecache, lod, meshstream, native

REFERENCE = Path(__file__).resolve().parents[1] / "data" / "native" / "reference.npz"

# One call per kernel, through its public wrapper. Each returns something comparable.
G = np.random.default_rng(7)
P64 = G.normal(size=(300, 3))
P32 = P64.astype(np.float32)
OWNER = G.integers(0, 6, 300).astype(np.int64)
VALS = G.normal(size=(300, 2))
ROT = G.normal(size=(300, 4)).astype(np.float32)
SCALE = (G.random((300, 3)) * 0.1 + 1e-3).astype(np.float32)
ALB = G.random((300, 3)).astype(np.float32)
OPA = G.random(300).astype(np.float32)


def _mesh():
    r = c = 40
    u, v = np.meshgrid(np.linspace(0, 10, c), np.linspace(0, 10, r))
    P = np.stack([u.ravel(), v.ravel(), np.sin(u.ravel()) * np.cos(v.ravel())], 1).astype(np.float32)
    i = (np.arange(r - 1)[:, None] * c + np.arange(c - 1)[None, :]).ravel()
    C = np.concatenate([np.stack([i, i + 1, i + c + 1], 1), np.stack([i, i + c + 1, i + c], 1)]).astype(np.int64)
    box = (P.min(0).astype(np.float64), P.max(0).astype(np.float64))
    _, levels, err, _, _, _ = meshstream.bucket_levels(C, P, box, 256)
    return [x for lv in levels for x in lv] + [err]


def _splat_levels():
    at = {"scale": SCALE, "rot": ROT, "color": ALB, "opacity": OPA,
          "material": OWNER.astype(np.int32) % 3, "shell": np.zeros(300, np.uint8)}
    pl = lod.PointLOD.build(P32, lod.splat_radius(SCALE), 64)
    # rot and scale agree as Gaussians, not as numbers (axes up to sign): the "splat levels" cases below compare those
    keys = ("center", "color", "opacity", "material", "shell")
    return [lv[k] for lv in lod.splat_levels(pl, P32, at) for k in keys]


def _cache(tmp: Path):
    arrays = {"P": P32, "ids": OWNER}
    with framecache.open_writer(tmp / "c.orc", codec="raw") as w:
        for f in range(3):
            for k, v in arrays.items():
                w.write_array(f, k, v + f)
            w.commit(f)
    r = framecache.open_reader(tmp / "c.orc")
    return [r.read_array(f, k) for f in r.frames() for k in arrays]


def _lod_select():
    k = 8
    err = np.cumsum(np.random.default_rng(1).random((3, k)), axis=0)
    err[0] = 0.0
    nodes = np.array([[64] * k, [8] * k, [1] * k], np.int64)
    lo = np.arange(k * 3, dtype=np.float64).reshape(k, 3)
    return list(native.lod_select(err, nodes, lo, lo + 1.0, (0.0, 0.0, 0.0), 500.0, 1.0, budget=100))


def _field():
    from orrunfx.unified.baseline import reference_field

    return reference_field("hard")


def _bricks():
    from orrunfx.unified import bricks

    st = bricks.build(_field(), 0.05, edges=None)
    return [x for lv in st.levels for x in (lv.coord, lv.sdf)]


def _sdf_eval():
    from orrunfx.unified import sdf_native

    return sdf_native.distance(_field())(P64 * 0.3)


def _sdf_program():
    """Batches of a field with a deform go through a kept program."""
    from orrunfx.core.commands import Engine

    e = Engine()
    e.create_node("field_box", name="bar", params={"size": [0.6, 0.6, 1.0]})
    e.create_node("field_simple_deform", name="twist", params={"mode": "twist", "angle": 90.0})
    e.connect("bar", "field", "twist", "field")
    return e.field("twist").distance(np.tile(P64 * 0.3, (2, 1)))


def _store():
    from orrunfx.unified import bricks

    return bricks.BrickStore.from_field(_field(), 0.04)


def _layout_index():
    from orrunfx.unified import layout

    ix = layout.index(_store())
    return [ix.top, *ix.child[1:], ix.edge_slot, ix.edge_bits, ix.edge_first]


def _layout_find():
    from orrunfx.unified import layout

    st = _store()
    q = np.concatenate([st.levels[0].coord, st.levels[0].coord + 1, [[0, 0, 0], [5000, 0, 0]]])
    cells = np.stack([np.arange(600) % len(st.levels[0]), (np.arange(600) * 37) % 513], 1)
    return list(layout.lookup(st, 0, q, cells))


def _edges():
    from orrunfx.unified import bricks

    L = bricks.BrickStore.from_field(_field(), 0.04).levels[0]
    return [L.edge_cell, L.edge_planes]


def _brick_gen():
    from orrunfx.unified import bricks
    from orrunfx.unified import gen as GN

    g = GN.new_gen(bricks.BrickStore.from_field(_field(), 0.04))
    g2, d = g.edit({"kind": "sphere", "centre": (0.1, 0.1, 0.1), "radius": 0.15}, "subtract", 0.02)
    g3, d3 = g2.edit({"kind": "capsule", "a": (-0.2, 0, 0), "b": (0.2, 0, 0), "radius": 0.1}, "offset", 0, 0.01)
    out = [*g3.level(0), *g3.edges(), np.array([g3.bytes_alone([g2]), g3.nbytes()], np.int64)]
    for x in (*d["levels"], *d3["levels"]):
        out += [x["changed"], x["added"], x["removed"]]
    return out


def _tile_lsq():
    from orrunfx.unified import colour_quality as Q

    rng = np.random.default_rng(3)
    n, r = 4000, 4
    t = rng.integers(0, 20, n)
    tx, ty = rng.uniform(0, r, n), rng.uniform(0, r, n)
    idx, w = Q._bilerp(tx, ty, r)
    idx = idx + (t * r * r).astype(np.int32)[:, None]
    c = rng.uniform(0, 255, (n, 3)).astype(np.float32)
    return Q.lsq(idx, w, c, np.full((20 * r * r, 3), 128, np.float32), 30, 0.02, r * r)


def _tile_part():
    from orrunfx.unified import colour as C

    rng = np.random.default_rng(4)
    u, v = np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 1, 9))
    pts = np.stack([u.ravel(), v.ravel(), 0.2 * np.sin(5 * u.ravel()) * v.ravel()], 1)
    i = (np.arange(8)[:, None] * 9 + np.arange(8)[None, :]).ravel()
    tris = np.concatenate([np.stack([i, i + 1, i + 10], 1), np.stack([i, i + 10, i + 9], 1)])
    uv = np.stack([u.ravel() * 1.7 - 0.3, v.ravel()], 1).astype(np.float32)  # wraps around the texture
    return C.Part(pts, tris, uv, rng.integers(0, 256, (13, 11, 3), np.uint8))


def _tile_raster():
    from orrunfx.unified import colour_quality as Q

    return list(Q.raster([_tile_part(), _tile_part()], 0.013, np.array([-0.1, -0.1, -0.3]), where=True))


def _tile_fit_prep():
    from orrunfx.unified import colour_quality as Q

    p, d, c = Q.raster([_tile_part()], 0.013, np.array([-0.1, -0.1, -0.3]))
    t = Q.Tiles(0.1, 4).fit(p, d.astype(np.int64), c, iters=0)
    return [t.keys, t.img]


def _tile_dilate():
    from orrunfx.unified import colour as C

    rng = np.random.default_rng(5)
    img = rng.uniform(0, 255, (40, 4, 4, 3)).astype(np.float32)
    filled = rng.random((40, 4, 4)) < 0.15
    filled[0] = False  # a tile with nothing: the caller's fallback
    return C._dilate(img, filled)


def _bc_blocks():
    rng = np.random.default_rng(6)
    b = rng.uniform(0, 255, (300, 16, 3)).astype(np.float32)
    b[:20] = 40.0  # flat blocks (equal ends)
    b[20:40] = np.linspace(0, 255, 16, dtype=np.float32)[None, :, None]  # one line
    b[40:50] = 255.0
    return b


def _bc7():
    from orrunfx.unified import blocks as BC

    e = BC.bc7_encode(_bc_blocks())
    return [e, BC.bc7_decode(e)]


def _bc4():
    from orrunfx.unified import blocks as BC

    e = BC.bc4_encode(_bc_blocks()[..., 1])
    return [e, BC.bc4_decode(e)]


def _brick_rows():
    L = _store().levels[0]
    q = np.concatenate([L.coord.astype(np.int64), L.coord.astype(np.int64) + 1, [[-1, 0, 0], [1 << 21, 0, 0]]])
    return L.find(q)


def _apron():
    from orrunfx.unified import bricks

    return bricks.apron(_store())


def lumpy_ball():
    """(points, triangles) of a closed ball for the mesh queries."""
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 24, endpoint=False), np.linspace(0.1, np.pi - 0.1, 12))
    r = 1.0 + 0.1 * np.sin(3 * u) * np.cos(2 * v)
    V = np.stack([r * np.sin(v) * np.cos(u), r * np.sin(v) * np.sin(u), r * np.cos(v)], -1).reshape(-1, 3)
    V = np.vstack([V, [[0, 0, 1.2]], [[0, 0, -1.2]]])
    T = []
    for i in range(11):
        for j in range(24):
            a, b, c, d = i * 24 + j, i * 24 + (j + 1) % 24, (i + 1) * 24 + j, (i + 1) * 24 + (j + 1) % 24
            T += [[a, c, b], [b, c, d]]
    T += [[288, j, (j + 1) % 24] for j in range(24)] + [[289, 264 + (j + 1) % 24, 264 + j] for j in range(24)]
    return V, np.array(T)


def _mesh_query():
    from orrunfx.unified.meshquery import MeshQuery

    mq = MeshQuery(*lumpy_ball())
    p = np.random.default_rng(5).uniform(-1.5, 1.5, (200, 3))
    d = np.random.default_rng(6).normal(size=(200, 3))
    return list(mq.query(p)) + list(mq.ray(p, d, 5.0))


def _box_mesh():
    from orrunfx.destruction import fracture

    v, f = fracture.box_mesh((0.5, 0.3, 0.4))
    return v, np.asarray(f, np.int64)


def _winding_inside():
    from orrunfx.destruction import fracture

    return fracture.winding_inside(P64 * 0.4, *_box_mesh())


def _voxel_fill():
    from orrunfx.audio.modal import tetmesh

    m = tetmesh.voxelize(*_box_mesh(), 0.11)
    return [m.vertices, m.tets, m.surface]


def _quad_positions():
    from orrunfx.unified import bricks
    from orrunfx.unified import quadmesh as QM

    model = QM.gate_parts()["knob"]
    q = QM.remesh(bricks.BrickStore.from_field(model, 0.02), model, faces=300, iters=4, uv=False)
    return [q.V, q.F]


def _triplanar_read():
    from orrunfx.paint.fills import _triplanar

    g = np.random.default_rng(3)
    img, w = g.random((7, 9, 4)), g.random((300, 3)) ** 4
    w[:100] = np.eye(3)[g.integers(0, 3, 100)]  # square to an axis
    w[100:120] = 0.0
    q = P64 * 3.0
    q[:4] = [[0.0, 1.0, -1.0], [-1e-18, 0.5, 2.0], [1.0, 1.0, 1.0], [-7.25, 1e6, 0.0]]  # on the seams, and far out
    return [*_triplanar(img, q, w, (0.7, -0.7)), _triplanar(img, q, w)[0]]


def _land_noise():
    from orrunfx.terrain import noise

    x, y = P64[:, 0] * 900.0, P64[:, 1] * 900.0
    return [noise.fbm(x, y, 5, 240.0, 5, 2.1, 0.55, 7), noise.ridged(x, y, 5, 240.0, 5, 2.1, 0.55, 7), noise.gradient(x / 50, y / 50, -3, 2)]


def _land_layers():
    from orrunfx.terrain import fmath

    g = np.random.default_rng(6).random((3, 9, 12))
    x, y = P64[:, 0] * 5.0 + 5.0, P64[:, 1] * 4.0 + 4.0  # some past the border
    return fmath.layers(list(g), [True, False, True], x, y)


def lzw(data: bytes) -> bytes:
    """Packed as a TIFF block is (TIFF 6.0, section 13), in the plainest way."""
    table, wide, at = {bytes([i]): i for i in range(256)}, 9, b""
    codes = lambda n: format(n, f"0{wide}b")  # noqa: E731
    bits = codes(256)
    for b in data:
        if at + bytes([b]) in table:
            at += bytes([b])
            continue
        bits += codes(table[at])
        table[at + bytes([b])] = len(table) + 2
        at = bytes([b])
        if len(table) + 2 == 4095:
            bits += codes(256)
            table, wide = {bytes([i]): i for i in range(256)}, 9
        else:
            wide = max(9, (len(table) + 2).bit_length())
    bits += codes(table[at])
    bits += codes(257)
    bits += "0" * (-len(bits) % 8)
    return int(bits, 2).to_bytes(len(bits) // 8, "big")


def packed() -> bytes:
    g = np.random.default_rng(8)
    return bytes(9000) + g.integers(0, 256, 9000, np.uint8).tobytes() + np.repeat(g.integers(0, 4, 3000, np.uint8), 3).tobytes()


def _tiff_lzw():
    return native.core("tiff_lzw").tiff_lzw(lzw(packed()), len(packed()))


def _erosion():
    y, x = np.mgrid[0:40, 0:48] / 10.0
    h = 300.0 * (x % 1.7) * (y % 1.3) + 20.0 * P64[: 40 * 48 // 300 + 1, 0].sum() + 9.0 * np.random.default_rng(4).random(x.shape)
    one = np.ones_like(h)
    e = native.core("Erosion").Erosion(h, 30.0, one * 1e-3, one + 0.5 * (x > 2), one, np.zeros(h.shape, bool), one * 0.5, 9, (40.0, 0.7, 0.1, 0.05))
    e.run(4, 2000.0, 2e-5, 0.45, 0.6, 0.01, 31.0, 60.0, 0.2, -1e30)
    e.valley_floors(3.0, 1e4, 1e6)
    return [*e.result(), e.channels(2e4)]


def _cliff_cut():
    from orrunfx.terrain import cliffs
    from orrunfx.terrain.core import Terrain

    t = Terrain({"seed": 2, "size": 64, "cell": 4.0}, {"steps": 1, "years": 1.0, "uplift": 0.0, "base_relief": 0.0, "talus": 80.0}).with_feature(
        {"kind": "spline", "spline": "ridge", "points": "20 -200; 20 200", "width": 20.0, "soft": 30.0, "height": 60.0})  # a wall through the middle
    c = cliffs.Cliffs(t, {"kind": "cliffs", "rock": "sandstone", "block": 4.0, "slope": 32.0})
    skin = c.skin((-20.0, -20.0, 20.0, 20.0))
    q = P64[:300] * 6.0
    q[:, 2] += t.height(q[:, 0], q[:, 1])
    ground = skin.near(q)[0]
    return [c.carve(q, ground, np.ones(len(q)), skin, 0.25)]


def _rock_waves():
    from orrunfx.rocks import noise

    p = P64 * 9.0
    p[:3] = [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [-2.5, -2.5, 7.0]]  # on the lattice, and where corners tie
    return [noise.facets(p, 3), noise.smooth(p, 4), noise.rough(p, 5, 2.0, 0.1, 0.7, 0.4)]


def _phasor_sums():
    from orrunfx.terrain import phasor

    a = P64[:, 2] * 3.0
    wx, wy = np.cos(a), np.sin(a)
    x, y = P64[:, 0] * 900.0, P64[:, 1] * 900.0
    x[:3], y[:3] = [0.0, -48.0, 1e5], [0.0, 48.0, -1e5]  # on the lattice, and far out
    return [*phasor.phasor(x, y, wx, wy, 24.0, 7, 7001), *phasor.phasor(x.reshape(-1, 2), y.reshape(-1, 2), 1.0, 0.0, 8.0, 7)]


def _feather_beside():
    from orrunfx.hair import feather_layers as FL

    k = np.linspace(0.0, 1.0, 9)
    a = P64[:20, 2:] * 2.0
    P = np.stack([P64[:20, :1] + 0.3 * k * np.sin(a), P64[:20, 1:2] + k, 0.4 * k**2 * np.cos(a)], -1)
    s = FL.Sheets(P, np.tile([0.1, 0.0, 1.0], (20, 9, 1)), np.tile(0.2 * np.sin(np.pi * k), (20, 2, 1)), np.full(20, 0.5))
    j = np.arange(20)
    q = np.concatenate([s.samples((j + 1) % 20)[:, :, ::2].reshape(20, -1, 3), s.P], 1)  # near ones, and points on the shaft itself
    return FL.beside(s.P, s.T, s.N, s.X, s.wide, s.cup, s.L, j, q.reshape(-1, 3))


def _ground_heights():
    from orrunfx.look import ground

    a, b = (np.random.default_rng(k).random((n, n, 1)).astype(np.float32) for k, n in enumerate((64, 32)))
    u, v = P64[:, 0] * 40.0, P64[:, 1] * 40.0
    u[:3], v[:3] = [0.0, -3.0, 0.25], [0.0, 1.0, -0.5]  # on the lattice
    return [ground._laid(a, b, t, u, v, 19) for t in (0.0, 0.3)]


CALLS = {
    "transform_points": lambda t: native.transform_points(P64, np.diag([2.0, 1.0, 0.5]), translate=(1, 2, 3)),
    "unit_rows": lambda t: native.unit_rows(P64.copy()),
    "any_out_of_range": lambda t: native.any_out_of_range(OWNER, 5),
    "segment_first": lambda t: native.segment_first(OWNER, 6),
    "segment_reduce": lambda t: native.segment_reduce(VALS, OWNER, 6, "max"),
    "segment_reduce_into": lambda t: native.segment_reduce_into(np.zeros((6, 2)), VALS, OWNER, "sum"),
    "chunk_bounds": lambda t: list(native.chunk_bounds(P32, 7)),
    "morton_order": lambda t: native.morton_order(P32),
    "morton_codes": lambda t: native.morton_codes(P32),
    "lod_cluster": lambda t: list(native.lod_cluster(P32, OPA, np.array([0, 50, 120, 299]))),
    "lod_select": lambda t: _lod_select(),
    "mesh_levels": lambda t: _mesh(),
    "splat_levels": lambda t: _splat_levels(),
    "unique_pairs": lambda t: native.unique_pairs(OWNER, OWNER[::-1]),
    "pack_splats": lambda t: native.pack_splats(SCALE, ROT, ALB, OPA),
    "unpack_splats": lambda t: list(native.unpack_splats(native.pack_splats(SCALE, ROT, ALB, OPA)).values()),
    "quantize_chunks": lambda t: native.quantize_chunks(P32, P32.min(0)[None], P32.max(0)[None], 300),
    "dequantize_chunks": lambda t: native.dequantize_chunks(
        native.quantize_chunks(P32, P32.min(0)[None], P32.max(0)[None], 300), P32.min(0)[None], P32.max(0)[None], 300),
    "concat_bytes": lambda t: native.concat([P32, P32[:5], P32[:0]]),
    "concat_offset_i64": lambda t: native.concat_offset([OWNER, OWNER[:9]], [0, 300]),
    "CacheWriter": _cache,
    "CacheReader": _cache,
    "brick_build": lambda t: _bricks(),
    "sdf_eval": lambda t: _sdf_eval(),
    "SdfProgram": lambda t: _sdf_program(),
    "brick_index": lambda t: _layout_index(),
    "brick_find": lambda t: _layout_find(),
    "brick_apron": lambda t: _apron(),
    "brick_edges": lambda t: _edges(),
    "tile_lsq": lambda t: _tile_lsq(),
    "tile_raster": lambda t: _tile_raster(),
    "tile_fit_prep": lambda t: _tile_fit_prep(),
    "tile_dilate": lambda t: _tile_dilate(),
    "brick_rows": lambda t: _brick_rows(),
    "bc7_encode": lambda t: _bc7(),
    "bc7_decode": lambda t: _bc7(),
    "bc4_encode": lambda t: _bc4(),
    "bc4_decode": lambda t: _bc4(),
    "BrickGen": lambda t: _brick_gen(),
    "MeshBvh": lambda t: _mesh_query(),
    "winding_inside": lambda t: _winding_inside(),
    "voxel_fill": lambda t: _voxel_fill(),
    "rock_waves": lambda t: _rock_waves(),
    "feather_beside": lambda t: _feather_beside(),
    "ground_heights": lambda t: _ground_heights(),
    "phasor_sums": lambda t: _phasor_sums(),
    "cliff_cut": lambda t: _cliff_cut(),
    "quad_positions": lambda t: _quad_positions(),
    "triplanar_read": lambda t: _triplanar_read(),
    "land_noise": lambda t: _land_noise(),
    "land_layers": lambda t: _land_layers(),
    "tiff_lzw": lambda t: _tiff_lzw(),
    "Erosion": lambda t: _erosion(),
}


# -- harder cases ---------------------------------------------------------------------------------------------------
def _cube_points(n, seed):
    return np.random.default_rng(seed).normal(size=(n, 3)).astype(np.float32)


def _more_chunks():
    p = _cube_points(5000, 0)
    p[7, 1] = np.nan  # a NaN makes that chunk's bounds NaN on that axis
    box = ([-1, -1, -1], [1, 1, 1])  # points outside the box clamp to its faces
    order = native.morton_order(p)
    first = np.arange(0, 5000, 9)
    return [*native.chunk_bounds(p, 512), order, native.morton_order(p, *box), native.morton_codes(p),
            *native.lod_cluster(p[order], np.random.default_rng(2).random(5000).astype(np.float32), first)]


def select_table(k, levels=22, seed=0):
    """Chunk tables shaped like a real LOD: errors grow with the level, nodes shrink, boxes in a grid."""
    g = np.random.default_rng(seed)
    side = int(np.ceil(k ** (1 / 3)))
    lo = np.stack(np.unravel_index(np.arange(k), (side, side, side)), 1).astype(np.float64) * 10.0
    err = np.cumsum(g.random((levels, k)) * 0.05, axis=0)
    err[0] = 0.0
    nodes = np.maximum(65536 >> np.minimum(np.arange(levels), 16), 1)[:, None].repeat(k, 1).astype(np.int64)
    return err, nodes, lo, lo + 10.0


def _more_select():
    out = []
    for k in (1, 5, 33, 2000):
        table = select_table(k, seed=k)
        g = np.random.default_rng(k)
        for _ in range(4):
            eye = g.random(3) * 10.0 * k ** (1 / 3)
            for budget in (None, 1, 50_000, 10_000_000):
                vis = g.random(k) < 0.7 if g.random() < 0.5 else None
                out += native.lod_select(*table, eye, 1158.0, float(g.choice([0.5, 1.0, 4.0])), budget, vis)
    return out


def _more_mesh_levels():
    r, c = 60, 70
    u, v = np.meshgrid(np.linspace(0, 100, c), np.linspace(0, 100, r))
    P = np.stack([u.ravel(), v.ravel(), 3 * np.sin(u.ravel() * 0.3) * np.cos(v.ravel() * 0.2)], 1).astype(np.float32)
    i = (np.arange(r - 1)[:, None] * c + np.arange(c - 1)[None, :]).ravel()
    C = np.concatenate([np.stack([i, i + 1, i + c + 1], 1), np.stack([i, i + c + 1, i + c], 1)]).astype(np.int64)
    a = meshstream.bucket_levels(C, P, (P.min(0).astype(np.float64), P.max(0).astype(np.float64)), 512)
    return [a[0], a[2], *(x for lv in a[1] for x in lv)]


def splats(n, seed=0, mat_range=5, flat=False):
    g = np.random.default_rng(seed)
    p = (g.random((n, 3)) * 10).astype(np.float32)
    s = (g.random((n, 3)) * 0.02 + 1e-4).astype(np.float32)
    if flat:
        s[:, 2] = 1e-6
    return p, {
        "scale": s,
        "rot": g.normal(size=(n, 4)).astype(np.float32),
        "color": g.random((n, 3)).astype(np.float16),
        "opacity": g.random(n).astype(np.float32),
        "material": g.integers(0, mat_range, n).astype(np.int32),
        "shell": g.integers(0, 3, n).astype(np.uint8),
    }


def _gaussians(levels):
    """The coarse levels as Gaussians relative to their size: axes are only defined up to order and sign."""
    out = []
    for d in levels[1:]:
        s = d["scale"].astype(np.float64)
        big = np.maximum(s.max(axis=1), 1e-12)
        R = lod._matrix_from_quat(d["rot"].astype(np.float64))
        out += [d[k] for k in ("center", "color", "opacity", "material", "shell")]
        out += [np.sort(s, 1) / big[:, None], np.einsum("nij,nj,nkj->nik", R, s * s, R) / big[:, None, None] ** 2, big]
    return out


class _Lv:
    def __init__(self, first, m, n):
        self.first, self.R = first, np.zeros(m, np.float32)
        self.count = None if first is None else np.diff(np.append(first, n))

    def __len__(self):
        return len(self.R)


class _Lod:
    def __init__(self, order, firsts, n):
        self.order = order
        self.levels = [_Lv(None, n, n)] + [_Lv(np.asarray(f, np.int64), len(f), n) for f in firsts]


def _more_splat_levels():
    out = []
    for n, chunk, flat in ((1, 4096, False), (40, 4096, False), (3000, 1024, True)):
        p, at = splats(n, seed=n, flat=flat)
        out += _gaussians(lod.splat_levels(lod.PointLOD.build(p, lod.splat_radius(at["scale"]), chunk), p, at))
    p, at = splats(3000, seed=3, mat_range=2)
    p[:700] = p[0]  # many splats on one spot
    at["scale"][700:1300] = 0.01  # round splats: repeated eigenvalues, any axes
    at["opacity"][1300:1800] = 0.0  # transparent ones still get a shape
    at["scale"][1800:2100] = 0.0  # zero-sized
    at["material"][2100:] = np.arange(900) * 1_000_003 - 10**9  # a range too wide for a table: sorted path
    out += _gaussians(lod.splat_levels(lod.PointLOD.build(p, lod.splat_radius(at["scale"]), 1024), p, at))
    p, at = splats(1000, seed=9)
    firsts = [np.arange(0, 1000, 10), np.arange(0, 1000, 15), [0, 333, 500], [0]]  # 15 cuts through 10s: leaves
    return out + _gaussians(lod.splat_levels(_Lod(np.random.default_rng(1).permutation(1000), firsts, 1000), p, at))


def _more_pack():
    g = np.random.default_rng(3)
    n = 3000
    s = (g.random((n, 3)) * 0.05 + 1e-6).astype(np.float32)
    s[::3, 2] = 0.0  # surfels
    s[1:6:2, 0] = [1.2e-7, 2900.0, 1e-3]  # the ends of the documented range
    c = g.uniform(-0.02, 3.0, (n, 3)).astype(np.float32)
    o = g.uniform(-0.2, 1.2, n).astype(np.float32)  # clamped
    a = native.pack_splats(s, g.normal(size=(n, 4)).astype(np.float32), c, o, g.integers(0, 65536, n), g.integers(0, 256, n))
    return [a, *native.unpack_splats(a).values()]


def _cache_bytes():
    """The raw file itself: caches written by earlier versions must stay readable."""
    with tempfile.TemporaryDirectory() as tmp:
        with framecache.open_writer(Path(tmp) / "c.orc", codec="raw", chunk_rows=40) as w:
            w.write_array(0, "fluid/P", P32[:100])
            w.write_array(0, "ids", OWNER[:7])
            w.commit(0)
        return np.frombuffer((Path(tmp) / "c.orc").read_bytes(), np.uint8)


def box_part():
    from orrunfx.unified import colour as C

    V = np.array([(x, y, z) for z in (0, 1) for y in (0, 1) for x in (0, 1)], float) * 0.5 - 0.25
    T = np.array([[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4], [2, 6, 3], [3, 6, 7],
                  [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]])
    return C.Part(V, T, np.zeros((8, 2)), np.zeros((4, 4, 3), np.uint8))


def _more_edges():
    """Sharp-edge records: small batches, a field only Python can read, a mesh, creases next to cell faces."""
    from orrunfx.fields.core.recipe import Recipe

    from orrunfx.unified import bricks as B
    from orrunfx.unified import materials as M
    from orrunfx.unified import sdf_native as S

    m = _field()
    lo, hi = m.bounds()
    cell = float((hi - lo).max()) / 64
    dist = S.distance(m)
    python = B.BrickStore.from_distance(dist, m.bounds(), cell, lipschitz=m.lipschitz())
    knife = Recipe(name="kn", root="kn", nodes={
        "bx": {"kind": "box", "size": [0.3, 0.24, 0.2], "transform": {"translate": [0.0013, 0.001, 0.0011]}},
        "cut": {"kind": "box", "size": [0.12, 0.1, 0.2], "transform": {"rotate": [0, 0, 2], "translate": [0.0207, 0.0103, 0.0802]}},
        "kn": {"kind": "subtract", "children": ["bx", "cut"]},
    })
    stores = (B.BrickStore.from_field(m, cell, batch=3000), python, M.part_store(box_part(), 0.04, edges=30.0),
              B.BrickStore.from_field(knife, 0.01))
    return [x for st in stores for x in (st.levels[0].edge_cell, st.levels[0].edge_planes)]


def _mesh_distance():
    from orrunfx.unified import meshsdf

    th, ph = np.meshgrid(np.linspace(0, np.pi, 20), np.linspace(0, 2 * np.pi, 40), indexing="ij")
    P = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1).reshape(-1, 3)
    i = (np.arange(19)[:, None] * 40 + np.arange(39)[None]).ravel()
    T = np.concatenate([np.stack([i, i + 40, i + 1], 1), np.stack([i + 1, i + 40, i + 41], 1)])
    return meshsdf.distance(P, T)[0](np.random.default_rng(4).normal(size=(500, 3)))


SPHERE = {"kind": "sphere", "centre": (0.45, 0.0, 0.0), "radius": 0.2}
EDITS = [
    (SPHERE, "union", 0.0, 0.0),
    (SPHERE, "union", 0.05, 0.0),
    ({"kind": "box", "centre": (0, 0.35, 0), "half": (0.2, 0.2, 0.2), "round": 0.03}, "subtract", 0.0, 0.0),
    ({"kind": "box", "centre": (0, 0, 0), "half": (0.3, 0.3, 0.3), "round": 0.02}, "intersect", 0.02, 0.0),
    ({"kind": "capsule", "a": (-0.4, 0, 0), "b": (0, 0, 0.4), "radius": 0.08}, "offset", 0.0, 0.01),
    ({"kind": "sphere", "centre": (0, 0, 0.45), "radius": 0.1}, "offset", 0.0, -0.02),
    ({"kind": "sphere", "centre": (1.2, 0, 0), "radius": 0.2}, "union", 0.0, 0.0),  # grows the dense top grid
]


def _brick_edits():
    """Each step's content hash (every brick, page and edge record is in it), sizes and dirty lists."""
    from orrunfx.unified import bricks as B
    from orrunfx.unified import gen as GN

    out = []
    for dist, half, cell, edges in ((lambda p: np.linalg.norm(p, axis=1) - 0.4, 0.4, 0.02, None),
                                    (lambda p: np.maximum(np.abs(p).max(1) - 0.3, np.linalg.norm(p, axis=1) - 0.45), 0.3, 0.02, 30.0)):
        g = GN.new_gen(B.BrickStore.from_distance(dist, (np.full(3, -half), np.full(3, half)), cell, edges=edges))
        out += [np.array(g.hash()), np.array(g.nbytes(), np.int64)]
        for brush, op, k, s in EDITS:
            g2, d = g.edit(brush, op, k, s)
            out += [np.array(g2.hash()), np.array([g2.nbytes(), g2.bytes_alone([g]), g.bytes_alone([g2]), *d["top"], *d["top0"]], np.int64)]
            out += [lv[key] for lv in d["levels"] for key in ("changed", "added", "removed")]
            g = g2
    return out


def _more_quad_positions():
    from orrunfx.unified import bricks
    from orrunfx.unified import quadmesh as QM

    model = QM.gate_parts()["bracket"]
    lv = QM.hierarchy(QM.dense(bricks.BrickStore.from_field(model, 0.02), model), 0.06)[0]
    g = np.random.default_rng(0)
    Q = QM._unit(QM._tangent(g.normal(size=lv.V.shape), lv.N))
    O = lv.V + QM._tangent(g.normal(size=lv.V.shape), lv.N) * 0.01
    QM._pos_sweeps(lv, QM._Graph(lv), Q, O, g.uniform(0.02, 0.04, len(lv.V)), 3)
    return O


def ball_mesh(n=14):
    th, ph = np.meshgrid(np.linspace(0, np.pi, n + 1)[1:-1], np.arange(2 * n) * np.pi / n, indexing="ij")
    v = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1).reshape(-1, 3)
    m, k = 2 * n, len(v)
    f = [[i * m + j, (i + 1) * m + j, i * m + (j + 1) % m] for i in range(n - 2) for j in range(m)]
    f += [[i * m + (j + 1) % m, (i + 1) * m + j, (i + 1) * m + (j + 1) % m] for i in range(n - 2) for j in range(m)]
    f += [[k, j, (j + 1) % m] for j in range(m)] + [[k + 1, k - m + (j + 1) % m, k - m + j] for j in range(m)]
    return np.concatenate([v, [[0, 0, 1], [0, 0, -1]]]), np.array(f)


def _more_voxel_fill():
    from orrunfx.audio.modal import tetmesh

    v, f = ball_mesh()
    turned = v @ np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))[0]
    two = np.concatenate([v, v * 0.5]), np.concatenate([f, f[:, ::-1] + len(v)])  # a hollow ball
    box = tetmesh.box((0.5, 0.3, 0.2), cells=(5, 4, 3))  # walls along the grid
    out = []
    for V, F in ((v, f), (turned * [1.0, 0.2, 3.0], f), two, (box.vertices, box.surface.astype(np.int64))):
        for n in ([1, 1, 1], [9, 12, 7], [20, 16, 19]):
            full = np.zeros(n, bool)
            full[tuple(tetmesh.inside_cells(V, F, V.min(0), np.ptp(V, 0) / n, np.array(n)).T)] = True
            out.append(full)
    return out


MORE = {
    "chunks with NaN and a box": _more_chunks,
    "lod_select tables": _more_select,
    "mesh_levels wavy": _more_mesh_levels,
    "splat_levels shapes": _more_splat_levels,
    "pack_splats limits": _more_pack,
    "cache file bytes": _cache_bytes,
    "brick_edges cases": _more_edges,
    "mesh distance": _mesh_distance,
    "brick edits": _brick_edits,
    "quad_positions creases": _more_quad_positions,
    "voxel_fill shapes": _more_voxel_fill,
}


def answers(name: str) -> list[np.ndarray]:
    """The compiled core's answer to one call or case, as a flat list of arrays."""
    if name in MORE:
        return _flat(MORE[name]())
    with tempfile.TemporaryDirectory() as tmp:
        return _flat(CALLS[name](Path(tmp)))


def _flat(x):
    if isinstance(x, (list, tuple)):
        return [y for v in x for y in _flat(v)]
    return [np.asarray(x, np.int64 if type(x) is int else None)]  # (numpy 1 on Windows makes 32-bit numbers of ints)


if __name__ == "__main__":
    native.CONCAT_MIN_BYTES = 0
    with np.load(REFERENCE) as z:
        kept = {k: z[k] for k in z.files if k.rpartition(".")[0] not in sys.argv[1:]}
    for name in sys.argv[1:]:
        kept |= {f"{name}.{i}": a for i, a in enumerate(answers(name))}
    np.savez_compressed(REFERENCE, **kept)
