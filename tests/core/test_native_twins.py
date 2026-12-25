# SPDX-License-Identifier: GPL-3.0-or-later
"""Every compiled kernel has a twin, and code reaches kernels only through wrappers that fall back to it.

``native.TWINS`` lists each kernel of the compiled core with the wrapper that runs it. These tests check that
every ``_core.<name>`` in the source is listed, that the wheel has nothing unlisted, and that each wrapper still
works, with the twin's answer, under a core that lacks that one kernel (an older wheel or a partial build gave
an AttributeError before). Backlog B48.
"""

from __future__ import annotations

import re
import types
from pathlib import Path

import numpy as np
import pytest

from orrunfx.core import framecache, lod, meshstream, native

ROOT = Path(__file__).resolve().parents[2]
needs_native = pytest.mark.skipif(not native.available(), reason="orrunfx_core (compiled core) not installed")


def test_every_kernel_used_in_the_source_has_a_twin():
    used: dict[str, str] = {}
    for base in (ROOT / "src", ROOT / "packages"):
        for f in base.rglob("*.py"):
            for name in re.findall(r"\b_core\.([A-Za-z_]\w*)", f.read_text(encoding="utf-8")):
                if not name.startswith("__"):
                    used.setdefault(name, str(f.relative_to(ROOT)))
    missing = {n: f for n, f in used.items() if n not in native.TWINS and n not in native.COMPILED_ONLY}
    assert not missing, f"kernels used without an entry in native.TWINS (or COMPILED_ONLY): {missing}"


def test_every_twin_entry_names_a_real_wrapper():
    import importlib

    for kernel, (where, tier) in native.TWINS.items():
        mod, _, attr = where.rpartition(".")
        assert callable(getattr(importlib.import_module(mod), attr)), (kernel, where)
        assert tier in (native.BIT_EXACT, native.CLOSE), (kernel, tier)


@needs_native
def test_the_wheel_has_nothing_unlisted():
    public = {n for n in dir(native._core) if not n.startswith("_") and callable(getattr(native._core, n))}
    listed = set(native.TWINS) | set(native.COMPILED_ONLY)
    assert public == listed, (public ^ listed)
    assert not set(native.TWINS) & set(native.COMPILED_ONLY)


def test_compiled_only_kernels_are_refused_readably_without_the_core(monkeypatch):
    """A feature on a compiled-only kernel (Sculpt) says it needs the core instead of failing deep inside."""
    import importlib

    from orrunfx.interchange import InterchangeError
    from orrunfx.sculpt.brushes import StrokeError

    monkeypatch.setattr(native, "_core", None)
    for where in set(native.COMPILED_ONLY.values()):
        with pytest.raises((StrokeError, InterchangeError), match="compiled core"):
            importlib.import_module(where)._core()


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
    # rot and scale agree as Gaussians, not as numbers (axes up to sign): test_native_splatlod.py compares those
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

    return bricks.BrickStore.from_field(_field(), 0.04, use_native=False)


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
    out = [*g3.level(0), *g3.edges(), np.array([g3.hash(), g.hash()]), np.array([g3.bytes_alone([g2]), g3.nbytes()])]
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


def _mesh_query():
    from orrunfx.unified.meshquery import MeshQuery

    # a closed lumpy ball (no two triangles equally near the random points, so both pick the same triangle)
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
    mq = MeshQuery(V, np.array(T))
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
    q = QM.remesh(bricks.BrickStore.from_field(model, 0.02, use_native=False), model, faces=300, iters=4, uv=False)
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


def _cliff_cut():
    from orrunfx.terrain import cliffs
    from orrunfx.terrain.core import Terrain

    t = Terrain({"seed": 2, "size": 32, "cell": 20.0}, {"steps": 3, "thermal_iterations": 0, "base_relief": 900.0})
    c = cliffs.Cliffs(t, {"kind": "cliffs", "rock": "sandstone", "block": 4.0, "slope": 12.0})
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
}


def test_every_kernel_has_a_call_here():
    assert set(CALLS) == set(native.TWINS)


def _flat(x):
    if isinstance(x, (list, tuple)):
        return [y for v in x for y in _flat(v)]
    return [np.asarray(x)]


@needs_native
@pytest.mark.parametrize("kernel", sorted(native.TWINS))
def test_wrapper_falls_back_when_the_wheel_lacks_one_kernel(kernel, monkeypatch, tmp_path):
    monkeypatch.setattr(native, "CONCAT_MIN_BYTES", 0)  # the compiled concat at any size
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    want = _flat(CALLS[kernel](tmp_path / "a"))
    real = native._core
    partial = types.SimpleNamespace(**{n: getattr(real, n) for n in dir(real) if n != kernel and not n.startswith("__")})
    monkeypatch.setattr(native, "_core", partial)
    assert not native.has(kernel)
    got = _flat(CALLS[kernel](tmp_path / "b"))
    assert len(got) == len(want)
    for a, b in zip(want, got, strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype
        if native.TWINS[kernel][1] == native.BIT_EXACT:
            assert np.array_equal(a, b, equal_nan=a.dtype.kind == "f"), kernel
        else:
            assert np.allclose(a.astype(np.float64), b.astype(np.float64), rtol=1e-3, atol=1e-5), kernel


def test_the_type_stub_names_every_kernel():
    stub = (ROOT / "native" / "orrunfx-core" / "orrunfx_core.pyi").read_text(encoding="utf-8")
    named = set(re.findall(r"^(?:def|class) (\w+)", stub, re.MULTILINE))
    listed = set(native.TWINS) | set(native.COMPILED_ONLY)
    assert named == listed, named ^ listed
