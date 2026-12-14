# SPDX-License-Identifier: GPL-3.0-or-later
"""U1 brick store (docs/UNIFIED_FIELD.md "U1: the brick store"): block codecs, shape and its levels, surface
tiles, custom channels, edit layers, instances, the stream folder, and U0's budget on a small reference object."""

import json

import numpy as np
import pytest
from orrunfx.unified import blocks as BC
from orrunfx.unified import bricks as B
from orrunfx.unified import colour_quality as Q


def sphere(c=(0.0, 0.0, 0.0), r=0.3):
    c = np.asarray(c, float)
    return lambda p: np.linalg.norm(np.asarray(p) - c, axis=1) - r


def surface(n, c=(0.0, 0.0, 0.0), r=0.3, seed=0):
    v = np.random.default_rng(seed).normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return np.asarray(c) + r * v, v


@pytest.fixture(scope="module")
def ball():
    return B.BrickStore.from_distance(sphere(), (np.full(3, -0.3), np.full(3, 0.3)), 0.01)


# -- codecs ---------------------------------------------------------------------------------------------------------
def test_bc7_bits_decode_to_what_the_study_measured():
    rng = np.random.default_rng(0)
    smooth = np.linspace(0, 255, 16)[None, :, None] * np.array([1.0, 0.6, 0.2]) + rng.normal(0, 4, (300, 16, 3))
    for b in (rng.random((300, 16, 3)) * 255, np.clip(smooth, 0, 255)):
        b = b.astype(np.float32)
        enc = BC.bc7_encode(b)
        assert enc.shape == (300, 16) and enc.dtype == np.uint8
        assert (enc[:, 0] & 0x7F == 0x40).all()  # mode 6: six 0 bits then a 1
        np.testing.assert_array_equal(BC.bc7_decode(enc), Q.bc7(b))
    flat = np.full((2, 16, 3), 77.0, np.float32)
    assert np.abs(BC.bc7_decode(BC.bc7_encode(flat)) - 77).max() <= 1


def test_bc4_bc5_round_trip():
    rng = np.random.default_rng(1)
    two = np.where(rng.random((50, 16)) < 0.5, 20.0, 200.0)
    np.testing.assert_allclose(BC.bc4_decode(BC.bc4_encode(two)), two, atol=0.5)
    for v in (0.0, 128.0, 255.0):
        np.testing.assert_allclose(BC.bc4_decode(BC.bc4_encode(np.full((1, 16), v))), v)
    ramp = np.broadcast_to(np.linspace(0, 255, 16), (10, 16))
    assert np.abs(BC.bc4_decode(BC.bc4_encode(ramp)) - ramp).max() < 255 / 7 / 2 + 1
    xy = rng.random((20, 16, 2)) * 255
    assert BC.bc5_encode(xy).shape == (20, 16)
    assert np.abs(BC.bc5_decode(BC.bc5_encode(xy)) - xy).mean() < 12


# -- shape ----------------------------------------------------------------------------------------------------------
def test_shape_reads_the_distance_and_levels_nest(ball):
    p, _n = surface(5000)
    assert np.abs(ball.sample_sdf(p)).max() < 0.05 * ball.cell
    rng = np.random.default_rng(2)
    q = rng.uniform(-0.6, 0.6, (5000, 3))
    want = sphere()(q)
    got = ball.sample_sdf(q)
    near = np.abs(want) < ball.cell
    assert np.abs(got - want)[near].max() < 0.1 * ball.cell
    assert (np.sign(got) == np.sign(want))[np.abs(want) > 0.2 * ball.cell].all()  # every lookup resolves
    top = ball.levels[-1]
    assert len(top) == np.prod(ball.top)  # the top level is dense
    for lv in range(len(ball.levels) - 1):  # every brick's parent is one level up
        assert (ball.levels[lv + 1].find(ball.levels[lv].coord.astype(np.int64) >> 1) >= 0).all()
    assert ball.nbytes(0)["sdf"] == 512 * len(ball.levels[0])


def test_apron_is_the_plus_one_corners(ball):
    ap = ball.apron(0)
    L = ball.levels[0]
    assert ap.shape == (len(L), 9, 9, 9)
    np.testing.assert_array_equal(ap[:, :8, :8, :8].reshape(len(L), 512), np.asarray(L.sdf))
    i = 5
    c = L.coord[i].astype(np.int64) * 8 + np.array([8, 3, 8])
    want = ball.quantise(ball._sdf_level(ball.origin + c[None] * ball.cell, 0, ball.far()), 0)[0]
    assert abs(int(ap[i, 8, 3, 8]) - int(want)) <= 1


# -- tiles and channels ---------------------------------------------------------------------------------------------
def _grid_on_sphere(store, r=0.3, spacing=None):
    """An even-ish dense set of surface points (more than 2 a tile texel)."""
    n = int(4 * np.pi * r * r / (spacing or store.cell / 3) ** 2)
    return surface(n, r=r, seed=3)


def test_tiles_bake_read_and_coarser_levels(ball):
    st = B.BrickStore.from_distance(sphere(), (np.full(3, -0.3), np.full(3, 0.3)), 0.01)
    p, n = _grid_on_sphere(st)
    colour = lambda q: np.stack([128 + 300 * q[:, 0], 128 + 300 * q[:, 1], 100 + 200 * q[:, 2]], 1)  # noqa: E731
    info = st.bake_tiles(B.TileChannel("colour", "bc7", 8), p, B.facing_of(n), colour(p))
    assert info["outside"] == 0
    L0 = st.levels[0]
    assert L0.tiles["colour"].shape == (L0.ntiles * 4, 16)  # 8x8 tiles = 4 BC7 blocks
    assert (L0.tile_first[1:] >= L0.tile_first[:-1]).all()
    q, qn = surface(4000, seed=9)
    got = st.sample("colour", q, qn)
    err = got - colour(q)
    assert 10 * np.log10(255**2 / np.mean(err**2)) > 40
    coarse = st.sample("colour", q, qn, level=1)
    assert 10 * np.log10(255**2 / np.mean((coarse - colour(q)) ** 2)) > 30
    # a second channel shares the facing layout
    st.bake_tiles(B.TileChannel("normal", "bc5", 4, "normal"), p, B.facing_of(n),
                  np.tile([[128.0, 128.0, 255.0]], (len(p), 1)))
    nm = st.sample("normal", q, qn)
    assert np.abs(nm - [128, 128, 255]).max() < 3
    np.testing.assert_allclose(st.sample("colour", q, qn), got, atol=1e-3)


def test_custom_channels(ball):
    st = B.BrickStore.from_distance(sphere(), (np.full(3, -0.3), np.full(3, 0.3)), 0.01)
    mana = lambda q: 5 + 10 * q[:, 0]  # noqa: E731
    st.add_channel(B.VoxelChannel("mana", "u8", 1, 2, 0.0, 10.0), mana)
    st.add_channel(B.VoxelChannel("heat", "f16", 3, 8), lambda q: np.stack([q[:, 0], q[:, 1], q[:, 2]], 1))
    p, _n = surface(3000)
    assert np.abs(st.sample("mana", p)[:, 0] - mana(p)).max() < 0.25  # u8 steps + clamped at brick edges
    h = st.sample("heat", p)
    assert h.shape == (3000, 3) and np.abs(h - p).max() < 0.05  # one value a brick (8 cm bricks)
    assert st.levels[0].voxels["mana"].shape == (len(st.levels[0]), 64, 1)
    with pytest.raises(ValueError):
        st.add_channel(B.VoxelChannel("sdf"), 0.0)


# -- layers ---------------------------------------------------------------------------------------------------------
def test_edit_layers_are_non_destructive_and_resolve():
    st = B.BrickStore.from_distance(sphere(), (np.full(3, -0.3), np.full(3, 0.3)), 0.01)
    before = np.asarray(st.levels[0].sdf).copy()
    a = sphere((0.3, 0, 0), 0.15)
    b = sphere((0, 0.3, 0), 0.1)
    st.edit(a, ((0.1, -0.2, -0.2), (0.5, 0.2, 0.2)), "union")
    st.edit(b, ((-0.15, 0.15, -0.15), (0.15, 0.45, 0.15)), "subtract")
    np.testing.assert_array_equal(np.asarray(st.levels[0].sdf), before)  # the bricks below are untouched
    rng = np.random.default_rng(4)
    q = rng.uniform(-0.5, 0.5, (20000, 3))
    want = np.maximum(np.minimum(sphere()(q), a(q)), -b(q))
    near = np.abs(want) < st.cell
    got = st.sample_sdf(q)
    assert np.abs(got - want)[near].max() < 0.2 * st.cell
    st.layers[1].enabled = False
    assert np.abs(st.sample_sdf(q) - np.minimum(sphere()(q), a(q)))[np.abs(np.minimum(sphere()(q), a(q))) < st.cell].max() \
        < 0.2 * st.cell
    st.layers[1].enabled = True
    flat = st.resolve()
    assert not flat.layers
    assert np.abs(flat.sample_sdf(q) - got)[near].max() < 0.5 * st.cell  # min of trilinear vs trilinear of min


def test_paint_layer_blends_with_opacity():
    st = B.BrickStore.from_distance(sphere(), (np.full(3, -0.3), np.full(3, 0.3)), 0.01)
    p, n = _grid_on_sphere(st)
    st.bake_tiles(B.TileChannel("colour", "bc7", 4), p, B.facing_of(n), np.tile([[200.0, 40.0, 40.0]], (len(p), 1)))
    top = p[:, 2] > 0.2
    st.paint("colour", p[top], B.facing_of(n[top]), np.tile([[40.0, 40.0, 200.0]], (int(top.sum()), 1)), opacity=0.5)
    q, qn = surface(3000, seed=5)
    got = st.sample("colour", q, qn)
    hi = q[:, 2] > 0.27  # well inside the painted cap
    lo = q[:, 2] < 0.0
    np.testing.assert_allclose(got[hi].mean(0), [120, 40, 120], atol=4)
    np.testing.assert_allclose(got[lo].mean(0), [200, 40, 40], atol=3)
    flat = st.resolve()
    np.testing.assert_allclose(flat.sample("colour", q[hi], qn[hi]).mean(0), [120, 40, 120], atol=4)


# -- instances ------------------------------------------------------------------------------------------------------
def test_instances_reference_one_store(tmp_path):
    tree = B.BrickStore.from_distance(sphere(r=0.5), (np.full(3, -0.5), np.full(3, 0.5)), 0.05)
    rng = np.random.default_rng(6)
    xy = rng.uniform(-20, 20, (300, 2))
    s = rng.uniform(0.5, 2.0, 300)
    xf = np.zeros((300, 3, 4))
    xf[:, 0, 0] = xf[:, 1, 1] = xf[:, 2, 2] = s
    xf[:, :2, 3] = xy
    forest = B.BrickStore(np.zeros(3), 1.0, dense_top=False)
    forest.instance(tree, xf)
    centres = np.c_[xy, np.zeros(300)]
    q = np.concatenate([centres[:100] + rng.normal(0, 0.6, (100, 3)), rng.uniform(-20, 20, (500, 3))])
    want = (np.linalg.norm(q[:, None] - centres[None], axis=2) - 0.5 * s[None]).min(1)
    got = forest.sample_sdf(q)
    near = np.abs(want) < 0.1
    assert near.sum() > 10 and np.abs(got - want)[near].max() < 0.05
    assert forest.nbytes()["instances"] == 300 * 52  # 48 B transform + 4 B reference
    B.save(forest, tmp_path / "forest")
    assert len(list((tmp_path / "forest" / "refs").iterdir())) == 1  # the tree is saved once
    np.testing.assert_array_equal(B.open_store(tmp_path / "forest").sample_sdf(q), got)


# -- disk -----------------------------------------------------------------------------------------------------------
def test_stream_folder_round_trip(ball, tmp_path):
    st = B.BrickStore.from_distance(sphere(), (np.full(3, -0.3), np.full(3, 0.3)), 0.02)
    p, n = _grid_on_sphere(st)
    st.bake_tiles(B.TileChannel("colour", "bc7", 4), p, B.facing_of(n), np.tile([[10.0, 200.0, 90.0]], (len(p), 1)))
    st.add_channel(B.VoxelChannel("mana", "u8", 1, 8, 0.0, 1.0), 0.5)
    st.edit(sphere((0.3, 0, 0), 0.1), ((0.15, -0.15, -0.15), (0.45, 0.15, 0.15)), "union", "smooth", 0.03)
    dst = B.save(st, tmp_path / "s")
    meta = json.loads((dst / "meta.json").read_text())
    assert meta["format"] == "orrunfx.stream/1" and meta["kind"] == "bricks"
    assert meta["layers"][0]["op"] == "union" and meta["layers"][0]["blend"] == "smooth"
    n0 = meta["level_bricks"][0]
    assert (dst / "L0.sdf.u8").stat().st_size == n0 * 512  # raw: numpy (or a GPU upload) maps it as is
    assert (dst / "L0.colour.bc7").stat().st_size == meta["level_tiles"][0] * 16
    back = B.open_store(dst)
    q, qn = surface(2000)
    np.testing.assert_array_equal(back.sample_sdf(q), st.sample_sdf(q))
    np.testing.assert_array_equal(back.sample("colour", q, qn), st.sample("colour", q, qn))
    np.testing.assert_array_equal(back.sample("mana", q), st.sample("mana", q))
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "keep.txt").write_text("x")
    with pytest.raises(FileExistsError):
        B.save(st, tmp_path / "other")


# -- U0's budget ----------------------------------------------------------------------------------------------------
def test_budget_on_the_hard_object():
    from orrunfx.unified import budget

    r = budget.measure("hard", 96, instances=50, log=lambda _s: None)
    assert r["memory_total_b_per_brick"] <= budget.TARGET_MEMORY
    assert r["disk_b_per_brick"] <= budget.TARGET_DISK
    assert r["shape_memory_b_per_brick"]["sdf"] == 512
    assert r["surface_error_cells"]["p99"] < 0.5
    assert r["forest"]["instance_b"] == 52


# -- material maps harness ------------------------------------------------------------------------------------------
def test_material_maps_harness_on_a_cube():
    from orrunfx.unified import colour as C
    from orrunfx.unified import materials as M

    from test_colour import _cube  # same folder (pytest puts it on the path)

    cube = _cube(64)
    yy, xx = np.mgrid[0:64, 0:64]
    orm = np.stack([np.full_like(xx, 255), xx * 4, (yy // 16) * 80], -1).astype(np.uint8)
    nrm = np.stack([128 + 40 * np.sin(xx / 5), 128 + 40 * np.cos(yy / 7), np.full_like(xx, 240)], -1).astype(np.uint8)
    maps = {"colour": [cube], "orm": [C.Part(cube.points, cube.tris, cube.uv, orm)],
            "normal": [C.Part(cube.points, cube.tris, cube.uv, nrm)]}
    r = M.measure(maps, test=20_000, steps=(1.0,), log=lambda _s: None)
    stores = {(x["map"], x["store"]) for x in r["rows"]}
    assert ("orm", "tiles bc5 (rough, metal) + bc4 (occl.)") in stores
    assert ("normal", "tiles bc5 (x, y; z rebuilt)") in stores
    nb = next(x for x in r["rows"] if x["map"] == "normal" and x["store"].startswith("tiles bc5"))
    assert nb["angle_mean_deg"] < 3 and nb["psnr_db"] > 30
    full = r["budget"]["texel-sized"]
    assert full["brick_b"][1] < 1536


def test_a_brick_store_meshes_like_a_field_model():
    from orrunfx.fields.mesh import mesh_field
    from orrunfx.unified.baseline import reference_field

    model = reference_field("smooth")
    lo, hi = model.bounds()
    st = B.BrickStore.from_field(model, float((hi - lo).max()) / 64)
    V, Q, _cell = mesh_field(st.distance, st.gradient, *st.bounds(), 64, lipschitz=st.lipschitz)
    assert len(Q) > 1000
    assert np.abs(model.distance(V)).max() < 0.6 * st.cell  # the mesh of the bricks sits on the model's surface


def test_offset_layer_sculpts_and_keeps_tags(tmp_path):
    st = B.BrickStore.from_distance(sphere(), (np.full(3, -0.3), np.full(3, 0.3)), 0.01)
    bump = lambda p: -0.01 * np.exp(-np.sum((p - [0, 0, 0.3]) ** 2, 1) / 0.05**2)  # noqa: E731
    st.offset(bump, ((-0.2, -0.2, 0.1), (0.2, 0.2, 0.4)), opacity=0.5, tags={"tissue": "skin"},
              bind={"bone": "head", "rest": np.eye(3, 4).tolist()})
    q, _n = surface(3000)
    want = sphere()(q) + 0.5 * bump(q)
    assert np.abs(st.sample_sdf(q) - want).max() < 0.1 * st.cell
    st.layers[0].opacity = 1.0  # a number a cook can animate
    assert np.abs(st.sample_sdf(q) - (sphere()(q) + bump(q))).max() < 0.1 * st.cell
    back = B.open_store(B.save(st, tmp_path / "s"))
    assert back.layers[0].op == "offset" and back.layers[0].tags == {"tissue": "skin"}
    bind = back.layers[0].bind
    assert bind is not None and bind["bone"] == "head"
    np.testing.assert_array_equal(back.sample_sdf(q), st.sample_sdf(q))


def test_a_textured_prop_imports_as_brick_stores(tmp_path):
    from orrunfx.unified import colour as C
    from orrunfx.unified import materials as M

    from test_colour import _cube  # same folder (pytest puts it on the path)

    cube = _cube(64)
    grey = C.Part(cube.points, cube.tris, cube.uv, np.full((64, 64, 3), (255, 100, 30), np.uint8))
    flat = C.Part(cube.points, cube.tris, cube.uv, np.full((64, 64, 3), (128, 128, 255), np.uint8))
    asm = M.import_parts({"colour": [cube], "orm": [grey], "normal": [flat]}, step=1.0)
    assert len(asm.refs) == 1 and len(asm.inst_ref) == 1
    s = C.sample([cube], 4000, np.random.default_rng(0))
    got = asm.sample("colour", s.p, s.n.astype(np.float64))
    assert 10 * np.log10(255**2 / np.mean((got - s.c) ** 2)) > 24  # hard-edged checks through BC7 mode 6
    rm = asm.sample("roughmetal", s.p, s.n.astype(np.float64))
    np.testing.assert_allclose(rm.mean(0), [100, 30], atol=2)
    back = B.open_store(B.save(asm, tmp_path / "prop"))
    np.testing.assert_array_equal(back.sample("colour", s.p, s.n.astype(np.float64)), got)


def test_point_stream_reader_refuses_a_brick_store(ball, tmp_path):
    from orrunfx.core import stream

    B.save(ball, tmp_path / "b")
    with pytest.raises(ValueError, match="brick store"):
        stream.open_lod(tmp_path / "b")


def test_review_fixes_big_edits_rotated_instances_assemblies(tmp_path):
    st = B.BrickStore.from_distance(sphere(r=0.4), (np.full(3, -0.4), np.full(3, 0.4)), 0.01)
    # a box carving half the ball away: points deep inside the box (far from its surface) are cut too
    box = lambda p: np.max(np.abs(np.asarray(p) - [0.5, 0, 0]) - 0.5, axis=1)  # noqa: E731
    st.edit(box, ((0.0, -0.5, -0.5), (1.0, 0.5, 0.5)), "subtract")
    q = np.array([[0.35, 0.0, 0.0], [0.2, 0.1, 0.0], [-0.2, 0.0, 0.0]])
    d = st.sample_sdf(q)
    assert d[0] > 0 and d[1] > 0 and d[2] < 0
    # an edit may grow the object below its first bounds (the grid has headroom)
    st.edit(sphere((-0.5, 0, 0), 0.2), ((-0.7, -0.2, -0.2), (-0.3, 0.2, 0.2)), "union")
    assert st.sample_sdf(np.array([[-0.6, 0.0, 0.0]]))[0] < 0
    # rotated instance: tiles read in the instance's own facing
    obj = B.BrickStore.from_distance(sphere(), (np.full(3, -0.3), np.full(3, 0.3)), 0.02)
    p, n = surface(60000, seed=7)
    obj.bake_tiles(B.TileChannel("colour", "bc7", 4), p, B.facing_of(n),
                   np.where(n[:, 1:2] < -0.5, [[250.0, 0, 0]], [[0, 0, 250.0]]))
    rot = np.array([[0.0, -1, 0, 5], [1, 0, 0, 0], [0, 0, 1, 0]])  # +90 degrees about z, moved to x = 5
    asm = B.BrickStore(np.zeros(3), 1.0, dense_top=False)
    asm.instance(obj, rot[None])
    # world +x at the instance is its local -y: the red cap
    got = asm.sample("colour", np.array([[5.3, 0.0, 0.0]]), np.array([[1.0, 0.0, 0.0]]))
    assert got[0, 0] > 200 and got[0, 2] < 50
    # a point no instance claims reads the default instead of failing
    far = asm.sample("colour", np.array([[50.0, 50, 50]]), np.array([[0.0, 0, 1]]))
    np.testing.assert_allclose(far[0], obj.tile_channels["colour"].default)
    # saving over the folder a store is mapped from is refused
    back = B.open_store(B.save(obj, tmp_path / "o"))
    with pytest.raises(ValueError, match="read from there"):
        B.save(back, tmp_path / "o")
