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
    # a normal whose main facing has no tile nearby reads its second facing's tile before the coarser level
    sel = (q[:, 0] > 0.28) & (np.abs(q[:, 1]) < 0.05) & (np.abs(q[:, 2]) < 0.05)  # +x cap, no +y tiles near
    assert sel.sum() > 20
    tilt = qn[sel] * [0.5, 0, 0.2] + [0, 1, 0]  # now mostly +y, second axis +x
    assert (B.facing_of(tilt) == 2).all() and (B.second_facing(tilt) == 0).all()
    np.testing.assert_allclose(st.sample("colour", q[sel], tilt), got[sel], atol=1e-3)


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


# -- sharp edges and the normal frame ---------------------------------------------------------------------------------
def _rotated_box():
    a, b = np.radians(35), np.radians(20)
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    rot, half, c0 = rz @ rx, np.array([0.3, 0.2, 0.25]), np.array([0.0033, 0.0071, 0.0049])

    def dist(p):
        q = np.abs((np.asarray(p) - c0) @ rot) - half
        return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)

    dist.faces = lambda p: np.abs((np.asarray(p) - c0) @ rot) - half  # each face's plane distance
    rng = np.random.default_rng(3)
    loc = rng.uniform(-1, 1, (60_000, 3)) * half
    ax = rng.integers(0, 3, len(loc))
    loc[np.arange(len(loc)), ax] = rng.choice([-1, 1], len(loc)) * half[ax]
    near_edge = np.sort(np.abs(np.abs(loc) - half), 1)[:, 1] < 0.005  # within half a cell of an edge
    return dist, loc @ rot.T + c0, near_edge


def test_sharp_edge_cells_keep_a_box_crisp(tmp_path):
    dist, p, near = _rotated_box()
    bounds = (np.full(3, -0.4), np.full(3, 0.4))
    soft = B.BrickStore.from_distance(dist, bounds, 0.01, edges=None)
    sharp = B.BrickStore.from_distance(dist, bounds, 0.01)
    L = sharp.levels[0]
    assert len(L.edge_cell) > 300 and np.all(np.diff(L.edge_cell.astype(np.int64)) > 0)
    assert set(np.unique(L.edge_planes[:, 0] & 3)) <= {2, 3} and not (L.edge_planes[:, 0] & 4).any()  # convex: max
    three = (L.edge_planes[:, 0] & 3) == 3  # three planes at the 8 corners (and the cells next to them that a
    cid = L.edge_cell[three].astype(np.int64)  # corner's creases run through), not along the edges
    ctr = sharp.origin + (L.coord[cid >> 9].astype(np.int64) * B.BRICK
                          + np.stack([cid & 7, (cid >> 3) & 7, (cid >> 6) & 7], 1) + 0.5) * 0.01
    assert 8 <= three.sum() <= 64 and (np.linalg.norm(dist.faces(ctr), axis=1) >= 0.03).sum() <= 1  # 1 stray fit
    e_soft = np.abs(soft.sample_sdf(p[near])).mean() / 0.01
    e_sharp = np.abs(sharp.sample_sdf(p[near])).mean() / 0.01
    assert e_soft > 0.1 and e_sharp < e_soft / 4
    np.testing.assert_allclose(sharp.sample_sdf(p[~near]), soft.sample_sdf(p[~near]), atol=0.002)  # faces untouched
    # off the surface too (a cell either side): a true distance round the edges and corners, not max's underestimate
    rng = np.random.default_rng(5)
    q = rng.uniform(-0.4, 0.4, (400_000, 3))
    w = dist(q)
    q, w = q[np.abs(w) < 0.01], w[np.abs(w) < 0.01]
    err_soft, err_sharp = (np.abs(st.sample_sdf(q) - w) / 0.01 for st in (soft, sharp))
    g = np.floor((q - sharp.origin) / 0.01).astype(np.int64)
    loc = g & 7
    cid = L.find(g >> 3) * 512 + loc[:, 2] * 64 + loc[:, 1] * 8 + loc[:, 0]
    ine = L.edge_cell[np.minimum(np.searchsorted(L.edge_cell, cid), len(L.edge_cell) - 1)] == cid
    assert ine.sum() > 300 and err_sharp[ine].max() < 0.05 < 0.15 < np.percentile(err_soft[ine], 99)
    assert sharp.nbytes(0)["edges"] == len(L.edge_cell) * (4 + B.EDGE_BYTES)
    # a smooth ball has none; a subtracted box (a concave rim) gets min planes after resolve
    ball = B.BrickStore.from_distance(sphere(), (np.full(3, -0.3), np.full(3, 0.3)), 0.01)
    assert len(ball.levels[0].edge_cell) == 0
    c, h = np.array([0.3037, 0.0021, 0.0013]), 0.1513  # off the grid (an edge on a grid line has no clean side)
    ball.edit(lambda q: np.max(np.abs(np.asarray(q) - c) - h, axis=1), (c - h, c + h), "subtract")
    res = ball.resolve()
    ep = res.levels[0].edge_planes
    assert ((ep[:, 0] & 4) > 0).sum() > 20 and ((ep[:, 0] & 4) == 0).sum() > 20  # concave walls, convex rim
    # on disk, and the octahedral normals
    back = B.open_store(B.save(sharp, tmp_path / "box"))
    assert np.array_equal(back.levels[0].edge_cell, L.edge_cell) and back.edge_angle == B.EDGE_ANGLE
    np.testing.assert_array_equal(back.sample_sdf(p[near][:500]), sharp.sample_sdf(p[near][:500]))
    meta = json.loads((tmp_path / "box" / "meta.json").read_text())
    assert meta["level_edges"][0] == len(L.edge_cell) and meta["edges"]["bytes"] == B.EDGE_BYTES
    n = np.random.default_rng(0).normal(size=(2000, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    assert np.degrees(np.arccos(np.clip((B.oct_decode(B.oct_encode(n)) * n).sum(1), -1, 1))).max() < 1.0
    np.testing.assert_array_equal(B.oct_decode(B.oct_encode(np.eye(3))), np.eye(3))


def test_normal_tiles_are_in_the_facing_frame():
    from orrunfx.unified import colour as C
    from orrunfx.unified import materials as M

    pts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    tris = np.array([[0, 1, 2], [0, 2, 3]])
    part = C.Part(pts, tris, pts[:, :2].copy(), np.zeros((4, 4, 3), np.uint8))  # +z, tangent +x, bitangent +y
    tri, bary = np.array([0, 1]), np.full((2, 3), 1 / 3)
    flat = M.facing_normals(part, tri, bary, np.full((2, 3), [127.5, 127.5, 255.0]), np.array([4, 4]))
    np.testing.assert_allclose(flat, [[127.5, 127.5, 255]] * 2, atol=1e-6)
    v = np.array([0.6, 0.0, 0.8])  # tilted toward the tangent
    got = M.facing_normals(part, tri, bary, np.tile((v + 1) * 127.5, (2, 1)), np.array([4, 4]))
    np.testing.assert_allclose(got / 127.5 - 1, [v, v], atol=1e-6)
    # glTF tangents give the same; a mirrored bitangent (w = -1) flips y; a -z face flips B_f
    part.tangents = np.tile([1.0, 0, 0, 1], (4, 1))
    np.testing.assert_allclose(M.facing_normals(part, tri, bary, np.tile((v + 1) * 127.5, (2, 1)), np.array([4, 4])),
                               got, atol=1e-6)
    w = np.array([0.0, 0.6, 0.8])
    part.tangents[:, 3] = -1
    got = M.facing_normals(part, tri, bary, np.tile((w + 1) * 127.5, (2, 1)), np.array([4, 4])) / 127.5 - 1
    np.testing.assert_allclose(got[0], [0, -0.6, 0.8], atol=1e-6)
    down = C.Part(pts, tris[:, ::-1].copy(), pts[:, :2].copy(), np.zeros((4, 4, 3), np.uint8))  # -z face
    got = M.facing_normals(down, tri, bary, np.tile((w + 1) * 127.5, (2, 1)), np.array([5, 5])) / 127.5 - 1
    n, t, b = M.shading_frames(down, tri, bary)
    tf = np.array([1.0, 0, 0])
    want = (w[0] * t + w[1] * b + w[2] * n)
    np.testing.assert_allclose(got[0], [want[0] @ tf, want[0] @ np.cross(n[0], tf), want[0] @ n[0]], atol=1e-6)


def test_golden_store_for_other_readers(tmp_path):
    """tests/data/unified/golden-bricks (``python -m orrunfx.unified.budget --golden``) is what Orrastra Render's U1
    reader checks itself against: the committed files read back to the committed values, and the writer still
    makes them (regenerate the folder when the format changes on purpose, and tell the renderer)."""
    from pathlib import Path

    from orrunfx.unified import budget

    gold = Path(__file__).resolve().parents[1] / "data" / "unified" / "golden-bricks"
    want = np.load(gold / "expected.npz")
    asm = B.open_store(gold / "assembly")
    obj = asm.refs[0]
    q = want["points"]
    np.testing.assert_allclose(asm.sample_sdf(q), want["distance_assembly"], atol=1e-6)
    np.testing.assert_allclose(obj.sample_sdf(q), want["distance_layered"], atol=1e-6)
    assert len(obj.levels[0].edge_cell) > 0 and obj.layers[0].op == "subtract"
    for name in ("colour", "roughmetal", "occlusion", "normal"):
        np.testing.assert_allclose(obj.sample(name, q, want["normal_field"]), want[f"tile_{name}"], atol=1e-4)
    fresh = np.load(budget.write_golden(tmp_path / "g", points=q) / "expected.npz")
    for k in want.files:
        if not k.startswith("tile_"):
            np.testing.assert_allclose(fresh[k], want[k], atol=1e-5, err_msg=k)
            continue
        # Another processor's last digits move a few surface samples, and the texels those land in average differently:
        # leaving 10 of the 23,308 samples out changes up to 17 of 12,000 values, by up to 6 of 255 (2026-12-26).
        off = np.abs(fresh[k] - want[k])
        assert (off > 1.5).mean() < 0.01 and off.max() < 10, (k, float((off > 1.5).mean()), float(off.max()))


def test_uv_tangents_follow_mirrored_uvs():
    from orrunfx.unified import colour as C
    from orrunfx.unified import materials as M

    pts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    tris = np.array([[0, 1, 2], [0, 2, 3]])
    uv = pts[:, :2].copy()
    uv[:, 1] = 1 - uv[:, 1]  # v runs along -y: a mirrored island, no glTF normals or tangents
    part = C.Part(pts, tris, uv, np.zeros((4, 4, 3), np.uint8))
    n, t, b = M.shading_frames(part, np.array([0]), np.full((1, 3), 1 / 3))
    np.testing.assert_allclose(n[0], [0, 0, 1], atol=1e-9)
    np.testing.assert_allclose(t[0], [1, 0, 0], atol=1e-9)
    np.testing.assert_allclose(b[0], [0, -1, 0], atol=1e-9)  # dP/dv


# -- hero instances (format 2) ------------------------------------------------------------------------------------
def _hero_scene():
    box = (np.full(3, -0.6), np.full(3, 0.6))
    body = B.BrickStore.from_distance(sphere(r=0.5), box, 0.04)
    body.add_channel(B.VoxelChannel("v", "f16", 1, 8), lambda q: np.zeros(len(q)))
    hero = B.BrickStore.from_distance(sphere(r=0.52), box, 0.01)
    hero.add_channel(B.VoxelChannel("v", "f16", 1, 8), lambda q: np.ones(len(q)))
    asm = B.BrickStore(np.zeros(3), 0.01, dense_top=False)
    eye = np.eye(4)
    asm.instance(body, eye[None])
    cover = np.array([[0.2, -0.6, -0.6], [0.6, 0.6, 0.6]])  # the hero covers x > 0.2, blending over 0.1
    asm.instance(hero, eye[None], priority=1, cover=cover, band=0.1)
    return asm


def test_hero_instance_replaces_and_blends(tmp_path):
    asm = _hero_scene()
    d = np.array([[1.0, 0, 0], [0, 0, 1.0], [0.6, 0, 0.8]])
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    # deep in the hero's box the hero's surface wins, outside it the body's
    q = np.array([[0.51, 0.0, 0.0], [0.0, 0.0, 0.51]])
    got = asm.sample_sdf(q)
    np.testing.assert_allclose(got, [0.51 - 0.52, 0.51 - 0.5], atol=0.004)
    # across the band (x 0.2 .. 0.3) the two blend smoothly, with no step
    x = np.linspace(0.15, 0.35, 41)
    p = np.stack([x, np.zeros_like(x), np.sqrt(np.maximum(0.51**2 - x**2, 0))], 1)
    s = asm.sample_sdf(p)
    assert np.abs(np.diff(s)).max() < 0.002
    v = asm.sample("v", p)[:, 0]
    assert v[0] == pytest.approx(0, abs=1e-3) and v[-1] == pytest.approx(1, abs=1e-3)
    assert np.all(np.diff(v) >= -1e-4) and 0.3 < v[20] < 0.7
    B.save(asm, tmp_path / "asm")
    back = B.open_store(tmp_path / "asm")
    meta = json.loads((tmp_path / "asm" / "meta.json").read_text())
    assert meta["hero_instances"] and meta["version"] == 2
    B.save(_hero_scene().refs[0], tmp_path / "plain")  # nothing new in it: still version 1
    assert json.loads((tmp_path / "plain" / "meta.json").read_text())["version"] == 1
    np.testing.assert_array_equal(back.inst_priority, asm.inst_priority)
    np.testing.assert_allclose(back.sample_sdf(p), s, atol=1e-6)


def test_hero_instance_needs_a_cover():
    st = B.BrickStore.from_distance(sphere(), (np.full(3, -0.3), np.full(3, 0.3)), 0.05)
    asm = B.BrickStore(np.zeros(3), 0.05, dense_top=False)
    with pytest.raises(ValueError):
        asm.instance(st, np.eye(4)[None], priority=1)
    with pytest.raises(ValueError):
        asm.instance(st, np.eye(4)[None], priority=300, cover=np.zeros((2, 3)))


# -- half-float skin codecs (bc6h, f16) ------------------------------------------------------------------------------
def test_half_float_codecs_keep_physical_values():
    rng = np.random.default_rng(3)
    g = np.linspace(0, 1, 4)
    u, v = np.meshgrid(g, g)
    base = rng.uniform(0.02, 1.4, (300, 1, 3))
    tex = (base * (1 + 0.05 * (u.ravel() + v.ravel())[None, :, None])).astype(np.float32)
    f16 = BC.f16_decode(BC.f16_encode(tex))
    np.testing.assert_allclose(f16, tex, rtol=1e-3)
    bc6 = BC.bc6h_decode(BC.bc6h_encode(tex))
    assert BC.bc6h_encode(tex).shape == (300, 16)
    assert np.abs(bc6 / tex - 1).max() < 0.02


def test_bc6h_tile_channel_round_trips_a_store(tmp_path):
    st = B.BrickStore.from_distance(sphere(), (np.full(3, -0.3), np.full(3, 0.3)), 0.02)
    p, n = _grid_on_sphere(st)
    vals = np.stack([0.03 + 0.02 * p[:, 0], np.full(len(p), 0.7), 0.06 + 0.01 * p[:, 2]], 1)
    st.bake_tiles(B.TileChannel("skin_epi", "bc6h", 4, "skin", (0.03, 0.7, 0.06)), p, B.facing_of(n), vals)
    got = st.sample("skin_epi", p, n)
    assert np.abs(got - vals).max() < 0.004
    B.save(st, tmp_path / "s")
    assert json.loads((tmp_path / "s" / "meta.json").read_text())["version"] == 2
    np.testing.assert_array_equal(B.open_store(tmp_path / "s").sample("skin_epi", p, n), got)


def test_mesh_import_uses_the_exact_distance():
    """Orrastra Render FR3: the nearest-sample distance (up to a quarter cell off) rippled the field's normals; the
    import's exact BVH distance matches the box's own to float precision, sign included."""
    from orrunfx.unified import meshsdf

    from test_colour import _cube

    p = np.random.default_rng(1).uniform(-0.9, 0.9, (5000, 3))
    q = np.abs(p) - 0.5
    want = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)
    part = _cube(8)
    got = meshsdf.distance(part.points, part.tris)[0](p)
    np.testing.assert_allclose(got, want, atol=2e-6)


def test_normal_tiles_in_the_facing_axes():
    """``normal-axis`` stores the true normal in the facing's own axes: no dependence on the surface normal."""
    from orrunfx.unified import colour as C
    from orrunfx.unified import materials as M

    pts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    tris = np.array([[0, 1, 2], [0, 2, 3]])
    part = C.Part(pts, tris, pts[:, :2].copy(), np.zeros((4, 4, 3), np.uint8))  # +z, tangent +x
    tri, bary = np.array([0, 1]), np.full((2, 3), 1 / 3)
    v = np.array([0.6, 0.0, 0.8])
    enc = np.tile((v + 1) * 127.5, (2, 1))
    got = M.facing_normals(part, tri, bary, enc, np.array([4, 4]), frame="normal-axis") / 127.5 - 1
    np.testing.assert_allclose(got, [v, v], atol=1e-6)  # +z facing: (x, y, z)
    got = M.facing_normals(part, tri, bary, enc, np.array([0, 0]), frame="normal-axis") / 127.5 - 1
    np.testing.assert_allclose(got[0], [0.0, 0.8, 0.6], atol=1e-6)  # +x facing: (y, z, x)
