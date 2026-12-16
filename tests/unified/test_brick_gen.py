# SPDX-License-Identifier: GPL-3.0-or-later
"""Brick generations and edits (docs/BRICK_EDITS.md): the numpy twin against analytic shapes and the layout's
rules, the compiled BrickGen against the twin bit for bit, sharing (copy on write), content hashes and the chunk
store on disk."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.core import native
from orrunfx.unified import bricks as B
from orrunfx.unified import gen as GN
from orrunfx.unified import genstore as S

needs_native = pytest.mark.skipif(not native.has("BrickGen"), reason="orrunfx_core (compiled core) not installed")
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


def _ball(p):
    return np.linalg.norm(p, axis=1) - 0.4


def _cube(p):
    return np.maximum(np.abs(p).max(1) - 0.3, np.linalg.norm(p, axis=1) - 0.45)


@pytest.fixture(scope="module")
def ball():
    return B.BrickStore.from_distance(_ball, (np.full(3, -0.4), np.full(3, 0.4)), 0.02, edges=None)


@pytest.fixture(scope="module")
def cube():
    return B.BrickStore.from_distance(_cube, (np.full(3, -0.3), np.full(3, 0.3)), 0.01, edges=30.0)


def _parents_kept(st: B.BrickStore) -> None:
    for lv in range(len(st.levels) - 1):
        par = st.levels[lv].coord.astype(np.int64) >> 1
        assert (st.levels[lv + 1].find(par) >= 0).all(), f"level {lv} has a brick without its parent"


def test_a_generation_holds_the_store_it_was_made_from(cube):
    g = GN.BrickGen.from_store(cube)
    back = GN.to_store(g)
    for a, b in zip(cube.levels, back.levels, strict=True):
        assert np.array_equal(a.coord, b.coord) and np.array_equal(a.sdf, b.sdf)
    assert len(cube.levels[0].edge_cell) > 0
    assert np.array_equal(cube.levels[0].edge_cell, back.levels[0].edge_cell)
    assert np.array_equal(cube.levels[0].edge_planes, back.levels[0].edge_planes)
    assert GN.BrickGen.from_store(back).hash() == g.hash()


def test_csg_reads_like_the_analytic_shape(ball):
    g = GN.BrickGen.from_store(ball)
    rng = np.random.default_rng(1)
    p = rng.uniform(-0.7, 0.7, (20_000, 3))
    for brush, op, k, ref in [
        (SPHERE, "union", 0.0, lambda q, e: np.minimum(q, e)),
        (SPHERE, "subtract", 0.0, lambda q, e: np.maximum(q, -e)),
        (SPHERE, "intersect", 0.0, lambda q, e: np.maximum(q, e)),
        (SPHERE, "union", 0.06, lambda q, e: B._smin(q, e, 0.06)),
    ]:
        g2, _ = g.edit(brush, op, k)
        st = GN.to_store(g2)
        _parents_kept(st)
        want = ref(_ball(p), GN.brush_distance(brush, p))
        near = np.abs(want) < 0.03
        err = np.abs(st.sample_sdf(p[near]) - want[near])
        assert err.max() < 0.5 * ball.cell and np.median(err) < 0.05 * ball.cell, (op, k)  # creases: inside a cell


def test_a_sculpt_dab_moves_the_surface_by_its_strength(ball):
    g = GN.BrickGen.from_store(ball)
    dab = {"kind": "sphere", "centre": (0.0, 0.0, 0.4), "radius": 0.15}
    g2, d = g.edit(dab, "offset", strength=0.03)
    st = GN.to_store(g2)
    # straight up through the dab's centre the surface moved out by the strength (falloff 1 there)
    z = np.linspace(0.38, 0.46, 801)
    q = st.sample_sdf(np.stack([np.zeros_like(z), np.zeros_like(z), z], 1))
    top = z[np.argmax(q > 0)]
    assert abs(top - 0.43) < 0.004
    # outside the dab's radius nothing changed
    assert all(not len(x["removed"]) for x in d["levels"])
    far = GN.to_store(g).sample_sdf(np.array([[0.0, 0.0, -0.4]]))
    assert st.sample_sdf(np.array([[0.0, 0.0, -0.4]]))[0] == far[0]


def test_an_edit_shares_every_page_it_did_not_change(ball):
    g = GN.BrickGen.from_store(ball)
    g2, d = g.edit({"kind": "sphere", "centre": (0.0, 0.0, 0.4), "radius": 0.06}, "offset", strength=0.01)
    dirty = sum(len(x["changed"]) + len(x["added"]) for x in d["levels"])
    assert 0 < dirty < 0.05 * sum(g.count(lv) for lv in range(g.levels))
    alone = g2.bytes_alone([g])
    assert alone < g2.nbytes() / 5
    assert alone >= dirty * GN.PAGE  # every new page is the step's own
    # a brush that reaches no surface changes nothing: same hash, nothing of its own
    g3, d3 = g.edit({"kind": "sphere", "centre": (2.0, 2.0, 2.0), "radius": 0.05}, "subtract")
    assert g3.hash() == g.hash() and g3.bytes_alone([g]) == 0
    assert all(not len(x[k]) for x in d3["levels"] for k in x)


def test_the_hash_is_the_bricks_not_their_history(ball):
    g = GN.BrickGen.from_store(ball)
    a, _ = g.edit(SPHERE, "union")
    rebuilt = GN.BrickGen.from_store(GN.to_store(a))
    assert rebuilt.hash() == a.hash() != g.hash()


def test_edits_refuse_bad_brushes(ball):
    g = GN.BrickGen.from_store(ball)
    for brush, op in [({"kind": "cone"}, "union"), ({"kind": "sphere", "centre": (0, 0, 0), "radius": -1}, "union"),
                      ({"kind": "box", "centre": (0, 0, 0), "half": (0.1, 0.1, 0.1), "round": 0.5}, "union"),
                      (SPHERE, "melt"), ({"kind": "box", "centre": (0, 0, 0), "half": (0.1, 0.1, 0.1)}, "offset"),
                      ({"kind": "sphere", "centre": (0, 0, 0), "radius": float("inf")}, "union"),
                      ({"kind": "sphere", "centre": (0, 0, 0), "radius": 1e6}, "union")]:
        with pytest.raises(ValueError):
            g.edit(brush, op)
    if native.has("BrickGen"):
        with pytest.raises(ValueError, match="too far"):
            GN.new_gen(ball, use_native=True).edit({"kind": "sphere", "centre": (0, 0, 0), "radius": 1e6}, "union")


def test_the_chunk_store_round_trips_and_refuses_damage(cube, tmp_path):
    g = GN.BrickGen.from_store(cube)
    first = S.save(g, tmp_path)
    g2, _ = g.edit({"kind": "sphere", "centre": (0.3, 0.3, 0.3), "radius": 0.12}, "subtract")
    second = S.save(g2, tmp_path)
    assert 0 < second["chunks_written"] < first["chunks_written"]  # only the chunks the edit changed
    back = S.load(tmp_path, g2.hash(), use_native=False)
    assert back.hash() == g2.hash()
    assert np.array_equal(back.edges()[1], g2.edges()[1])
    assert S.prune(tmp_path, {g2.hash()}) > 0
    with pytest.raises(ValueError, match="missing"):
        S.load(tmp_path, g.hash())
    chunk = next((tmp_path / "chunks").iterdir())
    raw = chunk.read_bytes()
    chunk.write_bytes(raw[:-1] + bytes([raw[-1] ^ 0xFF]))  # always a different byte (a chunk can end in 0)
    with pytest.raises(ValueError, match="damaged"):
        S.load(tmp_path, g2.hash())
    with pytest.raises(ValueError, match="sha256"):
        S.load(tmp_path, "../etc")


@needs_native
@pytest.mark.parametrize("store", ["ball", "cube"])
def test_the_compiled_generation_gives_the_same_bits(store, request):
    st = request.getfixturevalue(store)
    gp, gr = GN.new_gen(st, use_native=False), GN.new_gen(st, use_native=True)
    assert gp.hash() == gr.hash() and gp.nbytes() == gr.nbytes()
    assert gp.chunk_list(0) == gr.chunk_list(0)
    for brush, op, k, s in EDITS:
        p2, dp = gp.edit(brush, op, k, s)
        r2, dr = gr.edit(brush, op, k, s)
        for lv in range(p2.levels):
            for a, b in zip(p2.level(lv), r2.level(lv), strict=True):
                assert np.array_equal(a, b), (op, lv)
            for key in ("changed", "added", "removed"):
                assert np.array_equal(dp["levels"][lv][key], dr["levels"][lv][key]), (op, lv, key)
        assert tuple(dp["top"]) == tuple(dr["top"]) and tuple(dp["top0"]) == tuple(dr["top0"])
        for a, b in zip(p2.edges(), r2.edges(), strict=True):
            assert np.array_equal(a, b)
        assert p2.hash() == r2.hash()
        assert p2.bytes_alone([gp]) == r2.bytes_alone([gr]) and gp.bytes_alone([p2]) == gr.bytes_alone([r2])
        gp, gr = p2, r2
    raw = [[(c, gr.chunk_bytes(lv, i)) for i, (c, _) in enumerate(gr.chunk_list(lv))] for lv in range(gr.levels)]
    args = (gr.origin, gr.cell, gr.band, gr.lipschitz, gr.dense_top, gr.top0, gr.top, gr.edge_angle, raw)
    assert native._core.BrickGen.from_chunks(*args).hash() == GN.BrickGen.from_chunks(*args).hash() == gr.hash()
