# SPDX-License-Identifier: GPL-3.0-or-later
"""Lasting damage on fields: holes, cuts, dents and scorch marks (docs/FIELD_MODELING.md, FS1)."""

from __future__ import annotations

import json
import time

import numpy as np
import pytest
from orrunfx_testing import assert_fast

from orrunfx.core.commands import CommandError, Engine
from orrunfx.fields import damage as D

pytest.importorskip("orrunfx.fields.core")


def _plate(e: Engine, size=(1.0, 0.02, 1.0), res=128) -> None:
    e.create_node("field_box", "plate", {"size": list(size)})
    e.create_node("field_material", "steel", {"material": "steel"})
    e.connect("plate", "field", "steel", "field")
    e.create_node("field_damage", "dmg", {})
    e.connect("steel", "field", "dmg", "field")
    e.create_node("field_to_mesh", "m", {"resolution": res})
    e.connect("dmg", "field", "m", "field")


def _field(e: Engine, frame=0.0):
    from orrunfx.core import nodegraph as G

    return G.Graph(e.scene.graph).evaluate("dmg", frame=frame)["field"]


def _capsule(p, a, b, r):
    pa, ba = p - a, b - a
    h = np.clip((pa @ ba) / (ba @ ba), 0, 1)
    return np.linalg.norm(pa - np.outer(h, ba), axis=1) - r


# -- the field core ---------------------------------------------------------------------------------------------
def test_cuts_are_exact_near_the_surface_and_never_overestimate_far_away():
    from orrunfx.fields.core.recipe import Recipe

    rng = np.random.default_rng(1)
    cuts = [[*a, *(a + rng.normal(size=3) * 0.05), r] for a, r in zip(rng.uniform(-0.4, 0.4, (300, 3)),
                                                                        rng.uniform(0.002, 0.01, 300))]  # fmt: skip
    r = Recipe(nodes={"b": {"kind": "box", "size": [1, 1, 1]}, "d": {"kind": "damage", "child": "b", "cuts": cuts}},
               root="d")  # fmt: skip
    p = rng.uniform(-0.55, 0.55, (40_000, 3))
    cut = np.min([_capsule(p, np.array(c[:3]), np.array(c[3:6]), c[6]) for c in cuts], axis=0)
    from orrunfx.fields.core import sdf

    box = sdf.box(p, [1, 1, 1])
    true = np.maximum(box, -cut)
    got = r.distance(p)
    band = np.abs(true) < 0.9 * max(c[6] for c in cuts)  # the exact band: the thickest radius
    assert np.allclose(got[band], true[band], atol=1e-9)
    assert np.all(np.sign(got) == np.sign(true))
    assert np.all(np.abs(got) <= np.abs(true) + 1e-9)  # never claims more room than there is


def test_dents_push_in_by_their_depth_and_keep_a_valid_distance_bound():
    from orrunfx.fields.core.recipe import Recipe

    dents = [[0, 0.5, 0, 0, -1, 0, 0.1, 0.03], [0.12, 0.5, 0, 0, -1, 0, 0.08, 0.02]]
    r = Recipe(nodes={"b": {"kind": "box", "size": [1, 1, 1]}, "d": {"kind": "damage", "child": "b", "dents": dents}},
               root="d")  # fmt: skip
    # the surface under the first dent's centre sits 3 cm lower
    ys = np.linspace(0.4, 0.5, 2001)
    v = r.distance(np.stack([np.zeros_like(ys) - 0.3, ys, np.zeros_like(ys)], 1))  # far from both: flat
    assert abs(ys[np.argmin(np.abs(v))] - 0.5) < 1e-4
    w = r.distance(np.stack([np.zeros_like(ys), ys, np.zeros_like(ys)], 1))
    assert abs(ys[np.argmin(np.abs(w))] - 0.47) < 2e-3  # the neighbour's lip lifts it a little
    # Lipschitz: |f(p) - f(q)| <= L |p - q| on random pairs around the dents
    L = r.lipschitz()
    assert 1.0 < L < 3.0
    rng = np.random.default_rng(2)
    p = np.array([0.05, 0.5, 0]) + rng.uniform(-0.25, 0.25, (20_000, 3))
    q = p + rng.normal(size=p.shape) * 0.01
    assert np.all(np.abs(r.distance(p) - r.distance(q)) <= L * np.linalg.norm(p - q, axis=1) + 1e-12)


def test_bad_damage_is_refused_with_a_reason():
    from orrunfx.fields.core.recipe import RecipeError, check_node

    nodes = {"b": {"kind": "box", "size": [1, 1, 1]}}
    for bad, words in (({"cuts": [[0, 0, 0, 1, 1, 1, 0]]}, "radius"), ({"dents": [[0, 0, 0, 0, 0, 0, 1, 0.1]]}, "direction"),
                       ({"dents": [[0, 0, 0, 0, 1, 0, 0.1, 0.2]]}, "half"), ({"marks": [[0, 0, 0, 1, 2]]}, "strength"),
                       ({"cuts": [[0, 0, 0]]}, "each of cuts")):  # fmt: skip
        with pytest.raises(RecipeError, match=words):
            check_node("d", {"kind": "damage", "child": "b", **bad}, nodes)


# -- the node and the tools -------------------------------------------------------------------------------------
def test_a_bullet_goes_straight_through_the_first_wall():
    e = Engine()
    _plate(e)
    out = e.field_shoot("dmg", origin=[0.1, 1.0, 0.2], direction=[0, -1, 0], calibre=0.02)
    assert np.allclose(out["entry"], [0.1, 0.01, 0.2], atol=1e-5) and np.allclose(out["exit"], [0.1, -0.01, 0.2], atol=1e-5)
    f = _field(e)
    assert f.distance(np.array([[0.1, 0.0, 0.2]]))[0] > 0.009  # the middle of the hole is air
    assert f.distance(np.array([[0.1, 0.0, 0.215]]))[0] < 0  # 15 mm off its axis is steel
    blind = e.field_shoot("dmg", [0.3, 1.0, 0.2], [0, -1, 0], calibre=0.01, through=False, depth=0.008)
    assert blind["exit"] is None
    f = _field(e)
    assert f.distance(np.array([[0.3, 0.005, 0.2]]))[0] > 0 and f.distance(np.array([[0.3, -0.005, 0.2]]))[0] < 0
    with pytest.raises(CommandError, match="misses"):
        e.field_shoot("dmg", [5.0, 1.0, 0.2], [0, -1, 0])


def test_damage_appears_from_its_frame_and_the_mesh_shows_it():
    e = Engine()
    _plate(e)
    e.field_shoot("dmg", [0.0, 1.0, 0.0], [0, -1, 0], calibre=0.05, frame=10)
    hole = np.array([[0.0, 0.0, 0.0]])
    assert _field(e, 9).distance(hole)[0] < 0 and _field(e, 10).distance(hole)[0] > 0
    before, after = e.geometry("m", frame=9), e.geometry("m", frame=12)
    assert (np.hypot(before.P[:, 0], before.P[:, 2]) < 0.02).any()  # the top face still covers the spot
    P = after.P
    assert not (np.hypot(P[:, 0], P[:, 2]) < 0.02).any()
    near = np.hypot(P[:, 0], P[:, 2]) < 0.03
    assert near.any() and np.allclose(np.hypot(P[near, 0], P[near, 2])[np.abs(P[near, 1]) < 0.005], 0.025, atol=0.004)
    assert e.geometry("m", frame=12) is after  # playing back does not mesh again
    assert set(after.attrib("prim", "material")) == {"steel"}  # a hole's wall is the part's own material


def test_dents_snap_onto_the_surface_and_scorch_marks_reach_the_mesh():
    e = Engine()
    _plate(e, size=(1.0, 0.04, 1.0))
    out = e.field_dent("dmg", at=[-0.2, 0.6, 0.0], direction=[0, -1, 0], radius=0.1, depth=0.02)
    edits = json.loads(e.get_node("dmg")["params"]["edits"])
    assert np.allclose(edits[0]["at"], [-0.2, 0.02, 0.0], atol=1e-5) and "dent" in out["what"]
    f = _field(e)
    ys = np.linspace(-0.01, 0.03, 4001)
    v = f.distance(np.stack([np.full_like(ys, -0.2), ys, np.zeros_like(ys)], 1))
    assert abs(ys[np.argmin(np.abs(v))] - 0.0) < 2e-4  # pushed in 2 cm
    e.field_scorch("dmg", at=[0.2, 0.02, 0.2], radius=0.05)
    g = e.geometry("m")
    s = np.asarray(g.attrib("prim", "scorch")).ravel()
    centres = np.array([g.P[g.prim_points(i)].mean(0) for i in range(g.count("prim"))])
    burnt = np.linalg.norm(centres - [0.2, 0.02, 0.2], axis=1) < 0.02
    assert s[burnt].min() > 0.5 and s[np.linalg.norm(centres - [0.2, 0.02, 0.2], axis=1) > 0.2].max() == 0


def test_edits_are_listed_removed_and_undone():
    e = Engine()
    _plate(e)
    e.field_shoot("dmg", [0.1, 1.0, 0.2], [0, -1, 0])
    e.field_cut("dmg", [[-0.4, 0.01, -0.4], [0.4, 0.01, -0.3]], width=0.006, frame=5)
    e.field_scorch("dmg", [0.0, 0.01, 0.0], tool="soot", strength=0.5)
    listed = e.field_damage_list("dmg")["edits"]
    assert [x["tool"] for x in listed] == ["bullet", "blade", "soot"] and listed[1]["frame"] == 5
    assert e.field_damage_remove("dmg", 1)["edits"] == 2
    e.undo()
    assert len(e.field_damage_list("dmg")["edits"]) == 3
    assert e.field_damage_remove("dmg")["edits"] == 0
    with pytest.raises(CommandError, match="not a Field Damage node"):
        e.field_shoot("plate", [0, 1, 0], [0, -1, 0])
    with pytest.raises(CommandError, match="half as deep"):
        e.field_dent("dmg", [0, 0.01, 0], [0, -1, 0], radius=0.01, depth=0.02)
    with pytest.raises(CommandError, match="no edit 7"):
        e.field_damage_remove("dmg", 7)


def test_damage_survives_save_and_load(tmp_path):
    e = Engine()
    _plate(e)
    e.field_shoot("dmg", [0.1, 1.0, 0.2], [0, -1, 0], frame=3)
    path = tmp_path / "shot.orrun"
    e.save_scene(str(path))
    e2 = Engine()
    e2.load_scene(str(path))
    assert e2.field_damage_list("dmg")["edits"][0]["frame"] == 3


# -- FS1 gate ---------------------------------------------------------------------------------------------------
def _gate_edits(n_holes=1000, n_dents=50, seed=0):
    """What a firefight leaves on a 1 m armour plate 2 cm thick: 9 mm bullet holes and 8 mm deep dents."""
    rng = np.random.default_rng(seed)
    xz = rng.uniform(-0.45, 0.45, (n_holes, 2))
    edits = [{"kind": "cut", "tool": "bullet", "frame": float(i % 48), "radius": 0.0045,
              "points": [[x, 0.03, z], [x, -0.03, z]]} for i, (x, z) in enumerate(xz)]  # fmt: skip
    edits += [{"kind": "dent", "tool": "impact", "at": [x, 0.01, z], "direction": [0, -1, 0], "radius": 0.04,
               "depth": 0.008} for x, z in rng.uniform(-0.4, 0.4, (n_dents, 2))]  # fmt: skip
    return edits, xz


@pytest.mark.serial  # a speed gate: it needs the machine to itself
def test_fs1_gate_a_thousand_bullet_holes_and_fifty_dents():
    """FS1 gate: 1,000 holes and 50 dents on a hull plate cost under 50 MB; re-meshing it at 256 cells takes
    under 3 s; every hole clear of the others is the bullet's size within half a cell (9 mm holes are 2.2 cells
    across: dual contouring keeps features of two cells and more)."""
    from orrunfx.fields.core.recipe import _cut_grid, _dent_grid

    e = Engine()
    _plate(e, size=(1.0, 0.02, 1.0), res=256)
    edits, xz = _gate_edits()
    e.set_node_param("dmg", "edits", D.dump(edits))
    f = _field(e, frame=100)
    # memory: the edits as saved plus the lookup grids the field builds for them
    rn = f.nodes["dmg"]
    grids = [_cut_grid(np.asarray(rn["cuts"])), _dent_grid(np.asarray(rn["dents"]))]
    extra = len(e.get_node("dmg")["params"]["edits"]) + len(json.dumps(rn))
    extra += sum(v.nbytes for g in grids for v in g.values() if isinstance(v, np.ndarray))
    assert extra < 50e6, f"{extra / 1e6:.1f} MB"
    t = time.perf_counter()
    g = e.geometry("m", frame=100)
    assert_fast(time.perf_counter() - t, 3.0, "FS1 gate plate with 1,000 holes at 256 cells")
    cell = 1.02 / 256  # the field's bounds are padded 1%
    P = g.P
    from scipy.spatial import cKDTree

    tree = cKDTree(xz)
    gap, _ = tree.query(xz, 2)
    dents = np.array([d["at"] for d in edits if d["kind"] == "dent"])[:, [0, 2]]
    from orrunfx.fields.core.recipe import DENT_REACH

    # rims of neighbouring holes do not touch, and the plate around it is flat (not in a dent)
    clear = (gap[:, 1] > 2 * 0.0045 + 4 * cell) & (cKDTree(dents).query(xz)[0] > DENT_REACH * 0.04 + 0.0045)
    pts = cKDTree(P[:, [0, 2]])
    worst = 0.0
    for x, z in xz[clear]:
        idx = np.asarray(pts.query_ball_point([x, z], 0.0045 + cell))
        wall = idx[np.abs(P[idx, 1]) < 0.01 - cell]  # the hole's wall, away from the rims
        if len(wall):
            worst = max(worst, float(np.abs(np.hypot(P[wall, 0] - x, P[wall, 2] - z) - 0.0045).max()))
    assert clear.sum() > 25 and worst < 0.5 * cell, (worst / cell, clear.sum())


def test_a_damaged_field_reads_the_same_through_the_compiled_core():
    """Damage used to send the whole model under it to the slow recipe: a drawn outline with two dents took 18 s to view."""
    e = Engine()
    ring = [[round(float(np.cos(a)), 4), round(0.6 * float(np.sin(a)), 4)] for a in np.linspace(0, 2 * np.pi, 80, endpoint=False)]
    e.create_node("field_outline", name="plate", params={"shape": "lasso", "points": json.dumps(ring), "size": [1, 1, 0.1], "cap": 0.01})
    e.create_node("field_damage", name="hit")
    e.connect(source="plate", output="field", target="hit", input="field")
    e.field_dent("hit", at=[0.3, 0, 0.05], direction=[0, 0, -1], radius=0.1, depth=0.03)
    e.field_cut("hit", points=[[-0.4, -0.2, 0.05], [-0.1, 0.2, 0.05]], width=0.02)
    e.create_node("field_box", name="post", params={"size": [0.1, 0.1, 0.6], "center": [0.7, 0, 0]})
    e.create_node("field_boolean", name="both", params={"mode": "union", "seam": "round", "radius": 0.02})
    e.connect(source="hit", output="field", target="both", input="a")
    e.connect(source="post", output="field", target="both", input="b")
    p = np.random.default_rng(4).uniform([-1.1, -0.7, -0.1], [1.1, 0.7, 0.1], (20_000, 3))
    for node in ("hit", "both"):  # damage last, and damage inside something else
        r = e.field(node).recipe()
        np.testing.assert_allclose(r.distance(p), r.evaluate(p)[0], atol=1e-9)
        assert any(k[0] == "compiled" and v is not None for k, v in r._cache.items() if isinstance(k, tuple))
