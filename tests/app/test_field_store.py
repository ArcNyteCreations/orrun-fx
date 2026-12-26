# SPDX-License-Identifier: GPL-3.0-or-later
"""The field view's brick store on the CPU: packed textures read like the store, picking marches the same bricks,
big stores bake coarser, and every recipe bakes to bricks (docs/FIELD_MODELING.md "Field view")."""

import json

import numpy as np
import pytest

from orrunfx.app import field_store as GF
from orrunfx.core.commands import Engine
from orrunfx.fields.model import FieldModel

MODES = ("solid", "wire", "xray", "heatmap", "color", "debug", "lit")


def engine() -> Engine:
    e = Engine()
    e.create_node("field_box", "hull", {"size": [1.2, 0.6, 0.4], "corner_radius": 0.02, "center": [0, 0, 0.5],
                                        "rotation": [0, 0, 15]})
    e.create_node("field_cylinder", "port", {"radius": 0.12, "height": 1.0, "rotation": [90, 0, 0],
                                             "center": [0, 0, 0.5]})
    e.create_node("field_boolean", "cut", {"mode": "subtract", "seam": "round", "radius": 0.02})
    e.connect("hull", "field", "cut", "a")
    e.connect("port", "field", "cut", "b")
    return e


def recipes_engine() -> Engine:
    """The recipes the old GPU program could not express (they fell back to the 64-cell mesh): a surface pattern
    (displace), damage, and a copy on points (scatter), each its own node on the hull."""
    e = engine()
    e.create_node("field_displace", "knurl", {"pattern": "knurl", "amplitude": 0.004, "scale": 0.05})
    e.connect("cut", "field", "knurl", "field")
    e.create_node("field_damage", "hits", {"edits": json.dumps([{"kind": "dent", "at": [0, 0, 0.7], "radius": 0.08,
                                                                 "depth": 0.03, "direction": [0, 0, -1]}])})
    e.connect("cut", "field", "hits", "field")
    e.create_node("field_sphere", "rivet", {"radius": 0.03})
    e.create_node("grid", "spots", {"size": [0.8, 0.3, 0.0], "rows": 3, "columns": 5, "center": [0, 0, 0.7]})
    e.create_node("field_copy_to_points", "rivets", {})
    e.connect("rivet", "field", "rivets", "field")
    e.connect("spots", "geometry", "rivets", "points")
    e.create_node("field_boolean", "riveted", {"mode": "union"})
    e.connect("cut", "field", "riveted", "a")
    e.connect("rivets", "field", "riveted", "b")
    return e


def cage_field() -> FieldModel:
    """A subdivision cage (the poly-cage kind): a cube with one face pulled out."""
    from orrunfx.fields.core.cage import Cage

    c = Cage.cube((0.6, 0.4, 0.4), (0.0, 0.0, 0.5)).extrude([0], 0.2)
    return FieldModel.build("cage", {"kind": "cage", "cage": c.to_dict(), "levels": 2})


def melted_engine() -> Engine:
    """A bar with a torch pit (Field Melt: the thin band kind)."""
    e = Engine()
    e.create_node("field_box", "bar", {"size": [0.6, 0.2, 0.2], "center": [0, 0, 0.5]})
    e.create_node("field_melt", "melt", {"heat": json.dumps([{"at": [0.05, 0.09, 1.2], "direction": [0, 0, -1],
                                                              "power": 20000.0, "radius": 0.02, "end": 4.0}]),
                                         "cell": 0.005})
    e.connect("bar", "field", "melt", "field")
    return e


@pytest.fixture
def no_mesher(monkeypatch):
    """The exit test's rule: the mesher raises, so anything that still meshes a field for the view fails."""
    from orrunfx.core import field_nodes
    from orrunfx.fields import mesh

    def refuse(*_a, **_k):
        raise AssertionError("a field was meshed for the view (the mesher is for export only)")

    monkeypatch.setattr(mesh, "mesh_field", refuse)
    monkeypatch.setattr(field_nodes, "mesh_field", refuse)
    monkeypatch.setattr(field_nodes, "field_geometry", refuse)


# ---------------------------------------------------------------- bricks, packing, picking (CPU)

def test_the_packed_textures_read_like_the_brick_store():
    f = engine().field("cut")
    for fine in (False, True):
        live = GF.live_field("cut", f, fine)
        assert live.fine is fine and (live.packed["edges"] > 0) is fine  # edge planes only in the full bake
        rng = np.random.default_rng(1)
        p = rng.uniform(live.lo, live.hi, (4000, 3))
        q = live.store.distance(p)
        near = np.abs(q) < 3 * live.store.cell  # in the band (further out both read the clamped band)
        got = GF.read_packed(live.packed, p)
        np.testing.assert_allclose(got[near], q[near], atol=0.02 * live.store.cell)


def test_the_view_steps_by_the_slope_of_its_bricks_not_the_fields_worst_case():
    """A filter's correction claims a slope of about 20; its bricks hold a few cells of up to 6."""
    e = Engine()
    e.create_node("field_sphere", name="ball", params={"radius": 0.1})
    st = GF.live_field("ball", e.field("ball"), fine=False).store
    st.lipschitz = 21.0
    assert GF.pack(st)["lip"] < 1.2
    from orrunfx.unified.bricks import steepest

    a = np.full((1, 9, 9, 9), 128, np.uint8)
    a[0, 4, 4, 4] = 255  # one cell apart, 127 of 255 steps over 2 x 8 cells, on all three axes
    assert steepest(a, 8.0) == pytest.approx(127 / 255 * 16 * 3**0.5)


def test_the_brick_view_is_within_a_cell_of_the_exact_field():
    f = engine().field("cut")
    live = GF.live_field("cut", f)
    rng = np.random.default_rng(2)
    p = rng.uniform(live.lo, live.hi, (20000, 3))
    exact = f.distance(p)
    near = np.abs(exact) < live.store.cell
    assert np.abs(live.store.distance(p[near]) - exact[near]).max() < 0.5 * live.store.cell


def test_a_store_too_big_to_trace_bakes_coarser(monkeypatch):
    monkeypatch.setattr(GF, "MAX_SLOTS", 400)
    live = GF.live_field("cut", engine().field("cut"), fine=False)
    assert sum(live.packed["dims"][0]) and live.store.cell > 1.2 / GF.QUICK_CELLS


def test_picking_marches_the_same_bricks_and_names_the_shape():
    live = GF.live_field("cut", engine().field("cut"), fine=False)
    down = np.array([0.0, 0.0, -1.0])
    node, dist = GF.pick(live, [0.4, 0.0, 3.0], down)
    assert node == "hull" and dist == pytest.approx(3.0 - 0.7, abs=0.1 * live.store.cell)
    assert GF.pick(live, [0.0, 0.0, 0.55], down)[0] == "port"  # inside the bore, down onto its floor
    assert GF.pick(live, [5.0, 5.0, 3.0], down) == (None, None)
    assert GF.pick(live, [0.4, 0.0, 3.0], down, scene_hit=1.0) == (None, None)
    at = GF.surface_point(live, [0.4, 0.0, 3.0], down)
    assert at is not None and at[2] == pytest.approx(0.7, abs=0.1 * live.store.cell)


def test_no_field_and_no_surface():
    e = engine()
    assert e.field("no_such_node") is None
    assert GF.live_field("x", None) is None
    e.create_node("field_box", "big", {"size": [3.0, 3.0, 3.0], "center": [0, 0, 0.5]})
    e.create_node("field_boolean", "gone", {"mode": "subtract"})
    e.connect("cut", "field", "gone", "a")
    e.connect("big", "field", "gone", "b")
    assert GF.live_field("gone", e.field("gone"), fine=False) is None  # all cut away: nothing to draw


def test_a_refresh_keeps_the_full_bake():
    f = engine().field("cut")
    assert GF.shown_live(f, "cut") is None
    fine = GF.live_field("cut", f, fine=True)
    assert GF.shown_live(f, "cut") is fine
    # two nodes can yield the same field object: the kept bake names the node asked about, so a Pull drag on
    # one never edits the other (main, after PR 405)
    other = GF.shown_live(f, "copy")
    assert other.node == "copy" and other.store is fine.store and GF.shown_live(f, "cut") is fine


@pytest.mark.parametrize("node", ["knurl", "hits", "riveted"])
def test_recipes_the_old_gpu_program_could_not_express_bake_to_bricks(no_mesher, node):
    f = recipes_engine().field(node)
    live = GF.live_field(node, f, fine=False)
    assert live.packed["levels"] >= 2 and len(live.store.levels[0]) > 50


def test_cages_and_melt_bands_bake_to_bricks(no_mesher):
    live = GF.live_field("cage", cage_field(), fine=False)
    assert len(live.store.levels[0]) > 20
    m = GF.live_field("melt", melted_engine().field("melt", 96), fine=False)
    rng = np.random.default_rng(4)
    p = rng.uniform([-0.05, 0.04, 0.5], [0.15, 0.14, 0.62], (400, 3))  # in the notch the torch cut
    f = melted_engine().field("melt", 96)
    exact = f.distance(p)
    near = np.abs(exact) < m.store.cell
    assert near.sum() > 10
    assert np.abs(m.store.distance(p[near]) - exact[near]).max() < m.store.cell




def test_a_brush_stroke_packs_nothing():
    """Paint never moves the surface: a painted field is viewed with the bricks and textures of the field under it."""
    from orrunfx.core.commands import Engine
    from orrunfx.core.import_nodes import StoreShape
    from orrunfx.fields.model import FieldModel

    e = Engine()
    e.create_node("field_box", "b", {"size": [0.1, 0.1, 0.1]})
    f = e.field("b")
    painted = []
    for k in range(2):  # what Field Paint hands on (paint_nodes.py), without cooking paint
        shape = StoreShape(GF.bake(f, 32, False), f"stroke{k}", None).register()
        shape.unpainted = f
        painted.append((shape, FieldModel({"p": {"kind": "external", "ref": shape.ref}}, "p")))
    a, b = (GF.live_field("p", q, False) for _s, q in painted)
    assert a.packed is b.packed and a.store is b.store and b.field is painted[1][1]
    assert GF.shown_live(painted[1][1], "p") is None
    fine = GF.live_field("p", painted[0][1], True)
    got = GF.shown_live(painted[1][1], "p")  # the next stroke goes straight to the full bake
    assert got.fine and got.packed is fine.packed and got.field is painted[1][1] and got.node == "p"
