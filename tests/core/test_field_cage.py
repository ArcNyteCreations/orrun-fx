# SPDX-License-Identifier: GPL-3.0-or-later
"""Poly cages in Edit mode (M2): the subdivision matrix, crease weights, primitives promoted with the same
surface, Blender's box-modelling verbs on named features, the Field Cage node, mesh in and Convert to Cage."""

import json

import numpy as np
import pytest

from orrunfx.core.commands import CommandError, Engine
from orrunfx.fields import features as F
from orrunfx.fields.model import FieldModel

CE = pytest.importorskip("splatchar.model.cage_edit")
from splatchar.model.cage import Cage  # noqa: E402
from splatchar.model.recipe import Recipe  # noqa: E402


# -- the cage maths ----------------------------------------------------------------------------------------------
def _odd_cage() -> Cage:
    c = Cage.cube((1.0, 2.0, 3.0)).extrude([1], 0.5).inset([1], 0.3).move([0], [0.1, 0.0, 0.2])
    c.creases = {(0, 1), (1, 3)}
    return c


def test_subdivision_matrix_reproduces_catmull_clark():
    c = _odd_cage()
    sub, M = c.subdivision(3)
    assert np.allclose(M @ c.oriented().verts, sub.verts, atol=1e-12)
    assert np.allclose(c.subdivide(3).verts, sub.verts, atol=1e-12)
    # rows name things: a cage corner, an edge middle and a face middle are found where the docs say
    V, E = len(c.verts), len(c.oriented().edges())
    assert M.shape == (len(sub.verts), V) and np.allclose(M[: V + E + len(c.faces)].sum(1), 1.0)


def test_crease_weight_goes_smoothly_from_smooth_to_sharp():
    base = Cage.cube((1.0, 1.0, 1.0))
    e = next(iter(base.edges()))
    mids = []
    for w in (0.0, 0.25, 0.5, 0.75, 1.0):
        c = CE.crease(base, [e], w)
        sub, M = c.subdivision(3)
        mids.append(sub.verts[len(c.verts) + list(c.oriented().edges()).index(e)])
    d = [float(np.linalg.norm(m - mids[-1])) for m in mids]  # how far each is from the fully sharp edge
    assert all(a > b for a, b in zip(d, d[1:])), d
    assert CE.crease(base, [e], 1.0).creases == {e} and not CE.crease(base, [e], 0.0).weights


def test_cage_dict_keeps_old_files_and_round_trips_new_keys():
    old = {"verts": Cage.cube().verts.tolist(), "faces": Cage.cube().faces, "creases": []}
    c = Cage.from_dict(old)
    assert c.to_dict() == {**old, "verts": np.round(Cage.cube().verts, 9).tolist()}, "no new keys on an old cage"
    c.weights[(0, 1)] = 0.5
    c.names = [f"f{i}" for i in range(6)]
    c.vnames = {0: "-x-y-z"}
    back = Cage.from_dict(json.loads(json.dumps(c.to_dict())))
    assert back.weights == c.weights and back.names == c.names and back.vnames == c.vnames


@pytest.mark.parametrize("node, tol", [
    ({"kind": "box", "size": [0.1, 0.06, 0.04]}, 1e-12),
    ({"kind": "box", "size": [0.1, 0.06, 0.04], "round": 0.01}, 1e-12),
    ({"kind": "cylinder", "radius": 0.02, "height": 0.08}, 2e-5),
    ({"kind": "cylinder", "radius": 0.02, "height": 0.08, "round": 0.004}, 2e-5),
    ({"kind": "cone", "radius1": 0.03, "radius2": 0.01, "height": 0.05}, 5e-5),
    ({"kind": "sphere", "radius": 0.05}, 2e-4),
    ({"kind": "torus", "major": 0.05, "minor": 0.015}, 2e-4),
    ({"kind": "capsule", "a": [0, 0, -0.03], "b": [0, 0, 0.03], "radius": 0.02}, 6e-4),
])  # fmt: skip
def test_a_promoted_primitive_keeps_its_surface(node, tol):
    c, rnd = CE.primitive(node)
    r = Recipe(name="x", nodes={"s": {"kind": "cage", "cage": c.to_dict(), "levels": 3, "round": rnd}}, root="s")
    want = Recipe(name="y", nodes={"s": node}, root="s")
    q = np.random.default_rng(0).uniform(-0.07, 0.07, (6000, 3))
    d = want.distance(q)
    near = np.abs(d) < 0.004
    assert np.max(np.abs(r.distance(q[near]) - d[near])) < tol


# -- the verbs -------------------------------------------------------------------------------------------------
def _box() -> Cage:
    return CE.box((0.1, 0.06, 0.04))


def _closed(c: Cage) -> bool:
    return not c.open_edges() and c.signed_volume() > 0


def test_verbs_keep_the_cage_closed_and_name_new_faces_after_the_op():
    b = _box()
    top = b.names.index("+z")
    ex = CE.extrude(b, [top], 0.02, "e:1")
    assert _closed(ex) and ex.names[top] == "+z" and sorted(ex.names[6:]) == [f"e:1#{k}" for k in range(4)]
    assert np.isclose(ex.verts[:, 2].max(), 0.04), "the top face moved up 20 mm"
    ins = CE.inset(b, [top], 0.01, "i:1")
    inner = ins.verts[ins.faces[top]]
    assert _closed(ins) and np.allclose(np.abs(inner[:, :2]).max(0), [0.04, 0.02]), "10 mm in from every edge"
    lc, loops = CE.loopcut(b, *_edge(b, "+z", "-y"), 2, 0.0, "l:1")
    assert _closed(lc) and len(lc.faces) == 6 + 8 and [len(lp) for lp in loops] == [4, 4]
    xs = sorted({round(float(lc.verts[v, 0]), 6) for v in loops[0] + loops[1]})
    assert np.allclose(xs, [-0.05 + 0.1 / 3, -0.05 + 0.2 / 3], atol=1e-6), "two cuts, evenly spaced along the box"
    holes = CE.inset(b, [b.names.index("+z"), b.names.index("-z")], 0.01, "i:2")
    br = CE.bridge(holes, holes.names.index("+z"), holes.names.index("-z"), "b:1")
    assert _closed(br) and br.signed_volume() < holes.signed_volume(), "a tunnel through the box"
    assert len([n for n in br.names if n.startswith("b:1#")]) == 4


def _edge(c: Cage, a: str, b: str) -> tuple[int, int]:
    fa, fb = set(c.faces[c.names.index(a)]), set(c.faces[c.names.index(b)])
    return tuple(sorted(fa & fb))


def test_knife_slide_merge_dissolve_spin():
    b = _box()
    a, c_ = _edge(b, "+z", "-y")
    d, e = _edge(b, "+z", "+y")
    k = CE.knife(b, [("e", a, c_, 0.5), ("e", d, e, 0.5)], "k:1")
    assert _closed(k) and len(k.faces) == 7 and "k:1#0" in k.names
    newv = [v for v in range(len(k.verts)) if v >= 8]
    sl = CE.slide(k, newv, 0.5)
    moved = np.linalg.norm(sl.verts[newv] - k.verts[newv], axis=1)
    assert np.allclose(moved, 0.025), "slid half way along the 50 mm edges beside the cut"
    m = CE.merge(b, list(b.faces[b.names.index("+z")]), b.verts[b.faces[b.names.index("+z")]].mean(0))
    assert _closed(m) and len(m.verts) == 5 and len(m.faces) == 5, "the top merges to a point: a pyramid"
    dk, ren = CE.dissolve_edges(k, [tuple(sorted(newv))])
    assert _closed(dk) and len(dk.faces) == 6 and ren == {"k:1#0": "+z"}
    sp = CE.spin(b, b.names.index("+x"), [0, 0, 1], [0.05, 0.05, 0], 90.0, 4, "s:1")
    assert _closed(sp) and len([n for n in sp.names if n.startswith("s:1#")]) == 16
    with pytest.raises(CE.CageError, match="360"):
        CE.spin(b, 0, [0, 0, 1], [0, 0, 0], 360.0, 4, "s:2")


def test_proportional_editing_falls_off():
    c = CE.box((0.1, 0.1, 0.1))
    c = CE.loopcut(c, *_edge(c, "+z", "-y"), 4, 0.0, "l")[0]
    top = [v for v in range(len(c.verts)) if c.verts[v, 2] > 0.04]
    one = int(np.argmin(c.verts[top, 0])) if False else top[0]
    w = CE.falloff_weights(c, [one], 0.06, "linear")
    d = np.linalg.norm(c.verts - c.verts[one], axis=1)
    assert w[one] == 1.0 and np.all(w[d > 0.06] == 0) and np.allclose(w[d < 0.06], 1 - d[d < 0.06] / 0.06)


# -- Field Edit on cages ------------------------------------------------------------------------------------------
def _hull(size=(0.12, 0.06, 0.04)) -> Engine:
    e = Engine()
    e.create_node("field_box", "hull", {"size": list(size), "center": [0, 0, size[2] / 2]})
    e.set_node_flag("hull", "display")
    return e


def _caged(size=(0.12, 0.06, 0.04)) -> Engine:
    """A box turned into a poly cage on purpose (Convert to Cage): the cage is opt-in."""
    e = _hull(size)
    e.field_edit_op("hull", "cage", "hull")
    return e


def test_a_corner_move_needs_convert_to_cage_first_and_the_cage_keeps_the_part():
    e = _hull()
    before = e.field("hull").bounds()
    with pytest.raises(CommandError, match="Convert to Cage first"):
        e.field_edit_op("hull", "move", "hull.+x+y+z", [0, 0, 0.01])
    assert "hull_edit" not in e.scene.graph["nodes"], "a refused edit leaves nothing behind"
    c = e.field_edit_op("hull", "cage", "hull")
    cage = e.field(c["node"]).recipe().nodes["hull"]["cage"]
    assert len(cage["verts"]) == 8 and len(cage["faces"]) == 6 and len(cage["creases"]) == 12, "clean, all hard"
    o = e.field_edit_op(c["node"], "move", "hull.+x+y+z", [0, 0, 0.01])
    assert o["row"]["status"] == "ok"
    ops = e.field_edit_ops(o["node"])
    assert [x["op"] for x in ops["ops"]] == ["cage", "move"] and "cage: hull" in ops["story"]
    f = e.field(o["node"])
    r = f.recipe()
    assert r.nodes["hull"]["kind"] == "cage", "the same node id: rigs and names keep working"
    assert F.placement(r, "hull")[0] == 1
    assert np.allclose(F.resolve(r, "hull.+x+y+z").point, [0.06, 0.03, 0.05])
    assert np.isclose(f.bounds()[1][2], before[1][2] + 0.01, atol=1e-3)
    e.undo()
    e.undo()
    assert "hull_edit" not in e.scene.graph["nodes"], "two Ctrl+Z: the move, then the cage"


def test_cage_ops_re_apply_when_the_box_upstream_changes():
    e = _caged()
    n = e.field_edit_op("hull_edit", "move", "hull.+x+y+z", [0, 0, 0.01])["node"]
    e.field_edit_op(n, "extrude", "hull.+x", 0.03)
    e.field_edit_op(n, "inset", "hull.+z", -0.004, thickness=0.006)
    e.field_edit_op(n, "loopcut", "hull.-x|hull.-y", count=1)
    with pytest.raises(CommandError, match="crease weight"):
        e.field_edit_op(n, "bevel", "hull.+y|hull.-z", 0.003, profile="chamfer")
    e.set_node_param("hull", "size", [0.2, 0.08, 0.05])
    rep = e.field_edit_ops(n)["report"]
    assert [x["status"] for x in rep] == ["ok"] * 5, rep
    assert np.isclose(F.resolve(e.field(n).recipe(), "hull.+x").point[0], 0.1 + 0.03), "it rode on the longer box"


def test_back_to_parametric_blocks_the_ops_that_need_the_cage():
    e = _caged()
    n = e.field_edit_op("hull_edit", "move", "hull.+x+y+z", [0, 0, 0.01])["node"]
    e.field_edit_op(n, "extrude", "hull.-x", 0.01)
    e.field_edit_repair(n, 0, "disable")
    rep = e.field_edit_ops(n)["report"]
    assert [x["status"] for x in rep] == ["off", "blocked", "blocked"]
    assert e.field(n).recipe().nodes["hull"]["kind"] == "box"


def test_region_ops_take_several_features_as_one_op():
    e = _caged()
    n = e.field_edit_op("hull_edit", "move", "hull.+x+y+z", [0, 0, 0.0])["node"] if False else None
    o = e.field_edit_op("hull_edit", "crease", ["hull.+x|hull.+z", "hull.-x|hull.+z"], 0.0)
    ops = e.field_edit_ops(o["node"])["ops"]
    assert [x["op"] for x in ops] == ["cage", "crease"] and ops[1]["with"] == ["hull.-x|hull.+z"]
    o2 = e.field_edit_op(o["node"], "extrude", ["hull.+z", "hull.+x"], 0.01)
    assert len(o2["ids"]) == 1 and o2["selection"] == ["hull.+z", "hull.+x"]
    del n


def test_knife_bridge_and_dissolve_by_name():
    e = _caged()
    n = e.field_edit_op("hull_edit", "knife", "hull.+z|hull.-y", path=[{"at": "hull.+z|hull.-y", "t": 0.25},
                                                                  {"at": "hull.+y|hull.+z", "t": 0.75}])["node"]  # fmt: skip
    r = e.field(n).recipe()
    names = r.nodes["hull"]["cage"]["names"]
    assert any(x.startswith("hull_edit:2#") for x in names)
    e.field_edit_op(n, "inset", ["hull.+x", "hull.-x"], 0.0, thickness=0.01)
    e.field_edit_op(n, "bridge", ["hull.+x", "hull.-x"])
    assert e.field_edit_ops(n)["report"][-1]["status"] == "ok"
    f = e.field(n)
    assert f.distance(np.array([[0.0, 0.0, 0.02]]))[0] > 0, "the bridge tunnels through the middle"


def test_field_cage_node_from_a_mesh_and_from_an_obj(tmp_path):
    p = tmp_path / "crate.obj"
    p.write_text("o crate\nv -1 -1 -1\nv 1 -1 -1\nv 1 1 -1\nv -1 1 -1\nv -1 -1 1\nv 1 -1 1\nv 1 1 1\nv -1 1 1\n"
                 "f 1 4 3 2\nf 5 6 7 8\nf 1 2 6 5\nf 2 3 7 6\nf 3 4 8 7\nf 4 1 5 8\n")  # fmt: skip
    e = Engine()
    o = e.field_cage_import(str(p), name="crate", scale=0.05)
    assert o == {"node": "crate", "faces": 6, "verts": 8}
    r = e.field("crate").recipe()
    assert r.nodes["crate"]["cage"]["names"][0] == "crate#0" and F.resolve(r, "crate.crate").kind == "face"
    f = e.field("crate")
    assert f.distance(np.array([[0.049, 0.049, 0.049]]))[0] > 0.01, "no creases: the smooth surface sits inside"
    with pytest.raises(CommandError, match="obj"):
        e.field_cage_import(str(tmp_path / "x.ply"))


def test_convert_to_cage_keeps_the_shape():
    e = _hull()
    e.create_node("field_cylinder", "bore", {"radius": 0.01, "height": 0.1, "center": [0.02, 0, 0.02]})
    e.create_node("field_boolean", "body", {"mode": "subtract"})
    e.connect("hull", "field", "body", "a")
    e.connect("bore", "field", "body", "b")
    o = e.field_to_cage("body", faces=300)
    assert o["faces"] > 150 and o["creases"] > 20
    body, cage = e.field("body"), e.field(o["cage"])
    q = np.random.default_rng(1).uniform([-0.06, -0.03, 0.0], [0.06, 0.03, 0.04], (8000, 3))
    d = body.distance(q)
    near = np.abs(d) < 0.001
    assert np.percentile(np.abs(cage.distance(q[near]) - d[near]), 95) < 6e-4


def test_features_on_a_cage_draw_on_the_surface_and_pick_back():
    from orrunfx.fields import select as S

    c, _ = CE.primitive({"kind": "cylinder", "radius": 0.02, "height": 0.08})
    f = FieldModel.build("pin", {"kind": "cage", "cage": c.to_dict(), "levels": 3}, [], None)
    r = f.recipe()
    rim = F.resolve(r, "pin.+z|pin.wall")
    assert rim.kind == "edge" and rim.info["closed"] and np.isclose(rim.info["length"], 2 * np.pi * 0.02, rtol=3e-3)
    feats = F.all_features(r)
    assert sum(1 for x in feats if x.kind == "face") == 18
    hit = S.pick(f, [0.0, 0.0, 0.5], [0.0, 0.0, -1.0], "face")
    assert hit.name == "pin.+z"
    assert S.loop(r, "pin.wall#0|pin.wall#1") != [], "a loop on a cage"


def test_merge_takes_where_in_at_and_crease_weights_show_on_edges():
    e = _caged()
    corners = ["hull.+x+y+z", "hull.+x-y+z"]
    o = e.field_edit_op("hull_edit", "merge", corners, at="first")
    ops = e.field_edit_ops(o["node"])["ops"]
    assert [x["op"] for x in ops] == ["cage", "merge"] and ops[1]["at"] == "first", "at = where, not a position"
    assert o["row"]["status"] == "ok"
    e.field_edit_op(o["node"], "crease", "hull.+z|hull.-y", 0.4)
    r = e.field(o["node"]).recipe()
    assert F.resolve(r, "hull.+z|hull.-y").info["weight"] == pytest.approx(0.4)


def test_review_fixes_dissolve_names_merge_kinds_region_move_and_spin_axis():
    # a chain of joins: every old name lands on the face that finally carries it
    c = CE.loopcut(CE.box([0.1, 0.1, 0.1]), *_edge(CE.box([0.1, 0.1, 0.1]), "+z", "-y"), 2, 0.0, "l")[0]
    up = [i for i in range(len(c.faces)) if c.face_normal(i)[2] > 0.9]
    es = sorted({(min(a, b), max(a, b)) for i in up for a, b in zip(c.faces[i], c.faces[i][1:] + c.faces[i][:1])
                 if sum(1 for j in up if a in c.faces[j] and b in c.faces[j]) == 2})  # fmt: skip
    out, ren = CE.dissolve_edges(c, es[::-1])  # joins strip 3 into 2, then 2 into 1
    assert set(ren) == {"l#0", "l#1"} and set(ren.values()) <= set(out.names), ren
    assert CE._final({"a": "b", "b": "c"}) == {"a": "c", "b": "c"}
    # dissolving a corner of a promoted cylinder leaves no corner on just two edges
    cyl, _r = CE.primitive({"kind": "cylinder", "radius": 0.05, "height": 0.1}, segments=8)
    rim = next(v for v in range(len(cyl.verts)) if cyl.verts[v, 2] > 0.0)
    out, _ = CE.dissolve_verts(cyl, [rim])
    deg = {}
    for a, b in out.edges():
        deg[a] = deg.get(a, 0) + 1
        deg[b] = deg.get(b, 0) + 1
    assert min(deg.values()) >= 3
    # spin about an axis through the face is refused with a reason (it would stack copies of the hinge)
    b = CE.box([0.1] * 3)
    with pytest.raises(CE.CageError, match="axis"):
        CE.spin(b, b.names.index("+x"), [0, 1, 0], [0.05, 0, 0.05], 90, 4, "s")
    # merge takes edges; several faces moved by a distance each go along their own normal (the part widens)
    e = _caged()
    o = e.field_edit_op("hull_edit", "merge", ["hull.+x|hull.+z"], at="centre")
    assert o["row"]["status"] == "ok"
    e2 = _caged()
    n = e2.field_edit_op("hull_edit", "crease", "hull.+x|hull.+z", 1.0)["node"]
    lo0, hi0 = e2.field(n).bounds()
    e2.field_edit_op(n, "move", ["hull.+x", "hull.-x"], 0.01)
    lo, hi = e2.field(n).bounds()
    assert (hi[0] - lo[0]) - (hi0[0] - lo0[0]) == pytest.approx(0.02, abs=1e-3), "both ends moved out 10 mm"


def test_field_cage_creases_survive_welding_split_points():
    from orrunfx.core.field_nodes import _cage_from_geometry
    from orrunfx.core.geometry import Geometry

    b = CE.box([0.1, 0.1, 0.1])
    # split every face apart (as a UV-seamed export would): 24 points, then mark them all as crease points
    P, polys = [], []
    for f in b.faces:
        polys.append(list(range(len(P), len(P) + len(f))))
        P += [b.verts[v] for v in f]
    g = Geometry.from_polys(np.asarray(P), polys)
    g.set_group("point", "crease", np.ones(len(P), bool))

    class Ctx:
        node_id = "c"

    c = _cage_from_geometry(Ctx(), g, 30.0)
    assert len(c.verts) == 8 and len(c.creases) == 12, "welded to a box, every edge still sharp"


def test_a_cage_is_viewed_through_bricks_like_any_field_and_keeps_its_creases_sharp():
    """The viewport traces a cage from its brick store (a field is never meshed for viewing): the store's surface
    lies on the cage's exact surface, and its creases get sharp-edge planes so they trace crisp, not rolled."""
    from orrunfx.core.field_nodes import PREVIEW_RESOLUTION, preview_geometry, view_bricks

    e = _caged()
    n = e.field_edit_op("hull_edit", "move", "hull.+x+y+z", [0, 0, 0.01])["node"]
    e.field_edit_op(n, "extrude", "hull.+x", 0.03)
    f = e.field(n)
    g = preview_geometry(f)
    assert g.count("point") > 1000 and set(g.attrib("point", "shape").reshape(-1)) == {"hull"}
    lo, hi = f.bounds()
    cell = float(np.max(np.asarray(hi) - np.asarray(lo))) / PREVIEW_RESOLUTION
    assert np.abs(f.distance(g.P)).max() < 0.5 * cell  # on the cage's own surface, within half a cell
    # a box promoted to a cage keeps its 12 creases: the traced store carries sharp-edge planes along them
    e2 = _caged()
    f2 = e2.field("hull_edit")
    st = view_bricks(f2, PREVIEW_RESOLUTION, True)
    assert len(st.levels[0].edge_cell) > 100
    lo, hi = (np.asarray(v, np.float64) for v in f2.bounds())
    c, h = (lo + hi) / 2, (hi - lo) / 2
    rng = np.random.default_rng(3)
    q = c + h * rng.uniform(-1, 1, (20000, 3))
    q[:, 0] = c[0] + h[0] * 0.999  # near the +x face, sweeping into its edges
    q[:, 1] = c[1] + h[1] * rng.choice([-0.999, 0.999], len(q))
    err = np.abs(st.sample_sdf(q) - f2.distance(q)) / (2 * h.max() / PREVIEW_RESOLUTION)
    assert np.percentile(err, 99) < 0.1, "crease corners trace sharp"

def test_the_core_builds_a_cage_from_its_subdivided_mesh_like_the_recipe():
    """Bricks are built in the compiled core: a cage compiles to a "mesh" node (exact BVH distance, pseudonormal
    sign) beside the program, round as an offset, and matches the recipe's own distance."""
    from orrunfx.core import native
    from orrunfx.unified import sdf_native

    if not native.wants("sdf_eval", None):
        pytest.skip("compiled core not built")
    e = _caged()
    n = e.field_edit_op("hull_edit", "extrude", "hull.+x", 0.02)["node"]
    for f in (e.field(n), e.field("hull_edit")):
        assert sdf_native.compile_model(f) is None, "a cage needs the mesh list"
        meshes: list = []
        prog = sdf_native.compile_model(f, meshes)
        assert prog is not None and len(meshes) == 1
        lo, hi = (np.asarray(v, np.float64) for v in f.bounds())
        q = np.random.default_rng(2).uniform(lo - 0.02, hi + 0.02, (20000, 3))
        got = sdf_native.distance(f, prog, None, meshes)(q)
        np.testing.assert_allclose(got, f.distance(q), atol=1e-9)
