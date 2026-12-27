# SPDX-License-Identifier: GPL-3.0-or-later
"""Value nodes on geometry (docs/VALUES.md)."""


import numpy as np
import pytest

from orrunfx.core import nodegraph as N
from orrunfx.core import value_use as U
from orrunfx.core import values as V
from orrunfx.core.geometry import Geometry, GeometryError
from orrunfx.fields.model import FieldModel

VALUE = [k for k in N.NODE_TYPES if N.NODE_TYPES[k].category == "value"]


VIEW = {"eye": [4.0, -6.0, 3.0], "target": [0.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0], "fov": 35.0, "width": 1920, "height": 1080}


def run(name, /, _frame=0, **kw):
    """Cook one node: inputs and settings by name; its only output, or all of them."""
    t = N.NODE_TYPES[name]
    ins = {s.name for s in t.inputs}
    given = {k: v for k, v in kw.items() if k in ins and (k not in t.params or V.is_value(v) or isinstance(v, (Geometry, FieldModel)))}
    p = {**t.defaults, **{k: v for k, v in kw.items() if k not in given}}
    assert set(p) == set(t.params), sorted(set(p) ^ set(t.params))
    ctx = N.Ctx("n", _frame, view=VIEW)
    out = t.cook(ctx, {s.name: given.get(s.name, [] if s.multi else None) for s in t.inputs}, p)
    return next(iter(out.values())) if len(out) == 1 else out


def quads(n=4):
    """An n by n sheet of squares, with a point colour, a face number and a group."""
    x, y = np.meshgrid(np.arange(n + 1.0), np.arange(n + 1.0), indexing="ij")
    P = np.column_stack([x.ravel(), y.ravel(), 0.1 * (x * y).ravel()])
    i = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    g = Geometry.from_polys(P, np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4))
    g.set_attrib("point", "Cd", P / n)
    g.set_attrib("prim", "face", np.arange(n * n), type="int")
    g.set_group("point", "left", P[:, 0] < 1.5)
    return g


def wired(name):
    """What a value node looks at: a surface, a volume, a curve or a rig."""
    kind = name.split("_")[0]
    if name == "value_choose":
        return {"first": V.const(2.0)}
    ends = [s.name for s in N.NODE_TYPES[name].inputs if s.type == "geometry" and not s.multi]
    if name == "scene_bone":
        return {"field": run("rig", field=run("field_sphere"))}
    if kind == "volume":
        return dict.fromkeys(ends, run("volume_from_value", voxel=0.25))
    if kind == "curve":
        return dict.fromkeys(ends, Geometry.from_polys(quads().P[:5], [[0, 1, 2, 3, 4]], closed=False))
    g = quads()
    g.set_attrib("point", "uv", np.asarray(g.P) / 4)
    return dict.fromkeys(ends, g)


@pytest.mark.parametrize("name", VALUE)
def test_every_value_node_gives_numbers(name):
    t = N.NODE_TYPES[name]
    out = run(name, **wired(name))
    out = out if len(t.outputs) > 1 else {t.outputs[0].name: out}
    for v in [out[s.name] for s in t.outputs if s.type == "value" and out[s.name] is not None]:
        got = U.Here(quads()).read(v)[0]
        assert len(got) == 25 and np.isfinite(got).all()
    assert t.summary and t.help


def test_changing_a_setting_keeps_the_program():
    """A slider must not make another kernel."""
    a, b = (V.program({"x": run("value_noise", scale=s, detail=d)["value"]}, {"P": 3}) for s, d in ((5.0, 2.0), (7.5, 4.0)))
    assert a[0] == b[0] and a[1] != b[1]


def test_set_attribute_reads_across_parts():
    g = quads()
    face = run("value_attribute", name="face")["number"]
    on_points = run("value_store", geometry=g, value=face, name="f").read("point", "f")
    assert on_points[0] == 0 and on_points[6] == np.mean([0, 1, 4, 5])
    red = run("value_attribute", name="Cd")["colour"]
    on_faces = run("value_store", geometry=g, value=red, name="c", on="prim").read("prim", "c")
    assert np.allclose(on_faces[0], np.asarray(g.read("point", "Cd"))[[0, 5, 6, 1]].mean(0))
    assert run("value_store", geometry=g, value=face, name="n", on="detail").detail("n") == 7.5


def test_where_leaves_the_rest_alone():
    g = quads()
    left = run("value_attribute", name="left")["number"]
    out = run("value_position_set", geometry=g, offset=(0.0, 0.0, 5.0), where=left)
    moved = np.asarray(out.P) - np.asarray(g.P)
    assert np.allclose(moved[:, 2], np.where(g._read_group("point", "left"), 5.0, 0.0), atol=1e-6) and np.allclose(moved[:, :2], 0, atol=1e-6)
    assert np.array_equal(run("value_group", geometry=g, where=left, name="again").groups["point"]["again"], g.groups["point"]["left"])


def test_normals_of_a_sheet():
    flat = Geometry.from_polys([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2, 3]])
    n = run("value_position")["normal"]
    for cls in ("point", "vertex", "prim", "detail"):
        assert np.allclose(U.Here(flat, cls).read(n)[0], (0, 0, 1))


def test_attributes_swap_in_one_node():
    g = quads()
    out = U.store(g, "point", {"P": V.attr("Cd", 3), "Cd": V.attr("P", 3)})
    assert np.allclose(out.P, g.read("point", "Cd")) and np.allclose(out.read("point", "Cd"), g.P)


def test_matrix_as_attribute():
    m = run("value_transform", move=(1.0, 2.0, 3.0), turn=(0.0, 0.0, 90.0))
    g = run("value_store", geometry=quads(), value=m, name="frame")
    p = run("value_matrix_apply", matrix=U.stored_matrix("frame"))
    P = np.asarray(g.P)
    assert np.allclose(U.Here(g).read(p)[0], np.column_stack([1 - P[:, 1], 2 + P[:, 0], 3 + P[:, 2]]), atol=1e-5)


def test_what_cannot_work_says_why():
    g = quads()
    g.set_attrib("point", "label", ["a"] * 25)
    with pytest.raises(GeometryError, match="holds text"):
        run("value_store", geometry=g, value=run("value_attribute", name="label")["number"])
    with pytest.raises(N.GraphError, match="matrix"):
        run("value_math", a=V.identity())
    with pytest.raises(N.GraphError, match="Pick|called"):
        run("value_choose", first=V.const(1.0), menu="day", pick="night")
    with pytest.raises(N.GraphError, match="ramp"):
        run("value_ramp", ramp="0: red")


def test_in_a_graph_with_time():
    g = N.Graph()
    t, m, s = (g.add_node(k) for k in ("value_time", "value_math", "value_store"))
    src = g.add_node("box_mesh")
    g.connect(src, "geometry", s, "geometry")
    g.connect(t, "seconds", m, "a")
    g.connect(m, "value", s, "value")
    run_ = N._Run(g, {}, N.Cooked(), 12.0, 24.0)
    assert np.allclose(run_.value(s)["geometry"].read("point", "Cd"), 1.0)
    assert np.allclose(N._Run(g, run_.cache, N.Cooked(), 24.0, 24.0).value(s)["geometry"].read("point", "Cd"), 1.5)


def test_every_value_node_answers_on_every_class():
    """A value can be stored on points, corners, faces or the whole: each node gives as many numbers as there are of them.
    (Copy Info gave its boxes one a point everywhere: "operands could not be broadcast together".)"""
    from orrunfx_nodebench import cook

    from orrunfx.core.value_nodes import _NAMES

    P = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    Q = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
    box = Geometry.from_polys(P, Q)
    box.set_attrib("vertex", "uv", np.column_stack([np.linspace(0, 1, 24), np.linspace(1, 0, 24), np.zeros(24)]))
    box.set_attrib("point", "h", np.arange(8.0))
    asked = 0
    for name in _NAMES:
        shapes = {s.name: box for s in N.NODE_TYPES[name].inputs if s.type == "geometry"}
        values = {s.name: V.attr("h", 1) for s in N.NODE_TYPES[name].inputs if s.type == "value"}
        for given in ({**shapes, **values}, shapes):
            try:
                got = cook(name, given)
            except (N.GraphError, ValueError):
                continue  # wants a file, a camera or another kind of value
            for v in got.values():
                if isinstance(v, (str, Geometry)):
                    continue  # text and shapes have no numbers on elements
                for cls in ("point", "vertex", "prim", "detail"):
                    try:
                        a = U.Here(box, cls).read(v)[0]
                    except GeometryError:
                        continue  # a refusal in words ("Blur works on points or faces")
                    assert len(a) == box.count(cls), (name, cls)
                    asked += 1
    assert asked > 500
