# SPDX-License-Identifier: GPL-3.0-or-later
"""The camera, bones, sounds and files as nodes, against Blender's answers (tests/data/geometry/make_scene.py)."""

import json
from pathlib import Path

import numpy as np
import pytest
from orrunfx_nodebench import close, cook, num, read

from orrunfx.core import scene_view
from orrunfx.core import values as V
from orrunfx.core.commands import Engine
from orrunfx.core.geometry import Geometry, GeometryError
from orrunfx.core.nodegraph import Ctx, GraphError, node_type
from orrunfx.core.pictures import to_linear

DATA = Path(__file__).parents[1] / "data" / "geometry"
FILES = DATA / "files"
B = np.load(DATA / "scene.npz")
CAMERA = {"eye": [4.0, -6.0, 3.0], "target": [0.0, 0.5, 1.0], "up": [0.0, 0.0, 1.0], "fov": 35.0, "width": 1920, "height": 1080}


def rows(m):
    return np.array([V.constant(r) for r in m.rows])


def through(view):
    t = node_type("scene_camera")
    return t.cook(Ctx("cam", view=view), {}, dict(t.defaults))


def test_the_camera_is_where_blender_has_it():
    got = through(CAMERA)
    close(rows(got["place"]), B["camera_cam"][0].reshape(4, 4).T, 1e-5)
    close(rows(got["view"]), B["camera_proj"][0].reshape(4, 4).T, 1e-5)
    close(V.constant(got["lens"]), B["camera_focal"], 1e-4)
    close(V.constant(got["sensor"]), B["camera_sensor"][0], 1e-4)
    down = through({**CAMERA, "eye": [0.0, 0.0, 5.0], "target": [0.0, 0.0, 0.0]})
    assert np.linalg.det(rows(down["place"])[:3, :3]) == pytest.approx(1.0)
    with pytest.raises(GraphError, match="no render camera"):
        through(None)


def test_a_moved_camera_cooks_what_looks_through_it():
    e = Engine()
    e.set_render_settings(camera={"eye": [1.0, 2.0, 3.0], "target": [0.0, 0.0, 0.0]})
    e.create_node("scene_camera", "cam")
    assert e.scene.graph["view"]["eye"] == [1.0, 2.0, 3.0]
    e.set_render_settings(camera={"eye": [5.0, 2.0, 3.0], "target": [0.0, 0.0, 0.0]})
    from orrunfx.core import nodegraph as G

    assert V.constant(G.Graph(e.scene.graph).evaluate("cam")["position"]) == (5.0, 2.0, 3.0)
    e.undo()
    assert V.constant(G.Graph(e.scene.graph).evaluate("cam")["position"]) == (1.0, 2.0, 3.0)
    e.delete_node("cam")
    assert "view" not in e.scene.graph


def test_only_what_sees_the_camera_cooks_again():
    seen = scene_view.key_part("scene_camera", "value", {"view": CAMERA})
    assert seen and not scene_view.key_part("value_math", "value", {"view": CAMERA, "final": True})
    assert scene_view.key_part("mine", "asset", {"view": CAMERA, "final": True})
    assert not scene_view.reads({"nodes": {"a": {"type": "line"}}})
    assert scene_view.reads({"nodes": {}, "assets": {"mine": {"1": {"graph": {"nodes": {"a": {"type": "scene_camera"}}}}}}})


def test_the_final_picture_can_have_more():
    t = node_type("scene_final")
    assert V.constant(t.cook(Ctx("f"), {}, {})["value"]) == (0.0,)
    assert V.constant(t.cook(Ctx("f", final=True), {}, {})["value"]) == (1.0,)
    data = {"nodes": {}}
    assert scene_view.for_picture(data) is data
    with scene_view.final():
        assert scene_view.for_picture(data)["final"]
    assert scene_view.for_picture(data) is data


def arm(mode="{}"):
    ball = cook("field_sphere", radius=0.1)["field"] if "radius" in node_type("field_sphere").params else cook("field_sphere")["field"]
    rig = {"bodies": {"upper": {"parts": [], "bone": {"head": [0, 0, 0], "tail": [0, 0, 1]}}, "lower": {"parts": [], "bone": {"head": [0, 0, 1], "tail": [0, 0, 1.5]}}},
           "joints": [{"id": "a", "kind": "hinge", "parent": "world", "child": "upper", "anchor": [0, 0, 0], "axis": [1, 0, 0]},
                      {"id": "b", "kind": "hinge", "parent": "upper", "child": "lower", "anchor": [0, 0, 1], "axis": [1, 0, 0]}]}  # fmt: skip
    field = cook("rig", {"field": ball}, rig=json.dumps(rig))["field"]
    return field, cook("rig_pose", {"field": field}, channels=mode)["field"]


def test_a_bone_moves_with_its_rig():
    rest, posed = arm(json.dumps({"a": {"value": 90.0}, "b": {"value": -90.0}}))
    r, p = (cook("scene_bone", {"field": f}, bone="lower") for f in (rest, posed))
    close(V.constant(r["head"]), [0, 0, 1], 1e-9)
    close(V.constant(r["tail"]), [0, 0, 1.5], 1e-9)
    assert V.constant(r["length"]) == pytest.approx((0.5,))
    close(V.constant(p["head"]), [0, -1, 0], 1e-6)  # the upper bone lies down, the lower one stands on its end
    close(V.constant(p["tail"]), [0, -1, 0.5], 1e-6)
    close(rows(p["place"]) @ [0, 0.5, 0, 1], [0, -1, 0.5, 1], 1e-6)
    close(rows(p["moved"]) @ [0, 0, 1.5, 1], [0, -1, 0.5, 1], 1e-6)
    parent = cook("scene_bone", {"field": posed}, bone="upper")
    above = rows(parent["place"]) @ np.linalg.inv(rows(parent["rest"])) @ rows(p["rest"])
    close(above @ rows(p["local"]), rows(p["place"]), 1e-6)
    none = cook("scene_bone", {"field": posed}, bone="tail")
    assert V.constant(none["exists"]) == (0.0,) and V.constant(p["exists"]) == (1.0,)


def test_sound_levels():
    """Where the sound is steady Blender gives the same numbers. Where a tone begins, grows or ends, Blender reads up to a few hundred
    samples beside the moment asked for; this node reads the moment itself."""
    names = ("hann", "hamming", "blackman", "rectangular")
    steady = []
    for (at, low, high, ch, size, w), want in zip(B["sound_in"], B["sound"], strict=True):
        got = cook("value_sound", {"seconds": V.const(at, "number")}, file=str(FILES / "tones.wav"), low=low, high=high, channel=int(ch) + 1, size=str(int(size)), window=names[int(w)])
        got = V.constant(got["value"])[0]
        assert abs(got - want) < 0.1
        if at in (0.5, 0.77) and size == 2048:
            steady.append(abs(got - want))
    assert len(steady) == 24 and max(steady) < 5e-5


def test_each_point_can_hear_its_own_pitch():
    g = Geometry.from_points(np.zeros((3, 3)))
    g.set_attrib("point", "hz", np.array([200.0, 600.0, 950.0]))
    got = cook("value_sound", {"seconds": V.const(0.8, "number"), "low": num("hz"), "high": num("hz") + 100.0}, file=str(FILES / "tones.wav"))["value"]
    a = read(g, got).ravel()
    assert a[0] > 0.2 and a[2] > 0.2 and a[1] < 1e-3
    assert V.constant(cook("value_sound", {"seconds": V.const(9.0, "number")}, file=str(FILES / "tones.wav"))["value"]) == (0.0,)
    with pytest.raises(GraphError, match="2 channels"):
        cook("value_sound", file=str(FILES / "tones.wav"), channel=3)


def test_a_table_becomes_points():
    g = cook("file_table", file=str(FILES / "table.csv"), place="")["geometry"]
    close(g.P, B["table_csv.position"])
    for ours, theirs in (("x", "x"), ("y", "y"), ("count", "count"), ("a_name", "a name")):
        a = g.read("point", ours)
        close(a, B[f"table_csv.{theirs}"])
        assert np.issubdtype(a.dtype, np.integer) == (B[f"table_csv.{theirs}"].dtype.kind == "i")
    assert not g.has_attrib("point", "mixed")
    close(cook("file_table", file=str(FILES / "table.csv"), place="x y")["geometry"].P, [[0.5, 1, 0], [1.5, 2, 0], [-2, 3, 0]])


@pytest.mark.parametrize("name", ["shape.ply", "points.ply", "ascii.stl", "binary.stl", "two.obj"])
def test_shapes_from_files(name):
    g = cook("file_shape", file=str(FILES / name))["geometry"]
    k = name.replace(".", "_")
    close(g.P, B[f"{k}.position"])
    np.testing.assert_array_equal(g.vertex_point, B[f"{k}.loops"])
    np.testing.assert_array_equal(np.diff(g.prim_start), B[f"{k}.sizes"])
    if name == "shape.ply":
        close(np.c_[to_linear(g.read("point", "Cd")), g.read("point", "Alpha")], B[f"{k}.Col"], 1e-5)  # (Cd is as a screen shows it)
        close(g.read("point", "weight"), B[f"{k}.weight"], 1e-6)
    if name == "points.ply":
        close(g.read("point", "N"), B[f"{k}.normal"])
        close(g.read("point", "id"), B[f"{k}.id"])
    if name == "two.obj":
        close(np.asarray(g.read("vertex", "uv"))[:, :2], B[f"{k}.UVMap"])
        assert list(g.read("prim", "material")) == ["red", "blue"] and list(g.read("prim", "piece")) == ["first", "second"]


def test_a_shape_can_be_turned_and_scaled():
    a = cook("file_shape", file=str(FILES / "shape.ply"))["geometry"].P
    b = cook("file_shape", file=str(FILES / "shape.ply"), up="y", scale=2.0)["geometry"].P
    close(b, 2.0 * np.stack([a[:, 0], -a[:, 2], a[:, 1]], 1))


@pytest.mark.parametrize(("name", "raw"), [("a.ply", b"ply\nformat ascii 1.0\nelement vertex 9999\nproperty float x\nend_header\n1"), ("a.stl", b"solid but not"), ("b.stl", b"\0" * 90),
                                           ("a.obj", b"v 0 0 0\nf 1 2 3\n"), ("a.ply", b"nonsense"), ("a.txt", b"")])  # fmt: skip
def test_a_broken_file_says_so(tmp_path, name, raw):
    (tmp_path / name).write_bytes(raw)
    if raw == b"solid but not":
        assert cook("file_shape", file=str(tmp_path / name))["geometry"].count("point") == 0
        return
    with pytest.raises((GeometryError, GraphError)):
        cook("file_shape", file=str(tmp_path / name))


def test_image_info(tmp_path):
    from orrunfx.terrain.images import write_png

    write_png(tmp_path / "a.png", np.zeros((4, 6, 3), np.uint8))
    got = cook("value_image_info", image=str(tmp_path / "a.png"))
    assert [V.constant(got[k])[0] for k in ("width", "height", "aspect", "see_through")] == [6, 4, 1.5, 0]


def test_a_changed_file_is_read_again(tmp_path):
    from orrunfx.core import nodegraph as G

    f = tmp_path / "t.csv"
    f.write_text("x\n1\n")
    g = G.Graph()
    n = g.add_node("file_table", "t")
    g.set_param(n, "file", str(f))
    cache: dict = {}
    assert g.evaluate(n, cache)["geometry"].count("point") == 1
    f.write_text("x\n1\n2\n")
    assert g.evaluate(n, cache)["geometry"].count("point") == 2
