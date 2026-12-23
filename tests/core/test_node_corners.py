# SPDX-License-Identifier: GPL-3.0-or-later
"""Corners of the value nodes that a review found: wires that look like settings, scaled distances, odd files, lookups in functions."""

import os
import subprocess
import sys

import numpy as np
import pytest
from orrunfx_nodebench import close, cook, num, read, vec

from orrunfx.core import looks as L
from orrunfx.core import values as V
from orrunfx.core.commands import Engine
from orrunfx.core.geometry import Geometry, GeometryError


def points(n=5):
    g = Geometry.from_points(np.c_[np.arange(n), np.zeros((n, 2))])
    g.set_attrib("point", "x", np.arange(n, dtype=float))
    return g


def test_wired_angles_are_radians_even_from_a_vector_node():
    quarter = (np.pi / 2, 0.0, 0.0)
    wired = cook("value_rotation", {"euler": cook("value_vector", vector=quarter)["value"]})["value"]
    typed = cook("value_rotation", euler=(90.0, 0.0, 0.0))["value"]
    close(V.constant(wired), V.constant(typed), 1e-6)


@pytest.mark.parametrize("voxel", [0.0, 0.1])
def test_distances_grow_with_the_shape(voxel):
    ball = cook("sphere_mesh", rows=24, columns=48, radius=0.5, center=(0, 0, 0))["geometry"]
    g = cook("volume_from_shape", {"geometry": ball}, make="distance", voxel=0.05, band=8)["geometry"]
    g = cook("volume_outside", {"geometry": g}, channel="distance", number=0.4)["geometry"]
    big = cook("volume_place", {"geometry": g}, scale=2.0, voxel=voxel)["geometry"]
    at = Geometry.from_points([[1.2, 0, 0], [0.85, 0, 0], [9.0, 0, 0]])
    d = cook("volume_sample", {"target": big}, channel="distance")["value"]
    close(read(at, d).ravel(), [0.2, -0.15, 0.8], 0.02)


def test_a_turned_vdb_keeps_its_distances_and_houdinis_names_load(monkeypatch):
    from orrunfx.gas import vdb

    turn = np.array([[0, -0.1, 0, 0], [0.1, 0, 0, 0], [0, 0, 0.1, 0], [0, 0, 0, 1.0]])
    one = {"tiles": np.zeros((1, 3), int), "active": np.ones((1, 8, 8, 8), bool), "background": 0.0}
    grids = {"distance": {**one, "blocks": np.ones((1, 8, 8, 8)), "matrix": turn}, "vel": {**one, "blocks": np.ones((1, 8, 8, 8, 3)), "matrix": turn},
             "pressure": {**one, "blocks": np.ones((1, 8, 8, 8)), "matrix": turn}}
    monkeypatch.setattr(vdb, "read_vdb", lambda *a, **k: grids)
    g = cook("volume_import", file="smoke.vdb")["geometry"]
    close(np.asarray(g.read("point", "distance")).max(), 1.0, 1e-6)
    assert g.has_attrib("point", "v") and g.has_attrib("point", "pressure_vdb")


def test_a_wired_file_is_read_again_when_it_changes(tmp_path):
    f = tmp_path / "t.csv"
    f.write_text("x\n1\n2\n")
    e = Engine()
    e.new_scene()
    e.create_node("text_text", "name", {"text": f'"{f}"'})
    e.create_node("file_table", "table", {})
    e.connect("name", "text", "table", "file")
    assert e.geometry("table").count("point") == 2
    f.write_text("x\n1\n2\n3\n")
    os.utime(f, ns=(1, 1))
    assert e.geometry("table").count("point") == 3


def test_a_typed_windows_path_keeps_its_backslashes():
    from orrunfx.core.text_nodes import typed

    for path in (r"C:\new\t.csv", r'"D:\a\nodes\table.csv"', r"\\server\tools\n.csv"):
        assert typed(path) == path
    assert typed(r"one\ntwo\tthree\\") == "one\ntwo\tthree\\"


def test_a_broken_table_says_so(tmp_path):
    (tmp_path / "bad.csv").write_text('x\n"' + "1" * 200_000)
    with pytest.raises(GeometryError, match="can't be read"):
        cook("file_table", file=str(tmp_path / "bad.csv"))


def test_file_colours_are_screen_colours(tmp_path):
    (tmp_path / "p.ply").write_text("ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\n"
                                    "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n0 0 0 128 0 255\n")
    close(cook("file_shape", file=str(tmp_path / "p.ply"))["geometry"].read("point", "Cd"), [[128 / 255, 0, 1]], 1e-6)


def test_an_input_nobody_filled_is_its_stand_in_in_a_look():
    a = cook("function_input", name="a")["value"]
    b = cook("function_input", {"unwired": V.const(0.25, "number")}, name="b")["value"]
    got = L.load_values(L.dump_values({"x": a + 0.5, "y": b * 2.0}))
    assert V.constant(got["x"]) == (0.5,) and V.constant(got["y"]) == (0.5,)


def test_functions_reach_lookups():
    """The place a lookup looks from, and the value it reads there, may both be inputs of a function; twice over too."""
    line = Geometry.from_points(np.c_[np.arange(4.0), np.zeros((4, 2))])
    line.set_attrib("point", "w", np.arange(4.0) * 10)
    p = cook("function_input", name="p", kind="vector")["value"]
    k = cook("function_input", name="k")["value"]
    near = cook("near_surface", {"target": line, "position": p, "value": num("w") + k}, to="points")
    f = near["value"] + near["distance"]
    g = points(4)
    off = vec("P") + V.vec(0.0, 0.5, 0.0)
    one = cook("function_use", {"function": f, "a": off, "b": V.const(1.0)}, names="p k")["value"]
    two = cook("function_use", {"function": f, "a": vec("P"), "b": V.const(2.0)}, names="p k")["value"]
    close(read(g, one).ravel(), np.arange(4.0) * 10 + 1.5, 1e-5)
    close(read(g, two).ravel(), np.arange(4.0) * 10 + 2.0, 1e-5)
    close(read(g, one + two).ravel(), np.arange(4.0) * 20 + 3.5, 1e-5)
    # walk to the nearest point's position plus a step, three times
    q = cook("near_surface", {"target": line, "position": p}, to="points")["position"] + V.vec(0.9, 0.0, 0.0)
    walked = cook("function_repeat", {"function": q, "start": V.vec(0.0, 0.0, 0.0)}, times=3, name="p")["value"]
    close(read(points(1), walked), [[2.9, 0, 0]], 1e-5)


def test_a_colour_as_a_whole_number_is_one_number():
    things = [cook("box_mesh")["geometry"], cook("sphere_mesh")["geometry"]]
    g = cook("instance_on_points", {"points": points(3), "things": things, "pick": V.vec(1.0, 1.0, 1.0).as_("colour")}, together=False)["geometry"]
    assert g.count("point") == 3


def test_a_lookup_can_drive_a_sound(tmp_path):
    import wave

    with wave.open(str(tmp_path / "a.wav"), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(8000)
        w.writeframes((np.sin(np.arange(16000) * 0.5) * 20000).astype("<i2").tobytes())
    d = cook("near_surface", {"target": points(1)}, to="points")["distance"]
    a = read(points(3), cook("value_sound", {"seconds": d * 0.2 + 0.5}, file=str(tmp_path / "a.wav"))["value"])
    assert (a > 0.1).all()


def test_nothing_to_copy_from_is_no_crash():
    src = points(3).delete("point", np.ones(3, bool))
    g = cook("attribute_transfer", {"geometry": points(3), "source": src}, by="nearest element", names="x")["geometry"]
    assert g.count("point") == 3


@pytest.mark.parametrize("module", ["orrunfx.render.look_code", "orrunfx.render.look_scene", "orrunfx.app.final_render, orrunfx.render.look_scene"])
def test_a_render_worker_can_load_looks_first(module):
    """A worker process loads the looks before anything else has loaded the node graph."""
    subprocess.run([sys.executable, "-c", f"import {module}"], check=True, timeout=120)
