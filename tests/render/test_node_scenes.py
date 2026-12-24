# SPDX-License-Identifier: GPL-3.0-or-later
"""Each family of nodes in a picture (docs/plans/blender-nodes.md, 7): a final render without the app, and the same with one wire
taken out, which has to look different."""

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("orrunrender")
pytest.importorskip("slangpy")
from orrunfx.app.node_scenes import SCENES, build, cut
from orrunfx.core.commands import Engine
from orrunfx.core.look_nodes import looks_on
from orrunfx.render import orrun as O
from orrunfx.terrain.images import read_rgb, write_png


@pytest.fixture
def send():
    from orrunfx.app.vk.viewport import vulkan_available

    if not vulkan_available():
        pytest.skip("no Vulkan device (GPU or lavapipe)")
    e = Engine()
    e.new_scene()
    e.set_render_settings(floor=True)

    def call(command, **arguments):
        return getattr(e, command)(**arguments)

    call.engine = e
    return call


@pytest.mark.parametrize("name", list(SCENES))
def test_a_final_render_shows_it(send, name, tmp_path):
    s = build(send, name)
    send("set_render_settings", width=96, height=54, spp=8, denoise=False, output=str(tmp_path / "with_#.exr"),
         camera={"eye": list(s.eye), "target": list(s.target), "fov": s.fov})
    assert not send("render_final", frames="1").get("notes")
    cut(send, s.without)
    send("set_render_settings", output=str(tmp_path / "without_#.exr"))
    send("render_final", frames="1")
    a, b = (np.asarray(read_rgb(tmp_path / f"{k}_1.png"), float) for k in ("with", "without"))
    off = np.abs(a - b).max(-1) / max(a.max(), 1.0)
    assert (off > 0.1).mean() > 0.01, f"only {(off > 0.1).sum()} of {off.size} pixels change"


def test_each_copy_has_its_own_random_number(send):
    build(send, "copies")
    (m,) = [m for m in O.build_scene(O.shot_from_engine(send.engine, camera=O.ShotCamera((0, -5, 3), (0, 0, 0))), 64, 48)[0].meshes if m.copy_attrs]
    r = np.asarray(m.copy_attrs["obj_random"], float)
    assert len(m.copies) == len(np.unique(r)) == 26 * 32 and 0.4 < r.mean() < 0.6 and r.min() >= 0 and r.max() < 1
    assert looks_on(send.engine.geometry("look"))


def test_files_sound_bones_and_lists_reach_the_picture(send, tmp_path):
    """A table says where, a shape file what, a picture its colour, a sound how bright, a bone how big and a list how turned."""
    tones = Path(__file__).parents[1] / "data" / "geometry" / "files" / "tones.wav"
    (tmp_path / "where.csv").write_text("x,y,z\n-1.2,0,1\n0,0,1\n1.2,0,1\n")
    v, f = O._CUBE_V, O._CUBE_T
    (tmp_path / "box.obj").write_text("".join(f"v {a} {b} {c}\n" for a, b, c in v) + "".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in f))
    write_png(tmp_path / "orange.png", np.full((4, 4, 3), (255, 120, 20), np.uint8))
    rig = {"bodies": {"arm": {"parts": [], "bone": {"head": [0, 0, 0], "tail": [0, 0, 0.5]}}}, "joints": []}
    nodes = {"table": ("file_table", {"file": str(tmp_path / "where.csv")}), "shape": ("file_shape", {"file": str(tmp_path / "box.obj")}),
             "picture": ("value_image", {"image": str(tmp_path / "orange.png")}), "half": ("value_number", {"number": 0.5}),
             "sound": ("value_sound", {"file": str(tones)}), "body": ("field_sphere", {}), "rig": ("rig", {"rig": json.dumps(rig)}),
             "bone": ("scene_bone", {"bone": "arm"}), "at": ("value_position", {}), "list": ("list_make", {"count": 3}), "third": ("near_index", {"index": 2}),
             "paint": ("look_lobe", {"kind": "glow"}), "look": ("look_output", {}), "copies": ("instance_on_points", {}), "shown": ("effect_output", {})}  # fmt: skip
    for n, (kind, p) in nodes.items():
        send("create_node", type=kind, name=n, params=p)
    wires = ("table.geometry copies.points", "picture.colour paint.colour", "sound.value paint.strength", "bone.length copies.scale", "third.value copies.rotation",
             "half.value sound.seconds", "body.field rig.field", "rig.field bone.field", "at.index list.value", "list.list third.target", "at.index third.value",
             "shape.geometry look.geometry", "paint.shader look.shader", "look.geometry copies.things", "copies.geometry shown.geometry")  # fmt: skip

    def wire(w):
        a, b = w.split()
        send("connect", source=a.split(".")[0], output=a.split(".")[1], target=b.split(".")[0], input=b.split(".")[1])

    def picture(name):
        send("set_render_settings", width=64, height=36, spp=4, denoise=False, output=str(tmp_path / f"{name}_#.exr"),
             camera={"eye": [0.0, -6.0, 1.0], "target": [0.0, 0.0, 1.0], "fov": 40.0})
        send("render_final", frames="1")
        return np.asarray(read_rgb(tmp_path / f"{name}_1.png"), float)

    for w in wires:
        wire(w)
    whole = picture("whole")
    for k, w in enumerate(wires[:5]):
        cut(send, w)
        assert (np.abs(whole - picture(f"cut{k}")).max(-1) > 0.05 * whole.max()).mean() > 0.01, w
        wire(w)
