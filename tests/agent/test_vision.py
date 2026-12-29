# SPDX-License-Identifier: GPL-3.0-or-later
"""Agents can see: scene pictures, contact sheets, before/after and the node graph, drawn off-screen."""

from __future__ import annotations

import asyncio
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from mcp import Client  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402

from orrunfx.core.commands import CommandError, Engine  # noqa: E402
from orrunfx.mcp.server import create_server  # noqa: E402
from orrunfx.render.preview import MAX_EDGE, ensure_qt  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def qt():
    return ensure_qt()


@pytest.fixture
def engine():
    e = Engine()
    e.new_scene("fluid_tank_gate", spacing=0.1)
    return e


def size(path):
    img = QImage(path)
    assert not img.isNull(), path
    return img.width(), img.height()


@pytest.mark.usefixtures("vulkan")
def test_scene_image_names_what_it_shows(engine, tmp_path):
    out = engine.scene_image(width=800, path=str(tmp_path / "a.png"))
    assert size(out["image"]) == (800, 500) and out["image"] == str((tmp_path / "a.png").resolve())
    assert "frame 0" in out["caption"] and "3 rigid" in out["caption"] and "water particles" in out["caption"]
    assert {"light", "neutral", "heavy", "water"} <= set(out["labelled"])
    assert engine.get_history()["undo"] == ["new scene (fluid_tank_gate)"]  # looking changes nothing


@pytest.mark.usefixtures("vulkan")
def test_every_view_and_the_size_limits(engine):
    for view in ("persp", "front", "side", "top"):
        assert f"{view} view" in engine.scene_image(view=view, width=200)["caption"]
    big = engine.scene_image(width=5000)
    assert max(size(big["image"])) == MAX_EDGE
    with pytest.raises(CommandError, match="view must be one of"):
        engine.scene_image(view="fisheye")
    with pytest.raises(CommandError, match="at least"):
        engine.scene_image(width=10)


@pytest.mark.usefixtures("vulkan")
def test_contact_sheet_runs_the_frames_and_labels_them(engine):
    out = engine.contact_sheet(frames=6, shots=4, width=600)
    assert out["frames_shown"] == [0, 2, 4, 6] and engine.sim.frame == 6
    assert "frames 0 to 6" in out["caption"] and out["stats"]["frame"] == 6
    w, h = size(out["image"])
    assert w <= 600 and h > 0
    with pytest.raises(CommandError, match="shots"):
        engine.contact_sheet(frames=4, shots=0)


@pytest.mark.usefixtures("vulkan")
def test_compare_says_how_much_changed(engine, tmp_path):
    a = engine.scene_image(width=400, path=str(tmp_path / "a.png"))["image"]
    same = engine.compare_images(a, a, width=900)
    assert same["changed_fraction"] == 0 and "no visible change" in same["caption"]
    engine.step(6)
    b = engine.scene_image(width=400, path=str(tmp_path / "b.png"))["image"]
    diff = engine.compare_images(a, b, labels=["start", "frame 6"])
    assert diff["changed_fraction"] > 0.01 and diff["tiles"] == ["start", "frame 6", "changed"]
    with pytest.raises(CommandError, match="cannot read"):
        engine.compare_images(a, str(tmp_path / "missing.png"))
    with pytest.raises(CommandError, match="two names"):
        engine.compare_images(a, b, labels=["one"])


def test_graph_image(engine):
    out = engine.graph_image(width=1000)
    assert "8 nodes" in out["caption"] and size(out["image"])[0] == 1000


@pytest.mark.usefixtures("vulkan")
def test_capture_view_without_the_app_says_so(engine):
    out = engine.capture_view(width=300)
    assert out["source"] == "offscreen" and out["caption"].startswith("no app open")


@pytest.mark.slow
def test_cloth_is_drawn(tmp_path):
    e = Engine()
    e.new_scene("cloth_gate")
    out = e.scene_image(width=600)
    assert "3 cloth" in out["caption"] and not out["warnings"]
    assert {"strap_left", "strap_right"} <= set(out["labelled"])


@pytest.mark.usefixtures("vulkan")
def test_the_agent_gets_the_picture_over_mcp():
    async def run():
        async with Client(create_server()) as c:
            await c.call_tool("new_scene", {"preset": "fluid_tank_gate", "params": {"spacing": 0.1}})
            r = await c.call_tool("scene_image", {"width": 300})
            assert not r.is_error, r.content[0].text
            kinds = [x.type for x in r.content]
            assert kinds == ["text", "image"] and r.content[1].mime_type == "image/png"
            assert r.structured_content["result"]["width"] == 300
            r = await c.call_tool("describe_scene", {})
            assert [x.type for x in r.content] == ["text"]  # only pictures carry pictures

    asyncio.run(run())


@pytest.mark.usefixtures("vulkan")
def test_characters_are_drawn_and_named():
    pytest.importorskip("pxr")
    from pathlib import Path

    data = Path(__file__).resolve().parents[1] / "data"
    e = Engine()
    e.new_scene("fluid_tank_gate", spacing=0.1)
    e.import_character(str(next(data.rglob("shot_lean.usda"))), name="leaning")
    out = e.scene_image(width=400)
    assert "1 character" in out["caption"] and "leaning" in out["labelled"] and not out["warnings"]


@pytest.mark.usefixtures("vulkan")
def test_pictures_from_other_packages_are_attached_too(tmp_path):
    """char_* tools (the character core) write PNGs under their own key names; the agent still sees them."""
    from orrunfx.mcp.server import _with_picture

    png = tmp_path / "body.png"
    e = Engine()
    e.new_scene("fluid_tank_gate", spacing=0.1)
    e.scene_image(width=200, path=str(png))
    r = _with_picture({"out_png": str(png), "poses": 2})
    assert [c.type for c in r.content] == ["text", "image"] and r.structured_content["result"]["image"] == str(png)
    assert _with_picture({"path": "scene.orrun"}) == {"path": "scene.orrun"}

def test_scene_image_shows_every_shown_model_in_detail_and_through_a_camera(tmp_path):
    e = Engine()
    for i, name in enumerate(("left", "right")):
        e.create_node("field_box", name, {"size": [0.4, 0.4, 0.4], "center": [i - 0.5, 0, 0.2]})
        e.object_look(name, colour=[1 - i, 0.1, i])
    got = e.scene_image(detail=200, focus="left", frame=12, path=str(tmp_path / "a.png"))
    assert "2 models (left, right)" in got["caption"] and "frame 12" in got["caption"] and got["warnings"] == []
    e.create_camera(name="eye", eye=[-0.5, -3, 0.2], target=[-0.5, 0, 0.2], fov=20)
    im = QImage(e.scene_image(width=320, camera="eye", paint=True, labels=False, path=str(tmp_path / "b.png"))["image"])
    c = im.pixelColor(160, 100)
    assert c.red() > 3 * max(c.blue(), c.green(), 1), "the red box, in the middle of its camera's picture"
    for bad in ({"camera": "nobody"}, {"focus": "nobody"}, {"detail": 5}, {"frame": float("nan")}):
        with pytest.raises(CommandError):
            e.scene_image(**bad)


def _middle(e, path, **kw):
    im = QImage(e.scene_image(width=320, camera="eye", paint=True, labels=False, path=str(path), **kw)["image"])
    c = im.pixelColor(im.width() // 2, im.height() // 2)
    return (c.red(), c.green(), c.blue()), im


def test_a_mesh_behind_a_field_model_stays_behind_it(tmp_path):
    e = Engine()
    e.create_node("field_box", "wall", {"size": [1, 0.1, 1], "center": [0, 0, 0.5]})
    e.object_look("wall", colour=[1, 0, 0])
    e.create_node("field_box", "crate_shape", {"size": [2, 0.4, 0.4], "center": [0, 1, 0.5]})
    e.create_node("field_to_mesh", "crate")
    e.connect("crate_shape", "field", "crate", "field")
    e.object_look("crate", colour=[0, 0, 1])
    e.create_camera(name="eye", eye=[0, -3, 0.5], target=[0, 0, 0.5], fov=30)
    e.set_render_settings(width=400, height=400)
    c, im = _middle(e, tmp_path / "a.png")
    assert c[0] > 3 * max(c[1:]), f"the red wall hides the crate: {c}"
    side = im.pixelColor(85, im.height() // 2)
    assert side.blue() > 2 * side.red(), "the crate, in its own colour, past the wall's edge"
    assert im.width() == im.height(), "the picture has the render's shape"
    e.set_node_param("crate_shape", "center", [0, -1, 0.5])
    c, _ = _middle(e, tmp_path / "b.png")
    assert c[2] > 3 * max(c[:2]), f"and in front of it, it shows: {c}"


def test_paint_and_a_broken_model_in_a_picture(tmp_path):
    e = Engine()
    e.create_node("field_box", "door", {"size": [0.4, 0.4, 0.4]})
    painted = e.paint_add_layer("door", {"name": "Green", "channels": {"albedo": {"value": [0, 1, 0]}}})["node"]
    e.create_node("field_transform", "moved", {"translate": [2, 0, 0]})
    e.connect(painted, "field", "moved", "field")
    e.show_object("moved", view=True)
    e.create_camera(name="eye", eye=[2, -3, 0], target=[2, 0, 0], fov=20)
    c, _ = _middle(e, tmp_path / "a.png")
    assert c[1] > 3 * max(c[0], c[2]), f"the paint goes where its model is moved: {c}"
    e.create_node("field_boolean", "broken")
    e.show_object("broken", view=True)
    assert any("broken" in w and "NoneType" not in w for w in e.scene_image(width=200, detail=200)["warnings"])
