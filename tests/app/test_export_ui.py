# SPDX-License-Identifier: GPL-3.0-or-later
"""File > Export: the baked cache as USD, smoke and fire as VDB, hair as USD or splats. Items say why they are
greyed out (bake first, no smoke, select a hair node), and the hint line names the file written."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

from orrunfx_testing import wait_until  # noqa: E402
from orrunfx.app import export as EX
from orrunfx.app.main_window import MainWindow
from orrunfx.core.commands import Engine


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait(app, cond, timeout=300):
    wait_until(cond, timeout, pump=app.processEvents, step=0.02)


def test_export_is_in_the_file_menu_and_says_why_items_are_grey(app):
    w = MainWindow(end_frame=4)
    assert w.export_menu in [a.menu() for a in w.file_menu.actions() if a.menu()]
    EX.refresh(w)
    for kind, a in w.export_actions.items():
        assert not a.isEnabled(), kind
        assert "·" in a.text() and "Grayed out" in a.toolTip(), (kind, a.text())
    assert "bake first" in w.export_actions["cache"].text()
    assert w.act_save_image in w.export_menu.actions()  # pictures are exports too
    rows = [e for e in w._export_entries() if e.title.startswith("Export Cache")]
    assert rows and not rows[0].enabled and rows[0].hint == "bake first"  # Ctrl+K greys it the same way
    assert not EX.export(w, "cache", "/nowhere/x.usda") and "bake first" in w.notice_label.text()
    w.close()


@pytest.mark.usefixtures("vulkan")
def test_bake_then_export_cache_writes_usd(app, tmp_path, monkeypatch):
    e = Engine()
    e.create_object(kind="rigid_box", name="box1", position=[0.0, 0.0, 0.5], half_extents=[0.1, 0.1, 0.1])
    w = MainWindow(engine=e, end_frame=4)
    w.resize(1200, 800)
    w.show()
    app.processEvents()
    monkeypatch.setattr(e, "autosave_path", tmp_path / "auto.json", raising=False)
    w.bake(end=4)
    assert EX.why_not(w, "cache") == "a bake is running"
    wait(app, lambda: w._baking is None and not w.busy)
    assert "File > Export > Cache" in w.notice_label.text()
    EX.refresh(w)
    assert w.export_actions["cache"].isEnabled() and w.export_actions["cache"].text() == "Cache (USD)…"
    out = tmp_path / "shot.usda"
    asked = []
    monkeypatch.setattr(EX.QFileDialog, "getSaveFileName", lambda *a, **k: (asked.append(a), (str(out), ""))[1])
    w.export_actions["cache"].trigger()
    wait(app, lambda: not w.busy)
    assert asked and out.exists() and "box1" in out.read_text()
    assert w.notice_label.text().startswith("Exported 5 frames to shot.usda, "), w.notice_label.text()
    w.close()


@pytest.mark.usefixtures("vulkan")
def test_export_smoke_as_vdb(app, tmp_path):
    w = MainWindow(end_frame=4)
    w.add_pyro("campfire")
    wait(app, lambda: not w.busy)
    assert EX.why_not(w, "gas") == ""
    out = tmp_path / "smoke.vdb"
    assert EX.export(w, "gas", str(out))
    wait(app, lambda: not w.busy)
    assert out.exists() and out.stat().st_size > 0
    assert "Exported smoke and fire at frame" in w.notice_label.text(), w.notice_label.text()
    w.close()


@pytest.mark.usefixtures("vulkan")
def test_export_smoke_sequence_from_the_bake_without_stepping_here(app, tmp_path, monkeypatch):
    e = Engine()
    w = MainWindow(engine=e, end_frame=3)
    w.add_pyro("campfire")
    wait(app, lambda: not w.busy)
    assert EX.why_not(w, "gas_seq") == "bake first"
    monkeypatch.setattr(e, "autosave_path", tmp_path / "auto.json", raising=False)
    w.bake(end=3)
    wait(app, lambda: w._baking is None and not w.busy)
    assert w._baked_gas == 3 and EX.why_not(w, "gas_seq") == ""
    frame = e.sim.frame if e.sim else None
    out = tmp_path / "seq"
    monkeypatch.setattr(EX.QFileDialog, "getExistingDirectory", lambda *a, **k: str(out))
    EX.refresh(w)
    assert "Smoke and Fire Sequence" in w.notice_label.text()  # the bake notice points at it
    w.export_actions["gas_seq"].trigger()
    wait(app, lambda: not w.busy)
    assert out.exists(), w.notice_label.text()
    assert sorted(p.name for p in out.iterdir()) == ["gas_0001.vdb", "gas_0002.vdb", "gas_0003.vdb", "pyro.json"]
    assert (e.sim.frame if e.sim else None) == frame  # the app's own sim did not step to export
    assert w.notice_label.text().startswith("Exported smoke and fire frames 1-3 (3 files) to seq"), \
        w.notice_label.text()
    w.close()


def test_hair_export_needs_a_hair_node_and_reports_failure(app, tmp_path):
    w = MainWindow(end_frame=4)
    w.send("create_node", type="groom_fibres", name="groom1")
    wait(app, lambda: not w.busy)
    w.selected_node = None  # (a new node is picked at once)
    assert EX.why_not(w, "hair") == "select a hair node"
    w.selected_node = "groom1"
    assert EX.fibre_node(w) == "groom1" and EX.why_not(w, "hair") == ""
    assert EX.export(w, "hair", str(tmp_path / "hair.usda"))  # no roots wired: the engine refuses, and says so
    wait(app, lambda: not w.busy)
    assert w.notice_label.text().startswith("Export failed"), w.notice_label.text()
    w.close()


def test_a_solver_node_lens_shows_what_it_simulates_and_the_shot_settings(app):
    """Judges r12 #16: solver nodes showed nothing in the Lens."""
    from PySide6.QtWidgets import QPushButton

    from orrunfx.app.widgets import PropPanel

    e = Engine()
    e.create_object(kind="rigid_box", name="box1", position=[0.0, 0.0, 0.5], half_extents=[0.1, 0.1, 0.1])
    w = MainWindow(engine=e, end_frame=4)
    w._on_graph_node("rigid_solver")
    w._fill_props()
    lay = w.params_layout
    panels = [lay.itemAt(i).widget() for i in range(lay.count())]
    panels = [p for p in panels if isinstance(p, PropPanel)]
    assert [p.toggle.text() for p in panels][-2:] == ["Simulation Objects", "Scene Simulation"]
    rows = [b for b in panels[-2].findChildren(QPushButton) if b.text().startswith("box1")]
    assert len(rows) == 1
    rows[0].click()
    assert w.selected == "box1"
    w.close()


def test_a_typed_name_gets_the_file_type():
    assert EX.with_suffix("/a/smoke", "OpenVDB volume (*.vdb)") == "/a/smoke.vdb"
    assert EX.with_suffix("/a/smoke.VDB", "OpenVDB volume (*.vdb)") == "/a/smoke.VDB"
    assert EX.with_suffix("/a/h.usda", "Numpy splats, one frame (*.npz)") == "/a/h.usda.npz"
    assert EX.with_suffix("", "OpenVDB volume (*.vdb)") == ""
    usdc = "USD binary, smaller and faster (*.usdc *.usd)"
    assert EX.with_suffix("/a/shot.usda", usdc) == "/a/shot.usdc"  # the binary filter swaps a USD suffix
    assert EX.with_suffix("/a/shot.usd", usdc) == "/a/shot.usd"
    assert EX.with_suffix("/a/shot.usdc", "USD scene (*.usda)") == "/a/shot.usda"


def test_a_shot_goes_out_and_a_scene_file_comes_in(app, tmp_path):
    from orrunfx.interchange import read

    e = Engine()
    w = MainWindow(engine=e, end_frame=6)
    assert EX.why_not(w, "scene") == "the scene is empty"
    w.import_scene_file(str(_slide(tmp_path / "slide.glb")))
    wait(app, lambda: not w.busy)
    node = e.scene.graph["display"]
    assert e.scene.graph["nodes"][node]["type"] == "file_geometry" and e.scene.render.camera
    assert "moving geometry" in w.notice_label.text() and "camera cam" in w.notice_label.text(), w.notice_label.text()
    assert "Import Scene File…" in [a.text() for m in w.file_menu.actions() if m.menu() for a in m.menu().actions()]
    assert EX.why_not(w, "scene") == ""
    w.slider.range_in, w.slider.range_out = 1, 3
    lo, hi = EX.play_range(w)
    for name in ("out.abc", "out.glb"):
        assert EX.export(w, "scene", str(tmp_path / name))
        wait(app, lambda: not w.busy)
        assert w.notice_label.text().startswith("Exported "), w.notice_label.text()
        d = read(tmp_path / name)
        assert d.frames[0] == lo and d.frames[-1] == hi and d.moves()
    w.undo()
    wait(app, lambda: not w.busy)
    assert not (e.scene.graph or {}).get("nodes", {}).get(node) and not e.scene.render.camera
    w.close()


@pytest.mark.usefixtures("vulkan")
def test_a_simulated_shot_is_baked_before_it_goes_out(app):
    e = Engine()
    e.create_object(kind="rigid_box", name="box1", position=[0.0, 0.0, 0.5], half_extents=[0.1, 0.1, 0.1])
    w = MainWindow(engine=e, end_frame=4)
    assert EX.why_not(w, "scene") == "bake first"
    e.start_recording()
    e.step(3)
    assert EX.why_not(w, "scene") == "" and EX.play_range(w) == (0, 3)
    w.close()


def _slide(path):
    import numpy as np

    from orrunfx.interchange import write
    from orrunfx.interchange.model import Camera, Doc, Mesh, Node

    move, back = np.repeat(np.eye(4)[None], 4, 0), np.eye(4)
    move[:, 0, 3], back[2, 3] = np.arange(4) * 0.1, 3.0
    tri = Mesh(np.eye(3), np.array([3]), np.arange(3))
    write(Doc([Node("slider", -1, move, tri), Node("cam", -1, back, Camera(35.0))], frames=np.arange(4.0)), path)
    return path
