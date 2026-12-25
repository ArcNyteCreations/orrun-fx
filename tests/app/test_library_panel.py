# SPDX-License-Identifier: GPL-3.0-or-later
"""The Library drawer (docs/plans/asset-browser.md): what it lists, putting a thing in the shot by button and by drag,
saving, favourites, removing with Undo, and the free materials' answers arriving late."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QMimeData, QPointF, Qt
from PySide6.QtGui import QDropEvent, QImage
from PySide6.QtWidgets import QApplication

from orrunfx_testing import wait_until  # noqa: E402
from orrunfx.app import library_panel as LP
from orrunfx.app.main_window import MainWindow
from orrunfx.core.commands import Engine
from orrunfx.terrain.images import write_png


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait(app, cond, timeout=60, what=""):
    wait_until(cond, timeout, pump=app.processEvents, what=what)


@pytest.fixture
def window(app, tmp_path, monkeypatch):
    monkeypatch.setenv("ORRUNFX_LIBRARY_DIR", str(tmp_path / "library"))
    monkeypatch.setattr(LP.SRC, "web", lambda words, limit=60: ([], {}))
    e = Engine()
    e.new_scene()
    e.create_object("rigid_box", "crate", position=[0.0, 0.0, 0.5], half_extents=[0.5, 0.5, 0.5])
    w = MainWindow(engine=e, layout="stage")
    w.autocook_btn.setChecked(False)
    w.resize(1600, 900)
    w.show()
    w._refresh_scene()
    w.stage.library_btn.click()
    wait(app, lambda: w.library_panel.isVisible() and w.library_panel.rows.rows, what="the listing")
    yield w
    w.cancel_cook()
    w.close()


def pick(p, ref):
    at = next(i for i, r in enumerate(p.rows.rows) if r["ref"].startswith(ref))
    p.grid.setCurrentIndex(p.rows.index(at))
    return p.rows.rows[at]


def idle(app, w):
    wait(app, lambda: w.pending == 0 and not w.library_panel.reading, what="the commands")


def test_lists_every_kind_and_searches(app, window):
    p = window.library_panel
    assert window.stage.library_btn.isChecked()
    assert {"lighting", "effect", "terrain", "scene", "material"} <= {r["kind"] for r in p.rows.rows}
    p.show_kind("lighting")
    assert p.rows.rows and {r["kind"] for r in p.rows.rows} == {"lighting"}
    p.show_kind("effect", "fire")
    assert p.rows.rows and all(r["kind"] == "effect" for r in p.rows.rows)
    p.words.setText("zzzqqq")
    p.search()
    assert not p.rows.rows and "Nothing found" in p.says.text() and not p.card.isVisible()


def test_lighting_and_effects_by_the_button_are_one_undo_step(app, window):
    w, p = window, window.library_panel
    p.show_kind("lighting")
    pick(p, "light:")
    p.library_add_btn.click()
    idle(app, w)
    assert (w.engine.scene.lighting or {}).get("preset")
    before = len(w.engine.get_history()["undo"])
    p.show_kind("effect")
    pick(p, "effect:")
    p.library_add_btn.click()
    idle(app, w)
    assert len(w.engine.get_history()["undo"]) == before + 1, "one step"
    assert any(c["source"] == "rigid" and c["target"] == "gas" for c in w.engine.scene.coupling), "the crate pushes it"
    w.send("undo")
    idle(app, w)
    assert len(w.engine.get_history()["undo"]) == before


def test_save_then_drag_into_the_shot_lands_under_the_cursor(app, window, monkeypatch):
    w, p = window, window.library_panel
    w.select("crate")
    monkeypatch.setattr(LP.LibraryPanel, "view_picture", lambda self, names=(): "")
    p.save_selected()
    d = p.findChild(LP.SaveDialog)
    assert d.name.text() == "crate"
    d.name.setText("Old crate")
    d.tags.setText("wood, prop")
    d.accept()
    idle(app, w)
    wait(app, lambda: any(r["name"] == "Old crate" for r in p.rows.rows), what="the saved crate")
    r = next(r for r in p.rows.rows if r["name"] == "Old crate")
    assert r["tags"] == ["wood", "prop"] and r["saved"]
    vp = w.viewport
    at = QPointF(vp.width() * 0.62, vp.height() * 0.72)
    want = vp.surface_at(at)
    assert want is not None
    md = QMimeData()
    md.setData(LP.MIME, r["ref"].encode())
    n = len(w.engine.scene.rigid_boxes)
    vp.dropEvent(QDropEvent(at, Qt.DropAction.CopyAction, md, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
    idle(app, w)
    assert len(w.engine.scene.rigid_boxes) == n + 1
    new = w.engine.scene.rigid_boxes[-1]
    assert np.allclose(new.position[:2], want[:2], atol=1e-3)
    assert w.selected == new.name


def test_a_drop_on_an_object_lands_on_it(window):
    vp = window.viewport
    vp.camera.frame(np.array([-0.5, -0.5, 0.0]), np.array([0.5, 0.5, 1.0]))
    vp.camera.pitch = 0.6
    tops = [q for y in np.linspace(0.1, 0.9, 80) if (q := vp.surface_at(QPointF(vp.width() / 2, vp.height() * y)))
            and abs(q[2] - 1.0) < 1e-3]
    assert tops and all(max(abs(q[0]), abs(q[1])) <= 0.5 + 1e-3 for q in tops), "the crate's top face"


def test_a_free_material_that_cannot_be_downloaded_says_so(app, window, monkeypatch):
    from orrunfx.paint import library as L

    def fetch(*_a, **_k):
        raise OSError("no connection")

    monkeypatch.setattr(L, "fetch", fetch)
    w, p = window, window.library_panel
    sent = []
    monkeypatch.setattr(w, "send_args", lambda c, a: sent.append(c))
    p._download("web:polyhaven/oak", "polyhaven/oak", "crate")
    wait(app, lambda: not p.busy, what="the download")
    assert p.says.text() == "no connection" and not sent and p.bar.isHidden()


def test_favourite_remove_and_undo(app, window, tmp_path):
    w, p = window, window.library_panel
    w.send("library_save", kind="object", name="Crate two", objects=["crate"])
    idle(app, w)
    pick(p, "saved:")
    p.library_like_btn.click()
    idle(app, w)
    p.rail.setCurrentRow(1)
    assert [r["name"] for r in p.rows.rows] == ["Crate two"]
    pick(p, "saved:")
    p.remove()
    idle(app, w)
    assert not any(r["name"] == "Crate two" for r in p.rows.rows)
    assert not p.library_back_btn.isHidden() and "Crate two" in p.says.text()
    p.library_back_btn.click()
    idle(app, w)
    assert any(r["name"] == "Crate two" for r in p.rows.rows)


def test_look_only_items_cannot_be_dragged_or_added(app, window):
    w, p = window, window.library_panel
    w.send("library_save", kind="object", name="Reference", objects=["crate"], look_only=True)
    idle(app, w)
    pick(p, "saved:")
    i = p.grid.currentIndex()
    assert not p.rows.flags(i) & Qt.ItemFlag.ItemIsDragEnabled
    assert not p.library_add_btn.isEnabled()


def test_pictures_load_off_the_window_thread(app, window, tmp_path):
    w, p = window, window.library_panel
    pic = tmp_path / "p.png"
    write_png(pic, np.full((40, 60, 3), 200, np.uint8))
    w.send("library_save", kind="object", name="Pictured", objects=["crate"], picture=str(pic))
    idle(app, w)
    r = pick(p, "saved:")
    assert r["picture"]
    p.picture(r)
    wait(app, lambda: p.picture(r) is not None, what="the picture")
    assert p.picture(r).width() == 60


def test_a_scene_from_the_library_never_saves_over_the_open_file(app, window, tmp_path):
    w = window
    w.send("library_save", kind="scene", name="Set")
    idle(app, w)
    w._save_to(str(tmp_path / "shotA.orrun"))
    idle(app, w)
    r = pick(w.library_panel, "saved:")
    w.library_panel.place(r["ref"])
    idle(app, w)
    assert w.scene_path is None and [b.name for b in w.engine.scene.rigid_boxes] == ["crate"]


def test_a_retaken_picture_replaces_the_old_one(app, window, tmp_path):
    w, p = window, window.library_panel
    for shade in (200, 20):
        write_png(tmp_path / f"{shade}.png", np.full((40, 60, 3), shade, np.uint8))
    w.send("library_save", kind="object", name="Pictured", objects=["crate"], picture=str(tmp_path / "200.png"))
    idle(app, w)
    r = pick(p, "saved:")
    wait(app, lambda: p.picture(r) is not None, what="the picture")
    w.send("library_edit", ref=r["ref"], picture=str(tmp_path / "20.png"))
    idle(app, w)
    wait(app, lambda: p.picture(r) is not None and p.picture(r).toImage().pixelColor(5, 5).red() < 60, what="the new one")


def test_the_picked_version_is_the_one_dragged_in(app, window):
    w, p = window, window.library_panel
    for _ in range(2):
        w.send("library_save", kind="object", name="Twice", objects=["crate"])
    idle(app, w)
    r = pick(p, "saved:")
    p.version.setCurrentIndex(p.version.findData(1))
    md = p.rows.mimeData([p.grid.currentIndex()])
    assert bytes(md.data(LP.MIME)).decode() == f"{r['ref']}@1"


def test_undo_after_remove_stays_when_the_sites_answer(app, window):
    w, p = window, window.library_panel
    w.send("library_save", kind="object", name="Gone soon", objects=["crate"])
    idle(app, w)
    pick(p, "saved:")
    p.remove()
    idle(app, w)
    p._found(p.number, [], {}, "")
    assert not p.library_back_btn.isHidden() and "Gone soon" in p.says.text()


def test_several_dropped_files_are_all_saved(app, window, tmp_path):
    from PySide6.QtCore import QUrl

    w, p = window, window.library_panel
    files = [tmp_path / "dawn_sky.hdr", tmp_path / "dusk_sky.hdr"]
    for f in files:
        f.write_bytes(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 1\n\x80\x80\x80\x80")
    md = QMimeData()
    md.setUrls([QUrl.fromLocalFile(str(f)) for f in files])
    p.dropEvent(QDropEvent(QPointF(5, 5), Qt.DropAction.CopyAction, md, Qt.MouseButton.LeftButton,
                           Qt.KeyboardModifier.NoModifier))
    idle(app, w)
    assert {"dawn sky", "dusk sky"} <= {r["name"] for r in p.rows.rows}


def test_the_picture_of_a_saved_object_frames_it_and_leaves_the_view_alone(app, window, monkeypatch):
    from orrunfx.app import view_image as V

    w = window
    vp = w.viewport
    vp.camera.distance *= 6.0
    before = (vp.camera, vp.camera.distance)
    seen, take = [], V.view_image

    def watched(viewport, *size, **options):
        seen.append((viewport.camera.distance, list(viewport.camera.target)))
        return take(viewport, *size, **options)

    monkeypatch.setattr(V, "view_image", watched)
    pics = [QImage(w.library_panel.view_picture(names)) for names in (["crate"], [])]
    assert (vp.camera, vp.camera.distance) == before
    assert all(p.width() > 100 for p in pics) and pics[0] != pics[1]
    box = vp.object_corners("crate")
    (near, target), (far, _) = seen
    size = float(np.linalg.norm(box.max(0) - box.min(0)))
    assert far == before[1] and near < far / 3 and size < near < 4 * size  # the crate fills the picture
    assert target == pytest.approx((0.5 * (box.max(0) + box.min(0))).tolist())


def test_late_answers_from_an_older_search_are_dropped(app, window):
    p = window.library_panel
    p.show_kind("material")
    n = p.number
    p.show_kind("lighting")
    shown = list(p.rows.rows)
    p._found(n, [{**shown[0], "ref": "web:polyhaven/late"}], {}, "")
    assert p.rows.rows == shown


def test_closing_the_window_stops_the_workers(app, window):
    p = window.library_panel
    window.close()
    assert p.stop.is_set()
    p._read("x", "y", p.number)  # nothing is posted to a closed window



def test_a_ready_made_model_is_fetched_first_and_then_placed(app, window, monkeypatch):
    from orrunfx.library import props as P

    p, asked, sent = window.library_panel, [], []
    monkeypatch.setattr(P, "fetch", lambda key, res, progress=None, cancel=None: asked.append((key, res)))
    monkeypatch.setattr(window, "send_args", lambda name, args: sent.append((name, args)))
    p.show_kind("model", "wine barrel")
    wait(app, lambda: any(r["ref"] == "prop:wine_barrel_01" for r in p.rows.rows), what="the models")
    pick(p, "prop:wine_barrel_01")
    assert p.res.isVisibleTo(p) and "CC0" in p.card_text.text() and "Poly Haven" in p.card_text.text()
    p.res.setCurrentText("1k")
    p.place("prop:wine_barrel_01", [1.0, 2.0, 0.0])
    wait(app, lambda: sent, what="the command")
    assert asked == [("wine_barrel_01", "1k")]
    assert sent == [("library_place", {"ref": "prop:wine_barrel_01", "resolution": "1k", "position": [1.0, 2.0, 0.0]})]
    assert not p.busy


def test_a_scene_gets_the_models_it_lacks(app, window, monkeypatch):
    from orrunfx.library import props as P

    p, asked = window.library_panel, []
    monkeypatch.setattr(P, "missing", lambda graph: [] if asked else [("wine_barrel_01", "2k")])
    monkeypatch.setattr(P, "fetch", lambda key, res, progress=None, cancel=None: asked.append((key, res)))
    p._show_missing()
    assert p.library_missing_btn.isVisibleTo(p) and p.library_missing_btn.text() == "Get 1 missing model"
    p.library_missing_btn.click()
    wait(app, lambda: asked and not p.busy, what="the download")
    assert asked == [("wine_barrel_01", "2k")] and not p.library_missing_btn.isVisibleTo(p)
