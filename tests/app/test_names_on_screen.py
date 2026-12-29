# SPDX-License-Identifier: GPL-3.0-or-later
"""The window calls things by the names their owner gave them, never by ids like ``field_box1_cut_place`` (judges, 2026-12-24)."""

import os
import re

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication, QLabel, QWidget

from orrunfx.app.main_window import MainWindow
from orrunfx.core import scene_objects as SO
from orrunfx.core.commands import Engine
from orrunfx_testing import wait_until

INNER = re.compile(r"field_|_place|_cut\b|[a-z]\d+_[a-z]")


def rest(app, w):
    calm = [0]

    def still():
        calm[0] = calm[0] + 1 if w.pending == 0 and w.geo_jobs.idle else 0
        return calm[0] > 5

    wait_until(still, 120, pump=app.processEvents, what="the window at rest")


def inner_names(w):
    for x in w.findChildren(QWidget):
        for word in ("text", "title", "currentText"):
            f = getattr(x, word, None)
            if x.isVisible() and callable(f):
                try:
                    said = f()
                except TypeError:  # (an item view's text(item))
                    continue
                if isinstance(said, str) and INNER.search(said):
                    yield type(x).__name__, x.objectName(), said
    yield from (("node", k, card.title_layout()[1]) for k, card in w.node_view.items_by_id.items()
                if INNER.search(card.title_layout()[1]))


def test_no_inner_name_anywhere_in_the_window():
    app = QApplication.instance() or QApplication([])
    w = MainWindow(layout="stage")
    try:
        w.resize(1920, 1080)
        w.show()
        w.set_shading("solid")
        rest(app, w)
        w.add_shape("field_box")
        rest(app, w)
        box = w.ops.current()[0]
        w.ops.rename(box, "Crate")
        rest(app, w)
        w.add_shape("field_sphere")
        rest(app, w)
        w.add_object("rigid_box")
        rest(app, w)
        assert "Box" in [x.text() for x in w.findChildren(QLabel, "title")] and not list(inner_names(w))
        ball = w.ops.current()[0]
        w.send("combine_objects", object=box, other=ball, how="cut")
        rest(app, w)
        w.send("place_object", object=box, location=[1.0, 0.0, 0.5])
        rest(app, w)
        w.ops.select(box)
        w.stage.on_drawer("Graph", True)
        for tab in ("Layout", "Modeling", "Sculpting", "Texturing", "Rigging"):
            w.stage.tab_buttons[tab].click()
            rest(app, w)
            w._stage_sync()
            assert not list(inner_names(w)), tab
            assert w.stage.selection_text.startswith("Crate"), tab
    finally:
        w.close()


def test_a_name_somebody_typed_stays():
    e = Engine()
    e.new_scene()
    e.create_node("field_box", name="hull")
    e.create_node("field_sphere")
    g = e.scene.graph
    ball = next(k for k in g["nodes"] if k != "hull")
    assert SO.node_name(g, "hull") == "hull" and SO.node_name(g, ball) == "Sphere"
    key = e.add_shape("field_box", name="Crate")["id"]
    e.place_object(key, location=[1.0, 0.0, 0.0])
    g = e.scene.graph
    end = SO.end_of(g, key)
    assert end != key and SO.shown_name(g, end) == SO.shown_name(g, key) == "Crate"


def test_typed_names_that_start_like_a_kind_stay_and_two_of_a_kind_differ():
    e = Engine()
    e.new_scene()
    for name in ("force_left", "force_right"):
        e.create_node("force", name=name)
    e.create_node("field_box", name="field_box1")
    e.create_node("field_box", name="field_box2")
    g = e.scene.graph
    assert [SO.node_name(g, n) for n in ("force_left", "force_right")] == ["force_left", "force_right"]
    assert [SO.node_name(g, n) for n in ("field_box1", "field_box2")] == ["Cube", "Cube 2"]


def test_the_list_and_the_rest_say_the_same_name():
    e = Engine()
    e.new_scene()
    e.create_node("field_box", name="field_box1")
    e.activate_object("field_box1")
    row = next(o for o in e.list_objects()["objects"] if o["id"] == "field_box1")
    assert row["name"] == SO.shown_name(e.scene.graph, "field_box1") == "Cube"
    assert e.rename_object("field_box1", "Cube")["name"] == "Cube"


def test_what_a_menu_simulates_has_a_name_too():
    e = Engine()
    e.new_scene()
    for name in ("box1", "box2", "crate7"):
        e.create_object("rigid_box", name=name, position=[0.0, 0.0, 1.0], half_extents=[0.1, 0.1, 0.1])
    assert {o["id"]: o["name"] for o in e.list_objects()["objects"]} == {"box1": "Box", "box2": "Box 2", "crate7": "crate7"}


def test_two_objects_never_read_the_same():
    e = Engine()
    e.new_scene()
    a, b = (e.add_shape("field_box")["id"] for _ in range(2))
    e.create_object("rigid_box", name="box1", position=[0.0, 0.0, 1.0], half_extents=[0.1, 0.1, 0.1])
    names = [o["name"] for o in e.list_objects()["objects"]]
    assert len(set(names)) == 3, names
    g = e.scene.graph
    assert SO.label(g, f"{a}_water1") == "Cube Water" and SO.label(g, f"{b}_water1") != "Cube Water"


def test_ids_in_a_line_read_as_names():
    e = Engine()
    e.new_scene()
    key = e.add_shape("field_box", name="Crate")["id"]
    e.place_object(key, location=[1.0, 0.0, 0.0])
    g = e.scene.graph
    say = lambda text: SO.in_words(g, text)  # noqa: E731
    assert say(f"rig {SO.end_of(g, key)}") == "rig Crate"
    assert say("Deleting cloth1…") == "Deleting Cloth…" and say("field_sphere3: radius") == "Sphere: radius"
    for text in ("Saved field_box1.orrun", "/home/me/box1/a", "Keyed at frame 12", "my_wall2 is hidden"):
        assert say(text) == text
