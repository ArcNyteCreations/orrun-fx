# SPDX-License-Identifier: GPL-3.0-or-later
"""The Person page (docs/plans/person-page.md): make someone, dress them, tell them what to do; every control is one command."""

import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QSlider

from orrunfx.app.main_window import MainWindow
from orrunfx.character import person as P
from orrunfx_testing import wait_until


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    return P.build("Man", P.Spec(age=40, sex="male"), tmp_path_factory.mktemp("page"), look=False)[0]


@pytest.fixture
def empty(app):
    w = MainWindow(layout="stage")
    w.resize(1600, 1000)
    w.show()
    w.send("new_scene")
    go(w)
    w.show_person()
    app.processEvents()
    yield w
    w.close()


@pytest.fixture
def page(empty, package, monkeypatch):
    """The page with Man on it. The flesh isn't rebuilt after each edit: that takes half a minute without a graphics card."""
    w = empty
    monkeypatch.setattr(w, "_scene_changed", lambda frame: None)
    w.send("create_object", kind="character", name="Man", package=package, tier="far")
    go(w)
    w.person_panel.pick("Man")
    return w


def go(w):
    wait_until(lambda: w.pending == 0, 120, pump=QApplication.processEvents)
    QApplication.processEvents()


def man(w):
    return next(c for c in w.engine.scene.characters if c.name == "Man")


def undo_steps(w):
    return len(w.engine.get_history()["undo"])


def item(box, name):
    return next(box.item(i) for i in range(box.count()) if box.item(i).data(Qt.ItemDataRole.UserRole) == name)


def test_with_nobody_the_page_asks_who_to_make(empty):
    p = empty.person_panel
    assert p.isVisible() and p.name is None and p.make_btn.text() == "Add person"
    assert "Add person" in p.note.text() and not any(p.tabs.isTabEnabled(i) for i in range(1, 5))
    p.new_name.setText("")
    assert not p.make_btn.isEnabled() and "name" in p.make_btn.toolTip()


def test_add_person_makes_and_selects_them(empty, monkeypatch, package):
    w, p = empty, empty.person_panel
    monkeypatch.setattr(P, "build", lambda name, spec, *a, **k: (package, P.spec_of(package)) if spec.age == 40 else pytest.fail("age"))
    sent = []
    real = w.send
    monkeypatch.setattr(w, "send", lambda c, **a: (sent.append((c, a)), real(c, **a)))
    p.new_name.setText("Bo")
    p.age.setValue(40)
    p.look.setChecked(False)
    p.make_btn.click()
    assert p.busy == "new_person" and not p.make_btn.isEnabled() and p.note.text().startswith("Making Bo")
    assert sent[0][0] == "new_person" and sent[0][1]["age"] == 40 and sent[0][1]["name"] == "Bo"


def test_body_sends_only_what_changed(page, monkeypatch):
    p, sent = page.person_panel, []
    assert p.age.value() == 40 and p.sex.currentData() == "male" and not p.make_btn.isEnabled()
    monkeypatch.setattr(page, "send", lambda c, **a: sent.append((c, a)))
    p.age.setValue(63)
    p.look.setChecked(False)
    assert p.make_btn.text() == "Change Man" and p.make_btn.isEnabled()
    p.make_btn.click()
    assert sent == [("change_person", {"name": "Man", "look": False, "age": 63.0})]
    p.on_failed("change_person: no room")
    assert not p.busy and p.note.text() == "no room" and p.age.value() == 63  # what was asked for stays


def test_clothes_are_one_click_and_follow_undo(page):
    w, p = page, page.person_panel
    p.tabs.setCurrentIndex(1)
    n = undo_steps(w)
    outfit = next(o for o in w.engine.list_outfits()["outfits"])
    p.outfits.itemClicked.emit(item(p.outfits, outfit))
    assert p.busy == "character_outfit" and p.note.text()
    go(w)
    assert man(w).outfit["outfit"] == outfit and undo_steps(w) == n + 1 and not p.busy
    assert p.outfits.currentItem().data(Qt.ItemDataRole.UserRole) == outfit and p._pieces
    piece = next(iter(p._pieces))
    p._colour_piece(piece, "red" if "red" in p._colours else next(iter(p._colours)))
    go(w)
    assert undo_steps(w) == n + 2
    if len(p._pieces) > 1:
        p._pieces[piece][0].click()
        go(w)
        assert man(w).outfit.get("without") == [piece] and not p._pieces[piece][0].isChecked()
        p._pieces[piece][0].click()
        go(w)
        assert not man(w).outfit.get("without")
    while undo_steps(w) > n:
        w.undo()
        go(w)
    assert not man(w).outfit and p.outfits.currentItem().data(Qt.ItemDataRole.UserRole) == "none" and not p._pieces


def test_every_armor_control_is_one_command(page):
    from orrunfx.character import armor as A

    w, p = page, page.person_panel
    p.tabs.setCurrentIndex(5)
    assert p.armors.currentItem().data(Qt.ItemDataRole.UserRole) == "none" and not p.armor_box.isVisible()
    n = undo_steps(w)
    p.armors.itemClicked.emit(item(p.armors, "shoulder guard"))
    assert p.busy == "character_armor" and p.note.text()
    go(w)
    assert man(w).armor["armor"] == "shoulder guard" and undo_steps(w) == n + 1 and p.armor_box.isVisible()

    def change(part):
        p.armor_part.setCurrentIndex(p.armor_part.findData(part))
        p.armor_part.activated.emit(p.armor_part.currentIndex())

    def now():
        return A.settings_of(man(w).armor)["pieces"]

    assert not p.armor_num["size"].isVisibleTo(p) and p.armor_num["thickness"].isVisibleTo(p)  # all pieces: only what all have
    p.armor_pick["metal"].setCurrentIndex(p.armor_pick["metal"].findData("bronze"))
    p.armor_pick["metal"].activated.emit(p.armor_pick["metal"].currentIndex())
    go(w)
    assert {q["metal"] for q in now().values()} == {"bronze"}
    change("left pauldron")
    assert p.armor_on.isChecked() and p.armor_num["size"].isVisibleTo(p) and not p.armor_pick["style"].isVisibleTo(p)
    p.armor_num["size"].setValue(100)
    go(w)
    assert now()["left pauldron"]["size"] == pytest.approx(p._value(p.armor_num["size"]))
    p._put(p.armor_num["lames"], 5)
    go(w)
    assert now()["left pauldron"]["lames"] == 5 and p.armor_val["lames"].text() == "5"
    p.armor_num["lames"].triggerAction(QSlider.SliderAction.SliderSingleStepAdd)
    go(w)
    assert now()["left pauldron"]["lames"] == 6 and p.armor_val["lames"].text() == "6"
    steps = undo_steps(w)
    p.armor_num["lames"].setValue(p.armor_num["lames"].value() - 40)  # not as far as the next number
    assert not p.busy and undo_steps(w) == steps and p.armor_val["lames"].text() == "6"
    change("helm")
    assert not p.armor_on.isChecked() and not p.armor_pick["style"].isEnabled()
    p.armor_on.click()
    go(w)
    assert "helm" in now() and p.armor_pick["style"].isEnabled()
    p.armor_on.click()
    go(w)
    assert "helm" not in now()
    p.arms_out.click()
    go(w)
    assert man(w).armor["arms_out"] is False
    change("cuirass")
    p.armor_on.click()  # it has an emblem to pick
    go(w)
    change("left pauldron")
    sent, seen = [], set()
    real, w.send = w.send, lambda c, **a: sent.append((c, a))
    try:
        p.armor_copy.click()
        copied, sent = sent, []
        p.on_failed("armor_to_objects: stopped")
        for part in ("helm", "left pauldron", "gorget", "cuirass", "tassets", "gauntlets", "cuisses", "sabatons", "all"):
            change(part)
            for k, row in {**p.armor_pick, **p.armor_num}.items():
                if not row.isVisibleTo(p) or not row.isEnabled():
                    continue
                if k in p.armor_pick:
                    row.activated.emit(row.currentIndex())
                else:
                    row.setValue(row.value() + (-1 if row.value() > 500 else 1) * (row.singleStep() if k in A.WHOLE else 200))
                seen.add(k)
                assert len(sent) == 1 and sent.pop()[0] == "character_armor", (part, k)
                p.on_failed("character_armor: stopped")
    finally:
        w.send = real
    assert seen >= set(p.armor_pick) - {"style"} | set(A.ALL) & set(p.armor_num)
    assert copied == [("armor_to_objects", {"name": "Man", "pieces": ["left pauldron"]})]
    while undo_steps(w) > n:
        w.undo()
        go(w)
    assert not man(w).armor and p.armors.currentItem().data(Qt.ItemDataRole.UserRole) == "none"


def test_hands_take_up_and_let_go(page):
    w, p = page, page.person_panel
    p.tabs.setCurrentIndex(5)
    n = undo_steps(w)
    assert p.held_note.text() == "Holds nothing" and not p.let_go_btn.isEnabled()
    p.held.setCurrentIndex(p.held.findData("sword"))
    p.hold_btn.click()
    assert p.busy == "hold_object"
    go(w)
    assert undo_steps(w) == n + 1 and p.held_note.text().startswith("Holds ") and p.held_note.text() != "Holds nothing"
    assert p.held.count() == 3 and man(w).layers[0]["name"] == "hold right"
    p.hand.setCurrentIndex(p.hand.findData("left"))
    p.hand.activated.emit(p.hand.currentIndex())
    assert p.held_note.text() == "Holds nothing" and not p.let_go_btn.isEnabled()
    p.hand.setCurrentIndex(p.hand.findData("right"))
    p.hand.activated.emit(p.hand.currentIndex())
    p.let_go_btn.click()
    go(w)
    assert undo_steps(w) == n + 2 and not man(w).layers and p.held_note.text() == "Holds nothing"
    while undo_steps(w) > n:
        w.undo()
        go(w)
    assert p.held.count() == 2


def test_hair_and_beard(page):
    w, p = page, page.person_panel
    p.tabs.setCurrentIndex(2)
    p.style_.setCurrentIndex(2)
    p.style_.activated.emit(2)
    go(w)
    assert man(w).hairstyle["style"] == p.style_.currentData()
    p.hair["volume"].setValue(800)
    go(w)
    assert man(w).hairstyle["volume"] == pytest.approx(p._value(p.hair["volume"]))
    assert p.beard.isEnabled()
    p.beard.setCurrentIndex(1)
    p.beard.activated.emit(1)
    go(w)
    assert man(w).hairstyle["beard"] == p.beard.currentData()
    p._was["age"] = 12.0  # (as for a child)
    p._show_hair(man(w))
    assert not p.beard.isEnabled() and "16" in p.beard_note.text()


def test_motions_filter_play_and_lengthen_the_range(page):
    w, p = page, page.person_panel
    p.tabs.setCurrentIndex(3)
    p.finder.setText("wave")
    shown = [p.motions.item(i) for i in range(p.motions.count()) if not p.motions.item(i).isHidden()]
    assert 0 < len(shown) < p.motions.count() and p.motions.currentItem() in shown
    p.finder.setText("no such thing")
    assert not p.do_btn.isEnabled() and p.motion_note.text() == "No motion by that name"
    p.finder.setText("")
    p.motions.setCurrentItem(item(p.motions, "walk"))
    p.seconds.setValue(8)
    w.set_play_range(0, 48)
    n = undo_steps(w)
    p.do_btn.click()
    go(w)
    assert undo_steps(w) == n + 1 and w.slider.range_out > 48
    p.pose_btn.click()
    go(w)
    assert undo_steps(w) == n + 2 and not p.busy


def test_walk_there_waits_for_one_click(page, monkeypatch):
    w, p, v = page, page.person_panel, page.viewport
    p.tabs.setCurrentIndex(3)
    b = p.go["character_walk_to"]
    b.click()
    assert p.asked == "character_walk_to" and b.isChecked() and "Click the place" in p.note.text()
    w.escape()
    assert p.asked is None and v.on_spot is None and not b.isChecked()
    b.click()
    b.click()  # a second press leaves it too
    assert p.asked is None
    sent = []
    monkeypatch.setattr(p, "send", lambda c, word, **a: sent.append((c, a)))
    b.click()
    monkeypatch.setattr(v, "thing_at", lambda pos: ([1.23456, 2.0, 0.0], None))
    QTest.mouseClick(v, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, v.rect().center())
    assert sent == [("character_walk_to", {"target": [1.235, 2.0], "gait": "walk", "frame": None})] and p.asked is None
    for command, thing, z, key, want in (("character_walk_to", "box", 0.5, "target", "box"), ("character_walk_to", "slab", 0.05, "target", [1.0, 2.0]),
                                         ("character_sit_on", "box", 0.5, "seat", "box"), ("character_look_at", "box", 0.5, "target", [1.0, 2.0, 0.5]),
                                         ("character_turn_to", "Man", 1.0, "target", [1.0, 2.0])):  # fmt: skip
        p.go[command].click()
        p.clicked([1.0, 2.0, z], thing)
        assert sent[-1][0] == command and sent[-1][1][key] == want
    p.go["character_look_at"].click()
    p.clicked(None, None)
    assert p.asked == "character_look_at" and "nothing there" in p.note.text()


def test_the_view_knows_what_is_under_the_mouse(page):
    w, v = page, page.viewport
    wait_until(lambda: bool(v.characters()), 60, pump=QApplication.processEvents)
    pts = np.array([[x, y, z] for x in (-0.3, 0.3) for y in (-0.2, 0.2) for z in (0.0, 1.8)])  # a block for a body
    tris = np.array([[0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3], [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6]])
    v.snapshot.characters["Man"]["mesh"] = {"points": pts, "triangles": tris}
    v.camera.target = np.asarray(pts.mean(0), float)
    w.deselect()
    pos = QPointF(v.width() / 2, v.height() / 2)
    at, name = v.thing_at(pos)
    assert name == "Man" and np.linalg.norm(np.asarray(at) - pts.mean(0)) < 1.2
    w.set_tool("select")
    QTest.mouseClick(v, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, pos.toPoint())
    assert w.selected == "Man"


def test_face_lines_and_other_bodies(page):
    w, p = page, page.person_panel
    p.tabs.setCurrentIndex(4)
    assert p.face_page.isVisible() and not p.say_btn.isEnabled() and not p.unsay_btn.isEnabled()
    p.line.setText("Hello")
    p.voice.setText("A calm man")
    assert p.say_btn.isEnabled()
    n = undo_steps(w)
    assert p.expression.currentData() != "neutral"  # a press on Set does something
    p.set_expression()
    go(w)
    p.blink()
    go(w)
    assert undo_steps(w) == n + 2 and not p.busy
    w.send("new_scene")
    go(w)
    assert p.name is None and not p.tabs.isTabEnabled(4)


def test_a_line_is_said_from_the_playhead(page, monkeypatch):
    w, p, sent = page, page.person_panel, []
    p.tabs.setCurrentIndex(4)
    monkeypatch.setattr(w, "send", lambda c, **a: sent.append((c, a)))
    w.slider.setValue(12)
    p.line.setText(" Hello ")
    p.voice.setText("A calm man")
    p.say_btn.click()
    assert sent == [("character_say", {"name": "Man", "text": "Hello", "voice": "A calm man", "frame": 12})]
    assert p.busy and not p.face_page.isEnabled()


def test_every_tab_lies_inside_the_sidebar(empty):
    bar = empty.person_panel.tabs.tabBar()
    assert bar.count() == 6 and bar.tabRect(5).right() <= empty.person_panel.tabs.width()


def test_a_wide_font_squeezes_the_tabs_instead_of_pushing_one_out(empty, app, monkeypatch):
    from orrunfx.app import person_panel as PP

    caps = PP.caps_font

    def wide(font):  # Windows without the app's own font: 332 px of words in a 244 px sidebar
        f = caps(font)
        f.setStretch(170)
        return f

    monkeypatch.setattr(PP, "caps_font", wide)
    tabs = empty.person_panel.tabs
    bar, before = tabs.tabBar(), tabs.width()
    for i in range(bar.count()):
        bar.setTabText(i, bar.tabText(i))  # lays the bar out again
    app.processEvents()
    assert sum(bar.tabSizeHint(i).width() for i in range(5)) > before  # wider than there is room for
    assert tabs.width() == before and bar.tabRect(4).right() <= before
    assert min(bar.tabRect(i).width() for i in range(5)) > 25


def test_a_waiting_direction_never_goes_to_someone_else_or_keeps_the_mouse(page, monkeypatch):
    w, p, v, sent = page, page.person_panel, page.viewport, []
    w.send("create_object", kind="rigid_box", name="box", position=[1, -1, 0.25], half_extents=[0.3, 0.3, 0.25])
    go(w)
    p.tabs.setCurrentIndex(3)
    p.go["character_walk_to"].click()
    p.target.setCurrentIndex(p.target.findData("box"))
    monkeypatch.setattr(p, "send", lambda c, word, **a: sent.append((c, a)))
    p.go["character_turn_to"].click()
    assert sent[0][0] == "character_turn_to" and sent[0][1]["target"] == "box" and v.on_spot is None and p.asked is None
    p.target.setCurrentIndex(0)
    p.go["character_walk_to"].click()
    assert v.on_spot is not None
    w.send("delete_object", name="Man")
    go(w)
    assert p.name is None and v.on_spot is None and p.asked is None


def test_every_named_age_can_be_picked(empty):
    p = empty.person_panel
    for i in range(1, p.age_name.count()):
        p.age_name.setCurrentIndex(i)
        p.age_name.activated.emit(i)
        assert p.age.value() == p.age_name.itemData(i) and p.age_name.currentIndex() == i


def test_a_set_height_stays_with_a_new_age(page, monkeypatch):
    w, p, sent = page, page.person_panel, []
    monkeypatch.setattr(w, "send", lambda c, **a: sent.append(a))
    p.age.setValue(63)
    p.make_btn.click()
    assert "height_m" not in sent[0]  # usual for the age, as the form says
    p.on_failed("change_person: no")
    p._asked_body["height_m"] = 1.7  # someone who was given 170 cm
    p.height_cm.setValue(170)
    p.make_btn.click()
    assert sent[1]["age"] == 63 and sent[1]["height_m"] == 1.7


def test_an_answer_goes_to_who_it_was_asked_for(page, package, monkeypatch):
    w, p, said, sent = page, page.person_panel, [], []
    w.send("create_object", kind="character", name="Bob", package=package, tier="far")
    go(w)
    monkeypatch.setattr(w, "notice", lambda text, *a: said.append(text))
    monkeypatch.setattr(w, "send", lambda c, **a: sent.append((c, a)))
    p.pick("Man")
    p.tabs.setCurrentIndex(3)
    p.play()
    w.select("Bob")
    assert sent[0][1]["name"] == "Man" and p.name == "Bob" and p.note.text().startswith("Man: ")
    p.on_done("character_motion", {"in_the_way": ["wall"]})
    assert said == ["Man walks through wall: go round it with two walks"] and not p.busy
    p.pick("Man")
    p.play()
    w.select("Bob")
    p.on_failed("character_motion: no room")
    assert said[-1] == "Man: no room" and "no room" not in p.note.text() and not p.busy


def test_on_a_stage_its_floor_is_a_place(page, monkeypatch):
    w, p, sent = page, page.person_panel, []
    w.send("set_param", name="Man", param="position", value=[0.0, 0.0, 0.2])
    go(w)
    monkeypatch.setattr(p, "send", lambda c, word, **a: sent.append(a["target"]))
    for z in (0.2, 0.7):
        p.go["character_walk_to"].click()
        p.clicked([1.0, 2.0, z], "stage")
    assert sent == [[1.0, 2.0], "stage"]


def test_mesh_objects_that_are_not_displayed_are_under_the_mouse_too(empty):
    from orrunfx.app.geo_overlay import OverlayMesh

    v = empty.viewport
    o, d = v._ray(pos := QPointF(v.width() / 2, v.height() / 2))
    mid = np.asarray(o, float) + 1.5 * np.asarray(d, float) / np.linalg.norm(d)
    pts = mid + [[-1, -1, 0], [1, -1, 0], [0, 1.5, 0]]
    v.overlay_effects = (OverlayMesh(points=pts, tris=np.array([[0, 1, 2]]), label="chair"),)
    at, name = v.thing_at(pos)
    assert name == "chair" and np.allclose(at, mid, atol=1e-6)


def test_describe_outfit_cuts_then_fits(page, monkeypatch, tmp_path):
    from orrunfx.cloth import worn as W

    def run(s, seconds, tell, still_after=None):  # stands in for the solver
        from orrunfx.cloth.pattern import build_garment

        tell(0.5)
        return {g.name: W._pack(build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners).positions) for g in s.garments}, {}

    monkeypatch.setattr(W, "_run", run)
    w, p = page, page.person_panel
    p.tabs.setCurrentIndex(1)
    assert not p.describe_btn.isEnabled() and not p.refit_btn.isVisible() and "Nothing sewn" in p.sewn_note.text()
    p.words.setText("a wool tunic with long sleeves and a crown")
    p.describe_btn.click()
    assert p.busy == "dress"
    go(w)
    assert [x["state"] for x in w.engine.list_worn()] == ["fitted"] and not p.busy
    assert "top" in p.sewn_note.text() and "fitted" in p.sewn_note.text()
    assert not p.stop_btn.isVisible() and p.refit_btn.isVisible()
    p.refit_btn.click()
    assert p.stop_btn.isVisible()
    p.stop_btn.click()
    go(w)
    # kept in a file, and put on again
    from PySide6.QtWidgets import QFileDialog

    f = tmp_path / "tunic.outfit.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a: (str(f).removesuffix(".outfit.json"), ""))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_a: (str(f), ""))
    p.keep_btn.click()
    go(w)
    assert f.exists()
    p.strip_btn.click()
    go(w)
    assert w.engine.list_worn() == [] and not w.engine.scene.garments and not p.strip_btn.isVisible()
    p.fetch_btn.click()
    go(w)
    assert [x["state"] for x in w.engine.list_worn()] == ["fitted"] and p.keep_btn.isVisible()


def test_closures_panel_opens_a_zipper(page):
    from PySide6.QtWidgets import QCheckBox, QComboBox

    from orrunfx.app.fabric_panel import closures_panel, finish_panel

    w = page
    w.engine.dress("a zipped canvas jacket", name="kit")
    g = w.engine.scene.garments[0]
    box = closures_panel(w, g.name)
    next(t for t in box.findChildren(QCheckBox) if t.text() == "Opens").setChecked(True)
    go(w)
    g = w.engine.scene.garments[0]
    assert g.closures[0]["opens"] == [1.0, 2.0] and len(w.engine.scene.snaps) > 3
    trims = finish_panel(w, g.name)
    tape = next(c for c in trims.findChildren(QComboBox) if c.accessibleName() == "Binding")
    tape.setCurrentIndex(tape.findData("leather"))
    tape.activated.emit(tape.currentIndex())
    go(w)
    assert w.engine.scene.garments[0].bindings


def test_body_guide_dialog_and_menu(page):
    from PySide6.QtWidgets import QMenu

    from orrunfx.app.body_guides import GuideDialog, add_guide_actions, joint_words

    w = page
    assert joint_words("l_lowarm") == "Left lowarm" and joint_words("c_neck") == "Neck"
    joints = w.engine.list_body_guides("Man")["joints"]
    d = GuideDialog(w, "Man", joints, {"Guide"})
    v = d.values()
    assert v["name"] == "Guide 2" and v["start"] == "l_lowarm" and v["radius"] == pytest.approx(0.06)
    w.send("add_body_guide", **v)
    go(w)
    menu = QMenu()
    add_guide_actions(w, menu)
    assert menu.actions()[0].text() == "Add Body Guide..."
    remove = menu.actions()[1].menu().actions()
    assert [a.text() for a in remove] == ["Guide 2"]
    w._show_arrange_points(True)
    assert any(x["region"] == "Guide 2" for x in w.viewport.arrange_points)
    remove[0].trigger()
    go(w)
    assert not w.engine.scene.body_guides


def test_mail_shows_its_rings_instead_of_a_sheet(page):
    from PySide6.QtWidgets import QCheckBox

    from orrunfx.app.fabric_panel import finish_panel
    from orrunfx.app.main_window import ScrubSpinBox

    w = page
    w.engine.dress("a mail shirt", name="kit")
    g = w.engine.scene.garments[0]
    box = finish_panel(w, g.name)
    hole = next(s for s in box.findChildren(ScrubSpinBox) if s.accessibleName() == "Ring size")
    assert hole.value() == pytest.approx(8.0)
    assert not next(t for t in box.findChildren(QCheckBox) if t.text() == "Solidify").isEnabled()
    hole.setValue(10.0)
    hole.editingFinished.emit()
    go(w)
    assert w.engine.scene.garments[0].rings["inner"] == pytest.approx(0.010)
