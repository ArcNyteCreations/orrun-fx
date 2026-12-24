# SPDX-License-Identifier: GPL-3.0-or-later
"""Render > Story in the real window: cards, drags, words, undo, saving, playing, making the film (docs/plans/story-video.md)."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from orrunfx_testing import wait_until  # noqa: E402
from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QPushButton  # noqa: E402

from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx.audio import wav  # noqa: E402
from orrunfx.render import picture as P  # noqa: E402
from orrunfx.story import model as M  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def files(tmp_path):
    for name, v in (("red", (200, 0, 0)), ("blue", (0, 0, 200))):
        P.write_png(tmp_path / f"{name}.png", np.full((36, 64, 3), v, np.uint8))
    wav.write(tmp_path / "tone.wav", 0.4 * np.sin(2 * np.pi * 440 * np.arange(48_000) / 48_000))
    return tmp_path


@pytest.fixture
def s(app, files):
    w = MainWindow(layout="stage")
    w.show()
    w.act_story.trigger()
    s = w.story_window
    s.resize(1200, 800)
    s.sound.play = lambda *a: None  # tests are quiet
    assert "Put your shots here" in s.view.hint and not s.film_btn.isEnabled()
    s.add_files([str(files / "red.png"), str(files / "blue.png")])
    s.fit()
    drawn(app, s)
    yield s
    w.close()


def drawn(app, s):
    app.processEvents()
    wait_until(lambda: s.painter.idle, 60.0, pump=app.processEvents)
    app.processEvents()


def cards(s):
    return [c["name"] or c["id"] for c in s.editor.story.cards]


def box(s, id):
    return next(b for b in s.strip.boxes if b.id == id)


def drag(app, s, a, b):
    a, b = QPoint(*map(round, a)), QPoint(*map(round, b))
    QTest.mousePress(s.strip, Qt.MouseButton.LeftButton, pos=a)
    QTest.mouseMove(s.strip, (a + b) / 2)
    QTest.mouseMove(s.strip, b)
    s.strip.grab()  # paints the drag
    QTest.mouseRelease(s.strip, Qt.MouseButton.LeftButton, pos=b)
    app.processEvents()


def colour(s):
    c = s.view.image.pixelColor(s.view.image.width() // 2, s.view.image.height() // 2)
    return c.red(), c.green(), c.blue()


def test_the_frame_at_the_playhead_is_shown(app, s):
    assert cards(s) == ["red", "blue"] and set(s.strip.pictures) == {"card1", "card2"}
    s.scrub(1.0)
    drawn(app, s)
    assert colour(s) == (200, 0, 0) and s.view.hint == ""
    s.slider.setValue(s.lay.frames - 1)
    drawn(app, s)
    assert colour(s) == (0, 0, 200)


def test_dragging_a_card_reorders_and_undo_puts_it_back(app, s):
    r = s.strip.box_rect(box(s, "card1"))
    drag(app, s, (r.center().x(), 50), (r.center().x() + r.width() + 10, 50))
    assert cards(s) == ["blue", "red"]
    QTest.keyClick(s, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    s.undo() if cards(s) != ["red", "blue"] else None  # (keys reach a window only while it is in front)
    assert cards(s) == ["red", "blue"]


def test_dragging_an_edge_trims_once(app, s):
    r, n = s.strip.box_rect(box(s, "card1")), len(s.editor.done)
    drag(app, s, (r.right() - 2, 50), (r.right() - 2 - s.strip.scale, 50))
    assert M.full(s.editor.story.cards[0])["seconds"] == pytest.approx(3.0, abs=2 / s.strip.scale)
    assert len(s.editor.done) == n + 1
    assert box(s, "card2").a == pytest.approx(3.0, abs=0.1)


def test_a_click_only_selects(app, s):
    n = len(s.editor.done)
    r = s.strip.box_rect(box(s, "card2"))
    QTest.mouseClick(s.strip, Qt.MouseButton.LeftButton, pos=r.center().toPoint())
    assert s.selected == "card2" and len(s.editor.done) == n and s.title.text() == "Picture"
    assert box(s, "card2").a <= s.at < box(s, "card2").b


def test_words_settings_and_what_a_text_stays_with(app, s):
    s.scrub(5.0)
    s.add_text()
    x = s.editor.story.texts[0]
    assert (x["card"], M.full(x)["start"]) == ("card2", 1.0) and s.selected == x["id"]
    s.words.setPlainText("Hello\nyou")
    s.flush()
    assert M.full(s.editor.story.texts[0])["text"] == "Hello\nyou"
    s.form._set("size", 9.0)
    assert M.full(s.editor.story.texts[0])["size"] == 9.0
    s.stay.setCurrentIndex(0)
    s._stays(0)
    x = s.editor.story.texts[0]
    assert (x["card"], M.full(x)["start"]) == ("", 5.0)  # the same moment of the film
    s.moves_of.setCurrentIndex(s.moves_of.findData("x"))
    s.moves.setText("0:0.2 1:0.8")
    s._moved()
    assert s.editor.story.texts[0]["keys"] == {"x": "0:0.2 1:0.8"}
    r = s.strip.box_rect(box(s, x["id"]))
    drag(app, s, (r.center().x(), r.center().y()), (r.center().x() - 2 * s.strip.scale, r.center().y()))
    assert M.full(s.editor.story.texts[0])["start"] == pytest.approx(3.0, abs=2 / s.strip.scale)


def test_a_refused_value_is_said_and_put_back(app, s):
    s.pick("card1")
    s.form._set("background", "reddish")
    assert "colour" in s.said.text() and s.form.values()["background"] == M.full(s.editor.story.cards[0])["background"]


def test_split_copy_leave_out_and_remove(app, s):
    s.pick("card1")
    s.scrub(1.5)
    s.cut()
    assert [round(b.b - b.a, 3) for b in s.strip.boxes if b.what == "cards"] == [1.5, 2.5, 4.0]
    s.copy()
    assert len(s.now.cards) == 4
    s.form._set("mute", True)
    left_out = box(s, s.selected)
    assert left_out.off == 0 and s.strip.hit(s.strip.box_rect(left_out).center())[0] is left_out
    s.remove()
    assert len(s.now.cards) == 3 and s.selected == "" and s.title.text() == "Story"


def test_commands_and_the_window_share_one_story(app, s):
    s.win.engine.story_add("", text="From a script")
    wait_until(lambda: len(s.now.cards) == 3, 10.0, pump=app.processEvents)
    assert "From a script" in [b.label for b in s.strip.boxes]


def test_it_saves_itself_once_it_has_a_file(app, s, files):
    s.save_as(str(files / "film"))
    s.add_title()
    again = M.Story.load(files / "film.orrstory")
    assert len(again.cards) == 3 and again.cards[0]["file"] == "red.png"
    s.new()
    assert not s.now.cards
    assert s.open(str(files / "film.orrstory")) and len(s.now.cards) == 3


def test_a_story_without_a_file_is_asked_about(app, s, monkeypatch):
    asked = []
    monkeypatch.setattr(s, "ask", lambda: asked.append(1) or "cancel")
    s.new()
    assert asked and len(s.now.cards) == 2
    monkeypatch.setattr(s, "ask", lambda: "discard")
    s.new()
    assert not s.now.cards


def test_playing_moves_the_playhead_and_a_change_stops_it(app, s, files):
    s.add_files([str(files / "tone.wav")])
    drawn(app, s)
    assert len(s.strip.waves["sound1"]) == 50 and s.strip.waves["sound1"].max() == pytest.approx(0.4, abs=0.01)
    s.strip.grab()
    s.scrub(0.0)
    s.toggle()
    wait_until(lambda: s.playing is not None and s.at > 0.2, 30.0, pump=app.processEvents)
    assert s.mixed[1].shape == (8 * 48_000, 2)
    s.add_title()
    assert s.playing is None


def test_make_film(app, s, files):
    s.do(s.editor.settings, width=64, height=36)
    for id in ("card1", "card2"):
        s.do(s.editor.change, id, {"seconds": 0.25})
    s.save_as(str(files / "film"))
    s.make()
    assert not s.stop_btn.isHidden() and not s.film_btn.isEnabled()
    wait_until(lambda: s.job is None, 240.0, pump=app.processEvents)
    assert s.film == files / "film.mp4" and s.film.stat().st_size > 500, s.said.text()
    assert not s.open_btn.isHidden() and s.film_btn.isEnabled()


def test_every_button_is_safe_on_an_empty_story(app, s, monkeypatch):
    """The monkey's part: each button once, dialogs answered with nothing."""
    from PySide6.QtWidgets import QFileDialog

    for name in ("getOpenFileName", "getSaveFileName"):
        monkeypatch.setattr(QFileDialog, name, lambda *a, **k: ("", ""))
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *a, **k: ([], ""))
    monkeypatch.setattr(s, "ask", lambda: "discard")
    s.new()
    for b in s.findChildren(QPushButton):
        if b.isEnabled() and not b.isHidden():
            b.click()
            app.processEvents()
    assert s.job is None


@pytest.mark.parametrize("seed", [1, 2])
def test_hurried_hands(app, s, seed):
    """The UI monkey's own story step, many times over; nothing raises, and the file reads back as the story it shows."""
    import random
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parents[1] / "stress"))
    from test_ui_monkey import a_story

    wrong, old = [], sys.excepthook
    sys.excepthook = lambda *a: wrong.append(a)
    try:
        r = random.Random(seed)
        for _ in range(150):
            a_story(r, s.win)
            app.processEvents()
        if s.job is not None:
            s.stop_job()
            wait_until(lambda: s.job is None, 120.0, pump=app.processEvents)
        s.flush()
        s.refresh()
    finally:
        sys.excepthook = old
    assert not wrong
    assert M.Story.load(s.editor.path).to_dict() == s.editor.story.to_dict()


def test_the_look_of_subtitles_stays_open_while_it_is_changed(app, s):
    s.pick("")
    next(b for b in s.form_box.findChildren(QPushButton) if b.text() == "How Subtitles Look").click()
    s.form._set("size", 9.0)
    s.form._set("outline", 0.1)
    assert s.title.text() == "Subtitles" and s.editor.story.subtitle_look == {"size": 9.0, "outline": 0.1}
    s.pick("card1")
    s.pick("")
    assert s.title.text() == "Story"


def test_another_story_with_the_same_cards_gets_its_pictures(app, s, files):
    s.save_as(str(files / "film"))
    s.add_files([str(files / "tone.wav")])
    assert s.open(str(files / "film.orrstory"))
    drawn(app, s)
    assert set(s.strip.pictures) == {"card1", "card2"} and set(s.strip.waves) == {"sound1"}


def test_a_changed_file_is_read_again_when_the_window_comes_back(app, s, files):
    s.close()
    P.write_png(files / "red.png", np.zeros((64, 36, 3), np.uint8))
    s.show()
    wait_until(lambda: s.editor.story.cards[0]["facts"]["width"] == 36, 30.0, pump=app.processEvents)


def test_changes_made_while_it_is_closed_are_saved_on_leaving(app, s, files):
    s.save_as(str(files / "film"))
    s.close()
    s.win.engine.story_add("", text="late")
    assert s.may_leave() and len(M.Story.load(files / "film.orrstory").cards) == 3
