# SPDX-License-Identifier: GPL-3.0-or-later
"""The head window (docs/RIG_MODE.md): dots, sliders, expressions and talking, by click and by drag."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("pxr")
from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx.character import face as F  # noqa: E402
from orrunfx.character import face_rig as FR  # noqa: E402
from orrunfx.character import person as P  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402
from orrunfx_testing import wait_until  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    return P.build("Ann", P.Spec(age=30, sex="female"), tmp_path_factory.mktemp("head"), look=False)[0]


@pytest.fixture
def h(app, package, tmp_path, monkeypatch):
    monkeypatch.setattr("orrunfx.core.setting_commands.presets_dir", lambda: tmp_path)
    e = Engine()
    e.new_scene()
    e.create_object("character", "Ann", package=package, tier="far")
    win = MainWindow(engine=e, end_frame=48)
    win.autocook_btn.setChecked(False)
    win.show()
    win._refresh_scene()
    win._scene_changed = lambda *_a: None  # the face is tested here, not the character's simulation
    win.select("Ann")
    win.show_head()
    wait_until(lambda: win.head_window.pad.picture is not None and win.head_window.pad.home, 60, pump=app.processEvents)
    yield win.head_window
    win.cancel_cook()
    win.close()


def now(h):
    return h.win.engine.character_face("Ann", float(h.win.slider.value()))["shapes"]


def settle(h, app, cond):
    wait_until(cond, 60, pump=app.processEvents)
    wait_until(lambda: not h.win.busy, 60, pump=app.processEvents)
    app.processEvents()


def drag(h, dot, by, let_go=True):
    at = h.pad.spot(dot).toPoint()
    QTest.mousePress(h.pad, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, at)
    QTest.mouseMove(h.pad, at + QPoint(*by))
    if let_go:
        QTest.mouseRelease(h.pad, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, at + QPoint(*by))


def test_every_dot_sits_on_its_part_and_moves_the_face_its_way(package):
    face = F.find(package)
    at = {d: face.rest[i] for d, i in FR.places(face).items()}
    assert set(at) == set(FR.DOTS)
    for d in at:
        x = at[d][0]
        assert abs(x) < 0.004 if not FR.DOTS[d].side else (x > 0.004) == (FR.DOTS[d].side == "Left"), d
    up = [at[k][2] for k in ("brow_l", "lid_l", "eye_l", "low_lid_l", "nose_l", "upper_lip", "lower_lip", "jaw")]
    assert up == sorted(up, reverse=True), "from the brow down to the chin"
    for d, dot in FR.DOTS.items():
        i = FR.places(face)[d]
        for way, (axis, sign) in FR.WAYS.items():
            if not getattr(dot, way) or d == "mouth" or way == "right" and d == "cheek_l" or d.startswith(("cheek", "corner")) and axis == 0:
                continue  # pucker and puffed cheeks go forward, not across
            goes = face.moves(face.vector(FR.put(d, *(sign * (axis == k) for k in (0, 1)))))[i]
            assert sign * goes[0 if axis == 0 else 2] > 0, (d, way)


def test_dots_read_back_what_they_put():
    for d, dot in FR.DOTS.items():
        x = 0.4 if dot.left else 0.0
        y = -0.3 if dot.down else 0.3 if dot.up else 0.0
        assert FR.read(d, FR.put(d, x, y)) == pytest.approx((x, y))
    both = FR.put("corner_l", 0.0, 0.5, both=True)
    assert both["mouthSmileLeft"] == both["mouthSmileRight"] == 0.5
    eyes = FR.put("eye_l", 0.6, 0.0, both=True)
    assert eyes["eyeLookOutLeft"] == eyes["eyeLookInRight"] == 0.6 and not eyes["eyeLookInLeft"], "the eyes look the same way"


def test_sliders_cover_every_shape_once(package):
    names = [f"{n}{s}" for g in FR.SLIDERS.values() for n in g for s in (FR.SIDES if FR.paired(n) else ("",))]
    assert sorted(names) == sorted(F.find(package).names)


def test_a_dot_shows_first_and_keys_when_let_go(h, app):
    drag(h, "jaw", (0, 20), let_go=False)
    assert h.trying["jawOpen"] == pytest.approx(20 / 34, abs=0.03) and not now(h)
    QTest.mouseRelease(h.pad, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, h.pad.spot("jaw").toPoint())
    settle(h, app, lambda: now(h))
    assert now(h)["jawOpen"] == pytest.approx(20 / 34, abs=0.03) and not h.trying
    assert h.sliders["jawOpen"].value() == pytest.approx(59, abs=3)
    drag(h, "corner_l", (0, -17))
    settle(h, app, lambda: "mouthSmileLeft" in now(h))
    assert now(h)["mouthSmileRight"] == now(h)["mouthSmileLeft"] > 0.4
    h.both.setChecked(False)
    h.sliders["browDownLeft"].setValue(70)
    settle(h, app, lambda: "browDownLeft" in now(h))
    assert "browDownRight" not in now(h)


def test_expressions_mouths_and_your_own(h, app):
    h.tiles["expression", "smile"].click()
    settle(h, app, lambda: now(h))
    assert now(h)["mouthSmileLeft"] == pytest.approx(0.55)
    h.how.setValue(50)
    settle(h, app, lambda: now(h)["mouthSmileLeft"] < 0.5)
    assert now(h)["mouthSmileLeft"] == pytest.approx(0.275)
    h.tiles["mouth", "oo"].click()
    settle(h, app, lambda: "mouthPucker" in now(h))
    assert now(h)["mouthPucker"] == pytest.approx(0.8)
    assert now(h)["cheekSquintLeft"] > 0.1, "the eyes and cheeks keep the smile"
    h.keep_as("Kissing")
    settle(h, app, lambda: ("expression", "Kissing") in h.tiles)
    h.rest()
    settle(h, app, lambda: not now(h))
    h.how.setValue(100)
    h.tiles["expression", "Kissing"].click()
    settle(h, app, lambda: now(h))
    assert now(h)["mouthPucker"] == pytest.approx(0.8) and h.drop_btn.isEnabled()
    wait_until(lambda: all(t.picture is not None for t in h.tiles.values()), 60, pump=app.processEvents)


def test_talking_and_eyes(h, app, monkeypatch):
    h.tabs.setCurrentIndex(1)
    assert not h.say_btn.isEnabled()
    h.line.setText(" Hello ")
    h.voice.setText("A calm man")
    assert h.say_btn.isEnabled()
    h.blink()
    settle(h, app, lambda: not h.busy)
    assert any("blink" in ly for ly in h.win.engine.character_face("Ann")["layers"])
    sent = []
    monkeypatch.setattr(h.win, "send", lambda c, **a: sent.append((c, a)))
    h.win.slider.setValue(12)
    h.say_btn.click()
    assert sent == [("character_say", {"name": "Ann", "text": "Hello", "voice": "A calm man", "frame": 12})]
    assert h.busy and not h.say_btn.isEnabled()


def test_wrinkles_have_a_tab_when_the_body_has_them(h, app, monkeypatch):
    from types import SimpleNamespace

    from orrunfx.character import body_look

    at = h.tabs.indexOf(h.creases)
    assert not h.tabs.isTabVisible(at)  # people made in the app have none
    monkeypatch.setattr(body_look, "reopen", lambda folder: SimpleNamespace(creases=True))
    h.win.send("character_wrinkles", name="Ann", strength=1.5, regions={"blink": 0.5})
    settle(h, app, lambda: h.crease.value() == 150)
    assert h.tabs.isTabVisible(at)
    h.crease_at.setCurrentIndex(h.crease_at.findData("blink"))
    assert h.crease_one.value() == 50
    sent = []
    monkeypatch.setattr(h.win, "send", lambda c, **a: sent.append((c, a)))
    h.crease.setValue(200)
    h.crease_one.setValue(100)
    assert sent == [("character_wrinkles", {"name": "Ann", "strength": 2.0}),
                    ("character_wrinkles", {"name": "Ann", "regions": {"blink": 1.0}})]  # fmt: skip


def test_nobody_with_a_face_says_what_to_do(h, app):
    h.win.send("new_scene")
    settle(h, app, lambda: not h.win.engine.scene.characters)
    assert not h.page.isVisible() and "Pick a person" in h.note.text()


def test_the_picture_opens_a_dark_mouth(h):
    d = h.drawer
    shut, wide = (d.draw(d.face.vector(s), 200).astype(int) for s in ({}, {"jawOpen": 0.8}))
    dark = lambda a: int(((a[..., 0] < 130) & (a[..., 1] < 80) & (a[..., 3] > 200))[110:170, 70:130].sum())  # noqa: E731
    assert dark(wide) > dark(shut) + 100
    assert np.abs(shut - wide)[:60].max() <= 2, "the brow stays"
