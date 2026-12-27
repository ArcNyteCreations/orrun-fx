# SPDX-License-Identifier: GPL-3.0-or-later
"""The Muscles screen by clicks: from a person to simulated flesh, test poses in plain words, what is wrong shown in the view,
and the button that mends it. The fit and the simulation are stood in for (tests/flesh runs the real ones)."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("pxr")
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from orrunfx.app.main_window import MainWindow  # noqa: E402
from orrunfx.character import person as P  # noqa: E402
from orrunfx.core.commands import Engine  # noqa: E402
from orrunfx.flesh import check, setup, solver  # noqa: E402
from orrunfx_testing import wait_until  # noqa: E402

BENT = 0.9  # m: the skin over this height is where the stand-in's bone comes out


class Body:
    """The skin at rest, a little moved."""

    def __init__(self, _model, ch, _fps):
        b = ch.body
        self.rest, self.faces = np.asarray(b.points, float), np.asarray(b.face_indices).reshape(-1, 3)
        self.goal = ch.skeleton.bind

    def points(self):
        return self.rest + [0.0, 0.0, 0.05]

    def close(self):
        pass


class Bones:
    out = 25.0

    def __init__(self, ch, _package):
        self.faces = np.asarray(ch.body.face_indices).reshape(-1, 3)

    def judge(self, _world, _skin):
        return {"bone_out_mm": self.out, "bone_out": "Left patella", "bone_in_mm": 0.0, "bone_in": ""}

    def near(self, skin):
        return (skin[self.faces][..., 2] > BENT).all(1)


@pytest.fixture
def w(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    package = P.build("Ann", P.Spec(age=30, sex="female"), tmp_path, look=False)[0]

    def filled(ch, package, s, *_a):
        path = setup.tissue_path(ch, package, s.cell, s.region)
        path.parent.mkdir(exist_ok=True)
        path.touch()

    monkeypatch.setattr(setup, "prepare", filled)
    monkeypatch.setattr(solver, "TissueSolver", Body)
    monkeypatch.setattr(check, "BonesSeen", Bones)
    monkeypatch.setattr(check, "faults", lambda _r, f, _x: np.zeros(len(f), bool))
    monkeypatch.setattr(check, "run", lambda _s, m, _n, _say: {"move": m, "misses": ["stretch_p99"] if m == "squat" else []})
    e = Engine()
    e.new_scene()
    e.create_object("character", "Ann", package=package, tier="far")
    win = MainWindow(engine=e, end_frame=48)
    win.autocook_btn.setChecked(False)
    win.resize(1500, 950)
    win.show()
    win._refresh_scene()
    win._scene_changed = lambda *_a: None  # the screen is tested here, not the simulation of the shot
    app.processEvents()
    yield win
    win.cancel_cook()
    win.close()


def click(w, button):
    app, p = QApplication.instance(), w.flesh_panel
    assert button.isVisible() and button.isEnabled(), button.text()
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    wait_until(lambda: not w.busy and not p.busy, 60, pump=app.processEvents)
    app.processEvents()


def test_from_a_person_to_mended_flesh(w, monkeypatch):
    w.select("Ann")
    w._stage_verb("Muscles")  # one click
    p = w.flesh_panel
    QApplication.instance().processEvents()
    assert p.isVisible() and p.setup_btn.text() == "Put in muscles"
    click(w, p.setup_btn)  # and the second: the flesh is in
    ann = w.engine.scene.find("Ann")
    assert ann.tier == "tissue"

    click(w, p.tests["squat"][4])
    _dot, what, see, fix, _run = p.tests["squat"]
    assert "A bone comes through the skin" in what.text() and "Skin stretched" in what.text()
    click(w, see)
    shown = w.viewport.flesh_layers["Ann"]
    bad, x = shown["part"][1], shown["tested"][0]
    assert len(bad) and x[bad][..., 2].min() > BENT  # the place itself is lit up
    click(w, see)
    assert "tested" not in w.viewport.flesh_layers.get("Ann", {})

    fat = w.engine.flesh_info("Ann")["settings"]["fat"]
    click(w, fix)
    assert w.engine.flesh_info("Ann")["settings"]["fat"] == pytest.approx(0.5 * fat)
    assert not w.engine.flesh_info("Ann")["tests"]  # found with other settings: to be tried again

    click(w, p.tests["elbow"][4])  # nothing a setting mends: said, shown, and no button that would do nothing
    _dot, what, see, fix, _run = p.tests["elbow"]
    assert "bone" in what.text() and see.isVisible() and not fix.isVisible()
    monkeypatch.setattr(Bones, "out", 3.0)
    click(w, p.tests["elbow"][4])
    assert not what.text() and "bends cleanly" in p.title.text()

    click(w, p.remove_btn)
    assert w.engine.scene.find("Ann").tier != "tissue"
