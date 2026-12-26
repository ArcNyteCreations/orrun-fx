# SPDX-License-Identifier: GPL-3.0-or-later
"""Play shows what there is: a bake's frames, keyed shapes in a scene that simulates nothing, and simulated frames
from wherever the playhead was put. It never sits still without saying why."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

from orrunfx_testing import wait_until  # noqa: E402
from orrunfx.app.main_window import MainWindow
from orrunfx.core.commands import Engine


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait(app, cond, timeout=120):
    wait_until(cond, timeout, pump=app.processEvents, step=0.01)


def _box_scene() -> Engine:
    e = Engine()
    e.create_object(kind="rigid_box", name="box1", position=[0.0, 0.0, 2.0], half_extents=[0.1, 0.1, 0.1])
    return e


@pytest.mark.usefixtures("vulkan")
def test_a_bake_plays_and_scrubs_without_simulating_again(app, tmp_path, monkeypatch):
    e = _box_scene()
    w = MainWindow(engine=e, end_frame=6)
    w.show()
    monkeypatch.setattr(e, "autosave_path", tmp_path / "auto.json", raising=False)
    w.bake(end=6, fresh=True)
    wait(app, lambda: w._baking is None and not w.busy)
    assert w.frame_numbers()[-1] == w.last_cooked == 6 and not w.frames.keys() - {0}
    sent = []
    monkeypatch.setattr(w, "send", lambda name, **k: sent.append(name))
    seen = []
    show = w._show
    monkeypatch.setattr(w, "_show", lambda s: (seen.append((s.frame, float(s.bodies[0][2]))), show(s)))
    w.slider.setValue(0)
    w.toggle_play()
    wait(app, lambda: w.slider.value() >= 6 or not w.play_timer.isActive())
    w.stop()
    assert "step" not in sent
    played = dict(seen)
    assert set(range(1, 7)) <= set(played)
    z = [played[f] for f in range(1, 7)]
    assert all(a > b for a, b in zip(z, z[1:])), "the box falls"
    # the same heights as simulating it here
    live = _box_scene()
    live.step(6)
    assert z[-1] == pytest.approx(float(live.sim.solvers["rigid"].body_transforms()[0][2]), abs=1e-4)
    w.slider.setValue(3)
    assert w.viewport.snapshot.frame == 3
    w.close()


@pytest.mark.usefixtures("vulkan")
def test_an_edit_lets_go_of_the_bake(app, tmp_path, monkeypatch):
    e = _box_scene()
    w = MainWindow(engine=e, end_frame=3)
    monkeypatch.setattr(e, "autosave_path", tmp_path / "auto.json", raising=False)
    w.bake(end=6, fresh=True)
    wait(app, lambda: w._baking is None and not w.busy)
    assert w.baked is not None
    w.viewport.on_move("box1", [0.0, 0.0, 1.0])
    wait(app, lambda: not w.busy)
    assert w.baked is None
    w.close()


def test_keyed_shapes_play_in_a_scene_that_simulates_nothing(app):
    w = MainWindow(end_frame=5)
    w.show()
    w.add_shape("field_box")
    wait(app, lambda: not w.busy and w.ops.current())
    key = w.ops.current()[0]
    w.send("key_object", object=key, frame=0)
    w.send("transform_object", object=key, move=[1.0, 0.0, 0.0], frame=5)
    w.send("key_object", object=key, frame=5)
    wait(app, lambda: not w.busy and w.geo_jobs.idle)
    w.set_play_range(0, 5)
    w.slider.setValue(0)
    w.toggle_play()
    wait(app, lambda: w.slider.value() == 5, timeout=30)
    w.stop()
    wait(app, lambda: w.geo_jobs.idle)
    assert not w.engine.scene.object_names() and w.engine.sim is None
    w.close()


@pytest.mark.usefixtures("vulkan")
def test_play_from_past_the_simulated_frames_starts_at_the_last_one(app):
    w = MainWindow(engine=_box_scene(), end_frame=20)
    w.show()
    w.send("step", frames=2)
    wait(app, lambda: not w.busy and w.last_cooked == 2)
    w.slider.setValue(9)
    w.toggle_play()
    wait(app, lambda: w.last_cooked >= 4, timeout=60)
    w.stop()
    wait(app, lambda: not w.busy)
    w.close()
