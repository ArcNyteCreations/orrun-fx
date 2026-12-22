# SPDX-License-Identifier: GPL-3.0-or-later
"""The Flesh verb's commands on a scene: one undo step each, settings checked, and the way back. The fit itself is stubbed
(it takes a minute; test_flesh_whole.py runs it nightly)."""

from types import SimpleNamespace

import numpy as np
import pytest

from orrunfx.core.commands import CommandError, Engine
from orrunfx.flesh import setup
from orrunfx.flesh.commands import FIXES, QUALITY, SLIDERS, slider_at, slider_value
from orrunfx.scene.scene import Character


@pytest.fixture
def engine(monkeypatch, tmp_path):
    from orrunfx.solvers import character

    monkeypatch.setattr(character, "load_character", lambda c: SimpleNamespace(muscles=[]))
    monkeypatch.setattr(setup, "refusal", lambda ch: None)
    monkeypatch.setattr(setup, "_key", lambda ch: "key")
    monkeypatch.setattr(setup, "prepare", lambda ch, package, settings, log=None: None)
    e = Engine()
    e.scene.characters.append(Character(name="Ann", package=str(tmp_path / "ann.usda"), keys=[]))
    return e


def ann(e):
    return e.scene.characters[0]


def test_setup_and_remove_are_one_undo_step_each(engine):
    was, steps = (ann(engine).tier, dict(ann(engine).flesh), ann(engine).activation), len(engine._undo)
    d = engine.flesh_setup("Ann", "final")
    assert d["on"] and d["quality"] == "final" and ann(engine).tier == "tissue"
    assert {k: ann(engine).flesh[k] for k in QUALITY["final"]} == QUALITY["final"]
    assert len(engine._undo) == steps + 1
    engine.undo()
    assert (ann(engine).tier, dict(ann(engine).flesh), ann(engine).activation) == was
    engine.redo()
    engine.flesh_remove("Ann")
    assert (ann(engine).tier, dict(ann(engine).flesh), ann(engine).activation) == was
    assert len(engine._undo) == steps + 2


def test_one_part_both_sides_and_back(engine):
    with pytest.raises(CommandError):
        engine.flesh_part("Ann", "Left breast", {"size": 1.1})  # no flesh yet
    engine.flesh_setup("Ann")
    cell, steps = ann(engine).flesh["cell"], len(engine._undo)
    d = engine.flesh_part("Ann", "Left breast", {"support": 0.5})
    assert d["values"] == {"size": 1.0, "firmness": 1.0, "support": 0.5, "bounce": 1.0}
    assert ann(engine).flesh["parts"] == {"Left breast": {"support": 0.5}, "Right breast": {"support": 0.5}}
    assert len(engine._undo) == steps + 1
    engine.flesh_part("Ann", "Left breast", {"size": 1.1}, both=False)
    assert ann(engine).flesh["parts"] == {"Left breast": {"support": 0.5, "size": 1.1}, "Right breast": {"support": 0.5}}
    engine.flesh_part("Ann", "Right breast", None)
    assert "parts" not in ann(engine).flesh and ann(engine).flesh["cell"] == cell
    for bad in (("Left ear", {"size": 1.1}), ("Left breast", {"size": 5}), ("Left breast", {"colour": 1}), ("Left breast", 3)):
        with pytest.raises(CommandError):
            engine.flesh_part("Ann", *bad)
    assert "parts" not in ann(engine).flesh


def test_sliders_go_there_and_back(engine):
    engine.flesh_setup("Ann")
    for k in SLIDERS:
        for t in (0.0, 0.3, 1.0):
            assert slider_at(k, slider_value(k, t)) == pytest.approx(t, abs=1e-9)
    d = engine.flesh_set("Ann", {"softness": 0.9})
    assert d["sliders"]["softness"] == pytest.approx(0.9, abs=1e-3)
    with pytest.raises(CommandError):
        engine.flesh_set("Ann", {"softness": 2})


def test_every_fix_changes_a_setting_that_exists():
    from orrunfx.flesh.check import MARKS
    from orrunfx.flesh.model import LIMITS

    assert set(FIXES) == set(MARKS)
    assert all(k in LIMITS for _w, change, _t in FIXES.values() for k in change)


def test_cloth_on_simulated_flesh_goes_to_the_solver_that_presses(engine):
    from orrunfx.cloth.groups import _flesh_reason

    engine.scene.coupling = [{"source": "character", "target": "cloth", "mode": "one_way"}]
    assert _flesh_reason(engine.scene) == ""
    engine.flesh_setup("Ann")
    assert "Ann" in _flesh_reason(engine.scene)
    engine.scene.coupling = []
    assert _flesh_reason(engine.scene) == ""


def test_a_push_on_the_skin_is_held_to_the_pressure_cap():
    from orrunfx.coupling.body import PRESSURE_CAP, vertex_areas_normals
    from orrunfx.flesh.solver import TissueSolver

    x = np.array([[0, 0, 0], [0.1, 0, 0], [0.1, 0.1, 0], [0, 0.1, 0]], float)
    f = np.array([[0, 1, 2], [0, 2, 3]])
    s = SimpleNamespace(x=x, faces=f, pushed=np.zeros((4, 3)))
    area, n = vertex_areas_normals(x, f)
    for _ in range(12):  # half of the last push is kept, so it settles
        TissueSolver.press(s, SimpleNamespace(f=-1e6 * n))
    np.testing.assert_allclose(np.linalg.norm(s.pushed, axis=1), PRESSURE_CAP * area, rtol=1e-3)
    assert ((s.pushed * n).sum(1) < 0).all()
