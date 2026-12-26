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
    monkeypatch.setattr(setup, "refusal", lambda ch, package="": None)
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
    from orrunfx.flesh.check import FOLDS, MARKS, MOVES
    from orrunfx.flesh.model import LIMITS

    assert set(FIXES) == {*MARKS, "folds_mm", "broke_down"}
    assert set(FOLDS) == set(MOVES)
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


def test_undo_is_one_step_with_a_full_history(engine):
    engine.scene.characters[0].flesh = {"softness": 1.0}
    engine.undo_limit = 3
    for x in range(6):
        engine.set_param("Ann", "position", [float(x), 0.0, 0.0])
    engine.flesh_setup("Ann")
    assert ann(engine).activation == "motion"
    engine.undo()
    assert ann(engine).tier != "tissue" and ann(engine).flesh == {"softness": 1.0} and ann(engine).activation != "motion"
    engine.undo()
    assert ann(engine).position[0] == 4.0  # the step before it was not eaten


def test_what_it_goes_back_to_is_kept_in_the_scene(engine, tmp_path):
    ann(engine).tier, ann(engine).flesh = "background", {"softness": 1.0}
    engine.flesh_setup("Ann")
    engine.flesh_setup("Ann", "final")
    engine.save_scene(str(tmp_path / "s.json"))
    again = Engine()
    again.load_scene(str(tmp_path / "s.json"))
    again.flesh_remove("Ann")
    assert (ann(again).tier, ann(again).flesh, ann(again).activation) == ("background", {"softness": 1.0}, "keys")


def test_another_tier_takes_no_tissue_settings(engine):
    engine.flesh_setup("Ann")
    engine.set_param("Ann", "tier", "hero")
    assert ann(engine).flesh == {}
    engine.undo()
    assert ann(engine).tier == "tissue" and ann(engine).flesh["cell"] == QUALITY["draft"]["cell"]


@pytest.mark.parametrize("bad", [{"substeps": 8.5}, {"region": "left foot"}, {"region": "shoulder"}, {"cell": 1.0}])
def test_bad_settings_are_refused_before_a_cook(engine, bad):
    engine.flesh_setup("Ann")
    was = dict(ann(engine).flesh)
    with pytest.raises(CommandError):
        engine.flesh_set("Ann", settings=bad)
    assert ann(engine).flesh == was


def test_edge_settings_still_read(engine):
    engine.flesh_setup("Ann")
    assert engine.flesh_set("Ann", settings={"skin": 0, "substeps": 8.0})["sliders"]["skin"] == 0.0


def test_half_a_file_is_made_again(tmp_path):
    p = tmp_path / "fit.npz"
    np.savez_compressed(p, a=np.arange(1000))
    p.write_bytes(p.read_bytes()[:200])
    assert setup._load(p) is None


def test_the_pose_tool_and_agents():
    from orrunfx.app.agent_panel import changes_scene
    from orrunfx.solvers.character import rig_flesh

    assert rig_flesh("tissue", {"cell": 0.012}) == {} and rig_flesh("hero", {"a": 1}) == {"a": 1}
    assert not changes_scene("flesh_info") and not changes_scene("flesh_test") and changes_scene("flesh_set")


def test_a_box_that_takes_anothers_place_does_not_sweep_there():
    from orrunfx.flesh.solver import TissueSolver

    s = TissueSolver.__new__(TissueSolver)
    at = lambda *x: [[k, 0, 0, 0, 0, 0, 1, 0.1, 0.1, 0.1] for k in x]  # noqa: E731
    s.first_boxes, s.boxes_was, s.which = np.array(at(1.0, 2.0)), np.array(at(1.0, 2.0)), np.array([4, 7])
    s.set_boxes(at(1.1, 9.0), [4, 8])
    assert s.boxes_was[:, 0].tolist() == [1.0, 9.0] and s.boxes[:, 0].tolist() == [1.1, 9.0]


def test_a_piece_cut_off_all_round_is_left_out():
    from orrunfx.flesh.model import _tied

    tet = np.array([[0, 1, 2, 3], [1, 2, 3, 4], [5, 6, 7, 8]])
    held = np.zeros(9, bool)
    held[0] = True
    assert _tied(tet, np.array([True] * 3), held).tolist() == [True, True, False]
    assert _tied(tet, np.array([False, True, True]), held).tolist()[1:] == [False, False]  # its only tie is no longer there
