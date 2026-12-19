# SPDX-License-Identifier: GPL-3.0-or-later
"""The Create area's engine commands on grown characters (docs/plans/grown-skeleton-p2.md, creator)."""

from __future__ import annotations

import time

import pytest
from orrunfx_testing import assert_fast

pytest.importorskip("splatchar")


@pytest.fixture()
def engine(tmp_path, monkeypatch):
    monkeypatch.setenv("ORRUNFX_CHARACTER_DIR", str(tmp_path / "characters"))
    from orrunfx.core.commands import Engine

    e = Engine()
    e.new_character("ada", sex=0.0)
    return e


def test_new_character_is_grown_and_has_sliders(engine):
    s = engine.character_sliders("ada")
    assert s["grown"] and len(s["sliders"]) == 14
    assert {x["panel"] for x in s["sliders"]} == {"body", "face"}
    assert all(abs(x["value"]) < 0.01 for x in s["sliders"])  # the average woman
    assert 155.0 < s["height_cm"] < 170.0
    assert engine.get_history()["undo"][-1] == "new character ada"


def test_live_drag_previews_then_release_publishes_one_step(engine):
    steps = len(engine.get_history()["undo"])
    t = time.perf_counter()
    live = engine.set_character_sliders("ada", {"leg_length": 2.0}, final=False)
    assert_fast(time.perf_counter() - t, 0.1, "a live slider move (the proxy: no body build)")
    assert live["live"] and "ada" in engine.character_preview
    assert len(engine.get_history()["undo"]) == steps  # a live move is no undo step
    before = engine.get_object("ada")["package"] if "package" in engine.get_object("ada") else None
    done = engine.set_character_sliders("ada", {"leg_length": 2.0}, final=True)
    assert "ada" not in engine.character_preview
    assert abs(next(x for x in done["sliders"] if x["id"] == "leg_length")["value"] - 2.0) < 0.05
    assert done["height_cm"] > live["height_cm"] - 0.01  # longer legs, taller body
    assert engine.get_history()["undo"][-1] == "shape ada"
    engine.undo()
    back = engine.character_sliders("ada")
    assert abs(next(x for x in back["sliders"] if x["id"] == "leg_length")["value"]) < 1e-6
    if before:
        assert back["package"] == before


def test_preset_reroll_tier_and_batch(engine):
    r = engine.apply_character_preset("ada", "broad")
    assert r["error"] < 0.05
    h0 = engine.character_sliders("ada")["height_cm"]
    engine.reroll_character("ada", seed=11)
    assert engine.character_sliders("ada")["height_cm"] != h0
    assert engine.set_character_outputs("ada", tier="background")["tier"] == "background"
    out = engine.create_character_batch(count=2, prefix="bg", seed=3, ranges={"height": [-0.5, 0.5]})
    assert [s["name"] for s in out["summaries"]] == ["bg1", "bg2"]
    for s in out["summaries"]:
        v = next(x for x in engine.character_sliders(s["name"])["sliders"] if x["id"] == "height")["value"]
        assert -0.55 <= v <= 0.55
    assert engine.get_history()["undo"][-1] == "batch of 2 characters"


def test_bad_arguments_are_refused(engine):
    from orrunfx.core.commands import CommandError

    with pytest.raises(CommandError):
        engine.set_character_sliders("ada", {"waist": 1.0})
    with pytest.raises(CommandError):
        engine.new_character("ada")
    with pytest.raises(CommandError):
        engine.character_sliders("nobody")


def test_grown_character_builds_and_steps(engine):
    engine.build()
    engine.step(2)
    from orrunfx.core import character_view

    mesh = character_view.gather(engine)["ada"]["mesh"]
    assert mesh is not None and len(mesh["points"]) > 1000
