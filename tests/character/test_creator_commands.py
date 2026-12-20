# SPDX-License-Identifier: GPL-3.0-or-later
"""The Create area's engine commands on grown characters (docs/plans/grown-skeleton-p2.md, creator)."""

from __future__ import annotations

import time

import numpy as np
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
    assert s["grown"] and len(s["sliders"]) == 31  # 25 measure sliders + 6 breast form
    assert {x["panel"] for x in s["sliders"]} == {"body", "physique", "face"}
    # a new woman has the reference build (owner 2026-12-20): slimmer than the survey average, within the sliders' range
    phys = {x["id"]: x["value"] for x in s["sliders"] if x["panel"] == "physique"}
    assert phys["belly"] < -0.3 and phys["hip_girth"] < -0.3
    assert all(abs(x["value"]) <= 3.0 + 1e-6 for x in s["sliders"])
    others = [x for x in s["sliders"] if x["panel"] != "physique" and x["id"] != "chest"]  # chest: her chest's breadth
    assert all(abs(x["value"]) < 0.02 for x in others)  # bones at the survey mean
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
        engine.set_character_sliders("ada", {"wingspan": 1.0})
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


def test_physique_drag_and_sculpt(engine):
    """P3: a drag on the belly grows the belly slider (live, then one undo step); a skin sculpt is clamped and
    survives a later slider change; undo takes each back."""
    from splatchar.grown.tissue import SCULPT_LIMIT, grow_skin

    g = engine._genome("ada")
    r = grow_skin(g.sex, g.stature, g.traits, iterations=1)
    i = int(np.argmax(r.regions["waistdepth"]))
    p = r.skin.points[i].tolist()
    steps = len(engine.get_history()["undo"])
    start = {x["id"]: x["value"] for x in engine.character_sliders("ada")["sliders"]}
    t = time.perf_counter()
    live = engine.drag_character_body("ada", p, 0.6, final=False)
    assert_fast(time.perf_counter() - t, 0.25, "a live body drag")
    assert live["live"] and live["slider"] == "belly"
    assert len(engine.get_history()["undo"]) == steps
    live = engine.drag_character_body("ada", p, 1.0, final=False)  # the running total, not a step
    done = engine.drag_character_body("ada", p, 1.0)
    val = {x["id"]: x["value"] for x in done["sliders"]}
    assert abs(val["belly"] - start["belly"] - 1.0) < 0.05 and abs(val["chest_girth"] - start["chest_girth"]) < 0.05
    assert engine.get_history()["undo"][-1] == "drag belly on ada"
    g = engine._genome("ada")
    p = grow_skin(g.sex, g.stature, g.traits, iterations=1).skin.points[i].tolist()  # the belly moved out
    s = engine.sculpt_character_skin("ada", p, 0.05)  # asks for 5 cm, gets the 8 mm clamp
    assert s["max_offset_mm"] <= 1000 * SCULPT_LIMIT + 1e-6 and s["points"] > 0
    engine.set_character_sliders("ada", {"upper_arms": 1.0})
    assert engine._genome("ada").sculpt  # the sculpt layer survives a trait change
    engine.undo()
    engine.undo()
    assert not engine._genome("ada").sculpt
    engine.undo()
    assert abs({x["id"]: x["value"] for x in engine.character_sliders("ada")["sliders"]}["belly"] - start["belly"]) < 0.01
    with pytest.raises(Exception, match="no physique slider"):
        head = r.skin.points[int(np.argmax(r.skin.points[:, 2]))].tolist()
        engine.drag_character_body("ada", head, 1.0)
