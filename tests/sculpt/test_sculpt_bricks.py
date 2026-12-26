# SPDX-License-Identifier: GPL-3.0-or-later
"""Sculpt strokes on brick generations (docs/SCULPT_MODE.md "On bricks"): the compiled brushes against the old numpy
kernel on float grids (``reference_brushes``), page sharing, the per-dab dirty lists the viewport takes, and the
layer state a stroke leaves behind."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from orrunfx.sculpt import gens as GS
from orrunfx.sculpt.brushes import BRUSHES, Stroke
from orrunfx.sculpt.canvas import Canvas, Lazy

_spec = importlib.util.spec_from_file_location("reference_brushes", Path(__file__).with_name("reference_brushes.py"))
RB = sys.modules.setdefault("reference_brushes", importlib.util.module_from_spec(_spec))
_spec.loader.exec_module(RB)  # the old numpy kernel (not a test module: no test_ prefix)

R = 0.1
CELL = 0.004
Q = 2 * GS.BAND * CELL / 255  # one 8-bit step of a page


def _ball(p):
    return np.linalg.norm(np.asarray(p, np.float64).reshape(-1, 3), axis=1) - R


def _plane(p):
    """What the Project brush goes to: the space under z = 0.11."""
    return np.asarray(p, np.float64).reshape(-1, 3)[:, 2] - 0.11


def _arc(n=13, half=0.03):
    return [[x, 0.0, float(np.sqrt(R * R - x * x)), 1.0] for x in np.linspace(-half, half, n)]


def _points():
    rng = np.random.default_rng(7)
    p = rng.normal(size=(6000, 3))
    p = p / np.linalg.norm(p, axis=1, keepdims=True) * R * (1 + rng.uniform(-0.2, 0.2, (6000, 1)))
    return p[p[:, 2] > 0.04]


@pytest.fixture
def as_the_dabs_left_it(monkeypatch):
    """The reference kernel has no re-measure at a stroke's end, so the compiled one is compared before its own."""
    monkeypatch.setattr(GS, "_remeasure", lambda s, base_fn: None)


def _both(d: dict, mask_first: dict | None = None):
    """The correction the old kernel and the compiled one make at the test points."""
    st = Stroke.from_dict(d)
    g, mask = Canvas(CELL), Canvas(CELL)
    lg = GS.LayerGens.start(CELL, (0.0, 0.0, R))
    if mask_first:
        RB.replay(Canvas(CELL), Lazy(CELL, _ball), Stroke.from_dict(mask_first), mask)
        GS.replay(lg, None, Stroke.from_dict(mask_first), _ball)
    RB.replay(g, Lazy(CELL, _ball), st, mask, target=_plane)
    GS.replay(lg, None, st, _ball, target=Lazy(CELL, _plane))
    p = _points()
    new = lg.grids()[None].sample(p) if None in lg.works else np.zeros(len(p))
    return g.sample(p), new


CASES = [{"brush": b} for b in BRUSHES if b != "mask"] + [
    {"brush": "draw", "falloff": "sphere"}, {"brush": "draw", "falloff": "root"}, {"brush": "draw", "falloff": "sharp"},
    {"brush": "draw", "falloff": "linear"}, {"brush": "draw", "falloff": "constant"},
    {"brush": "draw", "falloff": "curve", "curve": [[0, 1], [0.4, 0.8], [1, 0]]},
    {"brush": "draw", "stamp": "noise"}, {"brush": "draw", "stamp": "pores"}, {"brush": "draw", "stamp": "scales"},
    {"brush": "draw", "stamp": "ridges"}, {"brush": "draw", "cavity": 0.6}, {"brush": "inflate", "invert": True},
    {"brush": "boolean", "shape": "cube"}, {"brush": "layer", "height": 0.002}, {"brush": "draw", "symmetry": "x"},
    {"brush": "clay", "pressure_radius": True}, {"brush": "project", "invert": True},
]  # fmt: skip


@pytest.mark.parametrize("extra", CASES, ids=lambda d: "-".join(f"{v}" for v in d.values())[:40])
def test_compiled_brushes_match_the_numpy_kernel(extra, as_the_dabs_left_it):
    d = {"radius": 0.03, "strength": 0.8, "dabs": _arc()}
    d.update(extra)
    old, new = _both(d)
    err = np.abs(old - new)
    # pages hold 1/16-cell steps (the base too), so the surface normals a dab reads differ by a few percent: each
    # value is off by about a step, plus a few percent of the change where a stroke builds on its own earlier dabs
    # (strips, hooks) or has a hard rim (constant falloff)
    tol = 1.2 * Q + 0.08 * np.abs(old).max()
    assert err.max() <= tol, f"{extra}: {err.max() * 1e3:.3f} mm off (step {Q * 1e3:.3f} mm)"
    assert err.mean() <= 0.1 * Q, f"{extra}: {err.mean() * 1e3:.4f} mm off on average"


def test_the_mask_protects_on_bricks_as_on_grids(as_the_dabs_left_it):
    m = {"brush": "mask", "radius": 0.02, "strength": 1.0, "dabs": [[0.0, 0.0, R, 1.0]]}
    old, new = _both({"brush": "draw", "radius": 0.03, "strength": 0.8, "dabs": _arc()}, mask_first=m)
    assert np.abs(old - new).max() <= 1.2 * Q


def test_a_stroke_shares_every_page_it_does_not_change_and_reports_each_dab():
    from orrunfx_core import sculpt_changed

    lg = GS.LayerGens.start(CELL, (0.0, 0.0, R))
    GS.replay(lg, None, Stroke.from_dict({"brush": "draw", "radius": 0.03, "strength": 0.8, "dabs": _arc()}), _ball)
    before = lg.works[None]
    seen = []
    st = Stroke.from_dict({"brush": "inflate", "radius": 0.01, "strength": 0.5,
                           "dabs": [[0.0, 0.0, R, 1.0], [0.004, 0.0, R, 1.0]]})  # fmt: skip
    GS.replay(lg, None, st, _ball, on_dab=lambda w, dirty: seen.append((w, dirty)))
    assert len(seen) == 3, "each dab, then the re-measure at the stroke's end"
    after = lg.works[None]
    changed = sculpt_changed(after, before)
    assert 0 < len(changed) < before.count(0) // 2, "a small dab rewrites only the bricks it reaches"
    for _w, dirty in seen:
        assert len(dirty["changed"]) + len(dirty["added"]) > 0
    union = np.unique(np.concatenate([np.r_[d["changed"], d["added"]] for _, d in seen]).astype(np.uint64))
    assert set(changed.tolist()) <= set(union.tolist()), "every changed brick was in some dab's dirty list"
    assert after.hash() != before.hash()
    # the base gained only the bricks the dabs first reached, and shares the rest with the work
    assert GS.Correction(after, lg.base).stats()["bricks"] >= len(changed)


def test_a_stroke_that_changes_nothing_keeps_the_generation():
    lg = GS.LayerGens.start(CELL, (0.0, 0.0, R))
    st = Stroke.from_dict({"brush": "draw", "radius": 0.02, "strength": 0.0, "dabs": [[0.0, 0.0, R, 1.0]]})
    GS.replay(lg, None, st, _ball)
    assert GS.Correction(lg.works[None], lg.base).empty()


def test_sculpting_needs_the_compiled_core_and_refuses_far_brushes():
    lg = GS.LayerGens.start(CELL, (0.0, 0.0, R))
    far = Stroke.from_dict({"brush": "grab", "radius": 0.03, "strength": 1.0,
                            "dabs": [[0.0, 0.0, R, 1.0], [0.0, 0.0, R + 1e6, 1.0]]})  # fmt: skip
    with pytest.raises(ValueError):
        GS.replay(lg, None, far, _ball)


# -- undo and saves keep the generations: no replay -----------------------------------------------------------------
@pytest.fixture
def counted(monkeypatch):
    """Counts stroke replays (every cook that replays goes through gens.replay). Starts with no replay remembered:
    another test in this process may have made the same strokes on the same ball, and those are rightly reused."""
    from orrunfx.sculpt import layer as LY

    _clear_cache()
    calls = []
    real = LY.replay

    def spy(*a, **kw):
        calls.append(a[2].brush)
        return real(*a, **kw)

    monkeypatch.setattr(LY, "replay", spy)
    return calls


def _engine():
    from orrunfx.core.commands import Engine

    e = Engine()
    e.create_node("field_sphere", "ball", {"radius": R})
    e.set_node_flag("ball", "display")
    return e


def _clear_cache():
    from orrunfx.sculpt import layer as LY

    with LY._lock:
        LY._cache.clear()


TOP = np.array([[0.0, 0.0, R]])


def test_undo_and_redo_give_back_the_layer_without_replaying(counted):
    e = _engine()
    lay = e.sculpt_stroke("ball", {"brush": "draw", "radius": 0.03, "strength": 0.8, "dabs": _arc()})["layer"]
    e.sculpt_stroke(lay, {"brush": "inflate", "radius": 0.02, "strength": 0.8, "dabs": _arc(5, 0.01)})
    two = e.field(lay).distance(TOP)[0]
    stored = json.loads(e.scene.graph["nodes"][lay]["params"]["gens"])
    assert stored["v"] == 1 and stored["base"].startswith("sha256:") and stored["works"][0][0] is None
    _clear_cache()  # nothing remembered: undo must come from the step's own generations
    counted.clear()
    e.undo()
    one = e.field(lay).distance(TOP)[0]
    e.redo()
    assert e.field(lay).distance(TOP)[0] == pytest.approx(two, abs=1e-9)
    assert one > two and counted == [], "undo and redo replayed strokes"
    # the history pays for the pages the second stroke changed, not for the layer
    from orrunfx.core.commands import _scene_gens

    held = _scene_gens(e.scene, e._gens)
    assert held and all(g.hash() in e._gens for g in held)


def test_a_saved_scene_opens_its_layers_from_their_bricks(counted, tmp_path):
    from orrunfx.core.commands import Engine
    from orrunfx.unified import genstore

    e = _engine()
    lay = e.sculpt_stroke("ball", {"brush": "clay", "radius": 0.03, "strength": 0.8, "dabs": _arc()})["layer"]
    want = e.field(lay).distance(TOP)[0]
    path = tmp_path / "s.orrun"
    e.save_scene(str(path))
    folder = genstore.folder_for(path)
    assert any(folder.glob("*.json")), "the layer's generations are saved beside the scene"
    _clear_cache()
    counted.clear()
    e2 = Engine()
    e2.load_scene(str(path))
    assert e2.field(lay).distance(TOP)[0] == pytest.approx(want, abs=1e-9)
    assert counted == [], "opening the scene replayed the strokes"
    # without the folder the layer still opens: it replays its strokes
    import shutil

    shutil.rmtree(folder)
    _clear_cache()
    from orrunfx.unified import gen as GN

    GN.LIVE.clear()
    e3 = Engine()
    e3.load_scene(str(path))
    assert e3.field(lay).distance(TOP)[0] == pytest.approx(want, abs=Q)
    assert counted == ["clay"]


def test_stored_bricks_are_ignored_once_the_field_under_them_changes(counted):
    e = _engine()
    lay = e.sculpt_stroke("ball", {"brush": "draw", "radius": 0.03, "strength": 0.8, "dabs": _arc()})["layer"]
    counted.clear()
    e.set_node_param("ball", "radius", 0.12)
    assert e.field(lay).distance(np.array([[0, 0, 0.12]]))[0] < -0.003
    assert counted == ["draw"], "the strokes re-apply on the new field"


def test_a_stroke_previews_while_drawn_and_its_last_preview_is_the_finished_cook(counted):
    """Sculpt mode shows a stroke as it is drawn (engine._sculpt_preview, off the UI thread): the scene and undo
    are untouched, the layer's generation and dirty bricks come along for a viewport that uploads bricks, and the
    finished stroke reuses the last preview's cook (no second replay)."""
    e = _engine()
    lay = e.sculpt_stroke("ball", {"brush": "draw", "radius": 0.03, "strength": 0.8, "dabs": _arc()})["layer"]
    steps, scene = len(e._undo), e.scene
    stroke = {"brush": "inflate", "radius": 0.02, "strength": 0.8, "dabs": _arc(5, 0.01)}
    half = {**stroke, "dabs": stroke["dabs"][:2]}
    counted.clear()
    data, shown, plan = e._sculpt_preview(lay, half)
    assert shown == lay and e.scene is scene and len(e._undo) == steps
    mid = e.field(shown, graph=data).distance(TOP)[0]
    g1, dirty = e._sculpt_dirty(lay, plan, None)
    assert dirty is None
    data, shown, plan = e._sculpt_preview(lay, stroke)
    full = e.field(shown, graph=data).distance(TOP)[0]
    g2, dirty = e._sculpt_dirty(lay, plan, g1)
    assert len(dirty) > 0 and g2.hash() != g1.hash()
    assert e.field(lay).distance(TOP)[0] > mid > full - 1e-12
    n = len(counted)
    e.sculpt_stroke(lay, stroke)
    assert len(counted) == n, "the finished stroke replayed again"
    assert e.field(lay).distance(TOP)[0] == pytest.approx(full, abs=1e-9)
    # a new layer previews too (the field shown is the new layer's)
    data, shown, _plan = e._sculpt_preview(lay, stroke, new_layer=True)
    assert shown not in e.scene.graph["nodes"] and data["nodes"][shown]["type"] == "sculpt_layer"
