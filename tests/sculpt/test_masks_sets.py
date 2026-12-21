# SPDX-License-Identifier: GPL-3.0-or-later
"""Masks, face sets, gestures, trims and extracts (docs/plans/modeling-build.md part B, acceptance 2)."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.sculpt import gens as GS
from orrunfx.sculpt import ops as OP
from orrunfx.sculpt.brushes import Stroke, StrokeError

R = 0.1
CELL = 0.004


def _ball(p):
    return np.linalg.norm(np.asarray(p, np.float64).reshape(-1, 3), axis=1) - R


BOX = {"lo": [-0.12] * 3, "hi": [0.12] * 3}


def _state(items):
    lg = GS.LayerGens.start(CELL, (0.0, 0.0, R))
    for d in items:
        it = OP.parse(d) if "op" in d else Stroke.from_dict(d)
        GS.replay(lg, None, it, _ball)
    return lg


def _ortho_top():
    """World to clip for a camera looking down -z with x right, y up, 0.3 m half width."""
    M = np.eye(4)
    M[0, 0] = M[1, 1] = 1 / 0.3
    M[2, 2] = -0.1
    M[2, 3] = 0.0
    return M.reshape(-1).tolist()


def _surface_points(n=3000, seed=1):
    rng = np.random.default_rng(seed)
    p = rng.normal(size=(n, 3))
    return p / np.linalg.norm(p, axis=1, keepdims=True) * R


def _mask_at(lg, p):
    return np.array([lg.mask.gather(g, g)[0, 0, 0] for g in np.rint(p / CELL).astype(np.int64)])


def _top_cap_mask():
    return {"op": "gesture", "shape": "box", "points": [[-0.15, -0.15], [0.15, 0.15]], "matrix": _ortho_top(),
            "target": "mask", **BOX}


def test_box_gesture_masks_what_the_view_sees_inside_it():
    lg = _state([_top_cap_mask()])
    p = _surface_points()
    m = _mask_at(lg, p)
    xy = p[:, :2] / 0.3
    inside = np.all(np.abs(xy) <= 0.15, axis=1)
    agree = (m > 0.5) == inside
    assert agree.mean() > 0.97  # vertices on the lattice round to a cell of the true surface point


def test_lasso_matches_the_polygon_test_and_line_takes_one_side():
    poly = [[-0.2, -0.2], [0.25, -0.1], [0.05, 0.3]]
    lg = _state([{"op": "gesture", "shape": "lasso", "points": poly, "matrix": _ortho_top(), **BOX}])
    p = _surface_points()
    xy, _ = OP.project(_ortho_top(), p)
    want = OP.inside_polygon(xy, np.asarray(poly))
    assert ((_mask_at(lg, p) > 0.5) == want).mean() > 0.97
    lg = _state([{"op": "gesture", "shape": "line", "points": [[0, -1], [0, 1]], "matrix": _ortho_top(), **BOX}])
    m = _mask_at(lg, p)
    assert ((m > 0.5) == (p[:, 0] < 0)).mean() > 0.97  # left of an upward line is -x


def test_grow_then_shrink_returns_the_mask_and_invert_twice_is_identity():
    base = _state([_top_cap_mask()])
    lg = _state([_top_cap_mask(), {"op": "mask_filter", "mode": "grow", "amount": 2},
                 {"op": "mask_filter", "mode": "shrink", "amount": 2}])
    p = _surface_points()
    a, b = _mask_at(base, p) > 0.5, _mask_at(lg, p) > 0.5
    assert (a == b).mean() > 0.97
    grown = _state([_top_cap_mask(), {"op": "mask_filter", "mode": "grow", "amount": 2}])
    assert (_mask_at(grown, p) > 0.5).sum() > a.sum()
    twice = _state([_top_cap_mask(), {"op": "mask_filter", "mode": "invert", **BOX},
                    {"op": "mask_filter", "mode": "invert", **BOX}])
    assert ((_mask_at(twice, p) > 0.5) == a).mean() > 0.99
    cleared = _state([_top_cap_mask(), {"op": "mask_filter", "mode": "clear"}])
    assert not cleared.mask.blocks


def test_masked_area_is_protected_from_strokes():
    draw = {"brush": "draw", "radius": 0.03, "strength": 1.0, "dabs": [[0, 0, R, 1.0]]}
    p = np.array([[0.0, 0.0, R - 0.002]])
    free = _state([draw]).grids()[None].sample(p)[0]
    held = _state([_top_cap_mask(), draw])
    assert free < -1e-4
    assert None not in held.works or abs(held.grids()[None].sample(p)[0]) < 0.1 * abs(free)


def test_slope_mask_and_expand():
    lg = _state([{"op": "mask_from", "source": "slope", "direction": [0, 0, 1], "angle": 30, **BOX}])
    p = _surface_points()
    m = _mask_at(lg, p) > 0.5
    ang = np.degrees(np.arccos(p[:, 2] / R))
    assert (m[ang < 25]).mean() > 0.9 and (m[ang > 40]).mean() < 0.1
    lg = _state([{"op": "expand", "seed": [0, 0, R], "distance": 0.05, **BOX}])
    m = _mask_at(lg, p) > 0.5
    geo = R * np.arccos(np.clip(p[:, 2] / R, -1, 1))  # surface distance from the pole
    assert (m[geo < 0.035]).mean() > 0.9 and (m[geo > 0.06]).mean() < 0.05


def test_expand_measures_along_the_surface_cells():
    """The mask is the shortest way over touching surface cells (26 neighbours), worked out here one cell at a time."""
    import heapq

    dist = 0.05
    lg = _state([{"op": "expand", "seed": [0, 0, R], "distance": dist, **BOX}])
    ax = np.arange(-30, 31)
    G = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
    G = G[(np.abs(_ball(G * CELL)) <= 0.9 * CELL) & (G[:, 2] > 0)]
    cells = {tuple(g) for g in G.tolist()}
    best = {(0, 0, 25): 0.0}
    todo = [(0.0, (0, 0, 25))]
    while todo:
        d, c = heapq.heappop(todo)
        if d > best[c] or d > dist:
            continue
        for off in np.ndindex(3, 3, 3):
            n = tuple(a + b - 1 for a, b in zip(c, off, strict=True))
            e = d + CELL * np.linalg.norm(np.subtract(off, 1))
            if n in cells and e < best.get(n, np.inf):
                best[n] = e
                heapq.heappush(todo, (e, n))
    want = np.array([np.clip((dist - best.get(tuple(g), np.inf)) / (0.2 * dist), 0, 1) for g in G.tolist()])
    got = np.array([lg.mask.gather(g, g)[0, 0, 0] for g in G])
    assert 0 < (want > 0).sum() < len(G)
    assert np.abs(got - want).max() < 0.01  # the canvas keeps bytes


def test_face_sets_paint_hide_and_protect():
    paint = {"brush": "mask", "radius": 0.03, "strength": 1.0, "face_set": 3, "dabs": [[0, 0, R, 1.0]]}
    lg = _state([paint])
    s = np.rint(lg.sets.gather(np.array([0, 0, 25]), np.array([0, 0, 25])))[0, 0, 0]
    assert s == 3 and not lg.mask.blocks  # a face set stroke leaves the mask alone
    lg = _state([paint, {"op": "hide", "sets": [3]}])
    assert lg.hidden == {3}
    draw = {"brush": "draw", "radius": 0.02, "strength": 1.0, "dabs": [[0, 0, R, 1.0]]}
    lg = _state([paint, {"op": "hide", "sets": [3]}, draw])
    p = np.array([[0.0, 0.0, R - 0.002]])
    assert None not in lg.works or abs(lg.grids()[None].sample(p)[0]) < 2e-4
    lg = _state([paint, {"op": "hide", "sets": [3]}, {"op": "show", "sets": []}])
    assert not lg.hidden
    lg = _state([paint, {"op": "mask_from", "source": "set", "set": 3, **BOX}])
    assert lg.mask.blocks


def test_bad_ops_are_refused():
    for bad in ({"op": "nope"}, {"op": "mask_filter", "mode": "blur"}, {"op": "gesture", "shape": "box", **BOX},
                {"op": "hide", "sets": [0]}, {"op": "expand", "seed": [0, 0], **BOX}):
        with pytest.raises(StrokeError):
            OP.parse(bad)


# -- through the engine: one undo step each, trims and extracts as nodes ----------------------------------------
@pytest.fixture
def engine():
    from orrunfx.core.commands import Engine

    e = Engine()
    e.create_node("field_sphere", "ball", {"radius": R})
    e.set_node_flag("ball", "display")
    return e


def _volume(f, n=40):
    ax = np.linspace(-0.12, 0.12, n)
    P = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
    return float((np.asarray(f.distance(P)) < 0).mean() * 0.24**3)


def test_engine_ops_undo_and_box_trim_volume(engine):
    e = engine
    out = e.sculpt_op("ball", {"op": "gesture", "shape": "box", "points": [[-0.15, -0.15], [0.15, 0.15]],
                               "matrix": _ortho_top()}, new_layer=True)  # fmt: skip
    layer = out["layer"]
    marks = e.sculpt_marks(layer)
    assert len(marks["points"]) > 50 and max(marks["mask"]) > 0.9
    e.undo()
    assert layer not in e.scene.graph["nodes"]
    # trim the ball with a box through it: what is left is the ball minus a square prism
    t = e.sculpt_trim("ball", "box", [[-0.1, -1], [1, 1]], _ortho_top(), "cut")
    f = e.field(t["boolean"])
    full = 4 / 3 * np.pi * R**3
    P = np.random.default_rng(0).uniform(-R, R, (200_000, 3))
    inside_ball = np.linalg.norm(P, axis=1) < R
    want = full * (inside_ball & (P[:, 0] < -0.03)).sum() / inside_ball.sum()
    got = _volume(f, 60)
    assert abs(got - want) <= 0.02 * full + 0.02 * want, (got, want)


def test_line_project_cuts_one_side_flat(engine):
    e = engine
    t = e.sculpt_trim("ball", "line", [[0.0, -1.0], [0.0, 1.0]], _ortho_top())
    f = e.field(t["boolean"])
    assert float(f.distance(np.array([[-0.05, 0.0, 0.0]]))[0]) > 0.0  # the left (-x) side is gone
    assert float(f.distance(np.array([[0.05, 0.0, 0.0]]))[0]) < 0.0


def test_extract_makes_a_shell_of_the_asked_thickness(engine):
    e = engine
    out = e.sculpt_op("ball", _top_cap_mask(), new_layer=True)
    ex = e.sculpt_extract(out["layer"], "extract", thickness=0.006)
    f = e.field(ex["part"])
    r = np.linspace(R - 0.004, R + 0.012, 161)
    d = np.asarray(f.distance(np.c_[np.zeros_like(r), np.zeros_like(r), r]))
    inside = r[d < 0]
    assert abs((inside.max() - inside.min()) - 0.006) <= 0.5 * CELL + 2e-4
    sl = e.sculpt_extract(out["layer"], "slice")
    assert float(e.field(sl["rest"]).distance(np.array([[0, 0, R - 0.003]]))[0]) > 0  # the cap is cut off
    assert float(e.field(sl["part"]).distance(np.array([[0, 0, R - 0.003]]))[0]) < 0  # and is its own part


def test_face_set_ids_survive_undo_redo_save_and_reopen(engine, tmp_path):
    from orrunfx.core.commands import Engine

    e = engine
    out = e.sculpt_op("ball", {"op": "gesture", "shape": "box", "points": [[-0.15, -0.15], [0.15, 0.15]],
                               "matrix": _ortho_top(), "target": "set", "set": 7}, new_layer=True)  # fmt: skip
    layer = out["layer"]

    def sets(eng):
        m = eng.sculpt_marks(layer)
        return sorted({s for s in m["set"] if s > 0})

    assert sets(e) == [7]
    e.undo()
    assert layer not in e.scene.graph["nodes"]
    e.redo()
    assert sets(e) == [7]
    path = str(tmp_path / "sets.json")
    e.save_scene(path)
    e2 = Engine()
    e2.load_scene(path)
    assert sets(e2) == [7]
