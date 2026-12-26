# SPDX-License-Identifier: GPL-3.0-or-later
"""Cracks drawn on a breakable: its pieces' borders follow the line, and it opens there first (destruction/cracks.py)."""

import json

import numpy as np
import pytest

from orrunfx.core.commands import CommandError, Engine
from orrunfx.core.simulation import Simulation
from orrunfx.destruction import build as B
from orrunfx.destruction import cracks as C
from orrunfx.scene.scene import Breakable, RigidBox, Scene

X = np.linspace(-0.6, 0.6, 21)
LINE = [[float(x), -0.1, 0.12 * float(np.sin(5 * x))] for x in X]  # across a wall's front, in its own coordinates


def wall(cracks="", **kw) -> Breakable:
    return Breakable(**({"name": "wall", "position": (0, 0, 0.5), "half_extents": (0.6, 0.1, 0.5), "pieces": 30, "detail": 0.0, "cracks": cracks} | kw))


def drawn(*lines, **kw) -> str:
    return json.dumps({"lines": list(lines), **kw})


def _inside(sheet: C.Sheet, size: float, pieces) -> float:
    """The furthest any place on the sheet is from the sides of the piece it is in (not from its front and back)."""
    from scipy.spatial import ConvexHull

    P, _ = sheet.places(0.25 * size)
    worst = 0.0
    for p in pieces:
        e = ConvexHull(p.vertices + p.centre).equations
        e = e[np.abs(e[:, :3] @ sheet.into[len(sheet.into) // 2]) < 0.8]
        worst = max(worst, float(-(P @ e[:, :3].T + e[:, 3]).max(1).min()))
    return worst


def deepest(br: Breakable) -> tuple[float, float]:
    """How far inside a piece the drawn sheet ever runs, and the size of the pieces beside it."""
    v, f = B.world_mesh(br)
    fr = B.break_up(br)
    c = B.cracks_of(br)
    size = c.size or 0.5 * C.usual_size(v, f, fr.volume, br.pieces)
    assert fr.stats["volume_error"] < 1e-6
    return _inside(C.sheet(c.lines[0], v, f, 0.25 * size), size, fr.pieces), size


@pytest.mark.parametrize("kw", [{}, {"position": (3, 2, 1), "rotation": (0, 0, 30)}, {"material": "glass", "half_extents": (0.6, 0.004, 0.5)},
                                {"material": "oak", "grain": (1, 0, 0)}, {"half_extents": (0.6, 0.6, 0.5)}])
def test_the_pieces_borders_follow_the_line(kw):
    half = kw.get("half_extents", (0.6, 0.1, 0.5))
    worst, size = deepest(wall(drawn([[x, -half[1], z] for x, _, z in LINE]), **kw))
    assert worst < 0.6 * size  # "within one small piece's size"
    plain = deepest_without(wall(**kw), [[x, -half[1], z] for x, _, z in LINE], size)
    assert worst < 0.6 * plain


def deepest_without(br: Breakable, line, size: float) -> float:
    v, f = B.world_mesh(br)
    sheet = C.sheet(np.array(line) @ B._rotation(br.rotation).T + br.position, v, f, 0.25 * size)
    return _inside(sheet, size, B.break_up(br).pieces)


def test_without_a_line_nothing_changes():
    a, b = B.settings_of(wall()), B.settings_of(wall(drawn(LINE)))
    assert "line" not in a.key() and "lines" in b.key()
    assert B.cracks_of(wall(drawn())) is None


def test_the_glue_is_weaker_on_the_line_only():
    br = wall(drawn(LINE, strength=0.25))
    fr = B.break_up(br)
    weak, plain = B.bonds_for(br, fr, 0, 0.0), B.bonds_for(wall(), fr, 0, 0.0)
    k = np.array([a.tension / b.tension for a, b in zip(weak, plain, strict=True)])
    assert set(np.round(k, 6)) == {0.25, 1.0} and 10 < (k < 1).sum() < 0.6 * len(k)
    z = np.array([abs(b.point[2] - 0.5 - 0.12 * np.sin(5 * b.point[0])) for b in weak])
    assert z[k < 1].max() < 0.08


@pytest.mark.usefixtures("vulkan")
def test_a_blow_opens_the_line_first():
    s = Scene()
    s.breakables.append(wall(drawn(LINE)))
    s.rigid_boxes.append(RigidBox("ram", (0, -0.25, 0.85), (0.1, 0.1, 0.1), density=7800.0, velocity=(0, 6.0, 0)))
    sim = Simulation(s)
    r = sim.solvers["rigid"]
    br, fr = s.breakables[0], r.breakables[0].fracture
    k = np.array([a.tension / b.tension for a, b in zip(B.bonds_for(br, fr, 0, 0.0), B.bonds_for(wall(), fr, 0, 0.0), strict=True)])
    sim.step(3)
    broken = r.glue.broken_mask()[:len(k)]
    assert broken[k < 1].mean() > 0.9 and broken[k == 1].mean() < 0.1


@pytest.mark.parametrize("bad", ["x", "[]", '{"lines": [[[0,0,0]]]}', '{"lines": [[[0,0],[1,1]]]}', '{"lines": [[[0,0,0],[0,0,0]]]}',
                                 '{"lines": [], "strength": 0}', '{"lines": [], "size": -1}', '{"line": []}'])
def test_bad_lines_are_refused_with_the_reason(bad):
    with pytest.raises(ValueError, match="cracks"):
        B.check(wall(bad))


def test_the_command_draws_adds_clears_and_undoes():
    e = Engine()
    e.create_object("breakable", "wall", position=[2, 0, 0.5], half_extents=[0.6, 0.1, 0.5], rotation=[0, 0, 90])
    # turned a quarter, the front (its own -y) faces +x
    front = [[2.1, y, 0.5] for y in (-0.5, 0.0, 0.5)]
    r = e.crack_along("wall", points=front)
    assert r == {"name": "wall", "lines": 1, "strength": 0.4, "size": 0.0}
    b = e.scene.breakables[0]
    assert np.allclose(C.parse(b.cracks).lines[0], [[y, -0.1, 0] for y in (-0.5, 0.0, 0.5)], atol=1e-6)
    assert np.allclose(B.cracks_of(b).lines[0], front, atol=1e-6)
    e.set_node_param("wall", "position", [0, 0, 0.5])  # they go with it
    assert np.allclose(B.cracks_of(e.scene.breakables[0]).lines[0][0], [0.1, -0.5, 0.5], atol=1e-6)
    curve = e.create_node("field_spline", params={"points": json.dumps([{"co": [0.1, -0.4, 0.2]}, {"co": [0.1, 0.4, 0.8]}])})["id"]
    assert e.crack_along("wall", curve=curve, strength=0.2)["lines"] == 2
    e.undo()
    assert len(C.parse(e.scene.breakables[0].cracks).lines) == 1
    for bad in ({}, {"points": [[0, 0, 0]]}, {"points": [[9, 9, 9], [9, 9, 8]]}, {"curve": "wall"}, {"points": front, "curve": curve}, {"points": front[:2], "strength": 0}):
        with pytest.raises(CommandError):
            e.crack_along("wall", **bad)
    assert e.crack_along("wall", clear=True)["lines"] == 0 and e.scene.breakables[0].cracks == ""


def test_scaled_with_its_solid():
    b = B.places_moved(wall(drawn(LINE, size=0.1)), (5, 0, 0), 2.0)
    c = C.parse(b.cracks)
    assert c.size == 0.2 and np.allclose(c.lines[0], 2 * np.array(LINE), atol=1e-6)
