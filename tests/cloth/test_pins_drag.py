# SPDX-License-Identifier: GPL-3.0-or-later
"""3D cloth tools' solver side: points inside a panel, pins that let go, drags, folds whose angle varies."""

import math

import numpy as np
import pytest

from orrunfx.cloth.pattern import build_garment, check_path, folded_rest, mesh_panel, parse_point, path_at, resolve_point
from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import Attachment, Garment, Panel, Scene, Tack

SQ = [(0.0, 0.0), (0.2, 0.0), (0.2, 0.2), (0.0, 0.2)]


def hung(att, backend="vbd"):
    s = Scene()
    s.settings.cloth_backend = backend
    s.garments.append(Garment("g", [Panel("p", SQ, position=(0, 0, 1.0), rotation=(90, 0, 0))], [], resolution=0.02))
    s.attachments += att
    return s


def run(scene, frames):
    sim = Simulation(scene)
    try:
        c = sim.solvers["cloth"]
        out = []
        for _ in range(frames):
            sim.step()
            out.append(c.positions("g").copy())
        return np.array(out)
    finally:
        sim.close()


# -- points inside a panel ---------------------------------------------------------------------
def test_point_refs_parse_and_resolve():
    assert parse_point("front@0.12,0.3") == ("front", 0.12, 0.3)
    assert parse_point("front:2:3") is None and parse_point("front:@0.5") is None
    for bad in ("front@0.1", "@0.1,0.2", "front@a,b"):
        with pytest.raises(ValueError):
            parse_point(bad)
    panels = [Panel("p", SQ)]
    gm = build_garment(panels, [], 0.02)
    i = resolve_point(gm, panels, "p@0.11,0.07")
    assert np.linalg.norm(gm.rest[i] - [0.11, 0.07]) <= 0.015
    assert resolve_point(gm, panels, "p:0:0") == gm.panel_edges[0][0][0]
    with pytest.raises(ValueError, match="not on the panel"):
        resolve_point(gm, panels, "p@0.3,0.1")
    with pytest.raises(ValueError, match="unknown panel"):
        resolve_point(gm, panels, "q@0.1,0.1")


def test_a_tack_between_two_inner_points_pairs_them():
    panels = [Panel("p", SQ)]
    plain = build_garment(panels, [], 0.02)
    gm = build_garment(panels, [], 0.02, tacks=[Tack("p@0.05,0.1", "p@0.15,0.1")])
    assert len(gm.seam_pairs) == len(plain.seam_pairs) + 1
    a, b = gm.seam_pairs[-1]
    assert abs(gm.rest[a][0] - 0.05) < 0.015 and abs(gm.rest[b][0] - 0.15) < 0.015


def test_an_inner_point_can_be_pinned():
    x = run(hung([Attachment("g", "p@0.10,0.10", "world")]), 12)
    start = run(hung([Attachment("g", "p@0.10,0.10", "world")]), 1)[0]
    held = np.argmin(np.linalg.norm(start - [0.1, 0.0, 1.1], axis=1))
    assert np.linalg.norm(start[held] - [0.1, 0.0, 1.1]) < 0.015  # the panel's point nearest (0.1, 0.1)
    assert np.linalg.norm(x[-1][held] - start[held]) < 1e-3  # held in place while the rest falls
    assert x[-1][:, 2].mean() > 1.0  # the cloth hangs from it (free, it would have fallen 1.2 m)


# -- paths and release ------------------------------------------------------------------------
def test_paths_are_checked_and_read():
    p = check_path([(0.5, 0, 0, 1), (1.0, 0, 1, 1)], release=2.0)
    assert np.allclose(path_at(p, 0.75), [0, 0.5, 1]) and np.allclose(path_at(p, 3.0), [0, 1, 1])
    for bad, rel in (([(1.0, 0, 0, 1), (0.5, 0, 0, 1)], None), ([(0.0, 0, 0)], None), ([(0.5, 0, 0, 1)], 0.4)):
        with pytest.raises(ValueError):
            check_path(bad, rel)


CORNERS = [Attachment("g", "p:2:0", "world"), Attachment("g", "p:2:-1", "world")]
DRAG = Attachment("g", "p@0.10,0.05", "world", path=[(0.25, 0.1, 0.0, 1.05), (0.75, 0.1, 0.3, 1.05)])


def _check_release(backend):
    x = run(hung([Attachment("g", "p:2:0", "world", release=0.5), Attachment("g", "p:2:-1", "world", release=0.5)], backend), 24)
    assert x[9][:, 2].mean() > 1.09  # held until 0.5 s
    assert x[23][:, 2].mean() < 0.5  # then falls free


def _check_drag(backend):
    x = run(hung([*CORNERS, DRAG], backend), 24)
    assert x[4][:, 1].max() < 1e-3  # untouched before the drag starts at 0.25 s
    assert abs(x[23][:, 1].max() - 0.3) < 0.01  # pulled 30 cm sideways by 0.75 s and held there


def test_vbd_pin_lets_go():
    _check_release("vbd")


def test_vbd_drag_follows_its_path():
    _check_drag("vbd")


def zozo():
    from orrunfx.solvers import cloth_zozo as Z

    if not Z.available()[0]:
        pytest.skip("ZOZO contact solver not installed (set ORRUNFX_ZOZO_ROOT)")


@pytest.mark.zozo
@pytest.mark.slow
def test_zozo_pin_lets_go():
    zozo()
    _check_release("zozo")


@pytest.mark.zozo
@pytest.mark.slow
def test_zozo_drag_follows_its_path():
    zozo()
    _check_drag("zozo")


def test_drag_command_resimulates_to_the_current_frame():
    from orrunfx.core.commands import CommandError, Engine

    e = Engine(hung(list(CORNERS)))
    e.step(6)
    out = e.drag("g", "p@0.10,0.05", [[0.1, 0.0, 1.05], [0.1, 0.05, 1.05], [0.1, 0.1, 1.05]])
    assert out["frame"] == 6 and e.sim.frame == 6
    assert out["attachment"]["path"][0][0] == pytest.approx(6 / e.scene.settings.fps)
    e.step(12)
    assert e.sim.solvers["cloth"].positions("g")[:, 1].max() > 0.08
    with pytest.raises(CommandError):
        e.drag("g", "p@0.1,0.1", [[0, 1]])
    e.undo()
    assert all(a.path is None for a in e.scene.attachments)


# -- folds -------------------------------------------------------------------------------------
def _dihedral(x, tris, a, b):
    """Angle [deg] between the two triangles that share the mesh edge (a, b)."""
    ts = [t for t in tris if a in t and b in t]
    n = [np.cross(x[t[1]] - x[t[0]], x[t[2]] - x[t[0]]) for t in ts]
    n = [v / np.linalg.norm(v) for v in n]
    return math.degrees(math.acos(np.clip(abs(n[0] @ n[1]), -1, 1)))


def test_a_fold_angle_can_run_from_one_value_to_another():
    m = mesh_panel(SQ, 0.02, folds=[(0.1, 0.0, 0.1, 0.2, 10.0, 80.0)])
    assert len(m.folds[0]) == 6
    x = folded_rest(m.uv, m.folds)
    on = np.flatnonzero(np.abs(m.uv[:, 0] - 0.1) < 1e-9)
    on = on[np.argsort(m.uv[on, 1])]
    angles = []
    for a, b in zip(on[:-1], on[1:], strict=True):
        ts = [t for t in m.triangles if a in t and b in t]
        if len(ts) == 2:
            angles.append((float(m.uv[a, 1] + m.uv[b, 1]) / 2, _dihedral(x, m.triangles, a, b)))
    v, ang = np.array(angles).T
    assert ang[0] < 25 and ang[-1] > 65 and np.all(np.diff(ang) > -3)  # rises along the line
    same = folded_rest(m.uv, [(0.1, 0.0, 0.1, 0.2, 40.0)])
    assert np.allclose(same, folded_rest(m.uv, [(0.1, 0.0, 0.1, 0.2, 40.0, 40.0)]))
    with pytest.raises(ValueError):
        mesh_panel(SQ, 0.02, folds=[(0.1, 0.0, 0.1, 0.2)])


# -- the unified solver -----------------------------------------------------------------------
@pytest.mark.usefixtures("vulkan")
def test_unified_pin_lets_go():
    _check_release("unified")


@pytest.mark.usefixtures("vulkan")
def test_unified_drag_follows_its_path():
    _check_drag("unified")


@pytest.mark.usefixtures("vulkan")
def test_a_second_drag_takes_the_point_over_and_a_replay_is_the_same():
    """Two drags of one point, the first let go as the second starts; then the same shot again from the start."""
    first = Attachment("g", "p@0.10,0.05", "world", path=[(0.1, 0.1, 0.0, 1.05), (0.4, 0.1, 0.2, 1.05)], release=0.5)
    then = Attachment("g", "p@0.10,0.05", "world", path=[(0.5, 0.1, 0.2, 1.05), (0.9, 0.1, -0.1, 1.05)])
    sim = Simulation(hung([*CORNERS, first, then], "unified"))
    try:
        c = sim.solvers["cloth"]

        def shot():
            out = []
            for _ in range(24):
                sim.step()
                out.append(c.positions("g").copy())
            return np.array(out)

        x = shot()
        i = int(np.argmin(np.linalg.norm(x[0] - [0.1, 0.0, 1.05], axis=1)))
        assert abs(x[10][i, 1] - 0.2) < 0.005 and abs(x[23][i, 1] + 0.1) < 0.005
        sim.reset()
        assert np.abs(shot() - x).max() < 1e-6
    finally:
        sim.close()


@pytest.mark.usefixtures("vulkan")
def test_a_springy_pin_stretches_by_the_weight_it_carries():
    from orrunfx.cloth.materials import of_panel

    k = 40.0
    x = run(hung([Attachment("g", "p:2:0", "world", stiffness=k), Attachment("g", "p:2:-1", "world", stiffness=k)], "unified"), 72)
    weight = of_panel(Panel("p", SQ)).areal_density * 0.04 * 9.81
    corners = [int(np.argmin(np.linalg.norm(x[0] - [u, 0.0, 1.2], axis=1))) for u in (0.0, 0.2)]
    drop = 1.2 - x[-1][corners, 2].mean()
    assert drop == pytest.approx(weight / (2 * k), rel=0.15)
