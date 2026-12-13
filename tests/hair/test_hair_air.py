# SPDX-License-Identifier: GPL-3.0-or-later
"""Hair H7b: hair in moving air. Real air drag from each fibre's thickness, and a gas solver's moving air
(smoke, blasts, wind in a gas domain) sampled at every fibre point, on the shot's shared clock."""

import numpy as np
import pytest
from scipy.optimize import brentq

from orrunfx.core.commands import Engine
from orrunfx.hair import Strands
from orrunfx.hair.kinds import KINDS
from orrunfx.hair.solver import (
    AIR_DENSITY,
    AIR_VISCOSITY,
    PLATE_CD,
    FibreParams,
    FibreSolver,
)


def _straight(kind: str, S: int = 3, n: int = 9, length: float = 0.02, normal=(0.0, 0.0, 1.0)) -> Strands:
    P = np.zeros((S, n, 3))
    P[:, :, 0] = np.linspace(0.0, length, n)
    P[:, :, 1] = np.arange(S)[:, None] * 0.05
    r = KINDS[kind].radius_root
    N = np.zeros_like(P)
    N[:, :] = normal
    return Strands(P.reshape(-1, 3).astype(np.float32), np.full(S, n, np.int32), np.full(S * n, r, np.float32),
                   N.reshape(-1, 3).astype(np.float32), np.array([kind] * S), np.full((S, 3), -1, np.int32),
                   np.zeros((S, 3), np.float32), np.arange(S, dtype=np.int64))


def _terminal(kind: str, face_on: bool = False) -> float:
    """Speed where real air drag on a broadside cylinder (White's Cd = 1 + 10 Re^-2/3) balances gravity, plus a
    flat plate's drag (Cd 1.2) on a vane falling face-on."""
    k = KINDS[kind]
    d = 2 * k.radius_root
    plate = 0.5 * AIR_DENSITY * PLATE_CD * k.width / (k.density * np.pi * k.radius_root**2) if face_on else 0.0

    def f(v):
        cd = 1 + 10 * (v * d / AIR_VISCOSITY) ** (-2 / 3)
        return 2 * AIR_DENSITY * cd * v * v / (np.pi * k.density * d) + plate * v * v - 9.81

    return brentq(f, 1e-4, 100.0)


@pytest.mark.parametrize("kind", ["hair", "fur", "whisker"])
def test_a_falling_fibre_settles_at_its_real_terminal_speed(kind):
    """Gate: a free fibre falling broadside reaches the speed real air drag allows, within 1%. A human hair
    drifts down at about half a metre a second; a stiff whisker falls faster. (Bending is turned down: a straight
    fibre falling broadside never bends, and a fibre with no root at all leaves the float32 banded solve badly
    conditioned in its free drift, which never happens to rooted hair.)"""
    st = _straight(kind)
    s = FibreSolver(st, FibreParams(air=1.0, drag=0.0, hold=0.0, damping=0.0, substeps=8, youngs_scale=1e-3),
                    device="cpu")
    m = s.mass.numpy()
    m[m == 0] = m[m > 0].min()  # let the roots go: the whole fibre falls freely
    s.mass.assign(m)
    for _ in range(48):
        s.step(1 / 24)
    v = -s.velocities()[..., 2].mean()
    assert v == pytest.approx(_terminal(kind), rel=0.01)
    assert np.abs(s.velocities()[..., :2]).max() < 1e-3 * v  # broadside: it falls straight down


@pytest.mark.parametrize("face_on", [True, False])
def test_a_feather_falls_slowly_face_on_and_fast_edge_on(face_on):
    """Gate: a feather's vane is a flat plate. Falling face-on it settles at the plate's terminal speed (within 1%,
    a fraction of its rachis alone); edge-on only the rachis drags. The vane's normal is rebuilt from the fibre's
    shape each substep, so this holds however the feather turns."""
    k = KINDS["feather"]
    st = _straight("feather", normal=(0.0, 0.0, 1.0) if face_on else (0.0, 1.0, 0.0))
    s = FibreSolver(st, FibreParams(air=1.0, drag=0.0, hold=0.0, damping=0.0, substeps=8, youngs_scale=1e-3),
                    device="cpu")
    seg = 0.02 / 8
    length = np.tile(np.r_[seg / 2, np.full(7, seg), seg / 2], 3)
    m = k.density * np.pi * k.radius_root**2 * length  # free every point, each with its true mass
    s.mass.assign(m.astype(np.float32))
    s._vane.assign((0.5 * AIR_DENSITY * PLATE_CD * k.width * length / m).astype(np.float32) * face_on)
    for _ in range(48):
        s.step(1 / 24)
    v = -s.velocities()[..., 2].mean()
    assert v == pytest.approx(_terminal("feather", face_on), rel=0.01)
    if face_on:
        assert v < 0.3 * _terminal("feather")  # the vane slows it to about a quarter


def test_air_off_is_the_old_solver():
    st = _straight("hair")
    a = FibreSolver(st, FibreParams(wind=(2.0, 0, 0)), device="cpu")
    b = FibreSolver(st, FibreParams(wind=(2.0, 0, 0), air=0.0), device="cpu")
    for _ in range(6):
        a.step(1 / 24)
        b.step(1 / 24)
    assert np.array_equal(a.points(), b.points())


# -- in a shot, on the shared clock -----------------------------------------------------------------------
def _solver(e: Engine, kind: str) -> str:
    from orrunfx.core.nodegraph import Graph

    return Graph(e.scene.graph).solver_node(kind)


def _shot(gas: bool = True, jet: bool = True, wind=(0.0, 0.0, 0.0), count: int = 120) -> Engine:
    e = Engine()
    e.create_node("sphere_mesh", "body", {"radius": 0.1, "rows": 24, "columns": 48, "center": [0, 0, 1.0]})
    e.create_node("hair_roots", "roots", {"count": count, "seed": 1})
    e.create_node("groom_fibres", "groom", {"kind": "hair", "length": 0.15})
    for a in [("body", "geometry", "roots", "skin"), ("roots", "roots", "groom", "roots"),
              ("body", "geometry", "groom", "skin")]:
        e.connect(*a)
    e.create_node("hair_object", "mane", {"wind": list(wind)})
    e.connect("groom", "fibres", "mane", "fibres")
    e.connect("body", "geometry", "mane", "body")
    if gas:
        e.create_node("gas_domain", "air", {"lo": [-0.6, -0.4, 0.5], "hi": [0.6, 0.4, 1.5], "voxel_size": 0.05,
                                             "sides": "open"})
        e.set_coupling("gas", "hair", "field")
        e.connect("air", "objects", _solver(e, "gas"), "objects")
        if jet:  # a fan on the left blowing right through the groom
            e.create_node("gas_source", "fan", {"center": [-0.45, 0, 1.0], "size": [0.12, 0.12, 0.12],
                                                "velocity": [6.0, 0, 0], "temperature": 0.0, "density": 1.0})
            e.connect("fan", "objects", _solver(e, "gas"), "objects")
    else:
        e._edit("hair solver", lambda g: e._ensure_solver(g, "hair"))
    e.connect("mane", "objects", _solver(e, "hair"), "objects")
    return e


def _points(e: Engine) -> np.ndarray:
    return e.sim.solvers["hair"].points("mane")


def test_gas_wind_blows_exactly_like_still_air_wind():
    """A gas domain's own wind (no smoke anywhere) reaches every fibre point as the same air as the Hair Object's
    still-air wind: the two shots match exactly."""
    a = _shot(jet=False)
    a.set_node_param("air", "wind", [3.0, 0.0, 0.0])
    b = _shot(gas=False, wind=(3.0, 0.0, 0.0))
    a.step(6)
    b.step(6)
    assert np.array_equal(_points(a), _points(b))
    assert a.get_scene_stats()["hair"]["objects"]["mane"]["air"]
    from orrunfx.app.worker import snapshot

    seg, rgb = snapshot(a).hair["mane"]  # what the viewport draws
    assert seg.shape == (120 * 16 * 2, 3) and rgb.shape == (120 * 16, 3)


def test_a_fan_blows_the_hair_downstream():
    """Gate: a gas source pushing air at 6 m/s through the groom combs the fibres facing it downstream; with the
    same gas domain and no fan the hair hangs as in still air."""
    still = _shot(jet=False)
    fan = _shot()
    still.step(8)
    fan.step(8)
    S, F = _points(still), _points(fan)
    rest = S[:, -1] - S[:, 0]
    blown = F[:, -1] - F[:, 0]
    upwind = S[:, 0, 0] < -0.03  # fibres on the side facing the fan
    gain = blown[upwind, 0].mean() - rest[upwind, 0].mean()
    assert gain > 0.05  # tips move 5 cm or more downstream (fibres are 15 cm)
    assert np.abs(blown[:, 2]).max() < 0.16 and np.isfinite(F).all()


def test_hair_keeps_the_other_solvers_handover_rate():
    """Adding hair to a shot never changes how often the other solvers hand over; the hair steps its own
    substeps per frame, spread evenly over those handovers."""
    e = _shot(gas=False)
    e.create_node("rigid_box", "crate", {"position": [0.6, 0.0, 0.3]})
    e._edit("rigid solver", lambda g: e._ensure_solver(g, "rigid"))
    e.connect("crate", "objects", _solver(e, "rigid"), "objects")
    e.step(1)
    hair = e.sim.solvers["hair"]
    assert e.sim.scheduler.sync_steps == e.sim.solvers["rigid"].substeps
    assert hair.substeps == e.sim.solvers["rigid"].substeps
    assert hair._every(1.0 / (24 * hair.substeps)) * 8 == hair.substeps  # 8 hair steps a frame


def test_scene_file_keeps_settings_not_fibres(tmp_path):
    """The groom is cooked data: a saved shot holds the Hair Object's settings only, and reopening it cooks the
    groom again so the simulation builds."""
    from orrunfx.hair import cooked

    e = _shot(gas=False)
    path = tmp_path / "hair.orrun"
    e.save_scene(str(path))
    import json

    saved = json.loads(path.read_text())["hair"]
    assert [h["name"] for h in saved] == ["mane"] and "fibres" not in saved[0]
    assert path.stat().st_size < 200_000
    cooked._GROOMS.clear()
    f = Engine()
    f.load_scene(str(path))
    f.step(1)
    assert f.sim.solvers["hair"].points("mane").shape[0] == 120


def test_far_from_the_origin_hair_moves_as_at_the_origin():
    """Scale: a groom a kilometre from the world origin (a creature across a town) simulates like the same groom
    at the origin, up to float32's storage step there; each fibre is solved around its own root."""
    st = _straight("hair", S=4, n=12, length=0.1)
    far = Strands(st.points + np.float32([1000.0, -1000.0, 200.0]), st.counts, st.width, st.normal, st.kind,
                  st.root_tri, st.root_uvw, st.ids)
    p = FibreParams(hold=0.2, air=1.0, drag=0.0, wind=(0.0, 2.0, 0.0))
    a, b = FibreSolver(st, p, device="cpu"), FibreSolver(far, p, device="cpu")
    for _ in range(24):
        a.step(1 / 24)
        b.step(1 / 24)
    d = b.points() - np.array([1000.0, -1000.0, 200.0]) - a.points()
    assert np.abs(d).max() < 5e-4  # float32 holds 1 km to ~0.1 mm
    assert np.abs(a.points()[:, -1] - st.grid()[:, -1]).max() > 0.01  # and the wind really moved it
