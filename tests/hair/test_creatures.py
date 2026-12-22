# SPDX-License-Identifier: GPL-3.0-or-later
"""Hair H6a: fibres that move on their own. Raising (piloerection) and curling change the rest shape, and the
Fibre Solver (version 2) gets the fibres there by physics; ribbon normals turn with the fibres."""

from pathlib import Path

import numpy as np
import pytest

from orrunfx.core.commands import Engine
from orrunfx.hair import KINDS, Strands
from orrunfx.hair.actuate import curl_fibres, elevation, raise_fibres, turning
from orrunfx.hair.nodes import _SIM_CACHE

OLD = Path(__file__).resolve().parents[1] / "data" / "scenes" / "format2-hair-sim-v1.orrun"


def _engine(kind, count, sim):
    e = Engine()
    e.create_node("sphere_mesh", "body", {"radius": 0.1, "rows": 24, "columns": 48, "center": [0, 0, 1.0]})
    e.create_node("hair_roots", "roots", {"count": count, "seed": 1})
    e.create_node("groom_fibres", "groom", {"kind": kind})
    for a in [("body", "geometry", "roots", "skin"), ("roots", "roots", "groom", "roots"),
              ("body", "geometry", "groom", "skin")]:
        e.connect(*a)
    e.create_node("hair_sim", "sim", sim)
    e.connect("groom", "fibres", "sim", "fibres")
    e.connect("body", "geometry", "sim", "body")
    return e


def _whole_elevation(P, skin_n):
    d = P[:, -1] - P[:, 0]
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return np.degrees(np.arcsin(np.sum(d * skin_n, 1)))


def _straight(S=4, n=21, length=0.2):
    P = np.zeros((S, n, 3))
    P[:, :, 0] = np.linspace(0, length, n)
    N = np.zeros((S, n, 3))
    N[:, :, 2] = 1.0
    return P, N


def test_curl_makes_an_arc_of_the_asked_curvature():
    P, N = _straight()
    Q, M = curl_fibres(P, N, [5.0, 10.0, 20.0, -10.0], [0.0, 0.0, 90.0, 0.0])
    k = turning(Q)
    assert np.allclose(k[:3], [[5.0], [10.0], [20.0]], rtol=1e-3)
    assert np.allclose(k[3], 10.0, rtol=1e-3)  # negative curls the other way, same amount
    seg = np.linalg.norm(Q[:, 1:] - Q[:, :-1], axis=2)
    assert np.allclose(seg, 0.01)  # lengths kept
    assert Q[0, -1, 2] > 0 and Q[3, -1, 2] < 0 and abs(Q[2, -1, 2]) < 1e-9  # away, toward, sideways
    assert np.allclose(np.sum(M * (np.roll(Q, -1, 1) - Q)[:, :, :], 2)[:, :-1], 0.0, atol=1e-9)  # normals square


def test_raise_turns_to_the_erect_angle_about_the_follicle():
    P, N = _straight(S=3, n=5, length=0.07)
    skin = np.tile([0.0, 0.0, 1.0], (3, 1))
    Q, _ = raise_fibres(P, N, skin, ["quill", "quill", "tendril"], [1.0, 0.5, 1.0])
    e = elevation(Q, skin)
    assert e[0] == pytest.approx(KINDS["quill"].erect) and e[1] == pytest.approx(KINDS["quill"].erect / 2)
    assert e[2] == pytest.approx(0.0)  # a tendril cannot rise (it curls instead)
    assert np.allclose(Q[:, 0], P[:, 0])  # turned about the root


def test_raised_quills_stand_up_by_physics():
    """Gate: a raised quill reaches its target within 2 degrees, under gravity."""
    e = _engine("quill", 200, {"raise": 1.0})
    P = Strands.from_geometry(e.geometry("sim", frame=36)).grid()
    state = _SIM_CACHE["sim"]
    skin_n = state.skin_n
    assert np.abs(elevation(P, skin_n) - KINDS["quill"].erect).max() < 1e-3  # the hinge itself
    target = _whole_elevation(state.solver._rest_P, skin_n)
    assert np.abs(_whole_elevation(P, skin_n) - target).max() < 2.0  # the whole quill, after it has swung up
    assert target.mean() > 75.0


def test_tendrils_curl_to_the_asked_curvature():
    """Gate: a tendril asked to curl reaches its target curvature within 10% (no gravity: 5e4 Pa tendrils
    cannot hold their own weight in air, like a real octopus arm)."""
    e = _engine("tendril", 60, {"curl": 10.0, "gravity": [0.0, 0.0, 0.0]})
    groom = turning(Strands.from_geometry(e.geometry("groom")).grid()).mean()
    P = Strands.from_geometry(e.geometry("sim", frame=72)).grid()
    target = turning(_SIM_CACHE["sim"].solver._rest_P).mean()
    assert target > 3 * groom
    assert abs(turning(P).mean() - target) / target < 0.10


def test_feather_vanes_stay_flat_while_the_fibres_move():
    """Gate: vanes stay within 5 degrees of flat: the vane turns with the rachis and stays square to it."""
    e = _engine("feather", 100, {"wind": [4.0, 0.0, 0.0], "raise": 0.5})
    g0 = Strands.from_geometry(e.geometry("groom"))
    st = Strands.from_geometry(e.geometry("sim", frame=24))
    T = st.tangents()
    assert np.abs(np.sum(st.normal * T, 1)).max() < np.sin(np.radians(5.0))
    # along each feather the vane does not twist against its root (minimal-twist transport)
    N = st.normal.reshape(len(st), -1, 3)
    N0 = g0.normal.reshape(len(g0), -1, 3)
    twist = np.sum(N[:, 1:] * N[:, :-1], 2) - np.sum(N0[:, 1:] * N0[:, :-1], 2)
    assert np.abs(twist).max() < 1 - np.cos(np.radians(5.0))


def test_animated_raise_keeps_the_simulation_going():
    e = _engine("quill", 60, {})
    e.set_keyframes("sim", "raise", [[0, 0.0, "linear"], [24, 1.0, "linear"]])
    el, solvers = [], set()
    for f in range(1, 25, 4):
        P = Strands.from_geometry(e.geometry("sim", frame=f)).grid()
        el.append(elevation(P, _SIM_CACHE["sim"].skin_n).mean())
        solvers.add(id(_SIM_CACHE["sim"].solver))
    assert len(solvers) == 1  # one simulation all the way, not restarted per frame
    assert np.all(np.diff(el) > 0)


def test_old_fibre_solver_keeps_version_one():
    e = Engine()
    out = e.load_scene(str(OLD))
    assert out["outdated_nodes"] == ["sim"]
    g = Strands.from_geometry(e.geometry("sim", frame=3))
    g0 = Strands.from_geometry(e.geometry("groom"))
    assert np.array_equal(g.normal, g0.normal)  # version 1 never turned normals
    e.upgrade_node("sim")
    node = e.get_node("sim")
    assert node["version"] == 4 and node["params"]["sleep"] is True and node["params"]["raise"] == 0.0 and node["params"]["curl"] == 0.0
