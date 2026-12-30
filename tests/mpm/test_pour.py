# SPDX-License-Identifier: GPL-3.0-or-later
"""Sand, snow and mud poured from a shape (MPM Body, Flow inflow): how much comes and when, that it lands, that
what is still to come is never seen, and that a checkpoint carries on the same."""

import numpy as np
import pytest

from orrunfx.scene.scene import MpmBody, MpmDomain, Scene

BOX = {"lo": (-0.1, -0.1, 0.4), "hi": (0.1, 0.1, 0.5)}


def _pour(b, spacing=0.02):
    pytest.importorskip("slangpy")
    from orrunfx.solvers.mpm import pour

    return pour(Scene(), b, spacing)[:3]


def test_a_pour_gives_the_litres_asked_for():
    t, x, v = _pour(MpmBody("p", flow="inflow", lasts=2.0, litres=5.0, **BOX))
    assert abs(len(t) * 0.02**3 * 1e3 - 10.0) < 0.2  # 5 litres a second for 2 s
    assert (np.diff(t) >= 0).all() and t[0] >= 0 and t[-1] <= 2.0
    assert abs((t < 1.0).mean() - 0.5) < 0.02  # steady
    assert (v[:, 2] < 0).all() and x[:, 2].max() < 0.45


def test_a_pour_starts_stops_and_switches_off():
    t, _, _ = _pour(MpmBody("p", flow="inflow", start=0.5, lasts=1.0, **BOX))
    assert 0.5 <= t[0] < 0.6 and 1.4 < t[-1] <= 1.5
    t, _, _ = _pour(MpmBody("p", flow="inflow", lasts=2.0, anim={"on": [[0, 1.0], [24, 0.0]]}, **BOX))
    assert t[-1] <= 1.0 + 1e-6


def test_poured_sand_lands_and_resumes_the_same(vulkan):
    from orrunfx.core import checkpoint as K
    from orrunfx.core.simulation import Simulation

    def make():
        s = Scene()
        s.mpm_domains.append(MpmDomain("dom", (-0.4, -0.4, 0.0), (0.4, 0.4, 0.6), cell=0.05))
        s.mpm_bodies.append(MpmBody("heap", "sand", "cylinder", flow="inflow", lasts=0.4, speed=-1.5, **BOX))
        s.mpm_bodies.append(MpmBody("bed", "sand", "box", (-0.3, -0.3, 0.0), (0.3, 0.3, 0.1)))
        return Simulation(s)

    a = make()
    m = a.solvers["mpm"]
    whole = m.spans["heap"][1] - m.spans["heap"][0]
    seen = []
    for _ in range(3):
        a.step(2)
        i, j = m.ranges["heap"]
        seen.append(j - i)
        x = m.positions()[i:j]
        assert np.isfinite(x).all() and x[:, 2].min() > -0.05 and x[:, 2].max() < 0.5
    assert 0 < seen[0] < seen[1] < seen[2] < whole
    arrays, scalars = K.snapshot(a)
    a.step(6)
    i, j = m.ranges["heap"]
    assert j - i == whole and m.positions()[i:j, 2].mean() < 0.25  # all out, and down
    ref = m.positions().copy()
    b = make()
    K.restore(b, arrays, scalars)
    b.step(6)
    assert np.array_equal(b.solvers["mpm"].positions(), ref)
    assert not a.unstable_solvers()
    st = m.surface_stores()["heap"]
    assert len(st.levels[0]) > 0
    a.close()
    b.close()


def test_sand_still_to_come_has_no_speed(vulkan):
    """Its speed was not a number until the first grain fell (2026-12-30), and water beside it reads that."""
    from orrunfx.core.simulation import Simulation

    s = Scene()
    s.mpm_domains.append(MpmDomain("dom", (-0.4, -0.4, 0.0), (0.4, 0.4, 0.6), cell=0.05))
    s.mpm_bodies.append(MpmBody("heap", "sand", "cylinder", flow="inflow", start=1.0, lasts=0.4, **BOX))
    a = Simulation(s)
    a.step(1)
    assert a.solvers["mpm"].c.max_speed == 0.0
    a.close()


def test_a_pour_is_a_node_that_saves_and_plays_its_keys(tmp_path):
    pytest.importorskip("slangpy")
    from orrunfx.core.commands import Engine

    e = Engine()
    e.create_object("mpm_domain", "box", lo=[-0.4, -0.4, 0.0], hi=[0.4, 0.4, 0.6], cell=0.05)
    e.create_object("mpm_body", "pour", material="mud", flow="inflow", shape="cylinder", lo=[-0.1, -0.1, 0.4], hi=[0.1, 0.1, 0.5],
                    rotation=[0, 90, 0], speed=2.0)
    e.set_keyframe("pour", "on", 0, 1)
    e.set_keyframe("pour", "on", 12, 0)
    b = e.scene.mpm_bodies[0]
    assert b.anim["on"] and b.rotation == (0, 90, 0)
    t, _, v = _pour(b)
    assert t[-1] <= 12 / e.scene.settings.fps + 1e-6 and v[:, 0].min() > 1.9  # its own Z lies along X
    path = tmp_path / "pour.orrun"
    e.scene.save(path)
    assert Scene.load(path).mpm_bodies == e.scene.mpm_bodies


def test_a_body_can_be_any_shape():
    pytest.importorskip("slangpy")
    from orrunfx.solvers.mpm import fill

    b = MpmBody("c", shape="cylinder", rotation=(90, 0, 0), lo=(-0.1, -0.1, 0.0), hi=(0.1, 0.1, 0.4))
    x = fill(Scene(), b, 0.01)
    assert abs(len(x) * 0.01**3 / (np.pi * 0.01 * 0.4) - 1) < 0.05
    assert np.ptp(x[:, 1]) > 0.38 and np.ptp(x[:, 2]) < 0.21  # it lies on its side


def test_a_model_pours(vulkan):
    from orrunfx.core.commands import CommandError, Engine

    e = Engine()
    e.create_node("field_torus", "ring", {"major_radius": 0.15, "minor_radius": 0.04, "center": [0, 0, 0.4]})
    e.pour_from_model("ring", material="sand", name="rain", lasts=0.3)
    b, d = e.scene.mpm_bodies[0], e.scene.mpm_domains[0]
    assert b.shape == "model" and d.lo[2] == 0.0
    from orrunfx.solvers.mpm import pour

    _, x, _, _ = pour(e.scene, b, d.cell / 2)
    r = np.hypot(x[:, 0], x[:, 1])
    assert r.min() > 0.08 and r.max() < 0.22  # a ring of sand, open in the middle
    e.step(3)
    assert not e.sim.unstable_solvers()
    with pytest.raises(CommandError):
        e.pour_from_model("nothing")


def test_a_keyed_pour_turns_and_keeps_its_density():
    """Velocity keyed to another way turns the stream; Speed keyed up and down keeps it as dense, at Amount 0."""
    t, x, v = _pour(MpmBody("p", flow="inflow", lasts=2.0, velocity=(2.0, 0.0, 0.0), litres=3.0, anim={
        "velocity.x": [[0, 2.0], [24, 0.0]], "velocity.y": [[0, 0.0], [24, 2.0]]}, **BOX))
    assert v[t < 0.05, 0].min() > 1.8 and np.abs(v[t > 1.1, 0]).max() < 1e-6 and v[t > 1.1, 1].min() > 1.99
    assert abs(len(t) * 0.02**3 * 1e3 - 6.0) < 0.2
    for keys in ([[0, 4.0], [48, 1.0]], [[0, 0.0], [48, 4.0]]):
        side = {"rotation": (0.0, 90.0, 0.0)}  # out along +x, also where it starts from standing still
        t, x, v = _pour(MpmBody("p", flow="inflow", lasts=2.0, speed=keys[0][1], anim={"speed": [[f, s] for f, s in keys]}, **side, **BOX))
        assert (v[:, 0] >= 0).all() and np.abs(v[:, 2]).max() < 1e-6
        mean = 0.5 * (keys[0][1] + keys[1][1])
        area = len(t) * 0.02**3 / (mean * 2.0)  # what came, over how far the stream ran: its cross section, the same for both
        assert area == pytest.approx(0.2 * 0.2, rel=0.1)


def test_a_moving_pour_takes_its_motion_once():
    move = {"lo.x": [[0, -0.1, "linear"], [48, 5.9, "linear"]], "hi.x": [[0, 0.1, "linear"], [48, 6.1, "linear"]], "speed": [[0, 1.0], [48, 4.0]]}  # 3 m/s
    t, _, v = _pour(MpmBody("p", flow="inflow", lasts=2.0, speed=1.0, inherit=1.0, rotation=(180.0, 0.0, 0.0), anim=move, **BOX))
    assert np.allclose(v[:, 0], 3.0, atol=0.05) and v[t > 1.9, 2].max() < -3.7


def test_a_pour_off_its_whole_surface_goes_out_on_every_side():
    t, x, v = _pour(MpmBody("p", flow="inflow", lasts=1.0, speed=0.0, push_out=1.0, shape="sphere", lo=(-0.1, -0.1, 0.4), hi=(0.1, 0.1, 0.6)))
    out = (x - [0, 0, 0.5]) / np.linalg.norm(x - [0, 0, 0.5], axis=1)[:, None]
    assert len(t) > 1000 and (np.einsum("ij,ij->i", v, out) > 0.8).all() and np.abs(out.mean(0)).max() < 0.05


@pytest.mark.parametrize(("kind", "params", "volume"), [
    ("field_torus", {"major_radius": 0.15, "minor_radius": 0.04, "center": [0, 0, 0.4]}, 2 * np.pi**2 * 0.15 * 0.04**2),
    ("field_box", {"size": [0.4, 0.3, 0.05], "center": [0, 0, 0.5]}, 0.006)])
def test_a_model_is_filled_to_its_own_volume_at_the_usual_cell(kind, params, volume):
    from orrunfx.core.commands import Engine
    from orrunfx.solvers.mpm import fill

    e = Engine()
    e.create_node(kind, "m", params)
    e.pour_from_model("m", use="body", name="b")
    d = e.scene.mpm_domains[0].cell / 2
    assert len(fill(e.scene, e.scene.mpm_bodies[0], d)) * d**3 == pytest.approx(volume, rel=0.02)


def test_two_bodies_with_different_friction_rest_at_different_angles(vulkan):
    from orrunfx.core.simulation import Simulation

    def angle(friction):
        s = Scene()
        s.mpm_domains.append(MpmDomain("d", (-0.6, -0.6, 0), (0.6, 0.6, 0.6), cell=0.03))
        s.mpm_bodies.append(MpmBody("h", "sand", "cylinder", lo=(-0.12, -0.12, 0), hi=(0.12, 0.12, 0.3), friction_angle=friction))
        a = Simulation(s)
        a.step(30)
        x = a.solvers["mpm"].positions()
        a.close()
        return np.degrees(np.arctan2(x[:, 2].max(), np.percentile(np.hypot(x[:, 0], x[:, 1]), 95)))

    assert angle(45.0) > angle(15.0) + 10.0


@pytest.mark.parametrize("material", ["sand", "powder_snow"])  # (snow holds together: what comes in as one lot stays one)
def test_a_falling_stream_has_no_gaps(vulkan, material):
    from orrunfx.core.simulation import Simulation

    s = Scene()
    s.mpm_domains.append(MpmDomain("d", (-0.3, -0.3, 0), (0.3, 0.3, 2.0), cell=0.025))
    s.mpm_bodies.append(MpmBody("p", material, "cylinder", flow="inflow", lasts=2.0, speed=-1.2, lo=(-0.05, -0.05, 1.8), hi=(0.05, 0.05, 1.9)))
    a = Simulation(s)
    a.step(9)
    m = a.solvers["mpm"]
    i, j = m.ranges["p"]
    z = m.positions()[i:j, 2]
    a.close()
    n, _at = np.histogram(z, np.arange(z.min() + 0.02, 1.8, 0.02))
    near = np.array([np.median(n[max(k - 3, 0):k + 4]) for k in range(len(n))])  # (it thins the faster it falls)
    assert z.min() < 1.0 and (n > 0.6 * near).all() and (n < 1.6 * near).all()


@pytest.mark.parametrize("material", ["sand", "powder_snow"])
def test_what_falls_thin_lies_close(vulkan, material):
    """A thin pour closes up where it lands: the heap is about as dense as the material, not as thin as the stream."""
    from scipy.spatial import cKDTree

    from orrunfx.core.simulation import Simulation

    s = Scene()
    s.mpm_domains.append(MpmDomain("d", (-0.3, -0.3, 0), (0.3, 0.3, 0.6), cell=0.04))
    s.mpm_bodies.append(MpmBody("p", material, "box", flow="inflow", lasts=0.6, litres=20.0, speed=-1.5, lo=(-0.12, -0.12, 0.4), hi=(0.12, 0.12, 0.5)))
    a = Simulation(s)
    a.step(32)
    m = a.solvers["mpm"]
    i, j = m.ranges["p"]
    x = m.positions()[i:j]
    a.close()
    x = x[np.hypot(x[:, 0], x[:, 1]) < 0.1]
    near = cKDTree(x).query(x, 5)[0][:, 4]  # the fourth nearest: about 1.0 spacings away in the material at rest
    assert np.median(near) < 1.15 * 0.02
