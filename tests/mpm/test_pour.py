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

    return pour(Scene(), b, spacing)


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


def test_an_older_file_keeps_its_sand():
    s = Scene.load("tests/data/scenes/format40-sand-before-pours.orrun")
    assert [(b.name, b.flow, b.shape) for b in s.mpm_bodies] == [("dune", "body", "box"), ("ball", "body", "sphere")]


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

    _, x, _ = pour(e.scene, b, d.cell / 2)
    r = np.hypot(x[:, 0], x[:, 1])
    assert r.min() > 0.08 and r.max() < 0.22  # a ring of sand, open in the middle
    e.step(3)
    assert not e.sim.unstable_solvers()
    with pytest.raises(CommandError):
        e.pour_from_model("nothing")
