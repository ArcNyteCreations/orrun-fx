# SPDX-License-Identifier: GPL-3.0-or-later
"""Free hardware the cloth holds, solved in the cloth's own Newton step (solid/rigid.py RideSet, solid.slang "Rigid
pieces solved with the cloth"; docs/plans/hung-hardware.md). References: the pendulum, momentum, the piece's weight."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.scene.scene import AnimatedBox, Attachment, Garment, Hardware, Keyframe, Panel, Scene, Settings, Strap

G = 9.81
pytestmark = pytest.mark.usefixtures("vulkan")


def scene(material="brass", direction=(1.0, 0, 0), held=True, length=0.15) -> Scene:
    """A leather strap from (0, 0, 1) along ``direction`` with a buckle held on its far end."""
    s = Scene(settings=Settings(device="cpu", cloth_backend="unified"))
    d = np.asarray(direction, float)
    end, at = np.array([0, 0, 1.0]) + length * d, np.array([0, 0, 1.0]) + (length + 0.022) * d
    half = np.where(np.abs(d) > 0.5, 0.02, np.array([0.02, 0.015, 0.004]))
    s.straps.append(Strap("strap", (0, 0, 1.0), tuple(end), width=0.025, across=(0, 1, 0), material="leather", resolution=0.0125))
    s.hardware.append(Hardware("buckle", tuple(at), tuple(half), material=material))
    s.attachments.append(Attachment("strap", "end", "buckle"))
    if held:
        s.attachments.append(Attachment("strap", "start", "world"))
    return s


@pytest.fixture
def run():
    from orrunfx.core.simulation import Simulation

    sims = []

    def make(s):
        sims.append(Simulation(s))
        c = sims[-1].solvers["cloth"]
        assert type(c).__name__ == "UnifiedClothSolver"
        return sims[-1], c

    yield make
    for sim in sims:
        sim.close()


def body(c):
    b = c.body_of["buckle"]
    q, qd = c.state_0.body_q.numpy()[b].astype(float), c.state_0.body_qd.numpy()[b].astype(float)
    return q, qd, float(c.model.body_mass.numpy()[b]), c.model.body_inertia.numpy()[b].reshape(3, 3).astype(float)


def energy(c) -> float:
    """Kinetic and height energy of strap and buckle [J] (leaves out the strap's own bending and stretch)."""
    from orrunfx.solid.model import quat_matrix

    q, qd, m, inertia = body(c)
    w = quat_matrix(q[3:]).T @ qd[3:]
    pm = c.model.particle_mass.numpy().astype(float)
    x, v = c.state_0.particle_q.numpy().astype(float), c.state_0.particle_qd.numpy().astype(float)
    return float(0.5 * m * qd[:3] @ qd[:3] + 0.5 * w @ inertia @ w + m * G * q[2]
                 + 0.5 * (pm[:, None] * v * v).sum() + G * (pm * x[:, 2]).sum())


@pytest.mark.parametrize("material", ["brass", "plastic"])
def test_a_buckle_let_go_level_swings_as_a_pendulum(run, material):
    """Released level, a pendulum's strap pulls 3 m g at the bottom at most (point mass; the buckle's turn and the
    strap's own weight shift it a little), whatever the mass; and the swing never gains energy. Solved in turn with
    the cloth, the strap read 22 (brass) and 148 (plastic) times the buckle's weight."""
    sim, c = run(scene(material))
    start = energy(c)
    m = body(c)[2]
    pull, e = [], []
    for _ in range(9):
        sim.step(1)
        pull.append(c.strap_tension("strap") / (m * G))
        e.append((energy(c) - start) / (m * G * 0.172))
        assert c.attachment_error() < 1e-4
    assert body(c)[0][0] < 0.0  # past the bottom and up the other side
    assert 1.5 < max(pull) < 4.0, pull
    assert max(e) < 0.01, e


@pytest.mark.parametrize("material", ["brass", "plastic"])
def test_a_hanging_buckle_pulls_its_strap_with_its_weight(run, material):
    sim, c = run(scene(material, (0, 0, -1.0)))
    pull = []
    for k in range(12):
        sim.step(1)
        if k >= 6:
            pull.append(c.strap_tension("strap"))
    weight = body(c)[2] * G
    strap = float(c.model.particle_mass.numpy().sum()) * G
    assert weight * 0.9 < np.mean(pull) < (weight + strap) * 1.1
    assert np.linalg.norm(body(c)[1][:3]) < 0.01


def test_strap_and_buckle_keep_their_momentum(run):
    """Nothing holds the pair and nothing pulls on it: thrown and spinning, its momentum stays what it was."""
    s = scene("steel", held=False)
    s.settings.gravity = (0.0, 0.0, 0.0)
    sim, c = run(s)
    b = c.rigid.bodies[0]
    b.v[:], b.w[:] = (0.3, 0.2, -0.4), (2.0, 1.0, 3.0)
    v = (b.v + np.cross(b.w, c.core.positions() - b.centre())).astype(np.float32)  # the strap turns with it at first
    c.core.write_state(None, v)
    p0 = b.mass * b.v + (c.model.particle_mass.numpy()[:, None] * v).sum(0)
    c.core.set_drag(np.zeros(c.core.m.n, np.float32))

    def momentum():
        _, qd, m, _ = body(c)
        pm = c.model.particle_mass.numpy().astype(float)
        return m * qd[:3] + (pm[:, None] * c.state_0.particle_qd.numpy()).sum(0)

    sim.step(4)
    # what the linear solve leaves over at float precision acts as a stray force: a thousandth of the buckle's weight
    stray = np.abs(momentum() - p0).max() / (4 / 24.0)
    assert stray < 3e-3 * b.mass * G
    away = np.linalg.norm(c.state_0.particle_qd.numpy() - v, axis=1).max()
    assert away > 0.1  # and it did not just coast: the strap was swung round by the buckle


def test_layers_pressed_to_a_hair_still_move_on_together(run):
    """A strap and a sheet 20 um apart, thrown sideways through each other's plane at 2 m/s: both set
    off at once and never cross. Held back to a share of the gap in every direction, as OGC's ball does, both froze
    in mid-air while the body the strap was riveted to moved off (the cloth gate's torso turning back at 1.3 s)."""
    from orrunfx.solid.checks import crossings

    s = scene("steel", held=False)
    s.settings.gravity = (0.0, 0.0, 0.0)
    outline = [(0.0, 0.0), (0.08, 0.0), (0.08, 0.08), (0.0, 0.08)]
    s.garments.append(Garment("sheet", [Panel("p", outline, position=(0.03, -0.04, 0.9), material="cotton")], resolution=0.013,
                              sew_time=0.0))  # fmt: skip
    sim, c = run(s)
    x = c.core.positions().copy()
    o = c.objects["sheet"]
    sheet = np.arange(o["start"], o["start"] + o["count"])
    strap = np.arange(c.objects["strap"]["start"], c.objects["strap"]["start"] + c.objects["strap"]["count"])
    x[sheet, 2] = x[strap, 2].mean() - 20e-6
    v = np.tile(np.array([0.0, 0.0, -2.0], np.float32), (len(x), 1))
    c.core.write_state(x, v)
    c.rigid.bodies[0].v[:] = v[0]
    c.core.set_drag(np.zeros(c.core.m.n, np.float32))
    h = 1 / 24 / c.substeps
    c.step(h)
    moved = (c.core.positions() - x)[:, 2]
    assert moved[sheet].mean() < -0.5 * 2.0 * h and moved[strap].mean() < -0.5 * 2.0 * h
    for _ in range(c.substeps - 1):
        c.step(h)
        assert crossings(c.core.positions(), c.core.m.tri) == 0


def test_a_hung_buckle_swings_into_a_body_and_stops_on_it(run):
    from orrunfx.solid.model import quat_matrix

    s = scene("brass")
    s.animated_boxes.append(AnimatedBox("post", (0.02, 0.1, 0.3), [Keyframe(0.0, (0.0, 0.0, 0.68))]))
    s.coupling.append({"source": "anim", "target": "cloth", "mode": "one_way"})
    sim, c = run(s)
    for _ in range(12):
        sim.step(1)
        q = body(c)[0]
        corners = c.rigid.bodies[0].samples @ quat_matrix(q[3:]).T + q[:3]
        inside = np.minimum(0.02 - np.abs(corners[:, 0]), 0.98 - corners[:, 2])
        assert inside.max() < 1e-3  # no corner more than 1 mm into the post
    assert body(c)[0][0] > 0.0  # it never came out of the far side


def test_same_run_twice_and_from_a_checkpoint(run):
    from orrunfx.core import checkpoint

    a, ca = run(scene("plastic"))
    a.step(2)
    arrays, scalars = checkpoint.snapshot(a)
    arrays = {k: np.array(v) for k, v in arrays.items()}
    a.step(2)
    b, cb = run(scene("plastic"))
    checkpoint.resume(b, arrays, scalars)
    b.step(2)
    assert np.array_equal(ca.positions(), cb.positions())
    assert np.array_equal(body(ca)[0], body(cb)[0]) and np.array_equal(body(ca)[1], body(cb)[1])
