# SPDX-License-Identifier: GPL-3.0-or-later
"""What sewing clothes onto a body asks of the cloth solver: pins that slide to their place, and fronts stiffened from behind."""

import numpy as np
import pytest

from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import AnimatedBox, Attachment, Garment, Keyframe, Panel, Scene

pytestmark = pytest.mark.usefixtures("vulkan")


def _scene() -> Scene:
    s = Scene()
    s.settings.cloth_backend = "unified"
    return s


def test_a_pinned_point_slides_to_its_place_while_the_clothes_are_sewn():
    s = _scene()
    s.animated_boxes.append(AnimatedBox("post", (0.05, 0.05, 0.05), [Keyframe(0.0, (0.0, 0.0, 0.5))]))
    p = Panel("p", [(0, 0), (0.2, 0), (0.2, 0.2), (0, 0.2)], position=(0.1, 0.0, 0.5), rotation=(90, 0, 0))
    s.garments.append(Garment("flag", [p], resolution=0.04, sew_time=0.25))
    goal = np.array([0.08, 0.0, 0.15])  # in the post's own frame
    s.attachments.append(Attachment("flag", "p:3:0", "post", slide_to=tuple(goal)))
    s.coupling.append({"source": "anim", "target": "cloth", "mode": "one_way"})
    sim = Simulation(s)
    try:
        c = sim.solvers["cloth"]
        i = c.select("flag", "p:3:0")[0] - c.objects["flag"]["start"]
        goal = goal + (0.0, 0.0, 0.5)
        far = np.linalg.norm(c.positions("flag")[i] - goal)
        assert far > 0.04
        sim.step(3)
        half = np.linalg.norm(c.positions("flag")[i] - goal)
        assert 0.1 * far < half < 0.9 * far  # it is drawn there, not put there at once
        sim.step(9)
        assert np.linalg.norm(c.positions("flag")[i] - goal) < 1e-3
    finally:
        sim.close()


def test_thin_cloth_let_go_falls_at_once():
    """Its bending is damped as a share of its stiffness, next to nothing here: held level along one edge, it is down in a quarter second."""
    s = _scene()
    s.garments.append(Garment("g", [Panel("p", [(0, 0), (0.12, 0), (0.12, 0.1), (0, 0.1)], position=(0.0, 0.0, 1.0), material="cotton")],
                              resolution=0.025, sew_time=0.0))  # fmt: skip
    s.attachments += [Attachment("g", w, "world") for w in ("p:3", "p:0:1", "p:2:3")]
    sim = Simulation(s)
    try:
        sim.step(6)
        assert 1.0 - sim.solvers["cloth"].positions("g")[:, 2].min() > 0.05
    finally:
        sim.close()


def test_interfacing_holds_a_front_out(monkeypatch):
    from orrunfx.solvers import cloth_scene

    monkeypatch.setattr(cloth_scene, "interfaced", lambda g, gm: np.ones(len(gm.vertex_panel), bool))
    s = _scene()
    for name, y, faced in (("plain", 0.0, 0.0), ("faced", 0.5, 0.08)):
        p = Panel("p", [(0, 0), (0.12, 0), (0.12, 0.1), (0, 0.1)], position=(0.0, y, 1.0), material="cotton")
        s.garments.append(Garment(name, [p], resolution=0.025, sew_time=0.0, interfacing=faced))
        s.attachments += [Attachment(name, w, "world") for w in ("p:3", "p:0:1", "p:2:3")]  # an edge held level, as by a button
    sim = Simulation(s)
    try:
        sim.step(24)
        c = sim.solvers["cloth"]
        drop = {n: 1.0 - c.positions(n)[:, 2].min() for n in ("plain", "faced")}
    finally:
        sim.close()
    assert drop["plain"] > 0.06  # held level along one edge, cotton hangs
    assert drop["faced"] < 0.7 * drop["plain"], drop
