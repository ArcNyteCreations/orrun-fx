# SPDX-License-Identifier: GPL-3.0-or-later
"""Bolts through metal sheets (solvers/metal_bolts.py): into the world, a solid or another sheet, holding and breaking at their load."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import AnimatedBox, Joint, Keyframe, MetalSheet, RigidBox, Scene
from orrunfx.solvers.metal_bolts import plan

G = 9.81
PLATE = 0.2 * 0.2 * 0.003 * 7850.0 * G  # N, what a plate below weighs


def _plate(s: Scene, name: str, z: float, **more) -> None:
    s.metal_sheets.append(MetalSheet(name, position=(0, 0, z), size=(0.2, 0.2), thickness=0.003, **{"welded": "none", "resolution": 0.05, **more}))


def _corners(s: Scene, a: str, b: str, z: float, force: float) -> None:
    for i, (x, y) in enumerate(((-0.1, -0.1), (0.1, -0.1), (-0.1, 0.1), (0.1, 0.1))):
        s.joints.append(Joint(f"{a}{i}", a, b, "bolt", point=(x, y, z), break_force=force))


def _fallen(sim: Simulation, name: str) -> float:
    m = sim.solvers["metal"]
    return float(m.start_x[m._points(name), 2].mean() - m.positions(name)[:, 2].mean())


@pytest.mark.usefixtures("vulkan")
@pytest.mark.parametrize("share, holds", [(0.0, True), (1.5, True), (0.6, False)])
def test_bolts_to_the_world_hold_a_plate_up_to_their_load(share, holds):
    s = Scene()
    _plate(s, "plate", 1.0)
    _corners(s, "plate", "world", 1.0, share * PLATE / 4)
    sim = Simulation(s)
    sim.step(6)
    got = sim.solvers["metal"].bolt_state()
    assert sum(j["broken"] for j in got.values()) == (0 if holds else 4)
    assert (_fallen(sim, "plate") < 0.002) == holds


@pytest.mark.usefixtures("vulkan")
@pytest.mark.parametrize("share, holds", [(0.0, True), (1.4, True), (0.6, False)])
def test_a_loose_block_hangs_from_a_plate_by_its_bolts(share, holds):
    """The block's whole weight goes through the bolts: 9.6 kg under a welded plate."""
    s = Scene()
    _plate(s, "plate", 1.0, welded="all")
    s.rigid_boxes.append(RigidBox("block", position=(0, 0, 0.94), half_extents=(0.04, 0.04, 0.0585), density=6400.0))
    weight = 0.08 * 0.08 * 0.117 * 6400.0 * G
    s.joints.append(Joint("hung", "plate", "block", "bolt", point=(0, 0, 1.0), break_force=share * weight))
    sim = Simulation(s)
    sim.step(6)
    z = sim.solvers["rigid"].body_transforms()[0, 2]
    assert sim.solvers["metal"].bolt_state()["hung"] == {"bonds": 1, "broken": int(not holds)}
    assert z == pytest.approx(0.94, abs=0.002) if holds else z < 0.8


@pytest.mark.usefixtures("vulkan")
@pytest.mark.parametrize("share, holds", [(0.0, True), (1.5, True), (0.6, False)])
def test_a_plate_hangs_from_another_by_its_bolts(share, holds):
    s = Scene()
    _plate(s, "top", 1.0, welded="all")
    _plate(s, "low", 0.997)
    _corners(s, "low", "top", 0.9985, share * PLATE / 4)
    sim = Simulation(s)
    sim.step(6)
    assert sum(j["broken"] for j in sim.solvers["metal"].bolt_state().values()) == (0 if holds else 4)
    assert (_fallen(sim, "low") < 0.002) == holds


@pytest.mark.usefixtures("vulkan")
def test_a_plate_and_the_block_it_is_bolted_to_fly_as_one():
    s = Scene()
    _plate(s, "plate", 2.0, velocity=(1.0, 0.0, 0.0))
    s.rigid_boxes.append(RigidBox("block", position=(0, 0, 1.9475), half_extents=(0.1, 0.1, 0.05), density=500.0, velocity=(1.0, 0.0, 0.0)))
    _corners(s, "plate", "block", 2.0, 0.0)
    sim = Simulation(s)
    sim.step(6)
    x = sim.solvers["metal"].positions("plate").mean(0)
    b = sim.solvers["rigid"].body_transforms()[0]
    t = 6 / 24
    assert b[:3] == pytest.approx([t, 0.0, 1.9475 - 0.5 * G * t * t], abs=0.015)  # (steps of 5 ms fall a little further)
    assert x - b[:3] == pytest.approx([0.0, 0.0, 0.0525], abs=0.002)
    assert abs(b[6]) == pytest.approx(1.0, abs=1e-3)  # it does not turn


@pytest.mark.usefixtures("vulkan")
@pytest.mark.slow
def test_an_animated_box_carries_what_is_bolted_to_it_and_lifts_what_lies_on_it():
    s = Scene()
    s.settings.fps = 24
    s.animated_boxes.append(AnimatedBox("arm", half_extents=(0.2, 0.2, 0.05), keys=[Keyframe(0.0, (0, 0, 1.0)), Keyframe(0.5, (0, 0, 1.25))]))
    _plate(s, "tied", 1.0515 + 0.0005)
    _corners(s, "tied", "arm", 1.052, 0.0)
    sim = Simulation(s)
    sim.step(12)
    assert -_fallen(sim, "tied") == pytest.approx(0.25, abs=0.003)
    s.joints.clear()
    sim = Simulation(s)
    sim.step(12)
    assert -_fallen(sim, "tied") == pytest.approx(0.25, abs=0.01)


def test_which_points_a_bolt_holds():
    side = np.linspace(-0.1, 0.1, 5)
    grid = np.stack([*(a.ravel() for a in np.meshgrid(side, side)), np.zeros(25)], 1)
    s = Scene()
    for n in ("a", "b"):
        _plate(s, n, 0.0)
    s.rigid_boxes += [RigidBox("rib", (0, 0, -0.05), (0.2, 0.02, 0.048)), RigidBox("nut", (1, 0, 0), (0.1,) * 3)]
    pts, thick, wide = {"a": grid + [0, 0, 0.003], "b": grid}, {"a": 0.003, "b": 0.003}, {"a": 0.05, "b": 0.05}
    s.joints = [Joint("one+b", "a", "b", "bolt", point=(0, 0, 0), break_force=100.0), Joint("one+rib", "a", "rib", "bolt", point=(0, 0, 0), break_force=100.0)]
    (one,) = plan(s, pts, thick, wide)  # two joints, one bolt through both plates into the rib
    assert one.body == "rib" and not one.still and one.limit == 100.0 and {k: v.tolist() for k, v in one.points.items()} == {"a": [12], "b": [12]}
    s.joints.append(Joint("rib", "rib", "world", "fixed", point=(0, 0, -0.05)))
    assert plan(s, pts, thick, wide)[0].still
    s.joints = [Joint("wide", "a", "world", "bolt", point=(0, 0, 0), diameter=0.051)]
    assert len(plan(s, pts, thick, wide)[0].points["a"]) == 5
    s.joints = [Joint("row", "b", "rib", "bolt", fasteners=3)]  # no point: along where they meet
    assert sorted(x for b in plan(s, pts, thick, wide) for x in grid[b.points["b"], 0]) == pytest.approx([-0.05, 0.0, 0.05])
    for bad, why in ((Joint("j", "a", "world", "bolt"), "give it the point"), (Joint("j", "a", "world", "hinge", point=(0, 0, 0)), "bolt or a nail"),
                     (Joint("j", "a", "world", "bolt", point=(0, 0, 1)), "from the sheet"), (Joint("j", "a", "nobody", "bolt", point=(0, 0, 0)), "nobody"),
                     (Joint("j", "a", "nut", "bolt"), "do not touch")):
        s.joints = [bad]
        with pytest.raises(ValueError, match=why):
            plan(s, pts, thick, wide)


@pytest.mark.usefixtures("vulkan")
def test_a_plate_bolted_where_another_is_welded_hangs_on_that_weld():
    """The bolts take hold beside a weld that can let go, and fall with the plate when it does."""
    for strength, holds in ((1e5, True), (5.0, False)):
        s = Scene()
        _plate(s, "top", 1.0, welded="all", weld_strength=strength, resolution=0.025)
        _plate(s, "low", 0.997)
        _corners(s, "low", "top", 0.9985, 0.0)
        sim = Simulation(s)
        sim.step(6)
        assert (_fallen(sim, "low") < 0.01) == holds
        assert (sim.solvers["metal"].welds_broken() == 0) == holds
