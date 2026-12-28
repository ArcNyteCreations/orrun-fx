# SPDX-License-Identifier: GPL-3.0-or-later
"""Thin metal parts modeled with fields bend as shells on their own mid-surface (docs/FIELD_MODELING.md, F3c)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from orrunfx.core.commands import Engine

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
from test_field_f3 import _sword  # noqa: E402


def _lifted_sword(e: Engine, material: str = "spring_steel") -> None:
    _sword(e)
    e.set_node_param("steel", "material", material)
    e.create_node("field_transform", "lifted", {"translate": [0, 0, 1.0]})
    e.connect("sword", "field", "lifted", "field")
    e.field_to_physical("lifted", prefix="sword_", resolution=200, pieces=4)


def test_a_spring_steel_blade_is_as_stiff_as_beam_theory_says():
    """Held at the tang with gravity turned sideways, the blade (0.68 m free, 6 mm thick, E 205 GPa) sags 3.4 mm by beam
    theory, a tenth less as a plate, and as much less again on triangles this coarse: the clamp reaches one triangle in.
    Before many small steps it swung 0.15 to 0.68 m."""
    e = Engine()
    _lifted_sword(e)
    e.scene.breakables, e.scene.joints = [], []
    e.set_settings(gravity=[0, -9.81, 0])
    sh = e.scene.metal_sheets[0]
    P = np.asarray(sh.points) + np.asarray(sh.position)
    tip = int(np.argmax(P[:, 2]))
    ys = []
    for _ in range(9):
        e.step(1)
        ys.append(float(e.sim.solvers["metal"].positions("sword_steel")[tip, 1]))
    free = P[:, 2].max() - P[np.asarray(sh.weld_points), 2].max()
    theory = 7850.0 * 0.006 * 9.81 * free ** 4 / (8 * 205e9 * 0.006 ** 3 / 12)
    assert 0.75 * theory < -np.mean(ys[-4:]) < 1.05 * theory, (ys, theory)
    assert 1.2 * theory < -min(ys) < 2.0 * theory, ys  # let go at once, it swings past that and back


@pytest.mark.usefixtures("vulkan")
def test_a_blade_through_its_wooden_grip_stays_put():
    """The tang sits inside the grip and the blade runs through the guard: the shell must not fight the wooden
    pieces it starts inside (they are joined, not colliding)."""
    e = Engine()
    _lifted_sword(e)
    e.add_joint("vise", "sword_grip", "world", kind="fixed", point=[0, 0, 0.93])
    sh = e.scene.metal_sheets[0]
    P = np.asarray(sh.points) + np.asarray(sh.position)
    e.step(2)
    moved = np.linalg.norm(e.sim.solvers["metal"].positions("sword_steel") - P, axis=1).max()
    assert moved < 0.002, moved


@pytest.mark.usefixtures("vulkan")
def test_a_solid_bounces_off_a_steel_shell_without_gaining_speed():
    """A 1.8 kg block hits a 3 mm steel plate (a mesh shell, edges welded) at 4 m/s. The block moves inside
    the shell's small steps, so it may leave slower than it came, never faster. With the reaction handed
    over once per sync step it left at 8.9 m/s, then 22 m/s once the shell was stiff enough."""
    from orrunfx.destruction.sheets import plate_mesh
    from orrunfx.scene.scene import MetalSheet

    v, f = plate_mesh(0.6, 0.6, 0.04)
    v = v[:, [0, 2, 1]]  # plate upright, facing y
    edge = np.nonzero((np.abs(v[:, 0]) > 0.26) | (np.abs(v[:, 2]) > 0.26))[0]
    e = Engine()
    e.scene.add(MetalSheet(name="plate", position=(0, 0, 1.0), shape="mesh", points=tuple(map(tuple, v.tolist())),
                           triangles=tuple(map(tuple, f.tolist())), weld_points=tuple(int(i) for i in edge),
                           thickness=0.003, material="steel", welded="none"))
    e.create_object("rigid_box", "block", position=[0, 0.1, 1.0], half_extents=[0.05, 0.03, 0.05], density=3000.0,
                    velocity=[0, -4.0, 0])
    ys = []
    for _ in range(3):
        e.step(1)
        ys.append(float(e.sim.solvers["rigid"].body_transforms()[0, 1]))
    out = (ys[2] - ys[1]) * e.scene.settings.fps
    assert 0.5 < out < 4.2, ys  # bounced back, and no faster than it came
    x = e.sim.solvers["metal"].positions("plate")
    assert np.isfinite(x).all() and x[:, 1].min() > -0.02, x[:, 1].min()


@pytest.mark.usefixtures("vulkan")
def test_a_dropped_sword_falls_as_one_piece():
    """No vise: the wooden grip and guard fall and the blade, held by its tang in the grip, falls with them
    (before, its held points stayed put in the air, and the grip and guard pieces, modeled a few millimetres
    inside each other's hulls, flew apart at tens of metres a second)."""
    e = Engine()
    _lifted_sword(e)
    sh = e.scene.metal_sheets[0]
    P = np.asarray(sh.points) + np.asarray(sh.position)
    q0 = None
    for f in range(3):
        e.step(1)
        if q0 is None:
            q0 = e.sim.solvers["rigid"].body_transforms()[:, :3].copy()
            x0 = e.sim.solvers["metal"].positions("sword_steel")
    t = 2.0 / e.scene.settings.fps
    x = e.sim.solvers["metal"].positions("sword_steel")
    q = e.sim.solvers["rigid"].body_transforms()[:, :3]
    fall_wood = q0[:, 2].mean() - q[:, 2].mean()
    fall_blade = (x0 - x)[:, 2].mean()
    t0, t1 = 1.0 / e.scene.settings.fps, 3.0 / e.scene.settings.fps
    free = 0.5 * 9.81 * (t1 ** 2 - t0 ** 2)
    assert abs(fall_wood - free) < 0.003 and abs(fall_blade - free) < 0.003, (fall_wood, fall_blade, free, t)
    assert np.ptp(x - P, axis=0).max() < 0.003  # it falls straight, it doesn't flap
    assert np.abs(q[:, :2] - q0[:, :2]).max() < 0.003  # and the wood stays together
