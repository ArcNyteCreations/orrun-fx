# SPDX-License-Identifier: GPL-3.0-or-later
"""Cloth <-> flesh contract (coupling/body.py) on the unified solver: the skin as a collider that changes shape,
the force and pressure the cloth puts on it, and the take-turns bake."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("slangpy")

from orrunfx.coupling.body import (PRESSURE_CAP, BodySurface, contact_from_impulses, take_turns,  # noqa: E402
                                   vertex_areas_normals)
from orrunfx.solid.model import grid_cloth  # noqa: E402


@pytest.fixture(scope="module")
def solver_cls():
    from orrunfx.simkit import device

    try:
        device.sim_device()
    except Exception as e:  # noqa: BLE001
        pytest.skip(str(e))
    from orrunfx.solvers.cloth_unified import UnifiedClothSolver

    return UnifiedClothSolver


def skin(z=0.0, n=9, size=0.6):
    x, t = grid_cloth(n, n, size, size, origin=(-size / 2, -size / 2, z))
    return x.astype(np.float32), t.astype(np.int32)


class Slab:
    """A stand-in flesh solver: a flat skin that rises at ``speed`` and keeps what the cloth pressed on it."""

    def __init__(self, speed=0.0):
        self.x, self.t = skin()
        self.speed, self.last = speed, None

    def body_surface(self):
        return BodySurface("body", self.x.copy(), np.tile([0.0, 0.0, self.speed], (len(self.x), 1)), self.t)

    def apply_contact(self, c):
        self.last = c

    def step(self, dt):
        self.x[:, 2] += self.speed * dt

    def snapshot(self):
        return self.x.copy()

    def restore(self, s):
        self.x = s.copy()


def scene_with_sheet(z=0.02):
    from orrunfx.scene.scene import Garment, Panel, Scene, Settings, Tank

    s = Scene(settings=Settings(device="cpu"), garments=[Garment(
        name="a", resolution=0.05, panels=[Panel(name="p", outline=[(0, 0), (0.3, 0), (0.3, 0.3), (0, 0.3)],
                                                 position=(-0.15, -0.15, z))])])
    s.tank = Tank(lo=(-5, -5, -5), hi=(5, 5, 5))  # walls far away: no ground plane under the skin
    return s


def test_pressure_from_impulses_is_force_over_area_and_capped():
    x, t = skin(n=3, size=1.0)  # 1 m^2, 9 points
    imp = np.zeros((9, 3))
    imp[4] = (0, 0, -0.5)  # centre point pressed down: 0.5 N s over 0.1 s = 5 N on its share of the area
    c = contact_from_impulses("b", imp, 0.1, x, t)
    area = vertex_areas_normals(x, t)[0]
    assert area.sum() == pytest.approx(1.0)
    assert c.p[4] == pytest.approx(5.0 / area[4]) and c.mask.sum() == 1 and c.capped == 0
    imp[4] = (0, 0, -1e4)
    assert contact_from_impulses("b", imp, 0.1, x, t).p[4] == PRESSURE_CAP


def test_resting_cloth_presses_its_weight_on_the_skin(solver_cls):
    c = solver_cls(substeps=12)
    c.build(scene_with_sheet(), "cpu")
    body = Slab()
    for _ in range(24):  # one second: falls 2 cm and settles
        c.set_body_surface(body.body_surface())
        c.step_many(1 / 24 / 12, 12)
        contact = c.body_contact("body")
    weight = float(c.core.m.mass.sum()) * 9.81
    assert contact.f[:, 2].sum() == pytest.approx(-weight, rel=0.05)
    area = vertex_areas_normals(body.x, body.t)[0]
    assert (contact.p * area).sum() == pytest.approx(weight, rel=0.05)  # pressure times area is the weight
    assert c.positions("a")[:, 2].min() > -1e-3  # never through the skin
    c.close()


def test_take_turns_follows_a_rising_skin_without_passing_through(solver_cls):
    c = solver_cls(substeps=12)
    c.build(scene_with_sheet(z=0.005), "cpu")
    body = Slab(speed=0.2)
    moves = take_turns(c, body, frames=6, substeps=12, rounds=2)
    assert len(moves) == 6
    top = body.x[:, 2].max()
    assert top == pytest.approx(0.2 * 6 / 24, rel=1e-3)
    assert c.positions("a")[:, 2].min() > top - 1e-3  # lifted with the skin, never through it
    assert body.last is not None and body.last.mask.any() and np.isfinite(body.last.f).all()
    c.close()
