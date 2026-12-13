# SPDX-License-Identifier: GPL-3.0-or-later
"""Thin metal parts modeled with fields bend as shells on their own mid-surface (docs/FIELD_MODELING.md, F3c)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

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
    """Held at the tang with gravity turned sideways, the 0.72 m blade (50 x 6 mm, E 205 GPa) sags 4.2 mm by
    beam theory, so it swings to about 8.4 mm and back. Before many small steps it swung 0.15 to 0.68 m."""
    e = Engine()
    _lifted_sword(e)
    e.scene.breakables, e.scene.joints = [], []
    e.set_settings(gravity=[0, -9.81, 0])
    sh = e.scene.metal_sheets[0]
    P = np.asarray(sh.points) + np.asarray(sh.position)
    tip = int(np.argmax(P[:, 2]))
    ys = []
    for _ in range(4):
        e.step(1)
        ys.append(float(e.sim.solvers["metal"].positions("sword_steel")[tip, 1]))
    peak = -min(ys)
    assert 0.005 < peak < 0.014, ys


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
