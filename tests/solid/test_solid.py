# SPDX-License-Identifier: GPL-3.0-or-later
"""The unified solid solver on lavapipe (docs/plans/unified-solid-solver.md acceptance A1, A3, A6 and plumbing)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("slangpy")

from orrunfx.solid.model import S_BOX, S_PLANE, SolidModel, grid_cloth, shape_record  # noqa: E402

SHADER = Path(__file__).parents[2] / "src" / "orrunfx" / "simkit" / "shaders" / "solid.slang"


@pytest.fixture(scope="module")
def core_cls():
    from orrunfx.simkit import device

    try:
        device.sim_device()
    except Exception as e:  # noqa: BLE001
        pytest.skip(str(e))
    from orrunfx.solid.core import SolidCore

    return SolidCore


def sheet(n=6, size=0.2, z=1.0, mu=2000.0, lam=800.0, bend=1e-5, density=0.2):
    x, t = grid_cloth(n, n, size, size, origin=(-size / 2, -size / 2, z))
    m = SolidModel(np.zeros((0, 3)), np.zeros(0))
    m.self_contact = False
    m.add_cloth(x, t, density, mu, lam, bend)
    return m


def test_host_struct_matches_the_shader():
    from orrunfx.solid.core import FIELDS

    body = SHADER.read_text().split("struct Solid", 1)[1].split("};", 1)[0]
    found = []
    for ty, name in re.findall(r"^\s*(float\*|int\*|uint\*|int64_t\*|Mesh\*|BrickArrays\*|int|float)\s+(\w+);", body, re.M):
        found.append((name, "p" if ty.endswith("*") else ty[0]))
    assert found == list(FIELDS)


def test_free_fall_is_exact(core_cls):
    m = sheet()
    c = core_cls(m)
    for _ in range(3):
        c.step(1 / 24, 8)
    h, k = 1 / 24 / 8, 24  # implicit Euler: the k-th position falls g h^2 k (k + 1) / 2
    drop = c.positions()[:, 2] - m.x[:, 2]
    assert np.allclose(drop, -0.5 * 9.81 * h * h * k * (k + 1), rtol=1e-4)
    c.close()


def test_two_runs_are_bit_identical(core_cls):
    def run():
        m = sheet(z=0.05)
        m.shapes = shape_record(S_PLANE)[None]
        c = core_cls(m)
        for _ in range(4):
            c.step(1 / 24, 6)
        out = c.positions().copy()
        c.close()
        return out

    a, b = run(), run()
    assert np.array_equal(a.view(np.uint32), b.view(np.uint32))


def test_momentum_given_to_a_two_way_box_matches_what_the_cloth_lost(core_cls):
    """A3: no gravity, the sheet flies into a free box that only takes impulses (the rigid solver's side): the
    sheet's momentum change and the box's impulse are equal and opposite."""
    m = sheet(z=0.0, density=0.5)
    m.gravity = (0.0, 0.0, 0.0)
    m.v[:] = (0.0, 0.0, -1.0)
    m.shapes = shape_record(S_BOX, (0, 0, -0.06), size=(0.3, 0.3, 0.05), body=0)[None]
    c = core_cls(m)
    p0 = (m.mass[:, None] * m.v).sum(0)
    got = np.zeros(3)
    for _ in range(6):
        c.step(1 / 48, 6)
        got += c.shape_impulses()[0, :3]
    p1 = (m.mass[:, None] * c.velocities()).sum(0)
    assert p1[2] > p0[2] + 0.5 * abs(p0[2])  # it hit and was slowed or turned back
    assert np.allclose(got, -(p1 - p0), rtol=1e-3, atol=1e-4 * abs(p0[2]))
    c.close()


@pytest.mark.slow
@pytest.mark.parametrize("factor", [1.0, 10.0, 100.0])
def test_leather_cantilever_matches_the_elastica(core_cls, factor):
    """A1: the 7.5 cm leather strap clamped by 2 cm (the ZOZO gate's strap, built by the cloth builder) settles
    within 5% of the elastica tip drop at 1x/10x/100x bending rigidity."""
    from dataclasses import replace

    from orrunfx.cloth import materials as mats
    from orrunfx.scene.scene import Attachment, Scene, Strap
    from orrunfx.solvers.cloth_unified import UnifiedClothSolver

    sys.path.insert(0, str(Path(__file__).parents[1] / "solvers"))
    from test_cloth_zozo import _elastica

    leather = mats.sheet("leather")
    mats.SHEETS["leather_test"] = replace(leather, name="leather_test", bend=leather.bend * factor)
    try:
        s = Scene()
        s.straps.append(Strap("s", (0.0, 0.0, 1.0), (0.095, 0.0, 1.0), width=0.025, material="leather_test",
                              resolution=0.00625))
        s.attachments.append(Attachment("s", "start", "world", length=0.02))
        c = UnifiedClothSolver(substeps=24)
        c.build(s, "cpu")
        v = c.objects["s"]["rest_uv"][:, 1]
        tip = np.isclose(v, v.max())
        drops = []
        for f in range(96):
            c.step_many(1 / 24 / 24, 24)
            if f >= 72:
                drops.append(c.positions("s")[tip, 2].mean() - 1.0)
        c.close()
    finally:
        del mats.SHEETS["leather_test"]
    exp = _elastica(leather.areal_density * 9.81 * 0.025, leather.bend * factor * 0.025, 0.075)
    assert np.mean(drops) == pytest.approx(exp, rel=0.05)
