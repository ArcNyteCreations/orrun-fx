# SPDX-License-Identifier: GPL-3.0-or-later
"""The unified solid solver on lavapipe (docs/plans/unified-solid-solver.md acceptance A1, A3, A6 and plumbing)."""

from __future__ import annotations

import re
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


def test_an_edge_slides_off_a_corner_it_is_pushed_into(core_cls):
    """A triangle starts half a millimetre inside a wrist-sized box, one edge past its corner, and is pulled across and up.
    A point of that edge starts to count as it slides along the corner: priced within the step, no step was ever small enough and
    the triangle stood still (all of a costume with it)."""
    m = SolidModel(np.zeros((0, 3)), np.zeros(0))
    m.self_contact = False
    x = np.array([(0.0601, -0.0295, -0.0395), (0.0585, -0.0695, -0.0351), (0.055, -0.045, -0.075)])
    m.add_cloth(x, np.array([[0, 1, 2]]), 0.2, 2000.0, 800.0, 1e-5)
    m.gravity = (0.0, 30.0, 10.0)
    m.shapes = shape_record(S_BOX, (0, 0, 0), size=(0.1628, 0.04, 0.04))[None]
    c = core_cls(m)
    for _ in range(8):
        c.step(1 / 24, 24)
    assert (c.positions() - x)[:, 1].min() > 1.2  # off and away: free flight is 1.67 m
    c.close()


def _elastica(w, ei, length, n=400, it=4000):
    s = np.linspace(0, length, n)
    ds = s[1] - s[0]
    th = np.zeros(n)
    for _ in range(it):
        x = np.concatenate([[0], np.cumsum(np.cos(th[:-1]) * ds)])
        m = np.array([np.sum(w * ds * (x[i:] - x[i])) for i in range(n)])
        th = 0.9 * th + 0.1 * np.concatenate([[0], np.cumsum(m[:-1] / ei * ds)])
    return -float(np.sum(np.sin(th[:-1]) * ds))


@pytest.mark.slow
@pytest.mark.parametrize("factor", [1.0, 10.0, 100.0])
def test_leather_cantilever_matches_the_elastica(core_cls, factor):
    """A1: the 7.5 cm leather strap clamped by 2 cm (built by the cloth builder) settles
    within 5% of the elastica tip drop at 1x/10x/100x bending rigidity."""
    from dataclasses import replace

    from orrunfx.cloth import materials as mats
    from orrunfx.scene.scene import Attachment, Scene, Strap
    from orrunfx.solvers.cloth_unified import UnifiedClothSolver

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


def test_a_crowded_triangle_keeps_every_contact_it_has_room_for(core_cls):
    """Sixty-four points of a fine patch over one large triangle. With room for all of them the list does not depend on which
    thread came first; it is also right after a checkpoint, which does not carry the lists."""
    x, t = grid_cloth(8, 8, 0.02, 0.02, origin=(-0.01, -0.01, 0.0015))
    m = SolidModel(np.zeros((0, 3)), np.zeros(0))
    m.radius = 0.001
    m.add_cloth(np.array([[-0.1, -0.1, 0], [0.2, -0.1, 0], [-0.1, 0.2, 0]], float), np.array([[0, 1, 2]]), 0.2, 2000.0, 800.0, 1e-5)
    m.add_cloth(x, t, 0.2, 2000.0, 800.0, 1e-5)
    m.gravity = (0.0, 0.0, 0.0)
    for lists in (16, 100):
        c = core_cls(m, lists=lists)
        c.step(1 / 240, 1)
        assert int(c.b["tv_n"].to_numpy().view(np.int32)[0]) == min(lists, len(x))
        c.before_checkpoint()
        assert not {"vt", "tv", "ee"} & set(c.ckpt_index[0::2])
        d = core_cls(m, lists=lists)
        d.ckpt, d.ckpt_index = c.ckpt, c.ckpt_index
        d.after_restore()
        if lists > len(x):
            for core in (c, d):
                core.step(1 / 240, 2)
            assert np.array_equal(c.positions(), d.positions())
        c.close()
        d.close()


def test_crossings_are_found_beside_a_long_spike():
    """Two sheets, one through the other along a line, and a spike 60 pieces long that crosses only the lower one."""
    from orrunfx.solid.checks import crossings

    a, t = grid_cloth(20, 20, 0.2, 0.2, origin=(0.0, 0.0, 0.0))
    b, u = grid_cloth(20, 20, 0.2, 0.2, origin=(0.0031, 0.0017, 0.0))
    b[:, 2] = 0.3 * (b[:, 0] - 0.1021)
    x, tri = np.concatenate([a, b]), np.concatenate([t, u + len(a)])
    flat = crossings(x, tri, which=True)
    assert 20 <= len(flat) < 200 and np.abs(x[tri[flat]].mean(1)[:, 0] - 0.1021).max() < 0.02
    tip = len(a) + int(np.linalg.norm(b[:, :2] - (0.18, 0.1), axis=1).argmin())
    x[tip] = (0.18, 0.1, -0.6)
    more = np.setdiff1d(crossings(x, tri, which=True), flat)
    near = np.abs(x[tri[more]].mean(1)[:, :2] - (0.18, 0.1)).max(1)
    assert len(more) and near.max() < 0.03
    assert (more < len(t)).any()  # the lower sheet
