# SPDX-License-Identifier: GPL-3.0-or-later
"""Hair H7c-2: cloth over hair, two way. What the fibres press on the cloth goes back to it as forces (lagged),
so a garment rests on the hair instead of pushing through it to the skin."""

import logging

import numpy as np
import pytest

from orrunfx.coupling.coupler import Coupler, CouplingMode, CouplingRule
from orrunfx.hair import Strands
from orrunfx.hair.cloth_contact import GAP, ClothContact
from orrunfx.hair.solver import FibreParams, FibreSolver

pytestmark = pytest.mark.usefixtures("vulkan")

R = 4e-5


def _lying(S=6, n=11, length=0.1) -> Strands:
    """Fibres lying flat along +x at z = 0, side by side."""
    P = np.zeros((S, n, 3))
    P[:, :, 0] = np.linspace(0.0, length, n)
    P[:, :, 1] = np.arange(S)[:, None] * 0.01
    N = np.zeros_like(P)
    N[..., 2] = 1.0
    return Strands(P.reshape(-1, 3).astype(np.float32), np.full(S, n, np.int32), np.full(S * n, R, np.float32),
                   N.reshape(-1, 3).astype(np.float32), np.array(["hair"] * S), np.full((S, 3), -1, np.int32),
                   np.zeros((S, 3), np.float32), np.arange(S, dtype=np.int64))


def _sheet(z: float, size=0.4, cells=20):
    g = np.linspace(-size / 2, size / 2, cells + 1)
    X, Y = np.meshgrid(g, g)
    pts = np.stack([X.ravel() + 0.05, Y.ravel(), np.full(X.size, z)], 1)
    tri = []
    for i in range(cells):
        for j in range(cells):
            a = i * (cells + 1) + j
            tri += [[a, a + 1, a + cells + 2], [a, a + cells + 2, a + cells + 1]]
    return pts, np.array(tri)


def test_hair_resting_on_cloth_hands_it_its_weight():
    """Gate: soft fibres lying on a still sheet press on it with the weight of their free points (the roots
    hold the rest), straight down, on the points under them."""
    s = FibreSolver(_lying(), FibreParams(hold=0.0, youngs_scale=1e-3))
    s.cloth = ClothContact()
    th = 1e-3
    pts, tri = _sheet(-(0.5 * th + R + GAP))
    for _ in range(24):
        s.cloth.set_surface(pts, np.zeros_like(pts), tri, np.full(len(tri), th))
        s.step(1 / 24)
    F = s.cloth.forces()
    m = s.mass.numpy().reshape(s.S, s.n)
    weight = m[:, 2:].sum() * 9.81
    assert F.shape == pts.shape
    assert abs(-F[:, 2].sum() / weight - 1.0) < 0.1
    assert np.abs(F[:, :2].sum(0)).max() < 0.02 * weight  # friction on a still sheet: nothing sideways
    under = np.abs(F[:, 2]) > 0
    assert pts[under, 0].min() > -0.02 and pts[under, 0].max() < 0.12  # under the fibres only


def test_no_contact_no_force():
    s = FibreSolver(_lying(), FibreParams(hold=1.0))
    s.cloth = ClothContact()
    pts, tri = _sheet(-0.3)
    s.cloth.set_surface(pts, np.zeros_like(pts), tri, np.full(len(tri), 1e-3))
    s.step(1 / 24)
    assert not s.cloth.forces().any()


class _Cloth:
    def __init__(self, two_way=True):
        self.two_way = two_way
        self.got = []

    def surface(self):
        pts, tri = _sheet(0.0)
        return pts, np.zeros_like(pts), tri, np.full(len(tri), 1e-3)

    def set_surface_forces(self, source, forces):
        if not self.two_way:
            if forces is None or not len(forces):
                return
            raise NotImplementedError("ZOZO cloth: run two passes")
        self.got.append((source, forces))


class _Hair:
    def __init__(self):
        self.surfaces = 0

    def set_surface(self, source, surface):
        self.surfaces += 1

    def surface_forces(self, source):
        return np.ones((441, 3), np.float32)


def test_a_lagged_rule_hands_the_hair_forces_back_to_the_cloth():
    cloth, hair = _Cloth(), _Hair()
    c = Coupler({"cloth": cloth, "hair": hair}, [CouplingRule("cloth", "hair", CouplingMode.LAGGED)])
    c.push_colliders()
    c.pull_forces()
    assert hair.surfaces == 1 and len(cloth.got) == 1 and cloth.got[0][0] == "hair"
    one = Coupler({"cloth": cloth, "hair": hair}, [CouplingRule("cloth", "hair", CouplingMode.ONE_WAY)])
    one.push_colliders()
    one.pull_forces()
    assert hair.surfaces == 2 and len(cloth.got) == 1  # one way: nothing back


def test_a_cloth_that_cannot_take_forces_stays_one_way(caplog):
    cloth, hair = _Cloth(two_way=False), _Hair()
    c = Coupler({"cloth": cloth, "hair": hair}, [CouplingRule("cloth", "hair", CouplingMode.LAGGED)])
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            c.push_colliders()
            c.pull_forces()
    assert hair.surfaces == 3
    assert sum("stays one way" in r.message for r in caplog.records) == 1
