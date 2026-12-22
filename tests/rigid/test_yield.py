# SPDX-License-Identifier: GPL-3.0-or-later
"""Bonds that give before they break, and steel bars (docs/plans/destruction-film.md C1)."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.destruction import rebar
from orrunfx.destruction.bonds import Bond
from orrunfx.rigid.bonds import BondTable
from orrunfx.rigid.core import Part, RigidCore
from orrunfx.rigid.hull import box
from orrunfx.scene.scene import Breakable, Scene
from orrunfx.solvers.rigid_slang import SlangRigidSolver

pytestmark = pytest.mark.usefixtures("vulkan")
H = 1 / 1152


def hang(strength: float, give: float, softens=False) -> RigidCore:
    """A 10 cm block under one bond to the world, pulled on by its weight alone."""
    b = Bond(0, -1, np.array([0, 0, 1.05]), np.array([0, 0, 1.0]), tension=strength, compression=1e9, shear=1e9, torque=1e9,
             give=give, lever=0.1, softens=softens)
    t = BondTable([b], np.array([[0, 0, 1.0]]), np.array([[0, 0, 0, 1.0]]), np.array([2.0e6]))
    return RigidCore([Part(box((0.05,) * 3), np.array([0, 0, 1.0]))], [], t)


def test_a_yielding_bond_holds_draws_out_and_then_breaks():
    weight = 9.81  # N, a kilogram
    c = hang(1.5 * weight, 0.02)
    c.step(H, 300)
    assert c.read("x")[2] == pytest.approx(1.0, abs=1e-4) and not c.read("broken", np.int32)[0]  # below its strength: elastic
    c = hang(0.8 * weight, 0.02)
    z = []
    while not c.read("broken", np.int32)[0] and len(z) < 60:
        c.step(H, 12)
        z.append(float(c.read("x")[2]))
    # it falls with what its strength leaves of gravity, for as far as it gives
    t = H * 12 * np.arange(1, len(z) + 1)
    k = len(z) - 2
    assert 1.0 - z[k] == pytest.approx(0.5 * 0.2 * 9.81 * t[k] ** 2, rel=0.1)
    assert z[-1] <= 1.0 - 0.018 and z[-2] > 1.0 - 0.0215
    c.reset()  # and is as it was
    assert c.read("bdata")[26] == 0 and c.read("bdata")[3:6] == pytest.approx([0, 0, 1.05])


def slab(**kw) -> SlangRigidSolver:
    """A slab seen edge on: it sticks out from its held end, its weight across its thin way, its glue next to nothing."""
    s = Scene()
    s.settings.gravity = (0.0, -9.81, 0.0)
    s.breakables.append(Breakable("wall", (0, 0, 1.0), (0.6, 0.08, 0.25), pieces=14, anchored=False, strength=1e-4, seed=1, **kw))
    r = SlangRigidSolver()
    r.build(s, "cpu")
    c = np.array([p.centre for p in r.breakables[0].fracture.pieces])
    r.core.write("held", np.where(c[:, 0] < -0.3, 2, 0), np.int32)
    return r


def test_chunks_hang_from_a_wall_on_its_bars():
    loose, tied = slab(), slab(rebar=0.12, rebar_size=0.008)
    assert len(tied.bars) == 4 + 10
    before = tied.bar_lines()
    free = loose.core.read("held", np.int32)[: loose.core.made] == 0
    y0 = loose.core.read("x").reshape(-1, 3)[: len(free), 1]
    for r in (loose, tied):
        r.step_many(H, 1152)
    down = [y0 - r.core.read("x").reshape(-1, 3)[: len(free), 1] for r in (loose, tied)]
    assert (down[0][free] > 4.0).all()  # without bars it has fallen for a second
    assert loose.stats()["breakables"]["wall"]["broken"] > 5
    assert (down[1][free] < 1.3).mean() > 0.8  # with them it hangs, no lower than its length lets it
    assert down[1][free].max() > 0.1
    now = tied.bar_lines()
    assert len(now["x"]) == len(before["x"]) and np.abs(before["x"][:, 1] - now["x"][:, 1]).max() > 0.02  # on bent bars
    n = len(tied.core.bonds)
    assert tied.core.read("bdata").reshape(-1, 36)[:n, 26].max() > 1e-4  # for good


def test_a_tube_is_closed_and_as_thick_as_asked():
    v, f = rebar.tube(np.array([[0, 0, 0], [0.5, 0, 0], [1.0, 0.2, 0]]), 0.01)
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    _, n = np.unique(e, axis=0, return_counts=True)
    assert (n == 2).all()
    vol = np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum() / 6
    assert vol == pytest.approx(np.pi * 0.01**2 * 1.04, rel=0.12)
