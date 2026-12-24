# SPDX-License-Identifier: GPL-3.0-or-later
"""Copies on faces, edges and corners, arrays, and copies varied at random."""

from __future__ import annotations

import numpy as np
import pytest

import orrunfx.core.nodegraph as N
from orrunfx.core import instances as I
from orrunfx.core.copy_more_nodes import euler
from orrunfx.core.geometry import Geometry


def cook(type_: str, **k):
    t = N.NODE_TYPES[type_]
    wires = {s.name: k.pop(s.name) for s in t.inputs if s.name in k and not isinstance(k[s.name], str | float | int | tuple | bool)}
    unknown = set(k) - set(t.params)
    assert not unknown, unknown
    return t.cook(N.Ctx("n", 1, 24.0, 1 / 24, 0, None), wires, {**t.defaults, **k})["geometry"]


def box(sx=1.0, sy=1.0, sz=1.0) -> Geometry:
    P = np.array([[x, y, z] for z in (0, sz) for y in (0, sy) for x in (0, sx)], float)
    return Geometry.from_polys(P, np.array([[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]]))


def pin() -> Geometry:
    return Geometry.from_polys(np.array([[0, 0, 0], [0.1, 0, 0], [0, 0, 0.3]], float), [[0, 1, 2]])


def mats(g):
    return I.matrices(g)


def test_on_each_kind_of_part():
    for on, n in (("points", 8), ("faces", 6), ("edges", 12), ("corners", 24)):
        assert cook("copies_on_parts", shape=box(), things=[pin()], on=on).count("point") == n
    f = cook("copies_on_parts", shape=box(), things=[pin()], on="faces", lift=0.25)
    z = mats(f)[:, :3, 2]
    out = f.P - 0.5  # up is out of the box, and they stand a quarter off it
    assert np.allclose(out, z * 0.75) and np.allclose(np.linalg.det(mats(f)[:, :3, :3]), 1.0)
    assert np.allclose(mats(cook("copies_on_parts", shape=box(), things=[pin()], align=False))[:, :3, :3], np.eye(3))
    e = cook("copies_on_parts", shape=box(2.0), things=[pin()], on="edges", every=0.5)
    assert e.count("point") == 4 * 4 + 8 * 2


def test_size_by_face_and_corners_drawn_in():
    a = cook("copies_on_parts", shape=box(4.0), things=[pin()], by_area=True, area_times=0.5)
    size = np.linalg.norm(mats(a)[:, :3, 2], axis=1)
    assert np.allclose(np.sort(size), [0.5, 0.5, 1.0, 1.0, 1.0, 1.0])
    b = box()
    c = cook("copies_on_parts", shape=b, things=[pin()], on="corners", inward_m=0.1, even=True)
    d = np.abs(np.asarray(c.P)[:, None] - np.array([0.0, 1.0])[None, :, None]).min(1)
    assert np.allclose(np.sort(d, axis=1), [0.0, 0.1, 0.1])  # on its face and a tenth from both edges
    c = cook("copies_on_parts", shape=b, things=[pin()], on="corners", inward=1.0)
    assert len(np.unique(np.round(c.P, 6), axis=0)) == 6


def test_a_row_a_ring_a_grid_and_a_curve():
    r = cook("copies_array", things=[pin()], count=4, move=(0.5, 0.0, 0.0), scale=(0.5, 0.5, 0.5))
    # each step is taken along the copy before it, so halved copies step half as far
    assert np.allclose(r.P[:, 0], [0, 0.5, 0.75, 0.875])
    r = cook("copies_array", things=[pin()], count=5, move=(2.0, 0.0, 0.0), turn=(0.0, 0.0, 90.0), ends="the whole row")
    assert np.allclose(r.P[:, 0], np.linspace(0, 2, 5)) and np.allclose(mats(r)[2, :3, :3], euler(np.radians([[0, 0, 45.0]]))[0])
    r = cook("copies_array", things=[box(0.3)], count=3, move=(0.0, 0.0, 0.0), times=(1.0, 0.0, 0.0))
    assert np.allclose(r.P[:, 0], [0, 0.3, 0.6])
    c = cook("copies_array", things=[pin()], layout="circle", count=8, radius=2.0)
    assert np.allclose(np.linalg.norm(c.P, axis=1), 2.0) and np.allclose(mats(c)[:, :3, 0] * 2.0, c.P)
    assert cook("copies_array", things=[pin()], layout="circle", by="distance", step_angle=45.0, sweep=90.0).count("point") == 3
    assert cook("copies_array", things=[pin()], layout="grid", count=2, columns=3, layers=4).count("point") == 24
    line = Geometry.from_polys(np.array([[0, 0, 0], [0, 3.0, 0], [5, 0, 0], [5, 1.0, 0]], float), [[0, 1], [2, 3]], closed=False)
    a = cook("copies_array", things=[pin()], curve=line, layout="curve", count=4)
    assert a.count("point") == 8 and np.allclose(mats(a)[:, :3, 0], [0, 1, 0])
    a = cook("copies_array", things=[pin()], curve=line, layout="curve", by="distance", distance=0.5)
    assert a.count("point") == 7 + 3
    a = cook("copies_array", things=[pin()], curve=line, layout="curve", count=8, per_curve=False)
    assert (a.P[:, 0] < 1).sum() == 6
    ring = Geometry.from_polys(np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float), [[0, 1, 2, 3]])
    a = cook("copies_array", things=[pin()], curve=ring, layout="curve", count=4)
    assert len(np.unique(np.round(a.P, 6), axis=0)) == 4  # the last is not laid on the first


def test_steps_from_a_copy_ends_left_out_and_welds():
    step = cook("copies_array", things=[pin()], count=2, move=(0.0, 0.0, 0.7))
    stair = cook("copies_array", things=[pin()], count=4, steps=step.delete("point", np.array([True, False])))
    assert np.allclose(stair.P[:, 2], [0, 0.7, 1.4, 2.1])
    r = cook("copies_array", things=[pin()], count=10, first=2, last=3)
    assert list(r.read("point", "id")) == [2, 3, 4, 5, 6]
    w = cook("copies_array", things=[box()], count=3, join=1e-4)
    assert not w.refs and w.count("point") == 16 and w.count("prim") == 18


def test_varied_copies_stay_within_their_limits_and_the_same():
    g = cook("copies_array", things=[pin()], count=2000, move=(1.0, 0.0, 0.0))
    v = cook("copies_vary", geometry=g, vary_move=(0.1, 0.0, 0.2), vary_scale=0.3, flip_x=0.25, vary_turn=(0.0, 0.0, 180.0), seed=3)
    d = v.P - g.P
    assert np.abs(d).max(0)[0] <= 0.1 and 0.19 < np.abs(d[:, 2]).max() <= 0.2 and (d[:, 1] == 0).all()
    A = mats(v)[:, :3, :3]
    s = np.linalg.norm(A, axis=1)
    assert 0.7 <= s.min() < 0.71 and 1.29 < s.max() <= 1.3 and np.allclose(s[:, 0], s[:, 2])
    assert abs((np.linalg.det(A) < 0).mean() - 0.25) < 0.03
    assert np.allclose(A[:, 2, 2], s[:, 2])  # turned about z alone
    again = cook("copies_vary", geometry=g, vary_move=(0.1, 0.0, 0.2), vary_scale=0.3, flip_x=0.25, vary_turn=(0.0, 0.0, 180.0), seed=3)
    assert np.array_equal(again.P, v.P) and np.array_equal(mats(again), mats(v))
    ends = cook("copies_array", things=[pin()], count=5, vary_move=(0.2, 0.2, 0.2), vary_ends=False)
    assert np.allclose(ends.P[[0, -1]], [[0, 0, 0], [4, 0, 0]]) and np.abs(ends.P[1:4, 1]).min() > 0


def test_nothing_to_copy_is_said_in_words():
    with pytest.raises(N.GraphError, match="things"):
        cook("copies_array", things=[])
    with pytest.raises(N.GraphError, match="curve"):
        cook("copies_array", things=[pin()], layout="curve")
