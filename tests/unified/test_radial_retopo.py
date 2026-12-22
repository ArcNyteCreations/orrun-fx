# SPDX-License-Identifier: GPL-3.0-or-later
"""Radial copies of a retopo cage close exactly along their seams (docs/plans/modeling-round-two.md part B)."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from orrunfx.core.commands import CommandError, Engine
from orrunfx.unified import retopo as RT


def _wedge(n, rows=5, cols=3, off=0.0):
    """One n-th of a ball's skin from pole to pole; ``off`` metres of hand error on one border."""
    V, F = [], []
    th = np.linspace(0, np.pi, rows + 1)
    ph = np.linspace(0, 2 * np.pi / n, cols + 1)
    for i, t in enumerate(th):
        for j, p in enumerate(ph):
            wob = off * np.sin(3.0 * i) if j == cols and 0 < i < rows else 0.0
            V.append([0.1 * np.sin(t) * np.cos(p), 0.1 * np.sin(t) * np.sin(p) + wob, 0.1 * np.cos(t) + wob])
    for i in range(rows):
        for j in range(cols):
            a = i * (cols + 1) + j
            F.append([a, a + 1, a + cols + 2, a + cols + 1])
    return RT.merge({"verts": V, "faces": F}, 1e-6)  # one vertex at each pole


def _edges(F):
    return Counter(tuple(sorted(e)) for f in F for e in zip(f, [*f[1:], f[0]], strict=True))


@pytest.mark.parametrize("axis", ["x", "z"])
@pytest.mark.parametrize("n", [3, 6, 8])
def test_a_wedge_closes_into_a_watertight_ball(n, axis):
    w = _wedge(n, off=2e-4)
    if axis == "x":
        w["verts"] = np.asarray(w["verts"])[:, [2, 0, 1]].tolist()
    V, F = RT.build(w, None, "none", 1e-5, n, axis)
    assert set(_edges(F).values()) == {2}  # every edge has a face on each side
    assert len(V) - len(_edges(F)) + len(F) == 2  # a ball
    assert len(F) == n * len(w["faces"])
    turned = V @ RT.turns(n, axis)[1].T  # the whole cage lands on itself when turned one step
    d = np.linalg.norm(turned[:, None] - V[None], axis=2).min(1)
    assert d.max() < 1e-12


def test_radial_after_mirror_and_through_the_node():
    e = Engine()
    ball = e.create_node("field_sphere", params={"radius": 0.1})
    ball = ball["id"]
    node = e.retopo_new(ball, show=True)["node"]
    q = [[0.07, 0, 0.07], [0.09, 0, 0.03], [0.07, 0.05, 0.03], [0.05, 0.05, 0.07]]
    e.retopo_edit(node, "quad", points=q)
    e.retopo_edit(node, "mirror", axis="y")
    assert e.retopo_edit(node, "radial", count=3, axis="z")["radial"] == 3
    g = e.geometry(node)
    P = np.asarray(g.points)
    assert len(P) == 6 * 3
    assert np.abs(np.linalg.norm(P, axis=1) - 0.1).max() < 1e-6
    with pytest.raises(CommandError, match="radial needs"):
        e.retopo_edit(node, "radial", count=99, axis="z")
    e.undo()
    assert len(np.asarray(e.geometry(node).points)) == 6
