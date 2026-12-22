# SPDX-License-Identifier: GPL-3.0-or-later
"""Edge lists, hinges and colours give what the plain loops they replaced gave, in the same order
(docs/plans/slow-steps.md). The loops here are those loops, kept as the reference."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.core import tri_edges as TE
from orrunfx.solid import model as SM


def _pairs_loop(tris):
    seen, one, two = {}, [], []
    for t in tris.tolist():
        for k in range(3):
            side = (t[k], t[(k + 1) % 3], t[(k + 2) % 3])
            key = (min(side[:2]), max(side[:2]))
            if key in seen:
                one.append(seen.pop(key))
                two.append(side)
            else:
                seen[key] = side
    return np.array(one, np.int64).reshape(-1, 3), np.array(two, np.int64).reshape(-1, 3)


def _quads_loop(tris):
    opp = {}
    for t in tris.tolist():
        for k in range(3):
            a, b, c = t[k], t[(k + 1) % 3], t[(k + 2) % 3]
            opp.setdefault((min(a, b), max(a, b)), []).append((a, b, c))
    quads = [(*s[0], s[1][2]) for s in opp.values() if len(s) == 2]
    return np.array(list(opp), np.int64).reshape(-1, 2), np.array(quads, np.int64).reshape(-1, 4)


def _meshes():
    rng = np.random.default_rng(0)
    grid = SM.grid_cloth(9, 7, 1.0, 1.0)[1]
    return {
        "sheet": grid,
        "shuffled sheet": rng.permutation(grid),
        # edges with one, two, three, four and more faces, repeated faces, faces that use a vertex twice
        "soup": rng.integers(0, 12, (400, 3)),
        "far ids": grid + 5_000_000,
        "one face": grid[:1],
        "nothing": grid[:0],
    }


@pytest.mark.parametrize("name", list(_meshes()))
def test_edges_and_pairs_match_the_loops(name):
    t = _meshes()[name]
    for got, want in zip(TE.paired_sides(t) + TE.edges_and_quads(t), _pairs_loop(t) + _quads_loop(t), strict=True):
        assert got.dtype == np.int64
        assert np.array_equal(got, want)


def _bumpy_sheet():
    x, t = SM.grid_cloth(8, 6, 0.4, 0.3)
    return x + np.random.default_rng(2).normal(size=x.shape) * 0.004, t


def test_hinge_angles_and_lengths_match_one_hinge_at_a_time():
    x, t = _bumpy_sheet()
    x[9] = x[8]  # an edge of no length and flat faces: angle 0
    h, prm = SM.hinges_of(t, x, 2.0, 0.5)
    for row, p in zip(h, prm, strict=True):
        x0, x1, x2, x3 = x[row]
        e, n1, n2 = x3 - x2, np.cross(x2 - x0, x3 - x0), np.cross(x3 - x1, x2 - x1)
        el, l1, l2 = (np.linalg.norm(v) for v in (e, n1, n2))
        want = 0.0
        if el >= 1e-12 and l1 >= 1e-20 and l2 >= 1e-20:
            want = np.arctan2(np.cross(n1 / l1, n2 / l2) @ (e / el), (n1 / l1) @ (n2 / l2))
        assert p == pytest.approx([want, el, 2.0, 0.5], rel=1e-6, abs=1e-7)


@pytest.mark.parametrize("quadratic", [False, True])
def test_a_cloth_sheet_matches_one_triangle_at_a_time(quadratic):
    x, t = _bumpy_sheet()
    m = SM.SolidModel(np.zeros((2, 3)), np.ones(2))  # vertices already there: the sheet's ids start after them
    start = m.add_cloth(x, t, density=0.2, mu=100.0, lam=50.0, bend=1e-5, damping=0.1, quadratic=quadratic)
    assert start == 2
    assert np.array_equal(m.tri, t + 2)
    mass = np.zeros(len(x))
    area = {}
    for (a, b, c), p in zip(t.tolist(), m.tri_p, strict=True):
        e1, e2 = x[b] - x[a], x[c] - x[a]
        n = np.cross(e1, e2)
        s = 0.5 * np.linalg.norm(n)
        u = e1 / np.linalg.norm(e1)
        w = np.cross(n / np.linalg.norm(n), u)
        rest = np.linalg.inv([[e1 @ u, e2 @ u], [e1 @ w, e2 @ w]]).ravel()
        assert p[:4] == pytest.approx(rest, rel=1e-6, abs=1e-6 * np.abs(rest).max())
        assert p[4:] == pytest.approx([s, 100.0, 50.0, 0.1], rel=1e-6)
        mass[[a, b, c]] += 0.2 * s / 3
        for i, j in ((a, b), (b, c), (c, a)):
            area[min(i, j), max(i, j)] = area.get((min(i, j), max(i, j)), 0.0) + s
    assert m.mass[2:] == pytest.approx(mass, rel=1e-6)
    for (_, _, a, b), p, q in zip((m.hinge - 2).tolist(), m.hinge_p, m.hinge_q, strict=True):
        both = area[min(a, b), max(a, b)]
        if quadratic:
            assert q[4] == pytest.approx(1e-5 / both, rel=1e-6)
            assert abs(q[:4].sum()) < 1e-5 * np.abs(q[:4]).max()  # moving the hinge as a whole costs nothing
        else:
            assert p[2] == pytest.approx(SM.DIHEDRAL_C * 1e-5 * np.linalg.norm(x[b] - x[a]) / both, rel=1e-6)


def test_vertex_colours_are_the_first_free_ones():
    x, t = _bumpy_sheet()
    m = SM.SolidModel(np.zeros((0, 3)), np.zeros(0))
    m.add_cloth(x, t, 0.2, 100.0, 50.0, 1e-5)
    m.mass[5] = 0.0  # held still: no colour
    near = [set() for _ in x]
    for row in m.tri.tolist() + m.hinge.tolist():
        for v in row:
            near[v] |= set(row) - {v}
    col = {}
    for v in range(len(x)):
        if v != 5:
            used = {col[w] for w in near[v] if w in col}
            col[v] = next(c for c in range(99) if c not in used)
    ids, offs, counts = SM.colour(m)
    assert ids.tolist() == sorted(col, key=lambda v: (col[v], v))
    assert counts.tolist() == np.bincount(list(col.values())).tolist()
    assert offs.tolist() == [0, *np.cumsum(counts)[:-1].tolist()]


def test_constraint_colours_are_the_first_free_ones():
    pytest.importorskip("warp")
    from orrunfx.destruction.crumple import colour

    rows = np.random.default_rng(3).integers(0, 30, (200, 4))
    groups, used = [], []
    for i, row in enumerate(rows.tolist()):
        g = next((k for k, u in enumerate(used) if not u & set(row)), len(used))
        if g == len(used):
            groups.append([])
            used.append(set())
        groups[g].append(i)
        used[g] |= set(row)
    assert [g.tolist() for g in colour(rows, 30)] == groups
    assert colour(rows[:0], 30) == []
