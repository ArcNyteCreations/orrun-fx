# SPDX-License-Identifier: GPL-3.0-or-later
"""Room for cloth where a body closes on itself (solvers/skin_folds.py)."""

import numpy as np

from orrunfx.solvers import skin_folds as F


def slab(z, n=21, up=True):
    """A flat box 0.4 m square and 0.1 m thick with its face at ``z``, body below (``up``) or above it."""
    a = np.linspace(-0.2, 0.2, n)
    x, y = (q.ravel() for q in np.meshgrid(a, a, indexing="ij"))
    s = 1.0 if up else -1.0
    p = np.concatenate([np.column_stack([x, y, np.full(n * n, z)]), np.column_stack([x, y, np.full(n * n, z - 0.1 * s)])])
    i = np.arange(n * n).reshape(n, n)
    q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
    t = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    t = np.concatenate([t, t[:, ::-1] + n * n])
    return p, t if up else t[:, ::-1]


def two(gap):
    (a, ta), (b, tb) = slab(0.0), slab(gap, up=False)
    return np.concatenate([a, b]), np.concatenate([ta, tb + len(a)]), len(a)


def test_closing_skins_are_drawn_back_and_let_go():
    rest, tris, half = two(0.3)
    shut, _, _ = two(0.004)
    out, kept, soft = F.parted(np.stack([rest, shut]), tris, rest, 0.012)
    np.testing.assert_allclose(out[0], rest)  # nothing closes there
    n = 21 * 21
    gap = out[1][half:half + n, 2] - out[1][:n, 2]
    inner = (np.abs(rest[:n, :2]) < 0.1).all(1)
    assert gap[inner].min() > 0.010 and len(kept) == len(tris)
    assert soft[:n][inner].all() and not soft[n:half].any()  # the far sides stay as they were


def test_a_body_that_stays_open_is_left_alone():
    rest, tris, _ = two(0.3)
    out, kept, soft = F.parted(np.stack([rest, rest + 0.01]), tris, rest, 0.012)
    np.testing.assert_allclose(out[1], rest + 0.01)
    assert len(kept) == len(tris) and not soft.any()


def test_skin_that_already_cuts_through_skin_is_not_let_go():
    x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.2, 0.2, -0.5], [0.3, 0.2, 0.5], [0.2, 0.3, 0.5], [3, 3, 3], [4, 3, 3], [3, 4, 3]], float)
    hit = F._crossed(x, np.arange(9).reshape(3, 3), np.ones(9, bool))
    assert hit[:6].all() and not hit[6:].any()
