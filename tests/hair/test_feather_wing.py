# SPDX-License-Identifier: GPL-3.0-or-later
"""A few main feathers driving a wing (docs/plans/feathers.md F4, F5 over a whole fold)."""

import numpy as np
import pytest

from orrunfx.hair import feather as F
from orrunfx.hair import feather_layers as FL
from orrunfx.hair import feather_wing as W

from test_feather_layers import crossings

OUT = np.array([1.0, 0.0, 0.0])
UP = np.array([0.0, 0.0, 1.0])


def wing(fold, rows=3, count=24, k=17):
    """Flight feathers and two rows of coverts on a plain folding arm: (sheets, layer, order)."""
    arm = W.arm_line(1.0, fold)
    P, N, t = W.main_feathers(arm, UP, W.Wing(fold=fold), OUT)
    at = np.linspace(0, len(P) - 1, count)
    Ps, Ns, wide, layer, order = [], [], [], [], []
    u = np.linspace(0, 1, k)
    for r in range(rows):
        q = at if r % 2 == 0 else at[:-1] + 0.5 * (at[1] - at[0])
        A, B = W.between(P, N, q, 0.55**r, arm, t)
        A = A + UP * 0.002 * r
        A, B, L = F.even_shafts(A, B, k)
        e = F.settings_edges([0.16, 0.3, 0.42][r], 0.35, 0.6, 0.8, 0.6, 0.12)
        Ps.append(A)
        Ns.append(B)
        wide.append(np.stack([np.interp(u, e[s][:, 0], np.abs(e[s][:, 1]), left=0) for s in range(2)])[None] * L[:, None, None])
        layer.append(np.full(len(q), r))
        order.append(-q)
    s = FL.Sheets(np.concatenate(Ps), np.concatenate(Ns), np.concatenate(wide), np.full(sum(map(len, Ps)), 0.6))
    return s, np.concatenate(layer), np.concatenate(order)


def _turned(P, N):
    a = 0.8
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, 0.6, -0.8], [0, 0.8, 0.6]])
    return P @ R.T + [0.3, -0.1, 0.7], N @ R.T


def _length(P):
    return np.linalg.norm(np.diff(P, axis=1), axis=2).sum(1)


def test_between_passes_through_the_main_feathers_and_keeps_lengths():
    arm = W.arm_line()
    P, N, t = W.main_feathers(arm, UP, W.Wing())
    A, B = W.between(P, N, np.arange(len(P), dtype=float), 1.0, arm, t)
    assert np.abs(A - P).max() < 1e-12 and np.abs(B - N).max() < 1e-9
    A, _ = W.between(P, N, np.linspace(0, len(P) - 1, 50), 1.0, arm, t)
    L = _length(A)
    assert np.all(np.diff(L) > -1e-9), "lengths grow evenly from the first main feather to the last"
    assert L.min() > 0.99 * _length(P).min() and L.max() < 1.01 * _length(P).max()


def test_feathers_follow_the_main_ones():
    arm0, arm1 = W.arm_line(1.0, 0.0), W.arm_line(1.0, 0.7)
    rest = W.main_feathers(arm0, UP, W.Wing(), OUT)
    now = W.main_feathers(arm1, UP, W.Wing(fold=0.7), OUT)
    P, N = W.between(rest[0], rest[1], np.linspace(0, 6, 40), 1.0, arm0, rest[2])
    # nothing moves: nothing moves
    A, B = W.follow(P, N, rest[:2], rest[:2])
    assert np.abs(A - P).max() < 1e-12 and np.abs(B - N).max() < 1e-6
    # all as one body
    A, B = W.follow(P, N, rest[:2], _turned(*rest[:2]))
    Q, M = _turned(P, N)
    assert np.abs(A - Q).max() < 1e-6 and np.abs(B - M).max() < 1e-6
    # a fold: the main ones go exactly where they are told, the others keep their length
    A, B = W.follow(rest[0], rest[1], rest[:2], now[:2])
    assert np.abs(A - now[0]).max() < 1e-9
    A, B = W.follow(P, N, rest[:2], now[:2])
    assert np.abs(_length(A) / _length(P) - 1).max() < 0.01


def _placed(layer, order):
    place = np.lexsort((order, layer))
    rank = np.empty(len(place), int)
    rank[place] = np.arange(len(place))
    return rank


@pytest.mark.parametrize("fold", [0.0, 0.2, 0.4, 0.55, 0.7, 0.85, 1.0])
def test_a_wing_never_crosses_itself_through_its_whole_fold(fold):
    s, layer, order = wing(fold)
    root = s.P[:, 0].copy()
    left = FL.separate(s, _placed(layer, order), gap=4e-4)
    assert crossings(s) == set()
    assert left.max() < 4e-4
    assert np.abs(s.P[:, 0] - root).max() == 0.0


def test_nothing_jumps_from_frame_to_frame():
    was, step = None, []
    for f in np.linspace(0.5, 0.52, 7):
        s, layer, order = wing(f)
        own = s.P.copy()
        FL.separate(s, _placed(layer, order), gap=4e-4)
        push = s.P - own  # what the layering adds on top of the fold itself
        if was is not None:
            step.append(np.linalg.norm(push - was, axis=2).max())
        was = push
    assert max(step) < 2.5e-3, step  # a fortieth of the fold is about 5 mm at the tips
