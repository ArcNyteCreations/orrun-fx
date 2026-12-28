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


def test_a_hand_wears_a_smooth_mitten():
    from scipy.spatial import ConvexHull

    def arms(bend):  # a trunk with a bar each side that ends in two fingers
        p, t = [], []
        for x0, x1, y in ((-0.2, 0.2, 0.0), (0.15, 0.42, 0.0), (0.38, 0.5, 0.03), (0.38, 0.5, -0.03), (-0.42, -0.15, 0.0), (-0.5, -0.38, 0.03), (-0.5, -0.38, -0.03)):
            a, ta = slab(0.0, 9)
            a = a * [(x1 - x0) / 0.4, 0.05, 0.2] + [(x0 + x1) / 2, y * (1 + bend * (abs(a[:, :1]) > 0)[:, 0].mean()), 0.0]
            t.append(ta + sum(len(q) for q in p))
            p.append(a)
        return np.concatenate(p), np.concatenate(t)

    rest, tris = arms(0.0)
    frames = np.stack([rest, arms(0.5)[0]])
    out, t, r = F.mittens(frames, tris, rest)
    n = len(rest)
    np.testing.assert_array_equal(out[:, :n], frames)
    np.testing.assert_allclose(out[0, n:], r[n:])
    assert out.shape[1] == len(r) == n + 2 * len(F._globe()[0])
    for f, x in enumerate(out):
        tip = frames[f][rest[:, 0] > 0.42]
        e = ConvexHull(x[n:n + (len(r) - n) // 2]).equations
        assert (tip @ e[:, :3].T + e[:, 3]).max() < 0.003  # the fingers are inside
        tr = t[(t >= n).all(1)]
        a, b, c = (x[tr[:, k]] for k in range(3))
        assert np.einsum("ij,ij->i", a - x[n:].mean(0), np.cross(b - x[n:].mean(0), c - x[n:].mean(0))).sum() > 0  # facing out
    assert not (rest[t[(t < n).all(1)]][:, :, 0] > 0.45).all(1).any()  # and the hand itself is not met


def test_a_body_without_arms_keeps_its_shape():
    rest, tris = slab(0.0)
    out, t, r = F.mittens(rest[None], tris, np.zeros_like(rest))
    assert out.shape[1] == len(rest) and len(t) == len(tris)


def test_skin_hidden_under_base_clothes_is_left_out():
    rest, tris, half = two(0.3)
    shut, _, _ = two(0.004)
    skin, ts = slab(-0.008)  # the body under a waistband that covers it
    tris = np.concatenate([tris, ts + len(rest)])
    out, kept, _ = F.parted(np.stack([np.concatenate([rest, skin]), np.concatenate([shut, skin])]), tris, np.concatenate([rest, skin]), 0.012)
    n = 21 * 21
    inner = (np.abs(rest[:n, :2]) < 0.1).all(1)
    assert (out[1][half : half + n, 2] - out[1][:n, 2])[inner].min() > 0.010  # the waistband gives way
    top = (kept >= len(rest)) & (kept < len(rest) + n)
    x = out[0][kept[top.all(1)]]
    assert not (np.abs(x[:, :, :2]) < 0.15).all((1, 2)).any()  # and the skin under it is not met


def test_skin_cut_through_on_the_way_is_held():
    rest, tris, half = two(0.3)
    shut, _, _ = two(0.004)
    spike, ts = slab(0.0, 5)
    spike = spike[:, [0, 2, 1]] * [0.05, 0.1, 0.25] + [0.05, 0.05, 0.55]  # two upright plates
    down = spike - [0, 0, 1.0]  # from over both to under both, between two frames
    tris = np.concatenate([tris, ts + len(rest)])
    frames = np.stack([np.concatenate([rest, spike]), np.concatenate([shut, spike]), np.concatenate([shut, down])])
    _, kept, soft = F.parted(frames, tris, frames[0], 0.012)
    n = 21 * 21
    assert soft[:n].any()
    x = frames[2] * 0.45 + frames[1] * 0.55
    crossed = F._crossed(x, kept, np.ones(len(x), bool))
    assert crossed.any() and not soft[crossed].any()


def test_points_without_a_triangle_are_not_met():
    from orrunfx.solvers.cloth_bodies import _met

    frames = np.arange(2 * 6 * 3, dtype=float).reshape(2, 6, 3)
    out, tris, used = _met(frames, np.array([[5, 1, 2], [2, 1, 4]]))
    np.testing.assert_array_equal(used, [1, 2, 4, 5])
    np.testing.assert_array_equal(out[:, tris], frames[:, [[5, 1, 2], [2, 1, 4]]])


def test_loose_flakes_are_no_skin():
    _, t = slab(0.0, 5)
    flake = np.array([[100, 101, 102]])
    np.testing.assert_array_equal(F._whole(np.concatenate([t, flake]), 103), t)


def test_a_hem_moves_with_the_skin_under_it():
    a = np.linspace(-0.2, 0.2, 9)
    top, tt = slab(0.0)
    hem = np.stack([*np.meshgrid(a, a, indexing="ij"), np.full((9, 9), 0.006)], -1).reshape(-1, 3)
    i = np.arange(81).reshape(9, 9)
    q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
    rest = np.concatenate([top, hem])
    e = F.layers(rest, np.concatenate([tt, np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]) + len(top)]), F.LAYER)
    lo, hi = e.min(1), e.max(1)
    assert len(set(hi)) > 60 and (hi >= len(top)).all() and (np.abs(rest[lo, 2]) < 1e-9).all()  # the face under it, not the far side


def test_skin_gives_steadily():
    gave = np.zeros((12, 2))
    gave[4, 0] = 0.023  # a ray that found something in one frame only
    gave[8:, 1] = 0.02
    out = F._steady(gave)
    assert not out[:, 0].any() and (out[8:, 1] >= 0.02).all()
    assert np.abs(np.diff(out, axis=0)).max() <= F.PACE + 1e-9


def test_a_triangle_folded_onto_its_neighbour_is_found():
    """Two triangles share a corner; an edge of one goes through the other. A flat fan and an open fold are fine."""
    x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.5, 0.2, 0.3], [0.5, 0.2, -0.3], [2.0, 0, 0], [2.0, 1.0, 0.0]], float)
    tris = np.array([[0, 1, 2], [0, 3, 4], [1, 5, 6]])
    near = np.ones(len(x), bool)
    assert F.folded_over(x, tris, near).tolist() == [True, True, False]
    assert not F.folded_over(x + [0, 0, 1.0] * (np.arange(7) == 4)[:, None], tris, near).any()
    assert not F.folded_over(x, tris, np.arange(7) > 4).any()  # only where it was asked


def test_a_wrinkle_in_one_skin_is_no_fold():
    """A crease a few centimetres wide bends sharper, as the hem of base shorts does on a hip that moves: no hole may be cut there."""
    rest, tris = slab(0.0, 81)
    top = np.arange(len(rest)) < 81 * 81
    crease = np.exp(-((rest[:, 0] / 0.012) ** 2)) * top
    rest[:, 2] -= 0.004 * crease
    bent = rest - np.column_stack([np.zeros((len(rest), 2)), 0.012 * crease])
    bent[:, 0] -= np.clip(rest[:, 0], -0.012, 0.012) * 0.6 * top
    out, kept, soft = F.parted(np.stack([rest, bent, bent]), tris, rest, 0.021)
    assert len(kept) == len(tris) and not soft.any()
    np.testing.assert_allclose(out[1], bent)


def test_nothing_in_the_mitten_counts_as_outside():
    """The arm's end stands in its mitten: a cuff pushed in beside it was outside the arm, so nothing pushed it back out."""
    from scipy.spatial import ConvexHull

    a = 2 * np.pi * np.arange(24) / 24
    along = np.linspace(-0.5, 0.5, 401)
    thick = np.where(np.abs(along) < 0.435, 0.02, 0.042)  # an arm, and the hand's hull widening over its end
    rest = np.stack([np.column_stack([np.full(24, x), r * np.cos(a), r * np.sin(a)]) for x, r in zip(along, thick, strict=True)]).reshape(-1, 3)
    i, j = (q.ravel() for q in np.meshgrid(np.arange(400), np.arange(24), indexing="ij"))
    q = np.stack([i * 24 + j, i * 24 + (j + 1) % 24, (i + 1) * 24 + (j + 1) % 24, (i + 1) * 24 + j], 1)
    tris = np.concatenate([q[:, [0, 2, 1]], q[:, [0, 3, 2]]])
    if (F._normals(rest, tris)[200 * 24] * rest[200 * 24]).sum() < 0:
        tris = tris[:, ::-1]
    frames, t, _ = F.mittens(rest[None], tris, rest)
    hand = frames[0][len(rest) :]
    hand = hand[hand[:, 0] > 0]
    e = ConvexHull(hand).equations
    p = np.random.default_rng(0).uniform(hand.min(0), hand.max(0), (20000, 3))
    p = p[(p @ e[:, :3].T + e[:, 3]).max(1) < -0.004]
    x = np.concatenate([frames[0], p])
    outside = F._cast(F._near, x, np.zeros_like(x), t, 0.1)[len(frames[0]) :] >= 0
    assert len(p) > 500 and outside.mean() < 0.002  # 0.02 with the arm's end left in
