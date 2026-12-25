# SPDX-License-Identifier: GPL-3.0-or-later
"""Overlapping bent feathers pushed apart (docs/plans/feathers.md F5). The check for crossings shares no code with the solver."""

import numpy as np
import pytest

from orrunfx.hair import feather as F
from orrunfx.hair import feather_layers as FL


def triangles(s, fine=3):
    """(S, t, 3, 3) each feather's sheet as triangles, from the shaft out to both edges, fine enough to follow its cup."""
    at = np.linspace(0, s.P.shape[1] - 1, fine * (s.P.shape[1] - 1) + 1)
    k = np.minimum(at.astype(int), s.P.shape[1] - 2)

    def rows(a):
        w = (at - k).reshape(-1, *([1] * (a.ndim - 2)))
        return a[:, k] * (1 - w) + a[:, k + 1] * w

    part = np.linspace(0, 1, 5)[1:]
    left, right = rows(s.wide[:, 0])[..., None], rows(s.wide[:, 1])[..., None]
    x = np.concatenate([-left * part[::-1], 0 * left, right * part], -1)
    z = -s.cup[:, None, None] * x * x / s.L[:, None, None]
    P = rows(s.P)[:, :, None] + x[..., None] * rows(s.X)[:, :, None] + z[..., None] * rows(s.N)[:, :, None]
    a, b, c, d = P[:, :-1, :-1], P[:, 1:, :-1], P[:, 1:, 1:], P[:, :-1, 1:]
    t = np.stack([np.stack([a, b, c], 3), np.stack([a, c, d], 3)], 3)
    return t.reshape(len(P), -1, 3, 3)


def crossings(s, deep=2e-5):
    """Pairs of sheets that cut each other: an edge of one goes through a triangle of the other, by more than ``deep`` metres."""
    from scipy.spatial import cKDTree

    T = triangles(s)
    lo, hi = T.min(2), T.max(2)  # (S, t, 3)
    S, n = T.shape[:2]
    cen, rad = 0.5 * (lo + hi).reshape(-1, 3), 0.5 * np.linalg.norm((hi - lo).reshape(-1, 3), axis=1)
    pr = cKDTree(cen).query_pairs(2 * rad.max(), output_type="ndarray")
    a, b = pr.T
    lo, hi = lo.reshape(-1, 3), hi.reshape(-1, 3)
    ok = (a // n != b // n) & (lo[a] <= hi[b]).all(1) & (lo[b] <= hi[a]).all(1)
    a, b = a[ok], b[ok]
    flat = T.reshape(-1, 3, 3)
    bad = set()
    for p, q in ((a, b), (b, a)):
        tri = flat[q]
        n_ = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        area = np.linalg.norm(n_, axis=1)
        good = area > 1e-14
        for e in range(3):
            o, d = flat[p][:, e], flat[p][:, (e + 1) % 3] - flat[p][:, e]
            with np.errstate(divide="ignore", invalid="ignore"):
                den = (d * n_).sum(1)
                t = ((tri[:, 0] - o) * n_).sum(1) / den
                x = o + t[:, None] * d
                w0 = (np.cross(tri[:, 2] - tri[:, 1], x - tri[:, 1]) * n_).sum(1) / area**2
                w1 = (np.cross(tri[:, 0] - tri[:, 2], x - tri[:, 2]) * n_).sum(1) / area**2
                h0 = np.abs(((o - tri[:, 0]) * n_).sum(1)) / area
                h1 = np.abs(((o + d - tri[:, 0]) * n_).sum(1)) / area
                hit = good & (t > 0) & (t < 1) & (w0 > 0) & (w1 > 0) & (w0 + w1 < 1) & (np.minimum(h0, h1) > deep)
            for u, v in zip(p[hit] // n, q[hit] // n, strict=True):
                bad.add((min(u, v), max(u, v)))
    return bad


def coat(rows=11, cols=11, length=0.06, width=0.024, seed=0, on=None, k=17, cup=1.0, noise=1.0):
    rng = np.random.default_rng(seed)
    r, c = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    root = np.stack([(c + 0.5 * (r % 2)) * 0.6 * width, -r * 0.28 * length, 0 * r], -1).reshape(-1, 3).astype(float)
    S = len(root)
    root[:, :2] += rng.normal(0, 0.0012, (S, 2)) * noise
    u = np.linspace(0, 1, k)
    L = length * rng.uniform(1 - 0.15 * noise, 1 + 0.15 * noise, S)
    a = rng.normal(0, 0.12, S) * noise
    lift = 0.08 + rng.normal(0, 0.05, S) * noise
    curl = rng.uniform(-0.5, 0.8, S) * noise
    d = np.stack([np.sin(a), -np.cos(a), 0 * a], 1)
    up = np.array([0.0, 0.0, 1.0])
    el = lift[:, None] + curl[:, None] * u
    seg = np.cos(el)[..., None] * d[:, None] + np.sin(el)[..., None] * up
    P = np.concatenate([np.zeros((S, 1, 3)), np.cumsum(0.5 * (seg[:, 1:] + seg[:, :-1]) / (k - 1), 1)], 1) * L[:, None, None] + root[:, None]
    N = np.tile(up, (S, k, 1))
    e = F.settings_edges(width / length, 0.45, 0.6, 0.7, 0.6, 0.12)
    wide = np.stack([np.interp(u, e[s][:, 0], np.abs(e[s][:, 1]), left=0) for s in range(2)])[None] * L[:, None, None]
    if on is not None:
        P, N = on(P)
    return FL.Sheets(P, N, wide, np.full(S, cup))


def ball(P, R=0.12):
    """A flat coat laid on a ball: height stays height."""
    x, y = P[..., 0] - P[:, 0, 0].mean(), P[..., 1] - P[:, 0, 1].mean()
    a = np.hypot(x, y) / R
    f = np.where(a > 1e-9, np.sin(a) / np.maximum(a, 1e-9), 1.0) / R
    n = np.stack([x * f, y * f, np.cos(a)], -1)
    return n * (R + P[..., 2:]), n


@pytest.mark.parametrize("on", [None, ball])
def test_a_coat_ends_up_without_crossings(on):
    s = coat(on=on)
    assert len(crossings(s)) > 50, "the test needs a tangle to start from"
    root, L = s.P[:, 0].copy(), s.L.copy()
    skin = None
    if on is ball:
        def skin(p):
            return np.linalg.norm(p, axis=1) - 0.12
    left = FL.separate(s, FL.rank(s), skin=skin)
    assert crossings(s) == set()
    assert left.max() < 3e-4
    assert np.abs(s.P[:, 0] - root).max() == 0.0
    got = np.linalg.norm(np.diff(s.P, axis=1), axis=2).sum(1)
    assert np.abs(got / L - 1).max() < 0.01
    if skin:
        d = skin(s.samples(np.arange(len(s.P)))[:, 2:].reshape(-1, 3))
        assert d.min() > -2e-4


def test_feathers_that_are_clear_stay_put():
    s = coat(rows=5, cols=5, noise=0.0)
    s.P = s.P + np.arange(25)[::-1, None, None] * np.array([0, 0, 0.012])  # stacked well apart, in order
    s.frame()
    P, N = s.P.copy(), s.N.copy()
    left = FL.separate(s, np.arange(25)[::-1])
    assert np.array_equal(s.P, P) and np.array_equal(s.N, N) and left.max() == 0.0


def test_order_shingles_and_layers_come_first():
    s = coat(rows=6, cols=6)
    r = FL.rank(s).reshape(6, 6)
    assert (np.diff(r.mean(1)) < 0).all(), "rows further down lie under those above, as tiles do"
    layer = (np.arange(36) % 6 == 0).astype(int)
    r = FL.rank(s, layer=layer)
    assert r[layer == 1].min() > r[layer == 0].max()


def test_the_least_rise_and_roll():
    rng = np.random.default_rng(0)
    q = rng.normal(0, 1, (200, 7))
    q[rng.random(q.shape) < 0.3] = -np.inf
    h, g = FL.rise_and_roll(q)
    assert (h[:, None] + FL.COLS * g[:, None] >= q - 1e-6).all()
    assert (h[q.max(1) <= 0] == 0).all()
    cost = h**2 + FL.ROLL_COST * g**2
    for dh, dg in rng.normal(0, 0.3, (300, 2)):  # no other choice is cheaper
        ok = ((h + dh)[:, None] + FL.COLS * (g + dg)[:, None] >= q).all(1)
        assert ((h + dh) ** 2 + FL.ROLL_COST * (g + dg) ** 2 >= cost - 1e-9)[ok].all()


def test_a_heap_where_a_coat_runs_together_lifts_nothing_else():
    """Feathers hanging down a ball all meet at its foot. The rest of the coat must lie as flat as if they did not."""
    k = 17
    rng = np.random.default_rng(1)
    z = np.linspace(-0.97, 0.9, 420)
    turn = np.arange(420) * 2.399963 + rng.normal(0, 0.03, 420)
    a = np.arccos(z)[:, None] + np.linspace(0, 0.3, k)  # each runs down its meridian and past the foot
    n = np.stack([np.sin(a) * np.cos(turn)[:, None], np.sin(a) * np.sin(turn)[:, None], np.cos(a)], -1)
    P = 0.2 * n * (1 + 0.04 * np.linspace(0, 1, k))[:, None]
    e = F.settings_edges(0.42, 0.45, 0.55, 0.6, 0.6, 0.1)
    wide = np.stack([np.interp(np.linspace(0, 1, k), e[s][:, 0], np.abs(e[s][:, 1]), left=0) for s in range(2)])[None] * 0.061
    s = FL.Sheets(P.copy(), n.copy(), np.repeat(wide, 420, 0), np.full(420, 0.7))
    left = FL.separate(s, FL.rank(s), 4e-4, skin=lambda p: np.linalg.norm(p, axis=1) - 0.2)
    clear = z > -0.4
    moved = np.linalg.norm(s.P - P, axis=2).max(1)
    assert moved[clear].max() < 0.012 and left[clear].max() < 4e-4
    assert not [p for p in crossings(s) if clear[list(p)].all()]
