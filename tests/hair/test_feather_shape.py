# SPDX-License-Identifier: GPL-3.0-or-later
"""Feather types from settings, drawn lines and pictures (docs/plans/feathers.md F1, F2, F6)."""

import numpy as np
import pytest

from orrunfx.hair import feather as F
from orrunfx.hair import feather_trace as FT


def _drawn():
    """A bent feather drawn in a tilted plane: its shaft and edges, and the frame it was made in."""
    t = np.linspace(0, 1, 80)
    shaft = np.column_stack([0.03 * t**2, 0.3 * t, 0 * t])
    T = F.unit(np.gradient(shaft, axis=0))
    side = np.column_stack([T[:, 1], -T[:, 0], 0 * t])
    v = np.clip((t - 0.15) / 0.85, 0, 1)
    w = np.sin(np.pi * v**0.8)
    left, right = shaft - side * (0.02 * w)[:, None], shaft + side * (0.045 * w)[:, None]
    keep = t >= 0.15
    return shaft, left[keep], right[keep]


def _tilted(q):
    a, b = 0.7, -0.4
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    R = R @ np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    return q @ R.T + [1.0, 2.0, 0.5]


def _off_line(p, line):
    a, d = line[:-1], np.diff(line, axis=0)
    k = np.clip(((p[:, None] - a) * d).sum(-1) / np.maximum((d * d).sum(1), 1e-18), 0, 1)
    return np.linalg.norm(p[:, None] - a - k[..., None] * d, axis=2).min(1)


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 0, 1), (1, 2, 0)])
@pytest.mark.parametrize("back", [(), (1,), (1, 2)])
def test_drawn_barbs_end_on_the_drawn_edges(order, back):
    shaft, left, right = _drawn()
    lines = [q[::-1] if k in back else q for k, q in enumerate((shaft, left, right))]
    t = FT.type_from_lines("a", [_tilted(lines[k]) for k in order], [False] * 3, F.Barbs())
    assert abs(t.length - np.linalg.norm(np.diff(shaft, axis=0), axis=1).sum()) < 1e-3
    g = F.to_geometry([t])
    P = np.asarray(g.P)
    size = np.diff(g.prim_start)
    ends = P[g.prim_start[1:] - 1][1:]
    assert (size[1:] == size[1]).all()
    # back into the drawing's own frame: the shaft leaves its root along +y there
    d = shaft - shaft[0]
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(d, axis=0), axis=1))])
    p = np.array([np.interp(0.12 * s[-1], s, d[:, k]) for k in range(2)])
    a = np.arctan2(p[0], p[1])
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    both = np.vstack([(left - shaft[0])[::-1], right - shaft[0]]) @ R.T
    assert _off_line(ends, both).max() < 0.01 * t.length


def test_an_outline_alone_and_drawn_barbs():
    shaft, left, right = _drawn()
    ring = np.vstack([left, right[::-1][1:-1]])
    t = FT.type_from_lines("a", [_tilted(ring)], [True], F.Barbs(), length=0.2)
    assert t.length == 0.2
    assert np.abs(t.barbs[1, :, -1, 1]).max() > 0.05
    wide = np.abs(t.barbs[:, :, -1, 1]).max(1).sum() * np.linalg.norm(np.diff(ring[: len(left)], axis=0), axis=1).sum()
    assert wide == pytest.approx(0.065, rel=0.12)
    mid = shaft[40]
    barb = np.linspace(mid, mid + [0.03, 0.008, 0], 5)  # nearly square to the shaft
    t = FT.type_from_lines("a", [shaft, left, right, barb], [False] * 4, F.Barbs(curve=0.0))
    b = t.barbs[1, t.count // 3]
    d = b[1] - b[0]
    assert np.degrees(np.arctan2(d[1], d[0])) > 60


def test_what_cannot_be_a_feather_says_so():
    line = np.column_stack([np.zeros(5), np.linspace(0, 1, 5), np.zeros(5)])
    with pytest.raises(FT.TraceError, match="straight line"):
        FT.type_from_lines("a", [line], [False], F.Barbs())
    with pytest.raises(FT.TraceError, match="nothing is drawn"):
        FT.type_from_lines("a", [], [], F.Barbs())
    with pytest.raises(FT.TraceError):
        FT.trace(np.ones((200, 100, 4)))


def _inside(ring: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Which points ``q`` (m, 2) lie in the closed line ``ring``: an odd number of its sides lie to their right."""
    a, b = ring, np.roll(ring, -1, 0)
    odd = np.zeros(len(q), bool)
    for (ax, ay), (bx, by) in zip(a, b, strict=True):
        if ay != by:
            odd ^= ((ay > q[:, 1]) != (by > q[:, 1])) & (q[:, 0] < ax + (q[:, 1] - ay) * (bx - ax) / (by - ay))
    return odd


def _picture(angle: float, alpha: bool):
    """A drawn feather with a known mask and shaft, turned by ``angle``."""
    h = w = 500
    y, x = np.mgrid[0:h, 0:w].astype(float)
    c, s = np.cos(angle), np.sin(angle)
    X, Y = (c * (x - 250) + s * (y - 250)) / 440, (-s * (x - 250) + c * (y - 250)) / 440 + 0.5
    bend = 0.12 * (Y - 0.5) ** 2 - 0.03
    v = np.clip((Y - 0.18) / 0.82, 0, 1)
    wide = np.sin(np.pi * v**0.75) ** 0.8
    d = X - bend
    vane = (Y > 0.18) & (Y < 1) & (d > -0.07 * wide) & (d < 0.16 * wide)
    quill = (Y > 0) & (Y < 1) & (np.abs(d) < 0.007 * (1.2 - Y))
    m = vane | quill
    rng = np.random.default_rng(1)
    rgba = np.zeros((h, w, 4))
    rgba[..., :3] = [0.93, 0.93, 0.95] - 0.08 * (x / w)[..., None]
    barb = 0.06 * np.sin((Y - np.abs(d)) * 260)
    brown = np.array([0.4, 0.28, 0.18]) + barb[..., None]
    brown = np.where(((Y * 6) % 1 < 0.4)[..., None], brown * 0.55, brown)
    rgba[vane, :3] = brown[vane]
    rgba[quill, :3] = [0.82, 0.74, 0.6]
    rgba[..., :3] += rng.normal(0, 0.012, (h, w, 3))
    rgba[..., 3] = m if alpha else 1.0
    u = np.linspace(0, 1, 200)
    L = np.column_stack([0.12 * (u - 0.5) ** 2 - 0.03, u - 0.5]) * 440
    shaft = np.column_stack([c * L[:, 0] - s * L[:, 1], s * L[:, 0] + c * L[:, 1]]) + 250
    return rgba, m, shaft, vane


@pytest.mark.parametrize("angle,alpha", [(0.0, False), (0.6, False), (2.6, True), (-1.5, False)])
def test_a_traced_picture_gives_the_outline_and_the_shaft(angle, alpha):
    rgba, mask, shaft, vane = _picture(angle, alpha)
    t = FT.trace(rgba)
    assert (t.mask & mask).sum() / (t.mask | mask).sum() > 0.97
    assert _off_line(t.shaft, shaft).max() < 0.015 * 440
    assert np.linalg.norm(t.shaft[0] - shaft[0]) < 0.03 * 440, "the quill end is the root"
    # the outline as edges, back in the picture
    u = np.linspace(0, 1, F.STATIONS)
    d = F.unit(np.gradient(t.shaft, axis=0))
    ring = []
    for e in t.edges:
        at = np.column_stack([np.interp(e[:, 0], u, t.shaft[:, k]) for k in range(2)])
        dd = F.unit(np.column_stack([np.interp(e[:, 0], u, d[:, k]) for k in range(2)]))
        ring.append(at + e[:, 1:] * t.length * np.column_stack([dd[:, 1], -dd[:, 0]]))
    y, x = np.mgrid[0:500, 0:500]
    got = _inside(np.vstack([ring[0], ring[1][::-1]]), np.column_stack([x.ravel(), y.ravel()])).reshape(500, 500)
    assert (got & vane).sum() / (got | vane).sum() > 0.97
    ft = FT.type_from_picture("a", rgba, F.Barbs(), 0.2)
    assert ft.cd[np.abs(ft.barbs[..., 1]) > 0.03][:, 0].max() < 0.6, "no backdrop in the colours"
    assert ft.cd[..., 0].min() < 0.3


def test_a_ruffled_feather_with_a_faint_shaft_is_traced_along_its_shaft():
    """As on photos of real body feathers: bright loose down, a pale streak near one rim and a shaft that hardly shows."""
    rgba, mask, shaft, vane = _picture(0.3, False)
    y, x = np.mgrid[0:500, 0:500].astype(float)
    c, s = np.cos(0.3), np.sin(0.3)
    X, Y = (c * (x - 250) + s * (y - 250)) / 440, (-s * (x - 250) + c * (y - 250)) / 440 + 0.5
    d = X - (0.12 * (Y - 0.5) ** 2 - 0.03)
    rng = np.random.default_rng(4)
    row = Y - 0.9 * np.abs(d)  # barbs lean up and away from the shaft, each with a brightness of its own
    barbs = np.interp(row, np.linspace(-1, 1, 500), rng.random(500))
    grey = 0.3 + 0.25 * barbs + 0.3 * np.exp(-(((Y - 0.4) / 0.12) ** 2)) * barbs
    grey += 0.25 * np.exp(-(((d - 0.09) / 0.006) ** 2)) * (Y > 0.35) * (Y < 0.65)
    grey += 0.06 * (np.abs(d) < 0.006)
    rgba[mask, :3] = grey[mask][:, None]
    rgba[~mask, :3] = 0.03 + rng.normal(0, 0.005, (int((~mask).sum()), 1))
    t = FT.trace(rgba)
    assert (t.mask & mask).sum() / (t.mask | mask).sum() > 0.96
    assert _off_line(t.shaft, shaft).max() < 0.02 * 440


def test_types_go_through_a_wire_unchanged():
    e = F.settings_edges(0.2, 0.3, 0.6, 0.5, 0.5, 0.15)
    a = F.make_type("a", 0.2, e, F.Barbs(down=0.2), cup=0.5)
    b = F.make_type("b", 0.05, e, F.Barbs())
    got = F.from_geometry(F.to_geometry([a, b]))
    assert [t.name for t in got] == ["a", "b"]
    for p, q in zip((a, b), got, strict=True):
        assert np.allclose(p.barbs, q.barbs) and np.allclose(p.cd, q.cd) and np.allclose(p.loose, q.loose)
        assert np.allclose(p.shaft, q.shaft, atol=1e-6) and p.length == q.length and p.cup == q.cup
    from orrunfx.core.geometry import Geometry

    with pytest.raises(ValueError, match="not feather types"):
        F.from_geometry(Geometry.from_points(np.zeros((3, 3))))


def test_barbules_close_a_firm_vane_and_leave_air_in_a_loose_one():
    """The look's comb of side fibres: what share of a barb is there, and that a shaft and a plain sheet stay whole."""
    from orrunfx.core import values as V
    from orrunfx.hair.feather_nodes import barbules

    rng = np.random.default_rng(3)
    here, tone = barbules()

    def share(apart, across=None):
        s = np.column_stack([rng.uniform(-1, 1, 20000) if across is None else np.full(20000, across), rng.uniform(0, 400, 20000),
                             np.full(20000, apart), rng.integers(0, 90, 20000)]).astype(np.float32)  # fmt: skip
        got, bright = V.evaluate([here, tone], 20000, {"strand": s})
        assert set(np.unique(got)) <= {0.0, 1.0} and 0.5 < np.min(bright) and np.max(bright) < 1.3
        return float(np.mean(got))

    firm, worn, loose = share(0.0), share(0.5), share(1.0)
    assert firm > 0.93 and 0.4 < worn < 0.75 and 0.1 < loose < 0.4
    assert share(1.0, across=0.0) == 1.0, "the stem of a barb is never cut"


def test_gaps_wear_a_vane_without_moving_its_shaft_ends():
    t = F.make_type("a", 0.2, F.settings_edges(0.25, 0.4, 0.6, 0.5, 0.5, 0.15), F.Barbs())
    whole, worn = (F.make_barbs([t], np.ones((1, 1)), np.zeros(1, bool), np.zeros(1, int), F.Vane(gaps=g)) for g in (0.0, 0.5))
    assert np.array_equal(whole.uv[..., 0, :], worn.uv[..., 0, :])
    assert whole.open.max() == 0.0 and worn.open[..., -1].mean() > worn.open[..., 0].mean() + 0.2
    a, b = (np.abs(m.uv[..., -1, 1]) for m in (whole, worn))
    assert (b <= a + 1e-12).all() and (b >= 0.87 * a).all(), "barbs only get shorter, and not by much"


def test_barbs_touch_and_lie_on_the_bent_sheet():
    """F6: a whole vane has no gaps between neighbours, however the shaft is bent."""
    t = F.make_type("a", 0.2, F.settings_edges(0.25, 0.4, 0.6, 0.5, 0.5, 0.15), F.Barbs(), cup=0.6)
    for shown in (1.0, 0.25):
        m = F.make_barbs([t], np.ones((1, 1)), np.zeros(1, bool), np.zeros(1, int), F.Vane(shown=shown, gaps=0.0))
        s = np.linspace(0, 1, 17)
        P = np.stack([0.06 * s**2, 0.19 * s, 0.05 * s**2], -1)[None]
        W, quads, uv = F.ribbons(P, np.tile([0.0, 0, 1], (1, 17, 1)), m, np.array([t.cup]), 0.0)
        flat = uv[0].reshape(-1, 2)
        rng = np.random.default_rng(0)
        q = np.column_stack([rng.uniform(0.3, 0.9, 1500), rng.uniform(-1, 1, 1500)])
        e = t.edges(q[:, 0])
        q[:, 1] *= 0.85 * np.where(q[:, 1] < 0, e[0], e[1])
        covered = np.zeros(len(q), bool)
        for f in quads:
            covered |= _inside(flat[f], q)
        assert covered.mean() > 0.995, q[~covered][:10]
        lay = F.on_shaft(P, np.tile([0.0, 0, 1], (1, 17, 1)), uv.reshape(1, -1, 2), np.array([t.cup]))
        assert np.abs(lay.reshape(W.shape) - W).max() < 1e-9
