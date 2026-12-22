# SPDX-License-Identifier: GPL-3.0-or-later
"""The ready-made clouds over the whole sky, and lightning (docs/plans/sims-weather.md "The whole sky")."""

import dataclasses
import math

import numpy as np
import pytest

from orrunfx.weather import cover as C
from orrunfx.weather import lightning as LG
from orrunfx.weather.look import sparse

H = 150.0  # the viewport's


def flat(name, **kw):
    return C.patch(C.COVERS[name], 2 * H, 12, **kw)


def sky(name, **kw):
    return C.sky(C.COVERS[name] if isinstance(name, str) else name, H, (0.0, 0.0, 0.0), most=C.MOST[1], **kw)


@pytest.mark.parametrize("name", list(C.COVERS))
def test_a_patch_joins_up_with_itself(name):
    a = C._fine(C.COVERS[name], 2 * H, 40, 0.5, 0, {})
    for ax in (0, 1):
        steps = np.abs(np.diff(a, axis=ax, append=np.take(a, [0], ax))).mean(axis=tuple(k for k in range(3) if k != ax))
        assert steps[-1] <= 1.1 * steps[:-1].max() and steps[-1] < 3.0 * steps.mean()


def test_the_cover_amount_is_what_was_asked():
    c = dataclasses.replace(C.COVERS["broken"], rain=0.0)
    share = [float((C.patch(c, 300.0, 16, amount=a, seed=2).sum(2) > 1e-4).mean()) for a in (0.2, 0.5, 0.8)]
    assert np.allclose(share, (0.2, 0.5, 0.8), atol=0.12), share


def test_a_cover_rides_the_wind_and_changes_on_the_way():
    c = dataclasses.replace(C.COVERS["broken"], size=6000.0)
    a = C.patch(c, 2 * H, 12, wind=(10.0, 0.0)).sum(2)
    b = C.patch(c, 2 * H, 12, wind=(10.0, 0.0), time=2 * H * 2 / 10.0).sum(2)  # two voxels on
    same = [float(np.corrcoef(np.roll(a, k, 0).ravel(), b.ravel())[0, 1]) for k in range(5)]
    assert np.argmax(same) == 2 and 0.9 < same[2] < 0.99999


def test_the_whole_sky_is_held_once():
    v = sky("storm", detail=0.4)
    t, rows = C.whole(v)
    assert len(np.unique(t, axis=0)) == len(t) and rows.max() < len(v["density"])
    assert len(t) > 4 * len(v["density"])  # (and 14 times at the voxels that are drawn)
    assert np.hypot(*(t[:, :2].T * 8 * H)).max() > 0.95 * C.REACH
    m = v["period"] // 8
    assert m * 8 == v["period"]
    at = {}
    for q, r in zip(t.tolist(), rows.tolist(), strict=True):
        assert at.setdefault((q[0] % m, q[1] % m, q[2]), r) == r  # the same piece of sky a period on


def test_simulated_clouds_stand_in_an_opening():
    c = dataclasses.replace(C.COVERS["storm"], rain=0.0, scud=0.0)
    box = np.full((80, 80, 64), 0.002, np.float32)  # 12 km wide
    storm = sparse(box, (-40, -40, 8), H, (0.0, 0.0, 0.0))
    v = sky(c, storm=storm, detail=0.0)
    t, rows = C.whole(v)
    assert len(np.unique(t, axis=0)) == len(t)
    at = {tuple(q): r for q, r in zip(t.tolist(), rows.tolist(), strict=True)}

    def column(x, y):
        i, j = int(np.floor(x / H)), int(np.floor(y / H))
        return sum(float(v["density"][at[i // 8, j // 8, k]][i % 8, j % 8].sum()) for k in range(-1, 16) if (i // 8, j // 8, k) in at)

    far = np.mean([column(30_000 * math.cos(a), 30_000 * math.sin(a)) for a in np.linspace(0, 6.2, 40)])
    rim = np.mean([column(8_200 * math.cos(a), 8_200 * math.sin(a)) for a in np.linspace(0, 6.2, 40)])
    assert column(0.0, 0.0) >= 0.002 * 64 * 0.99  # all of the storm is there
    assert rim < 0.35 * far


@pytest.mark.parametrize("name", ["storm", "high"])
def test_nothing_of_the_storm_is_cut_away(name):
    """A narrow tower whose top spreads far out, over covers that lie low and high."""
    box = np.zeros((200, 200, 88), np.float32)
    box[80:120, 80:120, 6:80] = 0.003
    box[:, :, 36:64] = 0.0015  # 5.4 to 9.6 km up, 30 km wide
    storm = sparse(box, (-100, -100, 0), H, (0.0, 0.0, 0.0))
    v = sky(name, storm=storm, detail=0.0)
    t, rows = C.whole(v)
    assert len(np.unique(t, axis=0)) == len(t)
    at = {tuple(q): r for q, r in zip(t.tolist(), rows.tolist(), strict=True)}
    for q, d in zip(storm["tiles"].tolist(), storm["density"], strict=True):
        assert (v["density"][at[tuple(q)]] >= d - 1e-7).all()


def test_an_opening_is_the_same_sky_as_round_it():
    kw = {"wind": (9.0, 4.0), "time": 200.0, "most": 128}
    c, r = C.COVERS["broken"], C.PAD
    whole = C._fine(c, 2 * H, 24, 0.5, 3, kw)
    at, m = (100, -30), 60  # over the seam
    piece = C._fine(c, 2 * H, 24, 0.5, 3, kw, np.zeros((m + 2 * r,) * 2, np.float32), (at[0] - r, at[1] - r))
    i, j = (np.arange(2 * a, 2 * (a + m)) % 256 for a in at)
    assert np.allclose(piece, whole[np.ix_(i, j)], atol=1e-6 * whole.max() + 1e-9)


def test_the_billows_ride_along():
    kw = {"wind": (10.0, 0.0), "most": 128}
    c = C.COVERS["storm"]

    def billows(time):
        k = {**kw, "time": time}
        return C._fine(c, 2 * H, 24, 0.5, 0, k)[..., 16:40] - C._fine(c, 2 * H, 24, 0.0, 0, k)[..., 16:40]

    a, b = billows(0.0), billows(4 * H / 10.0)  # four voxels on
    same = [float(np.corrcoef(np.roll(a, k, 0).ravel(), b.ravel())[0, 1]) for k in range(7)]
    assert np.argmax(same) == 4, same


def test_the_viewport_and_the_render_show_the_same_sky():
    c = C.COVERS["storm"]
    for cell in (300.0, 500.0):
        a = C._fine(c, cell, 24, 0.0, 0, {"most": C.MOST[1] // 2, "time": 9.0, "wind": (9.0, 0.0)}).sum(2)
        b = C._fine(c, cell / 2, 48, 0.0, 0, {"most": C.MOST[0] // 2, "time": 9.0, "wind": (9.0, 0.0)}).sum(2)
        assert np.corrcoef(a.ravel(), b.reshape(256, 2, 256, 2).mean((1, 3)).ravel())[0, 1] > 0.95


def test_weather_that_runs_faster_moves_a_ready_made_sky_faster():
    from orrunfx.weather.presets import build

    w = build("clouds", "w")
    slow, fast = (dataclasses.replace(w, time_scale=k) for k in (1.0, 60.0))
    from orrunfx.solvers.weather import WeatherSolver

    def at(w, t):
        s = WeatherSolver(w.name)
        s.w, s.wind, s.rate, s._cover, s.time = w, (8.0, 0.0), np.zeros(2), {}, 0.0
        return s.volume(False, t)["density"]

    assert np.array_equal(at(fast, 1.0), at(slow, 60.0)) and not np.array_equal(at(fast, 1.0), at(fast, 0.0))


def test_the_patch_is_kept_while_nothing_changes():
    keep = {}
    kw = {"detail": 0.0, "keep": keep}
    sky("fair", **kw)
    was = keep["patch"][1]
    sky("fair", **kw)
    assert keep["patch"][1] is was
    sky("fair", time=60.0, wind=(9.0, 0.0), **kw)
    assert keep["patch"][1] is not was


def _flashes(rate, t0, t1, seed=3):
    return LG.flashes(rate, seed, t0, t1, (0.0, 0.0), 1500.0, 7000.0)


def test_lightning_strikes_as_often_as_asked_and_any_frame_can_come_first():
    every = [f for f in _flashes(20.0, 0.0, 1800.0) if 0.0 <= f.start < 1800.0]
    assert abs(len(every) - 600) < 4 * math.sqrt(600)
    assert 0.25 < np.mean([f.ground for f in every]) < 0.45
    f = every[10]
    g = next(g for g in _flashes(20.0, f.start, f.start + 0.02) if g.start == f.start)
    assert np.array_equal(f.path, g.path) and f.strokes == g.strokes


def test_a_higher_rate_only_adds_flashes():
    few, many = (_flashes(r, 0.0, 600.0) for r in (59.0, 61.0))
    paths = {f.path.tobytes() for f in many}
    assert len(many) > len(few) and all(f.path.tobytes() in paths for f in few)


def test_a_channel_is_crooked_and_reaches_the_ground():
    f = next(f for f in _flashes(20.0, 0.0, 300.0) if f.ground)
    d = np.diff(f.path, axis=0)
    length = np.linalg.norm(d, axis=1)
    assert f.path[-1, 2] == 0.0 and f.path[0, 2] > 1500.0
    assert 1.03 < length.sum() / np.linalg.norm(f.path[-1] - f.path[0]) < 1.8  # tortuosity
    assert f.light(f.start - 0.1, 0.02) == 0.0
    assert f.light(f.start, 0.02) > 0.4 > f.light(f.start + 1.5, 0.02)
    v, t = LG.tube(f.path, 2.0)
    assert len(v) == 5 * len(f.path) and t.max() < len(v) and np.isfinite(v).all()


def test_a_channel_is_drawn_as_far_as_the_clouds_let_it_be_seen():
    f = next(f for f in _flashes(20.0, 0.0, 300.0) if f.ground)
    eye = f.path[-1] + [6000.0, 0.0, 2.0]
    v = sky("grey", detail=0.0)  # its underside is some 1100 m up
    top = LG.seen_up_to(f, v, eye)
    path = LG.under(f.path, top)
    assert 700.0 < top < 1500.0 and path[:, 2].max() <= top and np.array_equal(path[-1], f.path[-1])
    clear = {**v, "density": np.zeros_like(v["density"])}
    assert len(LG.under(f.path, LG.seen_up_to(f, clear, eye))) >= len(f.path) - 1


def test_the_ground_goes_on_to_the_horizon_in_rings():
    from orrunfx.render.orrun import _round_a_square

    v, t = _round_a_square(-3.0, -2.0, 5.0, 6.0, 1000.0, 1.5)
    a, b, c = (v[t[:, k]] for k in range(3))
    area = 0.5 * np.cross(b - a, c - a)
    lo, hi = v.min(0), v.max(0)
    assert (area[:, 2] > 0.0).all() and (v[:, 2] == 1.5).all()  # face up, level
    assert lo[0] <= -1003.0 and hi[1] >= 1006.0
    assert np.isclose(area[:, 2].sum(), np.prod(hi[:2] - lo[:2]) - 64.0)  # no gap, no overlap, the square left open
    size = np.linalg.norm(b - a, axis=1)
    assert (size <= 1.42 * np.maximum(np.linalg.norm(a[:, :2] - [1.0, 2.0], axis=1), 4.0)).all()
