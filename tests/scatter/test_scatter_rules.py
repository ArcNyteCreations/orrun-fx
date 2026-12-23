# SPDX-License-Identifier: GPL-3.0-or-later
"""Scatter: the rules do what they say, and changing one thing leaves the rest where it was."""

import numpy as np
import pytest
from scipy.spatial import cKDTree

from orrunfx.scatter import Along, Ground, Layer, ScatterError, Skin, Within, scatter

BOX = (-50.0, -50.0, 50.0, 50.0)


def flat(**k):
    return scatter(Ground(BOX), dict(density=0.2, **k))


def test_density_and_ids_are_steady():
    a = flat()
    assert 0.95 * 2000 < len(a) < 1.05 * 2000
    assert len(np.unique(a.id)) == len(a)
    b = scatter(Ground((0.0, 0.0, 30.0, 30.0)), dict(density=0.2))
    same = a.P[np.isin(a.id, b.id)]
    assert len(same) == len(b) and np.allclose(np.sort(same[:, 0]), np.sort(b.P[:, 0]))  # a smaller area holds the same places


def test_by_chance_is_poisson():
    a = scatter(Ground((0, 0, 400.0, 400.0)), dict(density=0.05, even=False))
    n = np.histogram2d(a.P[:, 0], a.P[:, 1], bins=20, range=[[0, 400]] * 2)[0]
    assert abs(len(a) / 8000 - 1) < 0.05 and 0.75 < n.var() / n.mean() < 1.3
    assert len(np.unique(a.id)) == len(a)


def test_apart_holds_and_fills():
    a = flat(apart=2.0)
    d = cKDTree(a.P).query(a.P, k=2)[0][:, 1]
    assert d.min() >= 2.0
    free = flat()
    out = free.P[~np.isin(free.id, a.id)]
    assert cKDTree(a.P).query(out)[0].max() < 2.0  # nothing was taken away that had room


def test_room_uses_the_size_of_each():
    a = flat(weights=(1, 1), size=(0.5, 2.0), room=1.0, scale=(1.0, 1.0))
    i, j = cKDTree(a.P).query_pairs(4.0, output_type="ndarray").T
    assert (np.linalg.norm(a.P[i] - a.P[j], axis=1) >= a.radius[i] + a.radius[j] - 1e-9).all()


def test_layers_avoid_follow_and_shade():
    big = scatter(Ground(BOX), dict(name="trees", density=0.01, size=(3.0,), scale=(1.0, 1.0)))
    away = scatter(Ground(BOX), dict(density=1.0, near=[{"layer": "trees", "within": 3.0}]), [big])
    by = scatter(Ground(BOX), dict(density=1.0, near=[{"layer": "trees", "within": 3.0, "keep": "by"}]), [big])
    t = cKDTree(big.P[:, :2])
    assert t.query(away.P[:, :2])[0].min() > 3.0 and t.query(by.P[:, :2])[0].max() <= 3.0
    assert len(away) + len(by) == len(scatter(Ground(BOX), dict(density=1.0)))
    dark = scatter(Ground(BOX), dict(density=1.0, where=[{"what": "shade", "low": 0.5}]), [big])
    assert 0 < len(dark) <= len(by)
    with pytest.raises(ScatterError, match="no earlier layer"):
        scatter(Ground(BOX), dict(near=[{"layer": "rocks"}]), [big])


def test_a_map_of_the_users_drives_density():
    maps = lambda name, x, y: (x > 0) * 1.0 if name == "mist" else None  # noqa: E731
    a = scatter(Ground(BOX), dict(density=0.2, where=[{"what": "mist"}]), maps=maps)
    assert len(a) and a.P[:, 0].min() > 0
    with pytest.raises(ScatterError, match="nothing here is called 'fog'"):
        scatter(Ground(BOX), dict(where=[{"what": "fog"}]), maps=maps)


def test_standing_and_turning():
    P = np.array([[0, 0, 0], [10, 0, 10], [10, 10, 10], [0, 10, 0]], float)  # a 45 degree slope
    skin = Skin(P, [[0, 1, 2], [0, 2, 3]])
    up = scatter(skin, dict(density=1.0, align=0.0, scale=(1, 1)))
    on = scatter(skin, dict(density=1.0, align=1.0, scale=(1, 1), turn=(0, 0), face="downhill"))
    assert abs(len(up) - 141) <= 1
    assert np.allclose(up.A[:, :, 2], [0, 0, 1]) and np.allclose(on.A[:, :, 2], np.array([-1, 0, 1]) / 2**0.5)
    assert np.allclose(on.A[:, :, 1], np.array([-1, 0, -1]) / 2**0.5)  # +y looks down the hill
    assert np.allclose(np.einsum("nki,nkj->nij", up.A, up.A), np.eye(3)) and np.allclose(np.linalg.det(up.A), 1)
    assert np.allclose(np.linalg.det(scatter(skin, dict(density=1.0, flip=1.0, scale=(1, 1))).A), -1)


def test_by_hand():
    a = flat()
    k = int(a.id[7])
    b = flat(by_hand={"remove": [int(a.id[3])], "move": {str(k): {"at": [1.0, 2.0], "scale": 2.0}}, "add": [{"at": [60.0, 0.0], "scale": 3.0, "turn": 90.0}],
                      "erase": [{"at": [-40.0, -40.0], "size": 8.0}]})  # fmt: skip
    assert int(a.id[3]) not in b.id and np.allclose(b.P[b.id == k], [1, 2, 0]) and np.allclose(b.scale[b.id == k], 2 * a.scale[7])
    assert np.allclose(b.P[-1], [60, 0, 0]) and np.allclose(b.A[-1] @ [1, 0, 0], [0, 3, 0])
    assert np.hypot(*(b.P[:, :2] + 40).T).min() > 8.0


def test_curve_and_inside():
    c = scatter(Along([[[0, 0, 0], [10, 0, 0], [10, 10, 0]]]), dict(density=1.0, face="along", turn=(0, 0), scale=(1, 1)))
    assert len(c) == 20 and np.allclose(c.A[0] @ [0, 1, 0], [1, 0, 0]) and np.allclose(c.A[-1] @ [0, 1, 0], [0, 1, 0])
    v = np.array([[x, y, z] for x in (0, 4) for y in (0, 4) for z in (0, 4)], float)
    t = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
    w = scatter(Within(v, t), dict(density=5.0))
    assert abs(len(w) / 320 - 1) < 0.1 and w.P.min() >= 0 and w.P.max() <= 4


def test_camera_only_takes_away():
    a, b = flat(), flat(camera={"eye": (0, 0, 2), "look": (1, 0, 0), "angle": 50, "fade_from": 10, "fade_to": 40})
    assert 0 < len(b) < len(a) and np.isin(b.id, a.id).all()
    assert np.linalg.norm(b.P - [0, 0, 2], axis=1).max() < 40


def test_mistakes_are_said_plainly():
    for bad, why in ((dict(colour=1), "no colour"), (dict(scale=(0, 1)), "above 0"), (dict(weights=(0,)), "weight"), (dict(density=1e9), "Lower the density")):
        with pytest.raises(ScatterError, match=why):
            scatter(Ground(BOX), bad)
    assert Layer.of({"name": "a"}).name == "a"
