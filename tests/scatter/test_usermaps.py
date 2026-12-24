# SPDX-License-Identifier: GPL-3.0-or-later
"""The user's own map: brushes, lines, spots, fills, crossings and change over time."""

import numpy as np
import pytest

from orrunfx import usermaps as M


def one(*marks, x=0.0, y=0.0, **k):
    return M.value({"name": "mist", "marks": list(marks), **{a: b for a, b in k.items() if a in ("join", "most")}}, x, y, k.get("land"), k.get("frame", 1.0))


LINE = {"kind": "line", "points": [[-50, 0], [50, 0]], "width": 10, "strength": 0.6, "soft": 0.5}
CROSS = {**LINE, "points": [[0, -50], [0, 50]]}


def test_an_empty_map_is_zero():
    assert one() == 0.0


def test_line_width_and_edge():
    y = np.array([0, 2.4, 3.75, 5.1])
    assert np.allclose(one(LINE, x=0 * y, y=y), [0.6, 0.6, 0.3, 0.0])


def test_points_of_a_line_have_their_own_numbers():
    k = {**LINE, "points": [[-50, 0, 4, 0.2, 0], [50, 0, 20, 1.0, 0]]}
    v = one(k, x=np.array([-49.99, 0, 49.99, -49, 49]), y=np.array([0, 0, 0, 5, 5]))
    assert np.allclose(v, [0.2, 0.6, 1.0, 0.0, 0.992], atol=1e-3)


def test_crossings():
    assert one(LINE, CROSS) == 1.0 and one(LINE, CROSS, most=2.0) == pytest.approx(1.2)
    assert one(LINE, CROSS, join="strongest") == pytest.approx(0.6)


def test_a_bent_line_stays_smooth_and_through_its_points():
    c = M.curve(np.array([[0, 0, 2], [10, 5, 4], [20, 0, 2.0]]), 0.5)
    assert np.isclose(np.linalg.norm(c[:, :2] - [10, 5], axis=1).min(), 0) and c[:, 2].max() <= 4 and c[:, 2].min() >= 2


def test_brush_and_eraser():
    b = {"kind": "brush", "points": [[0, 0], [10, 0]], "size": 3, "strength": 0.8, "soft": 0.0}
    e = {"kind": "spot", "at": [5, 0], "size": 1, "strength": 1.0, "soft": 0.0, "erase": True}
    assert np.allclose(one(b, e, x=np.array([0, 5, 8, 14.0]), y=0.0), [0.8, 0.0, 0.8, 0.0])  # a stroke doesn't add to itself


def test_fill_and_time():
    f = {"kind": "fill", "of": "hollow", "low": 0, "high": 10, "strength": {"keys": [[1, 0.0], [11, 1.0]]}}
    land = lambda name, x, y: x if name == "hollow" else None  # noqa: E731
    assert np.allclose(one(f, x=np.array([0, 5, 10.0]), land=land, frame=6), [0, 0.25, 0.5])
    with pytest.raises(M.MapError, match="give the map a terrain"):
        one(f)


def test_mistakes():
    for bad, why in (({"name": " "}, "needs a name"), ({"name": "a", "join": "mix"}, "join"), ({"name": "a", "marks": [{"kind": "line", "points": [[0, 0]]}]}, "needs points")):
        with pytest.raises(M.MapError, match=why):
            M.check(bad)
