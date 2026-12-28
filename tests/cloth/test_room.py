"""How roomy sewn clothes are: a piece far bigger than what is under it is reported, one cut to fit is not."""

import numpy as np
import pytest

from orrunfx.cloth import outfit as O
from orrunfx.cloth.fit import mesh_frame
from orrunfx.cloth.room import girths, too_big

from figures import figure


@pytest.fixture(scope="module")
def frame():
    x, t = figure()
    f, _ = mesh_frame(x, t)
    f.skin = x
    return f


def tube(cx, cy, r, z0, z1, n=48, m=30):
    a, z = np.meshgrid(np.linspace(0, 2 * np.pi, n, endpoint=False), np.linspace(z0, z1, m))
    x = np.stack([cx + r * np.cos(a), cy + r * np.sin(a), z], -1).reshape(-1, 3)
    i = np.arange((m - 1) * n)
    j = i - i % n + (i + 1) % n
    return x, np.concatenate([np.stack([i, j, i + n], 1), np.stack([j, j + n, i + n], 1)])


@pytest.mark.parametrize(("more", "faults"), [(0.06, False), (0.30, True)])
def test_a_top_is_too_big_when_it_stands_far_off_what_is_under_it(frame, more, faults):
    girth = max(frame.girth(z) for z in (frame.z_chest + 0.02, frame.z_waist)) + more
    x, t = tube(frame.cx, frame.cy, girth / (2 * np.pi), frame.z_crotch, frame.z_shoulder)
    got = girths(frame, {"a_shirt": (x, t, ["front"], np.zeros(len(t), int))})
    assert got["chest"]["a_shirt"] == pytest.approx(girth, rel=0.01)
    o = O.Outfit(pieces=[O.Piece("top", name="shirt", fit="fitted")])
    chest = [w for w in too_big(o, "a", got) if "chest" in w]
    assert bool(chest) == faults


def test_the_gap_of_an_open_front_is_not_room(frame):
    x, t = tube(frame.cx, frame.cy, 0.20, frame.z_crotch, frame.z_shoulder)
    a = np.arctan2(-(x[t][:, :, 1] - frame.cy), x[t][:, :, 0] - frame.cx)
    t = t[~(np.abs(a - np.pi / 2) < np.radians(50)).any(1)]  # a third of the way round is open
    got = girths(frame, {"a_coat": (x, t, ["front"], np.zeros(len(t), int))})["waist"]["a_coat"]
    assert 0.60 < got / (2 * np.pi * 0.20) < 0.74
