# SPDX-License-Identifier: GPL-3.0-or-later
"""The pictures feather sheets wear: closed vanes, soft edges, a photo cut out of its backdrop (docs/FEATHERS.md "The picture")."""

from pathlib import Path

import numpy as np
import pytest
from test_feather_nodes import shape
from test_feather_shape import _picture

from orrunfx.core import pictures
from orrunfx.hair import feather as F
from orrunfx.hair import feather_card as FC
from orrunfx.hair import feather_trace as FT


@pytest.fixture(autouse=True)
def own_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("ORRUNFX_IMPORT_CACHE_DIR", str(tmp_path / "imports"))


def _type(**kw):
    return F.from_geometry(shape("a", **kw))[0]


def _middle(t, a):
    """Alpha well inside the vane: the upper half of the feather, out to 0.6 of its width there."""
    low, high, half = FC.frame(t)
    H, W = a.shape
    u, x = low + (np.arange(H) + 0.5) / H * (high - low), ((np.arange(W) + 0.5) / W * 2 - 1) * half
    out = []
    for side in range(2):
        end = t.barbs[side, :, -1]
        i = np.argsort(end[:, 0])
        wide = np.interp(u, end[i, 0], np.abs(end[i, 1]))
        me = (np.sign(x) == (-1, 1)[side])[None] & (np.abs(x)[None] < 0.6 * wide[:, None])
        out.append(a[me & ((u > 0.55) & (u < 0.85))[:, None]])
    return np.concatenate(out)


def test_a_vane_is_closed_with_a_soft_rim_and_splits_open_it():
    t = _type()
    whole = FC.draw(t, FC.Card(rows=512, splits=0.0, gaps=0.0))
    assert whole.min() >= 0 and whole.max() <= 1
    a = whole[..., 3]
    assert _middle(t, a).mean() > 0.97
    assert a[:, 0].max() < 0.05 and a[:, -1].max() < 0.05  # nothing is cut off at the picture's edge
    soft = ((a > 0.05) & (a < 0.95)).sum() / (a > 0.05).sum()
    assert 0.02 < soft < 0.6  # an alpha channel, not a stencil
    torn = FC.draw(t, FC.Card(rows=512, splits=8.0, split_size=2.0, split_depth=0.9))[..., 3]
    assert _middle(t, torn).mean() < _middle(t, a).mean() - 0.01


def test_pictures_of_a_type_differ_and_each_can_be_made_again():
    t, how = _type(), FC.Card(rows=256)
    a, b = FC.draw(t, how, 0), FC.draw(t, how, 1)
    assert np.abs(a - b).mean() > 0.005
    assert np.array_equal(a, FC.draw(t, how, 0))


def test_the_kept_file_reads_back_as_it_was_drawn_the_right_way_up():
    t, how = _type(), FC.Card(rows=256, kinds=2)
    s = FC.sheet(t, how)
    px = pictures.texels(pictures.source("image", s.path, "colour"))
    want = np.concatenate([FC.draw(t, how, k) for k in range(2)], 1)
    assert px.shape == want.shape and np.abs(px[..., 3] - want[..., 3]).max() < 0.01
    assert FC.sheet(t, how).path == s.path and FC.sheet(t, FC.Card(rows=256, kinds=2, seed=1)).path != s.path


@pytest.mark.parametrize("angle,alpha", [(0.6, False), (2.6, True)])
def test_a_traced_photo_is_cut_out_and_worn_straight(angle, alpha):
    rgba, *_ = _picture(angle, alpha)
    made = FT.type_from_picture("a", rgba, F.Barbs(), 0.2, keep=True)
    t = F.from_geometry(F.to_geometry([made]))[0]
    assert t.picture == made.picture and Path(t.picture).is_file()
    s = FC.sheet(t, FC.Card())
    assert s.kinds == 1 and s.path == t.picture
    px = pictures.texels(pictures.source("image", s.path, "colour"))
    a = px[..., 3]
    assert _middle(t, a).mean() > 0.95 and a[:, 0].max() < 0.05 and a[:, -1].max() < 0.05
    assert px[a > 0.9][:, 0].max() < 0.75  # the light backdrop is not in the colours
    Path(t.picture).unlink()
    assert FC.sheet(t, FC.Card(rows=256, kinds=1)).path != t.picture  # a lost photo: drawn from the traced shape and colours
