# SPDX-License-Identifier: GPL-3.0-or-later
"""How broken pieces look in a render: cracks still fit, the outside stays put, stones line up (destruction/looks.py)."""

import numpy as np
import pytest

from orrunfx.destruction import looks
from orrunfx.destruction.build import break_up, material_of
from orrunfx.scene.scene import Breakable

HALF = np.array([0.5, 0.1, 0.4])


@pytest.fixture(scope="module", params=["concrete", "oak", "brick"])
def wall(request):
    br = Breakable("w", (0, 0, 0.4), tuple(HALF), material=request.param, pieces=12)
    fr, m = break_up(br), material_of(br)
    size = (fr.volume / len(fr.pieces)) ** (1 / 3)
    drawn = [looks.render_piece(p, fr.style, m.interior, size, 0.02) for p in fr.pieces]
    return fr, m, drawn


def _rim(r):
    """Ends (N, 2, 3) of the edges where a drawn piece's outside meets its cracks: the crack lines one can see."""
    e = np.sort(r.faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1)
    inner = np.repeat(r.part >= 0, 3)
    a, b = (np.unique(e[k], axis=0) for k in (inner, ~inner))
    both, n = np.unique(np.concatenate([a, b]), axis=0, return_counts=True)
    return r.vertices[both[n == 2]]


def _far(p, seg):
    """Distance of each point to the nearest of the segments."""
    a, d = seg[:, 0], seg[:, 1] - seg[:, 0]
    t = np.clip(((p[:, None] - a) * d).sum(-1) / np.maximum((d * d).sum(-1), 1e-20), 0, 1)
    return np.linalg.norm(p[:, None] - a - t[..., None] * d, axis=-1).min(1)


def test_glued_pieces_still_fit(wall):
    """The crack lines on the outside are the same from both sides: P2 of docs/plans/destruction-film.md."""
    fr, _, drawn = wall
    rims = [_rim(r) + p.centre for p, r in zip(fr.pieces, drawn, strict=True)]
    gaps = [_far(rim[:, 0], np.concatenate([o for j, o in enumerate(rims) if j != i]))
            for i, rim in enumerate(rims) if len(rim)]
    assert np.concatenate(gaps).max() < 1.0e-4


def test_the_outside_stays_where_it_was(wall):
    fr, _, drawn = wall
    for p, r in zip(fr.pieces, drawn, strict=True):
        x = np.abs(r.vertices + p.centre - (0, 0, 0.4))
        over = (x - HALF).max(1)  # (a splinter that only touches an edge of the solid can stick out a little there)
        assert over.max() < 0.01 and (over > 0.003).mean() < 1e-3
        side = x[np.unique(r.faces[r.part < 0])] if (r.part < 0).any() else x[:0]
        assert len(side) == 0 or (np.abs(side - HALF).min(1) < 1e-6).all()


def test_relief_keeps_the_volume(wall):
    from orrunfx.destruction.fracture import mass_properties

    fr, _, drawn = wall
    assert sum(mass_properties(r.vertices, r.faces)[0] for r in drawn) == pytest.approx(fr.volume, rel=5e-3)


def test_inside_shows_what_it_is_made_of(wall):
    _, m, drawn = wall
    seen = np.unique(np.concatenate([r.part for r in drawn]))
    assert set(range(len(looks.PARTS[m.interior]))) <= set(seen.tolist())


@pytest.mark.parametrize("style", ["glass", "wood", "concrete", "stone"])
def test_shards_are_closed_shapes_about_the_size_they_collide_at(style):
    for v, f in looks.shard_shapes(style):
        e = np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1)
        assert (np.unique(e, axis=0, return_counts=True)[1] == 2).all()
        assert 0.4 < np.linalg.norm(v, axis=1).max() < 5.0
