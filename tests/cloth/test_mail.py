# SPDX-License-Identifier: GPL-3.0-or-later
"""Chainmail (cloth/mail.py): the rings link four at a time and never cross, and the fabric under them gives one way."""

import numpy as np
import pytest
from scipy.spatial import cKDTree

from orrunfx.cloth import mail as M
from orrunfx.cloth import materials
from orrunfx.cloth.describe import parse_outfit
from orrunfx.cloth.finish import finished
from orrunfx.cloth.outfit import OutfitError
from orrunfx.cloth.pattern import build_garment
from orrunfx.core.commands import CommandError, Engine
from orrunfx.scene.scene import Garment, Panel


def patch(w=0.08, h=0.08, wide=1.0, tall=1.0, inner=M.INNER, wire=M.WIRE):
    """A flat piece of mail, stretched along (``wide``) and across (``tall``) its rows."""
    g = Garment("m", [Panel("p", [(0, 0), (w, 0), (w, h), (0, h)], material="mail")], [], resolution=0.01, rings={"inner": inner, "wire": wire})
    gm = build_garment(g.panels, g.seams, g.resolution)
    return g, np.column_stack([gm.rest[:, 0] * wide, np.zeros(len(gm.rest)), gm.rest[:, 1] * tall])


def neighbours(at, inner=M.INNER, wire=M.WIRE):
    """For every two rings near each other: which, whether they are linked, and how near their wires' centre lines come."""
    r, a = 0.5 * (inner + wire), np.linspace(0, 2 * np.pi, 90, endpoint=False)
    line = at[:, None, :, 0] * (r * np.cos(a))[None, :, None] + at[:, None, :, 1] * (r * np.sin(a))[None, :, None] + at[:, None, :, 3]
    i, j = cKDTree(at[:, :, 3]).query_pairs(2 * r + wire, output_type="ndarray").T
    p = line[j] - at[i, None, :, 3]
    h = np.einsum("ekd,ed->ek", p, at[i, :, 2])
    gap = np.hypot(h, np.linalg.norm(p - h[..., None] * at[i, None, :, 2], axis=-1) - r).min(1)
    h1, p1 = np.roll(h, -1, 1), np.roll(p, -1, 1)
    cut = h * h1 < 0
    cross = np.linalg.norm(p + (p1 - p) * np.where(cut, h / np.where(cut, h - h1, 1.0), 0.0)[..., None], axis=-1)
    return i, j, ((cut & (cross < r)).sum(1) % 2) == 1, gap


@pytest.mark.parametrize(("inner", "wire"), [(0.008, 0.0015), (0.006, 0.0015), (0.010, 0.0012)])
def test_every_ring_holds_four_others_and_none_cross(inner, wire):
    g, x = patch(inner=inner, wire=wire)
    ((_, _, _, metal, at),) = finished(g, x).rings
    i, j, linked, gap = neighbours(at, inner, wire)
    links = np.bincount(np.concatenate([i[linked], j[linked]]), minlength=len(at))
    c = at[:, :, 3]
    inside = (np.abs(c[:, 0] - 0.04) < 0.025) & (np.abs(c[:, 2] - 0.04) < 0.025)
    assert metal == "mail" and inside.sum() > 20 and (links[inside] == 4).all()
    assert gap.min() > 0.97 * wire  # the wires touch at most


@pytest.mark.parametrize(("wide", "tall"), [(0.6, 1.0), (1.4, 0.92)])
def test_opened_and_closed_mail_stays_linked(wide, tall):
    ((*_, at),) = finished(*patch(wide=wide, tall=tall)).rings
    i, j, linked, gap = neighbours(at)
    links = np.bincount(np.concatenate([i[linked], j[linked]]), minlength=len(at))
    c = at[:, :, 3]
    inside = (np.abs(c[:, 0] - 0.04 * wide) < 0.02 * wide) & (np.abs(c[:, 2] - 0.04 * tall) < 0.02)
    assert (links[inside] == 4).all() and gap.min() > 0.8 * M.WIRE


def test_mail_gives_along_its_rows_and_locks_across_them():
    s = M.states()
    along, across = s.opens
    assert along > 1.4 and across < 1.15 and s.closes < 0.5
    assert s.hi[-1] < s.hi.max()  # opened wide, it gets shorter
    assert np.interp(s.px[-1], s.px, s.lean) < np.interp(s.px[0], s.px, s.lean)  # its rings lie down as it opens
    assert 7.0 < M.weight() < 13.0  # kilograms per square metre; a shirt of 1 to 1.4 m2 weighs about 10 kg
    f = materials.sheet("mail")
    assert f.lock > 0 and f.open_weft > 1.3 > f.open_warp >= 1.0


@pytest.mark.parametrize("ratio", [3.0, 13.0])
def test_rings_that_cannot_make_mail_are_refused(ratio):
    with pytest.raises(ValueError, match="times its wire"):
        M.states(ratio)


def test_words_for_mail():
    o, _ = parse_outfit("a quilted gambeson, a chain mail hauberk, a leather belt, a mail coif and a wool cloak")
    mail = [p for p in o.pieces if p.material == "mail"]
    assert [p.name for p in mail] == ["hauberk", "coif"] and mail[1].hood and mail[1].length == "shoulder"
    assert [p.kind for p in o.pieces].count("cape") == 2
    o, _ = parse_outfit("a knight in chainmail")
    assert [(p.kind, p.material) for p in o.pieces] == [("top", "mail")]


def test_ring_sizes_can_be_set_and_nonsense_is_refused():
    e = Engine()
    e.dress("a mail shirt")
    name = next(g.name for g in e.scene.garments)
    r = e.set_garment_trim(name, ring_inner=0.010)
    assert r["rings"] == {"inner": 0.010, "wire": M.WIRE}
    for bad in ({"ring_wire": 0.004}, {"quilting": 0.03}, {"binding": "mail"}):
        with pytest.raises(CommandError):
            e.set_garment_trim(name, **bad)
    e.undo()
    assert e.scene.garments[0].rings is None
    with pytest.raises((CommandError, OutfitError)):
        e.dress(outfit={"name": "x", "pieces": [{"kind": "belt", "material": "mail"}]})
    e.dress("a linen shirt", replace=True)
    with pytest.raises(CommandError, match="not chainmail"):
        e.set_garment_trim(e.scene.garments[0].name, ring_inner=0.01)
