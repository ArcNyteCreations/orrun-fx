# SPDX-License-Identifier: GPL-3.0-or-later
"""Cloth as final renders draw it (cloth/finish.py): smooth, closed at its seams, as thick as asked, with its thread."""

import dataclasses
import json

import numpy as np
import pytest

from orrunfx.cloth import finish as F
from orrunfx.cloth.pattern import build_garment
from orrunfx.scene.scene import Garment, Panel, Seam


def tube(stitch=None, resolution=0.02, **more):
    """Two flat halves sewn into a tube 0.4 m round and 0.3 m high, draped as a true cylinder."""
    half = [(0.0, 0.0), (0.2, 0.0), (0.2, 0.3), (0.0, 0.3)]
    g = Garment("tube", [Panel("a", half, material="wool"), Panel("b", half, material="wool")],
                [Seam("a", 1, "b", 3, stitch=stitch), Seam("a", 3, "b", 1, stitch=stitch)], resolution=resolution, **more)
    gm = build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners)
    u = gm.rest[:, 0] + 0.2 * (gm.vertex_panel == 1)
    r = 0.4 / (2 * np.pi)
    return g, np.column_stack([r * np.cos(u / r), r * np.sin(u / r), gm.rest[:, 1]])


def volume(p, t):
    return abs(float(np.einsum("ij,ij->i", p[t[:, 0]], np.cross(p[t[:, 1]], p[t[:, 2]])).sum())) / 6


def open_edges(p, t):
    """Edges used once, after points in the same place are taken as one."""
    _, one = np.unique(np.round(p, 7), axis=0, return_inverse=True)
    e = np.sort(one.ravel()[np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])], axis=1)
    return int((np.unique(e, axis=0, return_counts=True)[1] == 1).sum())


@pytest.mark.parametrize("levels", [0, 1, 2])
def test_thickness_is_what_was_asked(levels):
    g, x = tube(solid_thickness=0.004, subdivisions=levels)
    d = F.finished(g, x)
    assert volume(d.points, d.triangles) == pytest.approx(0.4 * 0.3 * 0.004, rel=0.05)
    assert set(np.unique(d.panel)) == {0, 1} and len(d.uv) == len(d.points)


def test_seams_close_and_the_sheet_smooths():
    g, x = tube(solidify=False, subdivisions=2)
    d = F.finished(g, x)
    assert len(d.triangles) == 16 * len(build_garment(g.panels, g.seams, g.resolution).triangles)
    r = np.hypot(d.points[:, 0], d.points[:, 1])
    assert np.ptp(r) < 0.0035  # still the same tube, no dent along the seams
    assert open_edges(d.points, d.triangles) == open_edges(*(lambda e: (e.points, e.triangles))(F.finished(
        dataclasses.replace(g, subdivisions=0), x))) * 4  # only the two hems stay open
    assert d.points[:, 2].min() == pytest.approx(0.0, abs=1e-9) and d.points[:, 2].max() == pytest.approx(0.3, abs=1e-9)


def test_an_open_seam_is_not_pulled_shut():
    g, x = tube(solidify=False, subdivisions=1)
    gm = build_garment(g.panels, g.seams, g.resolution)
    x = x + np.where(gm.vertex_panel[:, None] == 1, [0.0, 0.1, 0.0], 0.0)
    d = F.finished(g, x)
    assert np.ptp(d.points[:, 1]) == pytest.approx(np.ptp(x[:, 1]), abs=2e-3)


def test_offset_moves_the_cloth_out():
    g, x = tube(solid_thickness=0.004, subdivisions=0)
    out = F.finished(dataclasses.replace(g, solid_offset=1.0), x)
    mid = F.finished(g, x)
    a, b = (np.hypot(d.points[:, 0], d.points[:, 1]).mean() for d in (out, mid))
    assert abs(a - b) == pytest.approx(0.002, rel=0.25)


def test_stitches_are_thread_lying_on_the_cloth():
    g, x = tube(stitch={"style": "thread", "color": [0.8, 0.1, 0.1]}, solid_thickness=0.003)
    d = F.finished(g, x)
    assert len(d.threads) == 1
    p, t, rgb = d.threads[0]
    assert rgb == pytest.approx((0.8, 0.1, 0.1)) and len(t) > 500 and open_edges(p, t) == 0
    off = np.abs(np.hypot(p[:, 0], p[:, 1]) - 0.4 / (2 * np.pi))
    assert 0.0 < off.max() < 0.005
    assert not F.finished(dataclasses.replace(g, render_stitches=False), x).threads


def test_stitches_go_with_a_cloth_that_is_moved_out():
    g, x = tube(stitch={"style": "thread", "color": [0.8, 0.1, 0.1]}, solid_thickness=0.01, quilt={"spacing": 0.05, "pattern": "channels"})
    out = F.finished(dataclasses.replace(g, solid_offset=1.0), x)
    for (p, _, _), (q, _, _) in zip(out.threads, F.finished(g, x).threads, strict=True):
        assert np.hypot(p[:, 0], p[:, 1]).mean() - np.hypot(q[:, 0], q[:, 1]).mean() == pytest.approx(0.005, rel=0.25)


def test_a_strap_has_its_thickness():
    n = 5
    u, v = (q.ravel() for q in np.meshgrid(np.linspace(0, 0.4, n), np.linspace(0, 0.03, n), indexing="ij"))
    i = np.arange(n * n).reshape(n, n)
    q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
    p, t = F.slab(np.column_stack([u, v, 0 * u]), np.concatenate([q[:, :3], q[:, [0, 2, 3]]]), 0.003)
    assert volume(p, t) == pytest.approx(0.4 * 0.03 * 0.003, rel=1e-6)  # closed, facing out


def test_quilting_puffs_no_further_than_there_is_room():
    """A quilted coat under another: its channels are pressed flat where the cloth over it lies close, and full where nothing does."""
    (g, x), (over, y) = tube(quilt={"spacing": 0.035, "pattern": "channels"}), tube()
    y[:, :2] *= 1.0 + 0.005 / np.linalg.norm(y[:, :2], axis=1, keepdims=True)
    n = len(F._cached(json.dumps(F._look_free(g), sort_keys=True, default=list), g.subdivisions, True).mesh.rest)

    def outer(d):
        return np.linalg.norm(d.points[:n, :2], axis=1)

    alone, under = outer(F.finished(g, x)), outer(F.finished(g, x, [(over, y)]))
    sheet = np.linalg.norm(y[:, :2], axis=1).mean()
    assert alone.max() > sheet + 0.001 and under.max() < sheet
    assert np.allclose(under[alone < sheet - 0.004], alone[alone < sheet - 0.004])


def test_a_layer_drawn_under_another_stays_under_it():
    """Two thick layers simulated a millimetre apart: each drawn with its thickness, the lower one would show through the upper."""
    (g, x), (over, y) = tube(), tube()
    y[:, :2] *= 1.0 + 0.001 / np.linalg.norm(y[:, :2], axis=1, keepdims=True)


    def faces(d):  # how far from the axis each point of the sheet has its inner and its outer face (both garments are the same mesh)
        n = len(F._cached(json.dumps(F._look_free(g), sort_keys=True, default=list), g.subdivisions, True).mesh.rest)
        two = np.linalg.norm(d.points[:2 * n, :2], axis=1).reshape(2, n)
        return two.min(0), two.max(0)

    away = np.abs(F.finished(over, y).points[:, 2] - 0.15) < 0.1  # (hems are rolled)
    inside = faces(F.finished(over, y))[0]
    away = away[:len(inside)]
    assert (faces(F.finished(g, x))[1] > inside + 0.001)[away].all()  # as simulated, it comes through
    assert (faces(F.finished(g, x, [(over, y)]))[1] < inside)[away].all()
    assert np.allclose(F.finished(g, x, [(over, y + [1.0, 0.0, 0.0])]).points, F.finished(g, x).points)  # nothing over it: as it was


def test_a_garment_that_can_tear_is_finished_until_it_rips():
    """Its solver returns twice as many points, the second half kept for rips: the render uses its own ones, and a ripped one is drawn
    as the plain sheet it is."""
    from types import SimpleNamespace

    from orrunfx.render.orrun import _untorn

    x, t = np.arange(24.0).reshape(8, 3), np.array([(0, 1, 2), (1, 2, 3)])
    g = SimpleNamespace(tear=1.0)
    assert np.array_equal(_untorn(g, {"points": x, "triangles": t}), x[:4])
    assert _untorn(g, {"points": x, "triangles": np.array([(0, 1, 2), (4, 2, 3)])}) is None
    assert len(_untorn(SimpleNamespace(tear=0.0), {"points": x, "triangles": t})) == 8
