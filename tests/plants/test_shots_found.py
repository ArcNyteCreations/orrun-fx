# SPDX-License-Identifier: GPL-3.0-or-later
"""What the first full-size pictures of plants showed to be wrong, kept right."""

from __future__ import annotations

import numpy as np
import pytest

from orrunfx.core import instances as I
from orrunfx.core import scene_view as SV
from orrunfx.core.commands import Engine
from orrunfx.plants import signs as S
from orrunfx.plants import stand
from orrunfx.plants.bark import around
from orrunfx.plants.communities import community
from orrunfx.plants.mesh import wood_mesh
from orrunfx.plants.plant import Plant
from orrunfx.plants.presets import preset
from orrunfx.scatter import Ground, Layer, Skin, scatter


def test_bark_has_no_seam_down_the_trunk():
    """Across every triangle the bark's place changes by no more than the triangle is wide: before, one strip held a whole turn."""
    s = preset("oak")
    q = wood_mesh(Plant(s, 1.0, S.wood_of(s, 90, 0, 1.0)), 8, twigs=False)
    w, P = np.asarray(q.attrs["wood"], float), q.P
    r = np.linalg.norm(w[:, 1:], axis=1)
    thick = r[q.T].min(1) > 0.15
    assert thick.sum() > 100
    for a, b in ((0, 1), (1, 2), (2, 0)):
        i, j = q.T[thick, a], q.T[thick, b]
        assert (np.linalg.norm(w[i, 1:] - w[j, 1:], axis=1) < 1.3 * np.linalg.norm(P[i] - P[j], axis=1) + 0.02).all()
    assert around([1.0], [0.25], [0.5]) == pytest.approx(np.array([[1.0, 0.0, 0.5]]), abs=1e-9)


@pytest.mark.parametrize("name", ["oak", "spruce", "pine", "birch"])
def test_trunks_are_not_wrung(name):
    sk = S.wood_of(preset(name), 60, 0, 1.0)
    i = np.flatnonzero((sk.order == 0) & (sk.parent >= 0) & sk.main)
    turn = np.degrees(np.arccos(np.clip((sk.side[i] * sk.side[sk.parent[i]]).sum(1), -1, 1)))
    assert turn.max() < 25  # a conifer's first joint was turned by 90


def test_a_burrow_goes_into_the_ground_all_round():
    for q in S.burrow(preset("oak"), 0.3, 1):
        used, count = np.unique(np.sort(np.concatenate([q.T[:, [0, 1]], q.T[:, [1, 2]], q.T[:, [2, 0]]]), axis=1), axis=0, return_counts=True)
        assert q.P[np.unique(used[count == 1]), 2].max() < -0.05  # its open edge


def test_small_plants_on_a_huge_land_cost_only_what_is_seen():
    far = Layer("grass", 1.0, camera={"eye": (900.0, -400.0, 2.0), "fade_from": 20, "fade_to": 40})
    huge = scatter(Ground((-5000, -5000, 5000, 5000)), far)  # 100 million places
    near = scatter(Ground((800, -500, 1000, -300)), far)
    assert 1000 < len(huge) and np.array_equal(np.sort(huge.id), np.sort(near.id))
    x = np.linspace(-5000, 5000, 101)
    P = np.array([[a, b, 0.0] for b in x for a in x])
    k = np.array([j * 101 + i for j in range(100) for i in range(100)])
    T = np.concatenate([np.stack([k, k + 1, k + 102], 1), np.stack([k, k + 102, k + 101], 1)])
    assert 1000 < len(scatter(Skin(P, T), far)) < 6000


def test_near_trees_share_the_leaves_a_picture_can_hold():
    trees = community("broadleaf forest")[0]
    now = stand.Now(eye=(0.0, 0.0, 1.7), whole=True)
    p = stand.lay(Ground((-60, -60, 60, 60)), trees, now)
    d = np.linalg.norm(p.P - [0, 0, 1.7], axis=1)
    n = stand._leaves(p, trees, now, d)
    assert 0 < n.sum() < 2 * stand.SHARED and (n[d > 90] == 0).all()
    same = p.thing == p.thing[np.argmin(d)]
    assert n[same][np.argmin(d[same])] >= np.median(n[same])


def test_a_single_tree_has_all_its_leaves_in_a_final():
    e = Engine()
    node = e.plants_add("one oak")["nodes"]["grown"]
    count = lambda: I.real(e.geometry(node)).count("prim")  # noqa: E731
    view = count()
    with SV.final():
        assert count() > 4 * view
    e.set_node_param(node, "full", "never")
    with SV.final():
        assert count() == view


def test_a_forest_is_drawn_without_wires_in_the_view():
    from orrunfx.app import geo_overlay as O

    e = Engine()
    e.create_node("box_mesh", "floor", {"size": (20.0, 20.0, 0.1)})
    node = e.plants_add("birch wood", size=12.0, on="floor")["nodes"]["plants"]
    g = e.geometry(node)
    m = O.build(g)
    assert m.copies is not None and not len(m.edges) and len(m.copies.M) >= g.count("point")
    assert np.allclose(m.box, m.copies.box)
    e.create_node("box_mesh", "crate", {})
    assert len(O.build(e.geometry("crate")).edges) and not O.build(e.geometry("crate")).fine


def test_leaves_keep_their_colour_while_the_view_moves():
    """The moving view runs no material graphs: things that share one still show each its own colour, not black."""
    from orrunfx.core.commands import Engine
    from orrunfx.render.orrun import build_scene, shot_from_engine
    from orrunrender.slang.renderer import core_scene

    e = Engine()
    for kind in ("one oak", "one birch"):
        e.plants_add(kind)
    sc = build_scene(shot_from_engine(e), 32, 24)[0]
    before = [m.material for m in sc.meshes]
    core = core_scene(sc)[0]
    assert [m.material for m in sc.meshes] == before  # the shot itself is as it was
    leaves = [np.asarray(core.materials[m.material].albedo) for m in core.meshes if "reflect" in (m.attrs or {}) or "reflect" in (m.copy_attrs or {})]
    assert leaves and all(c[1] > 0.05 for c in leaves)
    assert len(core.materials) < len(sc.materials) + len(sc.meshes) + 1
