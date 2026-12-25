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


def _hit_wall(**kw):
    from orrunfx.core.commands import Engine

    e = Engine()
    e.create_object("breakable", "wall", position=[0, 0, 0.5], half_extents=[0.5, 0.06, 0.5], material="concrete", pieces=12, breaks=1,
                    max_pieces=60, impact=[0, 0, 0.5], anchored="on", shards=1500, **kw)  # fmt: skip
    e.create_object("rigid_box", "ram", position=[0, -0.3, 0.5], half_extents=[0.12] * 3, density=7800, velocity=[0, 14, 0])
    e.build()
    return e


def test_a_render_has_shards_and_the_inside_of_the_wall(vulkan):
    """P1 of docs/plans/destruction-film.md, by the pixels each object covers (Cryptomatte's ids)."""
    pytest.importorskip("orrunrender")
    from orrunfx.render import orrun as O
    from orrunrender.slang.aov import render_layers

    e = _hit_wall()
    e.step(5)
    shot = O.shot_from_engine(e, camera=O.ShotCamera((-1.2, 2.2, 0.9), (0.0, 0.2, 0.45)))
    sc, _ = O.build_scene(shot, 96, 72)
    out = render_layers(sc, 4)
    ranks, names = out.crypto["CryptoObject"]
    ids, share = ranks[..., 0].view(np.uint32), ranks[..., 1]

    def pixels(part: str) -> int:
        mine = [int(h, 16) for n, h in names.items() if n.startswith(part)]
        return int(((np.isin(ids, mine)) & (share > 0)).any(-1).sum())

    assert pixels("wall.inside") > 40 and pixels("wall.shards") > 40
    # the same frame without its dust is another picture
    assert len(shot.snap.dust)
    shot.snap.dust, shot.snap.dust_age = shot.snap.dust[:0], shot.snap.dust_age[:0]
    clean = render_layers(O.build_scene(shot, 96, 72)[0], 4)
    assert np.abs(clean.passes["Combined"][0] - out.passes["Combined"][0]).max() > 0.01


def test_blur_knows_shards_and_what_broke_in_the_shutter(vulkan):
    """P3 of docs/plans/destruction-film.md."""
    from orrunfx.core.snapshot import snapshot
    pytest.importorskip("orrunrender")
    from orrunfx.render import orrun as O

    e = _hit_wall()
    snaps = [snapshot(e, full=True)]
    while snaps[-1].cuts is None:
        assert len(snaps) < 8
        e.step(1)
        snaps.append(snapshot(e, full=True))
    shot = O.shot_from_engine(e)  # the frame it broke on; its pieces weren't there a frame ago
    e.step(1)
    sc, notes = O.build_motion_scene(shot, 64, 48, 0.5, snaps[-2], snapshot(e, full=True))
    by = {m.name: m for m in sc.meshes}
    assert not notes  # nothing had to be drawn sharp

    def goes(m) -> float:
        return float(np.linalg.norm(m.vertices_next - m.vertices_prev, axis=1).max())

    assert goes(by["wall"]) > 0.02 and goes(by["wall.inside"]) > 0.02 and goes(by["wall.shards"]) > 0.02
    old = goes(by["ram"])
    assert 0.1 < old < 2 * 14 / 24 * 1.1
    assert by["floor"].vertices_prev is None and by["floor"].vertices_next is None


def test_a_piece_about_to_break_moves_as_its_parts_will(vulkan):
    """Of the frame before a cut: the piece goes where the middle of its parts is a frame on, not where it broke."""
    from orrunfx.core.snapshot import snapshot
    from orrunfx.destruction import cuts

    e = _hit_wall()
    a = snapshot(e, full=True)
    while True:
        e.step(1)
        b = snapshot(e, full=True)
        if b.cuts is not None:
            break
        a = b
    had, tree = cuts.from_array(b.cuts), cuts.tree_of(e.scene)
    out = tree.wholes(b.bodies, had, [] if a.cuts is None else cuts.from_array(a.cuts))
    for c in had:
        if c.body < c.first and c.body in tree.owner:
            kids = b.bodies[c.first : c.first + c.count, :3]
            assert (out[c.body, :3] > kids.min(0) - 0.25).all() and (out[c.body, :3] < kids.max(0) + 0.25).all()
            assert out[c.body, 1] > a.bodies[c.body, 1]  # pushed on the way the ram goes


def test_a_render_uses_the_material_and_name_of_now(vulkan):
    """The pieces are kept from render to render; what they look like and are called follows the scene."""
    from types import SimpleNamespace

    from orrunfx.destruction import cuts
    from orrunfx.render import orrun as O
    from orrunfx.scene.scene import Scene

    def drawn(br):
        s = Scene()
        s.breakables.append(br)
        shot = SimpleNamespace(scene=s, snap=SimpleNamespace(bodies=None, cuts=None, chunks=None), hidden=set(), look=SimpleNamespace(materials={}))
        names = []
        b = SimpleNamespace(shot=shot, notes=[], sc=SimpleNamespace(meshes=[], own_motion={}), material=lambda *a, **k: None,
                            mesh=lambda name, *a, **k: names.append(name), solids=lambda n: 0)
        O._pieces(b)
        return cuts.tree_of(s), names

    old, a = drawn(Breakable("old", (0, 0, 1), (0.5, 0.1, 0.5), pieces=5, seed=2))
    new, b = drawn(Breakable("new", (0, 0, 1), (0.5, 0.1, 0.5), pieces=5, seed=2, material="brick"))
    assert a and b and all(n.startswith("old") for n in a) and all(n.startswith("new") for n in b)
