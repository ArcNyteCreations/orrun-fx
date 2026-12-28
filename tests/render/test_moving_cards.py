# SPDX-License-Identifier: GPL-3.0-or-later
"""Cards with a picture of colour and opacity (lashes, brows) in Rendered's moving view: cut out, not solid blocks."""
import numpy as np
import pytest

from orrunfx.render.cards import FINEST, MOST, _Covered, _halves, _longest, cut_out

QUAD = np.array([[0, 0, 0], [0.02, 0, 0], [0.02, 0, 0.01], [0, 0, 0.01]], float)
TRIS = np.array([[0, 1, 2], [0, 2, 3]])
UV = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)


@pytest.fixture
def brow(tmp_path):
    """Upright dark hairs, a quarter of the width each, with clear gaps; the top half is only half there."""
    QImage = pytest.importorskip("PySide6.QtGui").QImage  # pictures are read with it; the Blender job has none

    a = np.zeros((64, 128, 4), np.uint8)
    a[..., :3] = 60, 30, 10
    a[:, np.arange(128) % 16 < 4, 3] = 255
    a[:32, :, 3] //= 2  # (rows of a picture start at the top)
    im = QImage(a.tobytes(), 128, 64, 512, QImage.Format.Format_RGBA8888)
    path = tmp_path / "brow.png"
    assert im.save(str(path))
    from orrunfx.core import pictures

    return pictures.source("image", str(path), "colour")


def _area(q):
    return 0.5 * np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1).sum()


def test_halving_keeps_the_area_and_the_winding():
    w = _halves(QUAD[TRIS], np.broadcast_to(np.eye(3), (2, 3, 3)))
    p = np.einsum("nvw,nwk->nvk", w, np.tile(QUAD[TRIS], (2, 1, 1)))
    assert len(p) == 4 and _area(p) == pytest.approx(2e-4) and np.allclose(w.sum(2), 1)
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    assert (n[:, 1] < 0).all()  # as the card's own two


def test_a_posed_card_moves_the_pieces_it_was_cut_into(brow, monkeypatch):
    from orrunfx.render import cards

    first = cut_out(QUAD, TRIS, UV, brow, 1)
    monkeypatch.setattr(cards, "_pieces", None)
    turned = QUAD[:, [1, 0, 2]] + [0, 0, 1]
    for (a, c), (b, d) in zip(first, cut_out(turned, TRIS, UV, brow, 1), strict=True):
        assert c == d and np.allclose(a[:, :, [1, 0, 2]] + [0, 0, 1], b, atol=1e-7)


@pytest.mark.parametrize("wrap", [0, 1])
def test_only_boxes_with_nothing_in_them_are_clear(wrap):
    from orrunfx.core import pictures

    cover = np.zeros((16, 32, 4), np.float32)
    cover[3, 5], cover[15, 0] = 1, 1
    rng = np.random.default_rng(0)
    at = rng.uniform(-1.5, 2.5, (400, 1, 2)) + rng.uniform(0, 0.15, (400, 3, 2))
    said = _Covered(cover[..., 0], wrap)(at)
    w = rng.dirichlet(np.ones(3), 300)
    uv = np.einsum("sk,nkc->nsc", w, at) * [32, 16] - 0.5
    i, j = np.floor(uv).astype(int).transpose(2, 0, 1)
    seen = np.max([pictures._texel(cover, wrap, i + a, j + b)[..., 0] for a in (0, 1) for b in (0, 1)], 0).max(1) > 0
    assert seen.any() and said[seen].all() and not said.all()


def test_a_card_keeps_what_its_picture_covers(brow):
    parts = cut_out(QUAD, TRIS, UV, brow, 1)
    q = np.concatenate([p for p, _ in parts])
    low = q[q.mean(1)[:, 2] < 0.005]
    assert _area(low) == pytest.approx(1e-4 * 0.25, rel=0.05)
    assert _area(q) - _area(low) == pytest.approx(1e-4 * 0.125, rel=0.08)
    x = q.mean(1)[:, 0] / 0.02 * 128 % 16
    assert ((x < 5) | (x > 15)).all()  # nothing in the gaps between the hairs
    from orrunfx.core.pictures import to_linear

    for _, colour in parts:
        assert np.allclose(colour, to_linear(np.array([60, 30, 10]) / 255), atol=2e-3)


def test_a_big_card_is_cut_coarser_and_a_clear_one_is_gone(brow, tmp_path):
    big = cut_out(QUAD * 200, TRIS, UV, brow, 1)
    assert 0 < sum(len(p) for p, _ in big) <= MOST
    fine = np.concatenate([p for p, _ in cut_out(QUAD, TRIS, UV, brow, 1)])
    assert _longest(fine).max() <= FINEST
    assert cut_out(QUAD, TRIS, UV * 0 + [10.5 / 128, 0.25], brow, 1) == []


def test_the_moving_view_draws_the_cut_card_and_the_film_the_whole(brow):
    pytest.importorskip("orrunrender")
    from orrunrender.scene import Camera, Scene
    from orrunrender.slang.film_preview import _drawn
    from orrunrender.slang.renderer import core_scene

    sc = Scene(Camera((0, -1, 0), (0, 0, 0), width=8, height=8))
    card = sc.add_mesh("k.brow", QUAD, TRIS, sc.add_material(name="brow"))
    card.moving = cut_out(QUAD, TRIS, UV, brow, 1)
    shade = sc.add_mesh("k.shade", QUAD, TRIS, 0)
    shade.moving = []
    plain = sc.add_mesh("wall", QUAD, TRIS, 0)
    core, _ = core_scene(sc)
    assert [m for m in core.meshes if any(m is x for x in (card, shade, plain))] == [plain]
    assert sum(len(m.triangles) for m in core.meshes) == 2 + sum(len(p) for p, _ in card.moving)
    assert len(sc.meshes) == 3 and sc.meshes[0] is card and len(sc.materials) < len(core.materials)
    film = _drawn(sc)
    assert [m.name for m in film.meshes] == ["k.brow", "k.shade", "wall"] and all(m.moving is None for m in film.meshes)
    assert card.moving  # the view's own scene keeps it


@pytest.mark.parametrize("view", [False, True])
def test_a_built_shot_has_the_card_whole_and_cut_out_for_the_view(brow, monkeypatch, view):
    """Through all of ``build_scene``, which gives the card its graph and says that its holes are only known there."""
    pytest.importorskip("orrunrender")
    from dataclasses import replace

    from orrunrender.slang.renderer import core_scene

    from orrunfx.core.commands import Engine
    from orrunfx.render import orrun as O

    says = {"picture": brow[1], "roughness": 0.5, "repeats": False}
    sheets = O._sheets

    def with_cards(b):
        sheets(b)
        O._sheet(b, "k.brow", "sheet", says, QUAD, TRIS, None, UV)
        O._sheet(b, "k.shade", "sheet", {**says, "shade": True}, QUAD, TRIS, None, UV)

    monkeypatch.setattr(O, "_sheets", with_cards)
    shot = O.shot_from_engine(Engine(), camera=O.ShotCamera((0, -1, 0), (0, 0, 0)))
    sc, _ = O.build_scene(replace(shot, view=view), 32, 32)
    card, shade = (next(m for m in sc.meshes if m.name == n) for n in ("k.brow", "k.shade"))
    assert sc.materials[card.material].opacity == sc.materials[shade.material].opacity == 0.0
    assert shade.moving == [] and bool(card.moving) == view
    if view:
        drawn = [m for m in core_scene(sc)[0].meshes if m.name.startswith("k.")]
        assert {m.name for m in drawn} == {"k.brow"} and sum(len(m.triangles) for m in drawn) == sum(len(p) for p, _ in card.moving)
