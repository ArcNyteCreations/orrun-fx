# SPDX-License-Identifier: GPL-3.0-or-later
"""Cards with a picture of colour and opacity (lashes, brows) in Rendered's moving view: cut out, not solid blocks."""
import numpy as np
import pytest

from orrunfx.render.cards import MOST, _cuts, cut_out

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


def test_cuts_fill_the_triangle_and_keep_its_winding():
    for k in (1, 2, 5):
        c = _cuts(k)
        assert len(c) == k * k
        flat = c[:, :, 1:]
        e, f = flat[:, 1] - flat[:, 0], flat[:, 2] - flat[:, 0]
        cross = e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]
        assert np.allclose(cross, 1.0 / k**2)
        assert np.allclose(c.sum(2), 1) and c.min() >= 0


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
