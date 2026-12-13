# SPDX-License-Identifier: GPL-3.0-or-later
"""C4: auto sewing, image to pattern, and the pattern picture for agents.

Auto sewing is checked against a reference: the outfit program's own seams. Each garment loses its seams and
auto_sew must find them again from where the panels sit and their lengths."""

import copy
import os

import numpy as np
import pytest

from orrunfx.cloth import autosew
from orrunfx.cloth.outfit import Outfit, build
from orrunfx.core.commands import CommandError, Engine

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _keys(seams):
    return {frozenset({(s.a, s.a_edge), (s.b, s.b_edge)}): s.reverse for s in seams}


@pytest.mark.parametrize("pieces", [
    [{"kind": "top"}],
    [{"kind": "top", "sleeves": "short"}],
    [{"kind": "top", "sleeves": "none", "fit": "loose"}],
    [{"kind": "skirt"}],
    [{"kind": "pants"}],
])  # fmt: skip
def test_auto_sew_finds_the_outfit_programs_own_seams(pieces):
    _, b = build(Outfit.from_dict({"name": "m", "pieces": pieces}))
    g = b.garments[0]
    ref = _keys(g.seams)
    bare = copy.deepcopy(g)
    bare.seams = []
    sug, notes = autosew.suggest(bare)
    got = _keys(sug)
    assert not notes
    assert set(ref) <= set(got), f"missed {[tuple(k) for k in ref if k not in got]}"
    assert all(got[k] == ref[k] for k in ref), "a seam came back twisted"
    found = [s for s in sug if frozenset({(s.a, s.a_edge), (s.b, s.b_edge)}) in ref]
    assert min(s.score for s in found) > 0.1  # the Auto sew button's threshold sews every real one
    # a sleeveless top's armholes face each other like a seam; anything else extra is a bug
    extra = [k for k in got if k not in ref]
    assert len(extra) <= (2 if pieces[0].get("sleeves") == "none" else 0), extra


def test_auto_sew_command_sews_the_gate_tunic_in_one_undo_step():
    e = Engine()
    e.new_scene("cloth_gate")
    g = e.scene.garments[0]
    ref = _keys(g.seams)
    for i in range(len(g.seams) - 1, -1, -1):
        e.remove_seam("tunic", i)
    look = e.auto_sew("tunic")
    assert look["suggestions"] and not e.scene.garments[0].seams  # looking changes nothing
    out = e.auto_sew("tunic", apply=True, min_score=0.1)
    assert out["added"] == len(ref) and _keys(e.scene.garments[0].seams) == ref
    e.undo()
    assert not e.scene.garments[0].seams
    with pytest.raises(CommandError):
        e.auto_sew("tunic", max_ratio=9)
    assert e.auto_sew("tunic", apply=True, min_score=2.0)["added"] == 0


def test_unplaced_panels_fall_back_to_lengths_and_say_so():
    e = Engine()
    e.create_object("garment", "g", panels=[{"name": "a", "outline": [[-0.2, -0.3], [0.2, -0.3], [0.2, 0.3], [-0.2, 0.3]],
                                             "position": [0, 0, 1.0], "rotation": [90, 0, 0]}])
    e.add_panel("g", "b", shape="rectangle", size=[0.4, 0.6], position=[0.01, 0, 1.0])
    out = e.auto_sew("g")
    assert out["notes"] and "arrange" in out["notes"][0]
    assert out["suggestions"] and all(s["score"] < 0.1 and s["gap"] is None for s in out["suggestions"])
    assert all(s["a"] != s["b"] for s in out["suggestions"])  # never a panel's hem to its own top
    assert e.auto_sew("g", apply=True, min_score=0.1)["added"] == 0  # the button's threshold sews none
    with pytest.raises(CommandError):
        e.auto_sew("g", apply=True, min_score="high")


def _picture(path, h=300, w=500):
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QColor, QImage, QPainter

    from orrunfx.render.preview import ensure_qt

    ensure_qt()
    img = QImage(w, h, QImage.Format_RGB32)
    img.fill(QColor(240, 238, 230))  # paper
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(QColor(40, 60, 140))
    p.setBrush(QColor(40, 60, 140))
    p.drawRect(50, 50, 200, 200)  # a 0.4 m square at width 1 m
    p.drawEllipse(QRectF(300, 75, 150, 150))  # a 0.3 m circle
    p.drawRect(480, 10, 3, 3)  # a speck
    p.end()
    img.save(str(path))
    return path


def test_trace_pattern_makes_panels_with_straight_and_curved_edges(tmp_path):
    pytest.importorskip("PySide6")
    from orrunfx.cloth.pattern import edge_lengths, outline_polygon, polygon_area

    path = _picture(tmp_path / "sheet.png")
    e = Engine()
    out = e.trace_pattern("sheet", str(path), width=1.0)
    g = e.scene.garments[0]
    assert g.name == "sheet" and [p.name for p in g.panels] == ["traced1", "traced2"]
    assert any("speck" in w for w in out["warnings"])
    sq, ci = g.panels
    assert len(sq.outline) == 4 and not sq.curves  # four corners, straight edges
    assert np.allclose(sorted(edge_lengths(sq.outline)), 0.4, atol=0.008)
    assert len(ci.curves) == len(ci.outline)  # a round piece: every edge a Bézier
    area = abs(polygon_area(outline_polygon(ci.outline, ci.curves)))
    assert area == pytest.approx(np.pi * 0.15**2, rel=0.03)
    assert np.allclose(sq.layout, (0.3, 0.3), atol=0.01)  # laid out where it was in the picture (v up)
    e.trace_pattern("sheet", str(path), width=1.0)  # into the same garment: new names, one more undo step
    g = e.scene.garments[0]
    assert len(g.panels) == 4
    from orrunfx.cloth.edit import layouts

    lay = layouts(g)
    old_right = max(outline_polygon(p.outline, p.curves)[:, 0].max() + lay[p.name][0] for p in g.panels[:2])
    new_left = min(outline_polygon(p.outline, p.curves)[:, 0].min() + lay[p.name][0] for p in g.panels[2:])
    assert new_left > old_right  # laid out beside the panels already there, not on top of them
    e.undo()
    assert len(e.scene.garments[0].panels) == 2
    e.undo()  # making the garment with its pieces was one step too
    assert not e.scene.garments
    with pytest.raises(CommandError):
        e.trace_pattern("sheet", str(tmp_path / "missing.png"))
    with pytest.raises(CommandError):
        e.trace_pattern("sheet", str(path), width=0)


def test_pattern_image_draws_edges_seams_and_suggestions(tmp_path):
    pytest.importorskip("PySide6")
    e = Engine()
    e.new_scene("cloth_gate")
    e.remove_seam("tunic", 0)
    out = e.pattern_image("tunic", width=800, path=str(tmp_path / "p.png"), suggestions=True)
    assert os.path.getsize(out["image"]) > 5000 and out["width"] == 800
    assert "2 panels, 3 seams, 1 suggested" in out["caption"] and "free edges:" in out["caption"]
    assert out["suggestions"][0]["a"] in ("front", "back")
    big = e.pattern_image("tunic", width=4000)
    assert big["width"] == 1568  # the image convention's clamp


def test_trace_keeps_real_corners_and_reads_outline_drawings(tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QColor, QImage, QPainter, QPen

    from orrunfx.cloth import trace as T

    img = QImage(400, 300, QImage.Format_RGB32)
    img.fill(QColor(255, 255, 255))
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(QColor(0, 0, 0))
    p.setBrush(QColor(0, 0, 0))
    p.drawChord(QRectF(20, 40, 200, 200), 0, 180 * 16)  # a half disc: two sharp corners, one curve
    p.setBrush(QColor(255, 255, 255))
    p.setPen(QPen(QColor(0, 0, 0), 1))
    p.drawRect(250, 60, 120, 180)  # a hairline outline drawing of a piece
    p.end()
    img.save(str(tmp_path / "d.png"))
    pieces, notes = T.trace(T.load_rgb(str(tmp_path / "d.png")), width=0.4)
    assert len(pieces) == 2 and not any("hole" in n for n in notes)
    rect = next(pc for pc in pieces if not pc.curves)
    assert len(rect.outline) == 4 and rect.size == pytest.approx((0.12, 0.18), abs=0.004)
    half = next(pc for pc in pieces if pc.curves)
    flat = np.array(half.outline)
    lo = flat[:, 1].min()
    assert sum(abs(v - lo) < 0.003 and abs(abs(u) - 0.1) < 0.004 for u, v in flat) == 2  # both diameter ends


def test_trace_pattern_refuses_bad_counts(tmp_path):
    pytest.importorskip("PySide6")
    path = _picture(tmp_path / "sheet.png")
    e = Engine()
    for bad in (0, True, 1.5):
        with pytest.raises(CommandError):
            e.trace_pattern("new", str(path), max_pieces=bad)
    assert not e.scene.garments
