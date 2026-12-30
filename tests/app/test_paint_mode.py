# SPDX-License-Identifier: GPL-3.0-or-later
"""Paint mode in the app (docs/plans/field-painter.md gate G12): a box painted with the mouse and keys. The mode
row's Paint button enters it with the Paint box showing; the box's Add menu lays a smart material; two drags
with the mirror on paint red into one paint layer (red on both sides); the eraser takes the first stroke away
where it crosses it; the box puts the layer in a folder with a Dirt generator; Tab leaves; undo walks back to
the start. Runs tests/app/paint_bench.py in its own process, and
tests/app/paint_tools_bench.py for the later tools (docs/plans/painter-2.md)."""

import contextlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("slangpy")
pytestmark = pytest.mark.timeout(900)  # a slow Windows machine without a graphics card compiled for over 500 s (2026-12-29)

HERE = Path(__file__).resolve().parent


def bench(script: str, timeout: float = 840) -> dict:
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "ORRUNFX_VIEWPORT": "software"}
    p = subprocess.run([sys.executable, str(HERE / script)], env=env, capture_output=True, text=True,
                       timeout=timeout)  # fmt: skip
    line = next((ln for ln in p.stdout.splitlines() if ln.startswith("PAINT ")), None)
    if line is None and "Vulkan" in p.stderr and "device" in p.stderr.lower():
        pytest.skip("no Vulkan device for the paint kernels")
    assert line, f"exit code {p.returncode}\n" + p.stdout[-2000:] + p.stderr[-4000:]
    return json.loads(line[len("PAINT "):])


@pytest.fixture(scope="module")
def run():
    return bench("paint_bench.py")


@pytest.fixture(scope="module")
def tools():
    return bench("paint_tools_bench.py")


def test_paint_mode_enters_with_its_box(run):
    assert run["entered"] and run["box"]
    assert run["after_smart"] == ["fill", "fill"], "Chipped Paint's two fills, from the box's Add menu"


def test_drags_paint_one_layer_with_the_mirror(run):
    assert run["paint_layer"] == {"kind": "paint", "strokes": 2}
    for c in run["red_mid"]:  # the stroke and its mirror image
        assert c[0] > 0.7 and c[1] < 0.15, run["red_mid"]


def test_the_eraser_takes_the_stroke_away_where_it_crosses(run):
    here, mirror, beside = run["after_erase"]
    assert here[1] > 0.3, "the erased spot shows the material below again"
    assert mirror[0] > 0.7 and beside[0] > 0.7, "the mirror image and the rest of the stroke stay"


def test_folders_and_generators_from_the_box(run):
    assert run["rows"][:2] == [[0, "folder"], [1, "paint"]]
    assert run["folder_masks"] == ["generator"]


def test_tab_leaves_and_undo_walks_back(run):
    assert run["object_after_tab"]
    assert run["steps"] == 6 and run["back"]
    assert "Empty scene" not in run["note_after_tab"]  # the note is the scene's now, not the one from before


def test_the_mouse_never_starts_a_paint_cook(run):
    """The brush cursor and the picking read the shape under the paint: cooking the paint on the window's thread
    froze the app (for good, on a machine where it can't cook)."""
    assert run["cooks_on_the_mouse"] == []


RED = [0.85, 0.05, 0.04]


def test_fill_paints_the_face_under_the_click(tools):
    front, top = tools["front_top"]
    assert tools["fill_btn"] and front == pytest.approx([0.1, 0.2, 0.8], abs=0.03)
    assert top == pytest.approx([0.5, 0.5, 0.5], abs=0.03), "the face round the edge keeps its color"


def test_shift_click_steady_and_copies(tools):
    assert all(c == pytest.approx(RED, abs=0.03) for c in tools["line"])
    assert tools["steady_px"] == pytest.approx(40.0, abs=2.0), "the brush trails the cursor"
    assert tools["radial"] == {"count": 4, "axis": "z"}
    assert tools["round_back"][0] == pytest.approx(RED, abs=0.03), "the copy on the other side"


def test_smudge_and_clone(tools):
    assert tools["smudge"] == {"brush": "smudge", "strength": 0.7}
    r, _g, b = tools["smudged"][0]
    assert 0.2 < r < 0.8 and b > 0.15, "red dragged down into the blue"
    assert not tools["clone_first_click_paints"]
    assert tools["cloned"][0] == pytest.approx(RED, abs=0.05)


def test_a_path_is_clicked_ended_and_its_point_moved(tools):
    assert tools["path_points"] == 3 and tools["path_row"] == ["paint", 3]
    assert tools["path_moved"] == pytest.approx([0.0, -0.15, -0.04], abs=0.011)


def test_layer_menu_filters_and_the_node_behind_a_layer(tools):
    assert tools["duplicated"] == 1
    assert tools["mask_shown"] == ["mask", True] and tools["all_shown"] == ["picture", False]
    assert tools["kinds"] == ["fill", "filter", "paint"]
    node, picked, graph_open = tools["node"]
    assert node and picked == [node] and graph_open
    assert tools["node_menu"], "the paint nodes are in the node editor's Add menu"


def test_free_materials_open_the_library(tools):
    is_open, kind, says = tools["library"]
    assert is_open and kind == "material" and says.endswith("ambientCG could not be reached")
    assert tools["library_add"] == {"node": "crate_paint", "source": "polyhaven", "material": "oak", "resolution": "2k"}


def test_the_new_tools_never_cook_on_the_mouse(tools):
    assert tools["cooks_on_the_mouse"] == []


def test_layer_swatches_look_like_the_paint():
    """Layers store albedo as linear ACEScg; the box showed those numbers as sRGB, far too dark."""
    from orrunfx.paint.core.colors import srgb_to_acescg

    from orrunfx.app.paint_mode import _srgb_chip

    c = _srgb_chip([float(v) for v in srgb_to_acescg([[0.85, 0.05, 0.04]])[0]])
    assert c is not None and [round(v, 2) for v in (c.redF(), c.greenF(), c.blueF())] == [0.85, 0.05, 0.04]


@pytest.mark.parametrize("device,shading,goes,says", [
    (True, "solid", [], False), (True, "lit", [], False), (True, "rendered", [], False), (True, "wire", ["lit"], False),
    (None, "solid", [], True)])  # fmt: skip
def test_paint_mode_stays_in_a_view_that_shows_paint(device, shading, goes, says):
    from types import SimpleNamespace as NS

    from orrunfx.app.paint_mode import PaintMode

    went, said = [], []
    m = NS(view=NS(shading=shading, device=device), win=NS(set_shading=went.append, notice=lambda t, ms: said.append(t)))
    m.can_be_seen = lambda: PaintMode.can_be_seen(m)
    PaintMode._show_paint(m)
    assert went == goes and bool(said) == says
    assert bool(PaintMode.why_unseen(m)) == (says or bool(goes))


def test_the_active_layer_stays_the_same_layer_when_paths_shift():
    """A move, a new folder or an undo changes every layer's path: the active one is followed by what it is, so the
    next stroke never lands in another layer."""
    from types import SimpleNamespace

    from orrunfx.app.paint_mode import PaintMode, flat_rows

    a = {"kind": "paint", "name": "Paint", "node": "p1", "strokes": [{"d64": "aa", "channels": {"roughness": 0.1}}]}
    b = {"kind": "paint", "name": "Paint", "node": "p2", "strokes": [{"d64": "bb", "channels": {"roughness": 0.1}}]}

    def see(m, items):
        m.items, m.rows = items, flat_rows(items)
        PaintMode._follow_layer(m)
        return m.layer

    m = SimpleNamespace(layer="1", _key=None)
    assert see(m, [a, b]) == "1"
    assert see(m, [b, a]) == "0"
    assert see(m, [a, {"kind": "folder", "name": "F", "node": "f1", "layers": [{**b, "opacity": 0.5}]}]) == "1.0"
    assert see(m, [a]) is None


def test_two_layers_of_one_name_are_told_apart_by_their_nodes():
    from orrunfx.app.paint_mode import layer_key

    a = {"kind": "paint", "name": "Path", "path": True, "strokes": [{"path": {}}], "node": "path1"}
    b = {**a, "node": "path2"}
    assert layer_key([{"kind": "fill"}, a, b], "1") == layer_key([a, b], "0") != layer_key([a, b], "1")


def test_another_object_gets_none_of_the_last_ones_clicks():
    from types import SimpleNamespace

    from orrunfx.app.paint_mode import PaintMode

    pm = PaintMode.__new__(PaintMode)
    pm.node, pm.path, pm.source, pm.last = "a", [np.zeros(3)], np.zeros(3), np.zeros(3)
    pm.active, pm.layer = True, None
    pm.win = SimpleNamespace(engine=SimpleNamespace(paint_layers=lambda _n: {"node": None, "layers": []}))
    pm.shown = lambda: "a"
    with contextlib.suppress(AttributeError):  # the rest of a refresh needs the window
        pm.refresh()
    assert len(pm.path) == 1 and pm.source is not None
    pm.shown = lambda: "b"
    with contextlib.suppress(AttributeError):
        pm.refresh()
    assert (pm.node, pm.path, pm.source, pm.last) == ("b", [], None, None)


def _strokes():
    """A Paint mode with no window: (mode, what it sent as (node, layer), a stroke)."""
    from types import MethodType
    from types import SimpleNamespace as NS

    from orrunfx.app.paint_mode import PaintMode

    sent, rests = [], []
    m = NS(tool="paint", node="crate", layer=None, active=False, stroke=None, waiting=False, overlay=None, drying=[], _sent=[], _held=[],
           _made={}, view=NS(overlay_field=None, rest_view=rests.append), rests=rests)
    m.win = NS(notice=lambda *a: None, send_args=lambda c, a: sent.append((a["node"], a.get("layer"))))
    m._lit = lambda: True
    m._wet_colour = lambda: None
    m.paint_layer = lambda: m.layer
    m.shape_node = lambda n: n.removesuffix("_paint")  # (a first stroke puts a paint node on the shape and shows that)
    m.wait_for_paint = lambda: False
    m.stroke_args = lambda s: {} if m.layer is None else {"layer": m.layer}
    for f in ("send", "finish", "_send_held", "stop_waiting", "shown_now", "_dried", "on_done", "on_failed"):
        setattr(m, f, MethodType(getattr(PaintMode, f), m))
    return m, sent, {"points": [[0.0, 0.0, 0.0]], "radius": 0.1}


def test_two_quick_strokes_share_the_new_layer():
    """The second stroke waits for the layer the first one makes (a bot got two layers, 2026-12-25)."""
    m, sent, stroke = _strokes()
    m.finish(stroke)
    m.finish(stroke)
    assert sent == [("crate", None)] and len(m.drying) == 2, "the second is drawn wet and waits"
    m.on_done("paint_stroke", {"index": 0})
    assert sent == [("crate", None), ("crate", "0")] and not m._held and not m._made


def test_a_waiting_stroke_stays_on_the_object_it_was_drawn_on():
    m, sent, stroke = _strokes()
    m.finish(stroke)
    m.finish(stroke)
    m.node, m.layer = "ball", None  # another object is clicked before the first is back
    m.finish(stroke)
    m.finish(stroke)
    m.on_done("paint_stroke", {"index": 3})
    assert m.layer is None, "the crate's layer is not the ball's"
    assert sent[1:] == [("crate", "3"), ("ball", None)] and len(m._held) == 1
    m.on_done("paint_stroke", {"index": 3})
    m.on_done("paint_stroke", {"index": 0})
    assert sent[3:] == [("ball", "0")] and not m._held and m.layer == "0"
    m.on_failed("paint_stroke: no")
    assert not m._sent


def test_rendered_goes_on_when_a_stroke_came_to_nothing():
    m, _sent, stroke = _strokes()
    m.waiting, m.tool = True, "erase"  # no layer to erase on
    m.finish(stroke)
    assert not m.waiting and m.rests == [0.0]
    m.waiting, m.drying = True, [{"over": None}]
    m.stop_waiting()
    assert m.waiting, "paint is still on its way"
