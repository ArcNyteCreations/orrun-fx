# SPDX-License-Identifier: GPL-3.0-or-later
"""Paint mode in the app (docs/plans/field-painter.md gate G12): a box painted with the mouse and keys. The mode
row's Paint button enters it with the Paint box showing; the box's Add menu lays a smart material; two drags
with the mirror on paint red into one paint layer (red on both sides); the eraser takes the first stroke away
where it crosses it; the box puts the layer in a folder with a Dirt generator; Tab leaves; undo walks back to
the start. Runs tests/app/paint_bench.py in its own process."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("slangpy")

HERE = Path(__file__).resolve().parent


@pytest.fixture(scope="module")
def run():
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "ORRUNFX_VIEWPORT": "software"}
    p = subprocess.run([sys.executable, str(HERE / "paint_bench.py")], env=env, capture_output=True, text=True,
                       timeout=500)  # fmt: skip
    line = next((ln for ln in p.stdout.splitlines() if ln.startswith("PAINT ")), None)
    if line is None and "Vulkan" in p.stderr and "device" in p.stderr.lower():
        pytest.skip("no Vulkan device for the paint kernels")
    assert line, p.stdout[-2000:] + p.stderr[-4000:]
    return json.loads(line[len("PAINT "):])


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


def test_layer_swatches_look_like_the_paint():
    """Layers store albedo as linear ACEScg; the box showed those numbers as sRGB, far too dark."""
    from splatchar.paint.colors import srgb_to_acescg

    from orrunfx.app.paint_mode import _srgb_chip

    c = _srgb_chip([float(v) for v in srgb_to_acescg([[0.85, 0.05, 0.04]])[0]])
    assert c is not None and [round(v, 2) for v in (c.redF(), c.greenF(), c.blueF())] == [0.85, 0.05, 0.04]


@pytest.mark.parametrize("adapter,shading,goes,says", [
    ("NVIDIA GeForce RTX 4090", "lit", ["rendered"], False), ("NVIDIA GeForce RTX 4090", "rendered", [], False),
    ("llvmpipe (LLVM 19)", "lit", [], True), (None, "solid", [], True)])  # fmt: skip
def test_paint_mode_goes_to_the_view_that_shows_paint(monkeypatch, adapter, shading, goes, says):
    """Lit and Solid draw a painted field plain grey: painting there showed nothing."""
    from types import SimpleNamespace as NS

    from orrunfx.app import view_modes as VM
    from orrunfx.app.paint_mode import PaintMode

    monkeypatch.setattr(VM, "renderer", lambda: None if adapter is None else object())
    went, said = [], []
    view = NS(shading=shading, device=NS(info=NS(adapter_name=adapter)))
    PaintMode._show_paint(NS(view=view, win=NS(set_shading=went.append, notice=lambda t, ms: said.append(t))))
    assert went == goes and bool(said) == says


def test_the_active_layer_stays_the_same_layer_when_paths_shift():
    """A move, a new folder or an undo changes every layer's path: the active one is followed by what it is, so the
    next stroke never lands in another layer."""
    from types import SimpleNamespace

    from orrunfx.app.paint_mode import PaintMode, flat_rows

    a = {"kind": "paint", "name": "Paint", "strokes": [{"d64": "aa", "channels": {"roughness": 0.1}}]}
    b = {"kind": "paint", "name": "Paint", "strokes": [{"d64": "bb", "channels": {"roughness": 0.1}}]}

    def see(m, items):
        m.items, m.rows = items, flat_rows(items)
        PaintMode._follow_layer(m)
        return m.layer

    m = SimpleNamespace(layer="1", _key=None)
    assert see(m, [a, b]) == "1"
    assert see(m, [b, a]) == "0"
    assert see(m, [a, {"kind": "folder", "name": "F", "layers": [{**b, "opacity": 0.5}]}]) == "1.0"
    assert see(m, [a]) is None
