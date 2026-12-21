# SPDX-License-Identifier: GPL-3.0-or-later
"""The modeling build's app tools with the mouse and keys (docs/plans/modeling-build.md, part G): the Sculpt box's
brush tabs, a Box Mask gesture and Grow Mask, a Lasso Trim; Curve mode's clicks, E and C; Retopo mode's quads, R,
M and the UV layout box. Runs tests/app/modeling_bench.py in its own process (Sculpt needs the compiled core)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
if os.environ.get("ORRUNFX_REQUIRE_NATIVE") != "1":
    from orrunfx.core import native

    if not native.has("SculptStroke"):
        pytest.skip("Sculpt needs the compiled core (the Compiled core CI job runs this)", allow_module_level=True)

HERE = Path(__file__).resolve().parent


@pytest.fixture(scope="module")
def run():
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "ORRUNFX_VIEWPORT": "software"}
    p = subprocess.run([sys.executable, str(HERE / "modeling_bench.py")], env=env, capture_output=True, text=True,
                       timeout=1200)  # fmt: skip
    line = next((ln for ln in p.stdout.splitlines() if ln.startswith("MODELING ")), None)
    assert line, p.stdout[-2000:] + p.stderr[-4000:]
    assert "Traceback" not in p.stderr, p.stderr[-4000:]
    return json.loads(line[len("MODELING ") :])


def test_sculpt_box_groups_masks_and_trim(run):
    assert run["shape_tab_brush"] == "smooth"  # a tab picks its group's first brush
    assert "smooth" in run["shape_tab_visible"] and "blob" not in run["shape_tab_visible"]
    assert run["blob_layer"]
    assert run["ops"] == ["gesture", "mask_filter"]
    assert run["trim_nodes"] == ["field_boolean", "field_outline"]


def test_curve_mode_clicks_extrude_and_close(run):
    c = run["curve"]
    assert c["curve"] and c["points"] == 4 and c["type"] == "bezier"
    assert run["curve_after_e"] == 5
    assert run["curve_closed"] is True and run["sweep"] is True


def test_retopo_mode_quads_relax_mirror_and_uv(run):
    r = run["retopo"]
    assert r["faces"] == 2 and r["verts"] == 6  # the second quad reuses the shared edge's two corners
    assert run["retopo_after"]["mirror"] == "x"
    uv = run["uv"]
    assert uv is not None and uv["overlap"] == 0.0 and uv["uv_charts"] >= 1
