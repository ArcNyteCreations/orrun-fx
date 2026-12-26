# SPDX-License-Identifier: GPL-3.0-or-later
"""U0 baseline (docs/UNIFIED_FIELD.md): the measurement runs on a small object and its byte counts agree with the
layouts the other docs state, so the recorded table can be trusted."""

import json

import numpy as np
import pytest

from orrunfx.unified import baseline


@pytest.fixture(scope="module")
def result(vulkan):
    return baseline.measure("hard", resolution=40, particles=5000, fibres=200)


def _row(result, kind, form_start):
    rows = [r for r in result["rows"] if r["kind"] == kind and r["form"].startswith(form_start)]
    assert len(rows) == 1, (kind, form_start, [r["form"] for r in result["rows"]])
    return rows[0]


def test_every_kind_is_measured(result):
    assert result["format"] == baseline.FORMAT
    assert {r["kind"] for r in result["rows"]} == {"quads", "triangles", "splats", "particles", "strands", "gas"}
    assert {r["where"] for r in result["rows"]} == {"memory", "disk"}
    for r in result["rows"]:
        assert r["elements"] > 0 and r["bytes"] > 0, r
    for c in result["conversions"]:
        assert c["elements"] > 0 and c["seconds"] >= 0, c
    json.dumps(result)  # the CLI writes it as is


def test_bytes_agree_with_the_documented_layouts(result):
    """Second method: the per-element sizes other docs give by hand."""
    assert _row(result, "splats", "splatchar SplatSet")["bytes_per_element"] == 184  # NATIVE_CORE.md
    assert _row(result, "splats", "SplatStore (f32")["bytes_per_element"] == pytest.approx(32, abs=0.5)
    assert _row(result, "splats", "SplatStore (q16")["bytes_per_element"] == pytest.approx(26, abs=0.5)
    assert _row(result, "strands", "HairSplats")["bytes_per_element"] == 82  # HAIR.md
    particle = _row(result, "particles", "Geometry")["bytes_per_element"]
    assert particle == pytest.approx(8 * (3 + 3 + 3 + 1 + 1 + 1), abs=0.01)  # P, v, Cd, pscale, age, id
    gas = _row(result, "gas", "TileGrid")
    assert gas["bytes_per_element"] == 4 * len(result["gas"]["fields"])  # float32 / int32 per field
    tri = _row(result, "triangles", "Geometry")
    assert tri["bytes"] >= result["triangles"] * (3 * 8 + 8 + 1)  # corners, prim start, closed flag


def test_surface_kinds_compare_per_area_and_per_brick(result):
    b = result["bricks"]
    assert b["bricks"] > 0 and b["voxels"] == 512 * b["bricks"]
    assert b["bricks"] <= b["mesher_band_bricks"]  # the mesher samples a wider band than the surface needs
    surface = [r for r in result["rows"] if "bytes_per_cm2" in r]
    assert len(surface) == len(b["break_even_bytes_per_voxel"]) >= 6
    for r in surface:
        key = f"{r['kind']}: {r['form']}"
        assert b["break_even_bytes_per_voxel"][key] == pytest.approx(r["bytes"] / b["voxels"])
        assert r["bytes_per_cm2"] == pytest.approx(r["bytes"] / result["area_cm2"])
    # the area is the object's: box faces minus the bore's openings plus the bore wall, within meshing error
    box = 2 * (1.0 * 0.6 + 1.0 * 0.4 + 0.6 * 0.4) * 1e4
    assert result["area_cm2"] == pytest.approx(box, rel=0.2)


def test_markdown_lists_every_row(result):
    text = baseline.markdown(result)
    assert text.count("\n| ") >= len(result["rows"]) + len(result["conversions"])


@pytest.mark.parametrize("obj", baseline.OBJECTS)
def test_reference_objects_are_solid(obj):
    f = baseline.reference_field(obj)
    lo, hi = (np.asarray(b) for b in f.bounds())
    assert f.distance(((lo + hi) / 2 + [0.3, 0, 0])[None])[0] < 0  # off the bore's axis, inside
    assert f.distance(hi[None] + 1.0)[0] > 0
