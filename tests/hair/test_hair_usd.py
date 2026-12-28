# SPDX-License-Identifier: GPL-3.0-or-later
"""Hair H4: fibres out as USD (BasisCurves + ribbons) for Cycles, matching the groom exactly."""

import re

import numpy as np
import pytest

from orrunfx.core.commands import CommandError, Engine
from orrunfx.hair import KINDS, Strands
from orrunfx.hair.usd import KIND_NAMES, ribbon_width


def _engine(kind="hair", count=400, sim=False):
    e = Engine()
    e.create_node("sphere_mesh", "head", {"radius": 0.1, "rows": 24, "columns": 48, "center": [0, 0, 1.0]})
    e.create_node("hair_roots", "roots", {"count": count, "seed": 1})
    e.create_node("groom_fibres", "groom", {"kind": kind, "length": 0.12, "segments": 12, "melanin": 0.7,
                                            "redness": 0.3})
    for a in [("head", "geometry", "roots", "skin"), ("roots", "roots", "groom", "roots"),
              ("head", "geometry", "groom", "skin")]:
        e.connect(*a)
    if sim:
        e.create_node("hair_sim", "sim", {"wind": [3.0, 0.0, 0.0]})
        e.connect("groom", "fibres", "sim", "fibres")
        e.connect("head", "geometry", "sim", "body")
    return e


def _array(text: str, name: str) -> np.ndarray:
    m = re.search(rf"{re.escape(name)} = \[([^\]]*)\]", text)
    return np.array([float(v) for v in re.findall(r"-?[\d.]+(?:e-?\d+)?", m.group(1))])


def test_still_groom_matches_exactly(tmp_path):
    e = _engine()
    st = Strands.from_geometry(e.geometry("groom"))
    res = e.export_hair("groom", str(tmp_path / "g.usda"))
    assert res["curves"] == len(st) == 400 and res["ribbons"] == 0 and res["frames"] == 1
    text = (tmp_path / "g.usda").read_text()
    assert 'uniform token wrap = "pinned"' in text and 'basis = "catmullRom"' in text
    counts = _array(text, "int[] curveVertexCounts")
    assert np.array_equal(counts, st.counts)
    pts = _array(text, "point3f[] points").reshape(-1, 3)
    assert np.abs(pts - st.points).max() < 1e-6 * 2  # 6 significant digits at 1 m
    widths = _array(text, "float[] widths")
    assert np.allclose(widths, 2 * st.width, rtol=1e-4)  # USD widths are diameters
    assert np.allclose(_array(text, "float[] primvars:melanin"), 0.7)
    assert np.allclose(_array(text, "float[] primvars:melanin_redness"), 0.3)
    assert set(_array(text, "int[] primvars:kind_index")) == {KIND_NAMES.index("hair")}


def test_feathers_become_ribbons(tmp_path):
    e = _engine("feather", count=50)
    res = e.export_hair("groom", str(tmp_path / "f.usda"))
    assert res["ribbons"] == 50 and res["curves"] == 0
    text = (tmp_path / "f.usda").read_text()
    pts = _array(text, "point3f[] points").reshape(-1, 3)
    n = 13
    assert len(pts) == 50 * 2 * n and len(_array(text, "int[] faceVertexIndices")) == 50 * (n - 1) * 4
    a, b = pts[0::2].reshape(50, n, 3), pts[1::2].reshape(50, n, 3)
    w = np.linalg.norm(a - b, axis=2)
    assert np.allclose(w, ribbon_width("feather", np.linspace(0, 1, n))[None], atol=1e-5)
    assert w[:, 0].max() < 1e-6 and w.max() == pytest.approx(KINDS["feather"].width, rel=0.05)  # bare quill


@pytest.mark.usefixtures("vulkan")
def test_simulated_groom_writes_time_samples(tmp_path):
    e = _engine(sim=True, count=100)
    res = e.export_hair("sim", str(tmp_path / "s.usda"), start=0, end=3)
    assert res["frames"] == 4 and res["start"] == 0 and res["end"] == 3
    text = (tmp_path / "s.usda").read_text()
    assert "points.timeSamples" in text and "endTimeCode = 3" in text
    f3 = Strands.from_geometry(e.geometry("sim", frame=3)).points
    m = re.search(r"\n\s+3: \[([^\]]*)\]", text)
    pts = np.array([float(v) for v in re.findall(r"-?[\d.]+(?:e-?\d+)?", m.group(1))]).reshape(-1, 3)
    assert np.abs(pts - f3).max() < 2e-6


def test_binary_usdc_and_errors(tmp_path):
    e = _engine(count=50)
    with pytest.raises(CommandError, match="no node"):
        e.export_hair("nope", str(tmp_path / "x.usda"))
    with pytest.raises(CommandError, match="usda or .usdc"):
        e.export_hair("groom", str(tmp_path / "x.abc"))
    with pytest.raises(CommandError, match="both start and end"):
        e.export_hair("groom", str(tmp_path / "x.usda"), start=0)
    with pytest.raises(CommandError, match="fibres"):
        e.export_hair("head", str(tmp_path / "x.usda"))
    pxr = pytest.importorskip("pxr")
    res = e.export_hair("groom", str(tmp_path / "g.usdc"))
    from pxr import Usd, UsdGeom

    assert pxr and res["bytes"] < (tmp_path / "g.usdc").stat().st_size + 1
    stage = Usd.Stage.Open(str(tmp_path / "g.usdc"))
    curves = UsdGeom.BasisCurves(stage.GetPrimAtPath("/groom/fibres"))
    assert len(curves.GetCurveVertexCountsAttr().Get()) == 50
    assert curves.GetWrapAttr().Get() == "pinned"
