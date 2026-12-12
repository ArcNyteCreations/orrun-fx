# SPDX-License-Identifier: GPL-3.0-or-later
"""Hair H5: fibres as strand-aligned Gaussians (capsules) for Orrun Render, matching the groom exactly."""

import re
from pathlib import Path

import numpy as np
import pytest

from orrunfx.core.commands import CommandError, Engine
from orrunfx.hair import KINDS, Strands
from orrunfx.hair.splats import (
    HAIR_COLUMNS,
    HairSplats,
    fibre_gaussians,
    quat_to_matrix,
)

FIXTURE = Path(__file__).resolve().parents[1] / "data" / "hair" / "groom_small.npz"


def _engine(kind="hair", count=300, sim=False):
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


def _capsule_ends(g: HairSplats) -> tuple[np.ndarray, np.ndarray]:
    axis = quat_to_matrix(g.rotations)[:, :, 0]
    half = g.scales[:, :1].astype(np.float64) * axis
    return g.positions - half, g.positions + half


def test_each_segment_is_a_capsule_on_the_fibre():
    e = _engine()
    st = Strands.from_geometry(e.geometry("groom"))
    g = fibre_gaussians(st)
    assert len(g) == int(np.sum(st.counts - 1)) == 300 * 12
    a, b = _capsule_ends(g)
    off = st.offsets
    i0 = np.concatenate([np.arange(off[s], off[s + 1] - 1) for s in range(len(st))])
    assert np.abs(a - st.points[i0]).max() < 1e-6 and np.abs(b - st.points[i0 + 1]).max() < 1e-6
    R = quat_to_matrix(g.rotations)
    assert np.allclose(np.einsum("nij,nik->njk", R, R), np.eye(3), atol=1e-5)  # orthonormal
    assert np.allclose(np.linalg.det(R), 1.0, atol=1e-5)  # right-handed
    radius = 0.5 * (st.width[i0] + st.width[i0 + 1])
    assert np.allclose(g.scales[:, 1], radius) and np.allclose(g.scales[:, 2], radius)
    assert np.allclose(g.hair, [0.7, 0.3, 0.3, 0.3, 2.0])  # pigment from the node, Principled Hair defaults
    assert list(HAIR_COLUMNS) == ["melanin", "redness", "roughness", "radial_roughness", "tilt_deg"]
    assert np.array_equal(g.segment[:12], np.arange(12)) and np.all(g.fibre[:12] == 0)
    assert g.nbytes == 82 * len(g)  # the memory budget in the module notes


def test_flat_kinds_are_not_hair_rows():
    e = _engine("feather", count=40)
    g = fibre_gaussians(Strands.from_geometry(e.geometry("groom")))
    assert np.isnan(g.hair).all()
    assert g.scales[:, 1].max() == pytest.approx(KINDS["feather"].width / 2, rel=0.05)  # wide along the vane
    assert (g.scales[:, 1] >= g.scales[:, 2] - 1e-9).all()  # never thinner across than through


def test_round_trips_through_npz_and_usd(tmp_path):
    e = _engine(count=80)
    st = Strands.from_geometry(e.geometry("groom"))
    res = e.export_hair_splats("groom", str(tmp_path / "g.npz"))
    assert res["gaussians"] == 80 * 12 and res["hair_gaussians"] == 80 * 12 and res["frames"] == 1
    g = HairSplats.load_npz(tmp_path / "g.npz")
    ref = fibre_gaussians(st)
    for k in ("positions", "rotations", "scales", "hair", "fibre", "segment", "ids"):
        assert np.array_equal(getattr(g, k), getattr(ref, k)), k
    res = e.export_hair_splats("groom", str(tmp_path / "g.usda"))
    text = (tmp_path / "g.usda").read_text()
    assert 'def ParticleField3DGaussianSplat "groom"' in text and "elementSize = 5" in text
    pxr = pytest.importorskip("pxr")
    from pxr import Usd

    stage = Usd.Stage.Open(str(tmp_path / "g.usda"))
    prim = stage.GetPrimAtPath("/groom")
    assert prim.GetTypeName() == "ParticleField3DGaussianSplat", pxr
    pos = np.array(prim.GetAttribute("positions").Get())
    assert np.abs(pos - ref.positions).max() < 1e-6
    q = np.array([[x.GetReal(), *x.GetImaginary()] for x in prim.GetAttribute("orientations").Get()])
    assert np.abs(q - ref.rotations).max() < 1e-5
    hair = np.array(prim.GetAttribute("primvars:orrun:hair").Get()).reshape(-1, 5)
    assert np.allclose(hair, ref.hair, atol=1e-4)


def test_simulated_groom_writes_time_samples(tmp_path):
    e = _engine(count=40, sim=True)
    res = e.export_hair_splats("sim", str(tmp_path / "s.usda"), start=0, end=3)
    assert res["frames"] == 4
    text = (tmp_path / "s.usda").read_text()
    assert "point3f[] positions.timeSamples" in text and "quatf[] orientations.timeSamples" in text
    blocks = re.findall(r"^\s+(\d+): \[", text, re.MULTILINE)
    assert blocks.count("3") == 3  # positions, orientations, scales
    with pytest.raises(CommandError, match="one frame"):
        e.export_hair_splats("sim", str(tmp_path / "s.npz"), start=0, end=3)
    with pytest.raises(CommandError, match=r"\.npz, \.usda or \.usdc"):
        e.export_hair_splats("sim", str(tmp_path / "s.abc"))
    with pytest.raises(CommandError, match="no node"):
        e.export_hair_splats("nope", str(tmp_path / "x.npz"))


def test_renderer_fixture_is_a_valid_groom():
    """tests/data/hair/groom_small.npz is what Orrun Render's hair tests load (they never import the app).
    Rebuild it with ``python -m orrunfx.hair.splats_fixture`` after a contract change."""
    g = HairSplats.load_npz(FIXTURE)
    assert 1000 < len(g) < 20000 and len(g.ids) == len(g.kinds)
    hair = ~np.isnan(g.hair[:, 0])
    assert hair.sum() > 0 and (~hair).sum() > 0  # round hair plus a few flat fibres
    a, b = _capsule_ends(g)
    assert np.all(np.linalg.norm(b - a, axis=1) > 0)
    assert np.allclose(np.linalg.norm(g.rotations, axis=1), 1.0, atol=1e-5)
