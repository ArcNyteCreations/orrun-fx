# SPDX-License-Identifier: GPL-3.0-or-later
"""fibre_gaussians: fibres as strand-aligned Gaussians (capsules) for the U0 size baseline, matching the groom."""

import numpy as np
import pytest

from orrunfx.core.commands import Engine
from orrunfx.hair import KINDS, Strands
from orrunfx.hair.splats import (
    HAIR_COLUMNS,
    HairSplats,
    fibre_gaussians,
    quat_to_matrix,
)


def _engine(kind="hair", count=300):
    e = Engine()
    e.create_node("sphere_mesh", "head", {"radius": 0.1, "rows": 24, "columns": 48, "center": [0, 0, 1.0]})
    e.create_node("hair_roots", "roots", {"count": count, "seed": 1})
    e.create_node("groom_fibres", "groom", {"kind": kind, "length": 0.12, "segments": 12, "melanin": 0.7,
                                            "redness": 0.3})
    for a in [("head", "geometry", "roots", "skin"), ("roots", "roots", "groom", "roots"),
              ("head", "geometry", "groom", "skin")]:
        e.connect(*a)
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


def test_deprecated_splat_export_forwards_to_usd_curves(tmp_path):
    from orrunfx.core.commands import CommandError

    e = _engine(count=20)
    res = e.export_hair_splats("groom", str(tmp_path / "g.usda"))
    assert res["curves"] == 20 and "BasisCurves" in (tmp_path / "g.usda").read_text()
    with pytest.raises(CommandError, match="retired"):
        e.export_hair_splats("groom", str(tmp_path / "g.npz"))
