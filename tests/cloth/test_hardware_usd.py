# SPDX-License-Identifier: GPL-3.0-or-later
"""Hardware in the USD cache: an animated Xform per piece, its render mesh, and its looks bound per face."""

import numpy as np
import pytest

from orrunfx.core.cache import CacheRecorder, hardware_render_mesh
from orrunfx.core.simulation import Simulation
from orrunfx.scene.scene import Attachment, Garment, Hardware, Panel, Scene
from orrunfx.solvers.cloth_zozo import box_mesh


def piece(**kw) -> Hardware:
    v, f, _ = box_mesh((0.02, 0.01, 0.005))
    return Hardware("buckle 1", (0.0, 0.0, 0.9), shape="mesh", points=tuple(map(tuple, v.tolist())),
                    triangles=tuple(map(tuple, f.tolist())), material="brass", **kw)  # fmt: skip


def test_render_mesh_prefers_the_fine_copy():
    h = piece()
    pts, tri = hardware_render_mesh(h)
    assert len(tri) == 12 and pts.shape == (8, 3)
    fine_v = np.asarray(h.points) * 1.01
    fine = piece(render_points=tuple(map(tuple, fine_v.tolist())), render_triangles=h.triangles)
    assert np.allclose(hardware_render_mesh(fine)[0], fine_v)


def test_falling_hardware_is_written_with_its_looks(tmp_path):
    s = Scene()
    s.settings.cloth_backend = "vbd"
    s.garments.append(Garment("g", [Panel("p", [(0, 0), (0.2, 0), (0.2, 0.2), (0, 0.2)], position=(0, 0.3, 1.0),
                                          rotation=(90, 0, 0))], []))  # fmt: skip
    s.attachments.append(Attachment("g", "p:2", "world"))
    s.hardware.append(piece(looks=("brass_polished", "enamel_red"), face_look=tuple([0] * 6 + [1] * 6)))
    sim = Simulation(s)
    rec = CacheRecorder()
    try:
        for _ in range(6):
            sim.step()
            rec.record(sim)
    finally:
        sim.close()
    path = tmp_path / "hw.usda"
    rec.write_usda(path, s)
    text = path.read_text()
    assert 'def Xform "buckle_1"' in text and 'def Material "enamel_red"' in text
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdShade

    stage = Usd.Stage.Open(str(path))
    xf = UsdGeom.Xformable(stage.GetPrimAtPath("/World/buckle_1"))
    z0 = xf.ComputeLocalToWorldTransform(1).ExtractTranslation()[2]
    z1 = xf.ComputeLocalToWorldTransform(6).ExtractTranslation()[2]
    assert z1 < z0 - 0.01  # it falls
    geo = stage.GetPrimAtPath("/World/buckle_1/geo")
    subsets = UsdGeom.Subset.GetGeomSubsets(UsdGeom.Imageable(geo), "face", "materialBind")
    assert sorted(len(ss.GetIndicesAttr().Get()) for ss in subsets) == [6, 6]
    mats = {UsdShade.MaterialBindingAPI(ss.GetPrim()).ComputeBoundMaterial()[0].GetPath().name for ss in subsets}
    assert mats == {"brass_polished", "enamel_red"}
