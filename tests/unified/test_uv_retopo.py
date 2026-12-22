# SPDX-License-Identifier: GPL-3.0-or-later
"""UV seams and packing, manual retopology (docs/plans/modeling-build.md acceptance 9 and 10)."""

import json

import numpy as np
import pytest

from orrunfx.core.commands import CommandError, Engine
from orrunfx.unified import uv as UV


@pytest.fixture(scope="module")
def remeshed():
    e = Engine()
    e.create_node("field_cylinder", "can", {"radius": 0.1, "height": 0.3})
    e.create_node("field_quad_remesh", "q", {"faces": 800, "layout": "regular"})
    e.connect("can", "field", "q", "field")
    return e


def test_packed_charts_never_overlap_and_fill_the_square(remeshed):
    rep = remeshed.uv_report("q")
    assert rep["overlap"] == 0.0
    assert rep["fill"] >= 0.6
    assert rep["uv_stretch_ok"] >= 0.95


def test_a_user_seam_splits_the_charts(remeshed):
    e = remeshed
    before = e.uv_report("q")["uv_charts"]
    seam = [[0.1 * np.cos(a), 0.1 * np.sin(a), 0.0] for a in np.linspace(0, 2 * np.pi, 64)]  # round the middle
    e.uv_seam_add("q", seam)
    g = e.geometry("q")
    qm = UV.from_geometry(g)
    rep = UV.report(qm)
    assert rep["uv_charts"] > before and rep["overlap"] == 0.0 and rep["uv_stretch_ok"] >= 0.95
    # every seam edge is a chart boundary: the two faces on it belong to different charts
    edge = float(np.mean([np.linalg.norm(qm.V[f[0]] - qm.V[f[1]]) for f in qm.F]))
    seam_e = UV.seam_edges(qm, [seam], 0.75 * edge)
    assert len(seam_e) >= 16
    owner: dict = {}
    for fi, f in enumerate(qm.F):
        k = f[f >= 0]
        for i in range(len(k)):
            a, b = int(k[i]), int(k[(i + 1) % len(k)])
            owner.setdefault((min(a, b), max(a, b)), []).append(fi)
    for ed in seam_e:
        fs = owner.get(ed, [])
        if len(fs) == 2:
            assert qm.chart[fs[0]] != qm.chart[fs[1]]
    e.uv_seams_clear("q")
    assert e.uv_report("q")["uv_charts"] == before


def test_uvs_round_trip_through_gltf_export(remeshed, tmp_path):
    seam = [[0.1 * np.cos(a), 0.1 * np.sin(a), 0.0] for a in np.linspace(0, 2 * np.pi, 64)]
    remeshed.field_export("can", str(tmp_path / "can.gltf"), faces=800, size=256, formats=["gltf"], seams=[seam])
    doc = json.loads((tmp_path / "can.gltf").read_text())
    assert any("TEXCOORD_0" in p["attributes"] for m in doc["meshes"] for p in m["primitives"])


def _sphere():
    e = Engine()
    e.create_node("field_sphere", "ball", {"radius": 0.2})
    e.retopo_new("ball", "rt")
    return e


def test_quad_draw_snaps_to_the_surface_and_extends():
    e = _sphere()
    pts = [[0.1, 0.1, 0.25], [-0.1, 0.1, 0.25], [-0.1, -0.1, 0.25], [0.1, -0.1, 0.25]]
    e.retopo_edit("rt", "quad", points=pts)
    e.retopo_edit("rt", "extend", edge=[0, 3], points=[[0.25, 0.1, 0.05], [0.25, -0.1, 0.05]])
    g = e.geometry("rt")
    cell = 0.4 / 128
    assert np.abs(np.linalg.norm(g.P, axis=1) - 0.2).max() < 0.25 * cell
    assert g.count("prim") == 2
    e.retopo_edit("rt", "relax", iters=3)
    assert np.abs(np.linalg.norm(e.geometry("rt").P, axis=1) - 0.2).max() < 0.25 * cell
    with pytest.raises(CommandError):
        e.retopo_edit("rt", "quad", points=pts[:2])


def test_mirror_makes_a_symmetric_cage():
    e = _sphere()
    e.retopo_edit("rt", "quad", points=[[0.0, 0.1, 0.2], [0.1, 0.1, 0.2], [0.1, -0.1, 0.2], [0.0, -0.1, 0.2]])
    e.retopo_edit("rt", "mirror", axis="x")
    P = e.geometry("rt").P
    assert len(P) == 6  # the two points on the plane are shared
    m = P.copy()
    m[:, 0] *= -1
    d = np.linalg.norm(P[:, None] - m[None], axis=2).min(1)
    assert d.max() < 1e-9


def test_export_obj_and_gltf(tmp_path):
    e = _sphere()
    e.retopo_edit("rt", "quad", points=[[0.1, 0.1, 0.25], [-0.1, 0.1, 0.25], [-0.1, -0.1, 0.25], [0.1, -0.1, 0.25]])
    obj = e.retopo_export("rt", str(tmp_path / "rt.obj"))
    txt = (tmp_path / "rt.obj").read_text()
    assert obj["faces"] == 1 and txt.count("\nv ") == 4 and "\nf 1 2 3 4" in txt
    e.retopo_export("rt", str(tmp_path / "rt.gltf"))
    doc = json.loads((tmp_path / "rt.gltf").read_text())
    import base64

    blob = base64.b64decode(doc["buffers"][0]["uri"].split(",", 1)[1])
    assert len(blob) == doc["buffers"][0]["byteLength"]
    pos = np.frombuffer(blob[: doc["bufferViews"][0]["byteLength"]], np.float32).reshape(-1, 3)
    idx = np.frombuffer(blob[doc["bufferViews"][1]["byteOffset"] :], np.uint32)
    assert len(pos) == 4 and len(idx) == 6 and idx.max() == 3
