# SPDX-License-Identifier: GPL-3.0-or-later
"""Hair H4 in Blender: an exported groom loads through Blender's USD importer, keeps every curve, width and
melanin value, is shaded with Principled Hair (Chiang) and renders in Cycles (needs bpy)."""

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

from orrunfx.hair.kinds import KINDS
from orrunfx.hair.strands import Strands
from orrunfx.hair.usd import write_hair_usda
from orrunfx.render import blender_scene as bs


def _strands(kind: str, n: int, melanin: float, phase: float = 0.0) -> Strands:
    """n fibres on a ring, curving outward and down (the render job has no solver stack, so no engine)."""
    k = KINDS[kind]
    m = k.segments + 1
    u = np.linspace(0.0, 1.0, m)
    a = np.linspace(0.0, 2 * np.pi, n, endpoint=False)[:, None]
    r = 0.1 + 0.03 * np.sin(np.pi * u)[None]
    pts = np.stack([r * np.cos(a + phase * u), r * np.sin(a + phase * u),
                    1.0 + 0.05 - 0.15 * u[None] + 0 * a], -1)
    nrm = np.stack([np.cos(a) + 0 * u, np.sin(a) + 0 * u, 0 * a + 0 * u], -1)
    S = n
    return Strands(points=pts.reshape(-1, 3).astype(np.float32), counts=np.full(S, m, np.int32),
                   width=np.tile(k.radius_at(u), S).astype(np.float32), normal=nrm.reshape(-1, 3).astype(np.float32),
                   kind=np.full(S, kind, dtype=object), root_tri=np.full((S, 3), -1, np.int64),
                   root_uvw=np.zeros((S, 3), np.float32), ids=np.arange(S),
                   prim_extra={"melanin": np.full(S, melanin), "melanin_redness": np.full(S, 0.25)})


@pytest.fixture(scope="module")
def groom(tmp_path_factory):
    d = tmp_path_factory.mktemp("hair")
    st = _strands("hair", 500, 0.8)
    write_hair_usda(d / "groom.usda", [(0.0, st)], name="groom")
    write_hair_usda(d / "feathers.usda", [(0.0, _strands("feather", 40, 0.3))], name="feathers")
    write_hair_usda(d / "sim.usda", [(float(f), _strands("hair", 50, 0.5, 0.2 * f)) for f in range(3)], name="sim")
    return d, st


def test_groom_loads_exactly_and_renders(groom, tmp_path):
    d, st = groom
    a = bs.args(["--cache", str(d / "groom.usda"), "--out", str(tmp_path / "h_####"), "--frames", "0",
                 "--samples", "4", "--res", "160x120", "--device", "CPU"])
    info = bs.build(a)
    assert info["hair"] == 1 and info["boxes"] == 0
    hair = next(o for o in bpy.data.objects if o.type == "CURVES")
    assert len(hair.data.curves) == len(st)
    pos = np.array([p.position[:] for p in hair.data.points])
    assert np.abs(pos - st.points).max() < 1e-5
    radius = np.array([p.radius for p in hair.data.points])
    assert np.allclose(radius, st.width, rtol=1e-3)
    mel = np.array([v.value for v in hair.data.attributes["melanin"].data])
    assert np.allclose(mel, 0.8) and len(mel) == len(st)
    mat = hair.data.materials[0]
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_HAIR_PRINCIPLED")
    assert bsdf.model == "CHIANG" and bsdf.parametrization == "MELANIN"
    assert bsdf.inputs["Melanin"].is_linked and bsdf.inputs["Melanin Redness"].is_linked
    assert not any(o.name.startswith("Glass") for o in bpy.data.objects)  # no tank around a groom
    out = bs.render(a, info["frames"])
    assert len(out) == 1


def test_feathers_load_as_ribbons(groom, tmp_path):
    d, _ = groom
    a = bs.args(["--cache", str(d / "feathers.usda"), "--out", str(tmp_path / "f_####"), "--no-render"])
    info = bs.build(a)
    assert info["hair"] == 1 and info["boxes"] == 0  # ribbons are not dressed as boxes
    rib = next(o for o in bpy.data.objects if o.type == "MESH" and "melanin" in o.data.attributes)
    assert len(rib.data.polygons) == 40 * KINDS["feather"].segments
    assert rib.data.materials[0].name.startswith("Ribbons")


def test_simulated_groom_animates(groom, tmp_path):
    d, _ = groom
    a = bs.args(["--cache", str(d / "sim.usda"), "--out", str(tmp_path / "s_####"), "--no-render"])
    info = bs.build(a)
    assert (info["start"], info["end"]) == (0, 2)
    hair = next(o for o in bpy.data.objects if o.type == "CURVES")
    want = _strands("hair", 50, 0.5, 0.4).points
    bpy.context.scene.frame_set(2)
    ev = hair.evaluated_get(bpy.context.evaluated_depsgraph_get())
    got = np.array([p.position[:] for p in ev.data.points])
    assert np.abs(got - want).max() < 1e-5
